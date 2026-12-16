"""Frozen 19-dataset evaluation driver for Paper 1 (rebuilds the 20261114
A0 Best-AR@900 protocol).
Usage (from the repository root, in the pf_rpn_retry environment):
  python tools/eval_19datasets_frozen.py --ckpt checkpoints/baseline_train_12ep/baseline_train_12ep/best_coco_bbox_AR@1000_epoch_3.pth --suite all
  python tools/eval_19datasets_frozen.py --ckpt <ckpt> --suite cdfsod
  python tools/eval_19datasets_frozen.py --ckpt <ckpt> --suite odinw13 --only UODD
Frozen protocol (identical to the historical evaluation chain):
  - Official dataset configs are used as-is; --cfg-options overrides the val/test
    evaluator with proposal_nums=(100, 300, 900); each dataset gets its own
    work_dir and outfile_prefix.
  - The metric key 'coco/bbox_AR@1000' is mmdet's hardcoded key; the value is
    computed with maxDets=900 and recorded as AR@900.
  - Mean statistics skip -1 entries for datasets without GT at that scale
    (same convention as the historical per_dataset_results.csv).
  - 11-key hard lock: any --cfg-options touching a frozen model key
    (csp_mode, csp_quantile_tau, csp_use_gate, csp_order, use_mpeb,
    mpeb_num_prototypes, mpeb_tau, mpeb_div_weight, mpeb_div_rho,
    mpeb_init_scale, mpeb_version) fails the run with a hard error.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITES = {
    'cdfsod': {
        'ArTaxOr': 'configs/pf-rpn/CDFSOD/artaxor.py',
        'Clipart1k': 'configs/pf-rpn/CDFSOD/clipart1k.py',
        'DIOR': 'configs/pf-rpn/CDFSOD/dior.py',
        'DeepFish': 'configs/pf-rpn/CDFSOD/deepfish.py',
        'NEU-DET': 'configs/pf-rpn/CDFSOD/neudet.py',
        'UODD': 'configs/pf-rpn/CDFSOD/uodd.py',
    },
    'odinw13': {
        'AerialMaritimeDrone': 'configs/pf-rpn/ODinW13/AerialMaritimeDrone_large.py',
        'Aquarium': 'configs/pf-rpn/ODinW13/Aquarium.py',
        'CottontailRabbits': 'configs/pf-rpn/ODinW13/CottontailRabbits.py',
        'EgoHands': 'configs/pf-rpn/ODinW13/EgoHands_generic.py',
        'NorthAmericaMushrooms': 'configs/pf-rpn/ODinW13/NorthAmericaMushrooms.py',
        'Packages': 'configs/pf-rpn/ODinW13/Packages.py',
        'PascalVOC': 'configs/pf-rpn/ODinW13/PascalVOC.py',
        'pistols': 'configs/pf-rpn/ODinW13/pistols.py',
        'pothole': 'configs/pf-rpn/ODinW13/pothole.py',
        'Raccoon': 'configs/pf-rpn/ODinW13/Raccoon.py',
        'ShellfishOpenImages': 'configs/pf-rpn/ODinW13/ShellfishOpenImages.py',
        'thermalDogsAndPeople': 'configs/pf-rpn/ODinW13/thermalDogsAndPeople.py',
        'VehiclesOpenImages': 'configs/pf-rpn/ODinW13/VehiclesOpenImages.py',
    },
}
METRIC_RE = re.compile(r'coco/bbox_(\w+)@?(\d*):\s*([\d.-]+)')
def parse_row(console):
    """Parse metric lines from console output (last occurrence of each metric wins)."""
    pairs = {}
    for m in METRIC_RE.finditer(console):
        pairs['{}{}'.format(m.group(1), m.group(2))] = float(m.group(3))
    row = {
        'AR@100': pairs.get('AR100', -1.0),
        'AR@300': pairs.get('AR300', -1.0),
        'AR@900': pairs.get('AR1000', -1.0),
        'ARs@900': pairs.get('AR_s1000', -1.0),
        'ARm@900': pairs.get('AR_m1000', -1.0),
        'ARl@900': pairs.get('AR_l1000', -1.0),
        'mAP': pairs.get('mAP', -1.0),
    }
    note = []
    for k in ('ARs@900', 'ARm@900', 'ARl@900'):
        if row[k] == -1.0:
            note.append('no-{}-GT'.format({'ARs@900': 'small', 'ARm@900': 'medium',
                                           'ARl@900': 'large'}[k]))
    row['note'] = ';'.join(note)
    return row
LOCK_KEYS = ('csp_mode', 'csp_quantile_tau', 'csp_use_gate', 'csp_order',
             'use_mpeb', 'mpeb_num_prototypes', 'mpeb_tau',
             'mpeb_div_weight', 'mpeb_div_rho', 'mpeb_init_scale',
             'mpeb_version')
def hard_lock_check(console, extra_options):
    """Mismatch-prevention hard lock: returns a list of problems (empty = pass).
      1) --cfg-options keys in LOCK_KEYS must appear by value in the dumped run config;
      2) missing/unexpected-keys log lines must not contain 'csp_gate' or 'mpeb'.
      Plain A0 evaluation (no relevant cfg-options, no protected-key logs) is unaffected.
    """
    problems = []
    if extra_options:
        for opt in extra_options:
            if '=' not in opt:
                continue
            key_path, val = opt.split('=', 1)
            key = key_path.split('.')[-1]
            if key not in LOCK_KEYS:
                continue
            val = val.strip().strip('\'"')
            matched = False
            try:
                val_float = float(val)
            except ValueError:
                val_float = None
            if val_float is not None:
                num_pat = re.compile(
                    r'(?:^|[\s,(])%s\s*=\s*([^\s,}\)]+)' % re.escape(key))
                for m in num_pat.finditer(console):
                    try:
                        if abs(float(m.group(1)) - val_float) < 1e-9:
                            matched = True
                            break
                    except ValueError:
                        continue
            else:
                pat = re.compile(
                    r'(?:^|[\s,(])%s\s*=\s*[\'"]?%s[\'"]?(?=[,\s}\)])' % (
                        re.escape(key), re.escape(val)))
                matched = bool(pat.search(console))
            if not matched:
                problems.append(
                    'cfg-option not effective in running config: {}={}'.format(
                        key_path, val))
    for kind in ('missing', 'unexpected'):
        for m in re.finditer(r'%s[_ ]?keys?\b[^\n]{0,600}' % kind, console, re.I):
            seg = m.group(0)
            if 'csp_gate' in seg or 'mpeb' in seg:
                problems.append(
                    '%s keys contain protected param: %s' % (
                        kind, seg.strip()[:180]))
    return problems
def make_mini_ann(cfg_path, max_images, out_dir):
    """Create a mini ann file with the first max_images images of a dataset config
    (dry-run check only; never runs the full set)."""
    from mmengine.config import Config
    cfg = Config.fromfile(cfg_path)
    ds = cfg.test_dataloader.dataset
    ann = ds.get('ann_file')
    if not ann:
        return None
    if not os.path.isabs(ann):
        root = ds.get('data_root') or cfg.get('data_root') or ''
        if root:
            ann = os.path.join(root, ann)
    with open(ann) as f:
        ann_data = json.load(f)
    imgs = ann_data['images'][:max_images]
    ids = {i['id'] for i in imgs}
    ann_data['images'] = imgs
    ann_data['annotations'] = [a for a in ann_data['annotations']
                               if a['image_id'] in ids]
    mini_path = os.path.join(out_dir, 'mini_ann_%d.json' % max_images)
    with open(mini_path, 'w') as f:
        json.dump(ann_data, f)
    return mini_path
def run_one(benchmark, name, cfg_path, ckpt, out_root, extra_options=None):
    out_dir = os.path.join(out_root, benchmark, name)
    os.makedirs(os.path.join(out_dir, 'predictions'), exist_ok=True)
    preds = os.path.join(out_dir, 'predictions', 'preds')
    console_path = os.path.join(out_dir, 'console.log')
    if os.path.exists(console_path):
        with open(console_path) as f:
            prev_console = f.read()
        if 'coco/bbox_mAP:' in prev_console:
            prev_problems = hard_lock_check(prev_console, extra_options)
            if prev_problems:
                print('[{}] ====== LOCK-FAIL {}/{} (cached run): {} ======'.format(
                    time.strftime('%H:%M:%S'), benchmark, name,
                    ' || '.join(prev_problems)), flush=True)
                return 'LOCK_FAIL', 0.0
            print('[{}] ====== SKIP {}/{} (already completed) ======'.format(
                time.strftime('%H:%M:%S'), benchmark, name), flush=True)
            return parse_row(prev_console), 0.0
    cmd = [
        sys.executable, 'tools/test.py', cfg_path, ckpt,
        '--work-dir', out_dir,
        '--cfg-options',
        'val_evaluator.proposal_nums=(100,300,900)',
        'test_evaluator.proposal_nums=(100,300,900)',
        'test_evaluator.outfile_prefix={}'.format(preds),
    ]
    if extra_options:
        cmd += list(extra_options)
    t0 = time.time()
    print('[{}] ====== START {}/{} ({}) ======'.format(
        time.strftime('%H:%M:%S'), benchmark, name, cfg_path), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    elapsed = time.time() - t0
    console = r.stdout + '\n' + r.stderr
    with open(os.path.join(out_dir, 'console.log'), 'w') as f:
        f.write(console)
    lock_problems = hard_lock_check(console, extra_options)
    if lock_problems:
        print('[{}] ====== LOCK-FAIL {}/{}: {} ======'.format(
            time.strftime('%H:%M:%S'), benchmark, name,
            ' || '.join(lock_problems)), flush=True)
        return 'LOCK_FAIL', elapsed
    if r.returncode != 0:
        print('[{}] ====== FAIL {}/{} rc={} ======'.format(
            time.strftime('%H:%M:%S'), benchmark, name, r.returncode), flush=True)
        return None, elapsed
    row = parse_row(console)
    print('[{}] ====== END {}/{} rc=0 ({:.1f}s) AR@100={:.3f} AR@900={:.3f} ARs={:.3f} ======'.format(
        time.strftime('%H:%M:%S'), benchmark, name, elapsed,
        row['AR@100'], row['AR@900'], row['ARs@900']), flush=True)
    return row, elapsed
def suite_mean(rows):
    metrics = ['AR@100', 'AR@300', 'AR@900', 'ARs@900', 'ARm@900', 'ARl@900']
    mean = {}
    for m in metrics:
        vals = [r[m] for r in rows if r[m] != -1.0]
        mean[m] = sum(vals) / len(vals) if vals else -1.0
    mean['mAP'] = -1.0
    return mean
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--suite', choices=['all', 'cdfsod', 'odinw13'], default='all')
    ap.add_argument('--only', default=None, help='only run this dataset (calibration)')
    ap.add_argument('--tag', default=time.strftime('%Y%m%d_%H%M%S'))
    ap.add_argument('--out-root', default=None, help='override full output dir (relative to repo root)')
    ap.add_argument('--tag-in-path', action='store_true',
                    help='append tag as a subdir of out-root (for sweeps sharing one root)')
    ap.add_argument('--cfg-options', nargs='*', default=None,
                    help='extra --cfg-options key=value pairs forwarded to tools/test.py')
    ap.add_argument('--max-images', type=int, default=None,
                    help='dry-run check: keep only the first N images of each '
                         'dataset (builds a mini ann file), never runs the full set')
    args = ap.parse_args()
    if args.out_root:
        out_root = os.path.join(REPO_ROOT, args.out_root)
        if args.tag_in_path:
            out_root = os.path.join(out_root, args.tag)
    else:
        out_root = os.path.join(REPO_ROOT, 'experiments', 'eval_19datasets', args.tag)
    os.makedirs(os.path.join(out_root, 'summary'), exist_ok=True)
    ckpt_sha = hashlib.sha256(open(args.ckpt, 'rb').read()).hexdigest()
    manifest = {
        'run_tag': args.tag,
        'checkpoint': args.ckpt,
        'checkpoint_sha256': ckpt_sha,
        'protocol': {
            'proposal_nums': [100, 300, 900],
            'override': 'val_evaluator+test_evaluator via --cfg-options',
            'AR@1000_key': 'value computed with maxDets=900 (mmdet hardcoded key)',
        },
        'datasets': {},
        'elapsed_sec': {},
    }
    all_rows = {}
    for suite in (['cdfsod'] if args.suite in ('cdfsod', 'all') else []) + \
                 (['odinw13'] if args.suite in ('odinw13', 'all') else []):
        for name, cfg_path in SUITES[suite].items():
            if args.only and name != args.only:
                continue
            extra = list(args.cfg_options) if args.cfg_options else []
            if args.max_images:
                mini = make_mini_ann(cfg_path, args.max_images, out_root)
                if mini is None:
                    print('!! {} has no ann_file, cannot build mini ann'.format(
                        name), flush=True)
                    continue
                extra.append('test_dataloader.dataset.ann_file="{}"'.format(mini))
            row, elapsed = run_one(suite, name, cfg_path, args.ckpt, out_root,
                                   extra)
            if row == 'LOCK_FAIL':
                print('!! LOCK-FAIL: aborting chain with non-zero exit '
                      '(config/weights mismatch detected).', flush=True)
                sys.exit(3)
            if row is None:
                print('!! {} failed, see console.log'.format(name), flush=True)
                continue
            all_rows[(suite, name)] = row
            manifest['datasets']['{}/{}'.format(suite, name)] = row
            manifest['elapsed_sec']['{}/{}'.format(suite, name)] = round(elapsed, 1)
    csv_path = os.path.join(out_root, 'summary', 'per_dataset_results.csv')
    header = ['benchmark', 'dataset', 'AR@100', 'AR@300', 'AR@900',
              'ARs@900', 'ARm@900', 'ARl@900', 'mAP', 'note']
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for suite in ('cdfsod', 'odinw13'):
            for name in SUITES[suite]:
                key = (suite, name)
                if key not in all_rows:
                    continue
                r = all_rows[key]
                w.writerow([suite, name, r['AR@100'], r['AR@300'], r['AR@900'],
                            r['ARs@900'], r['ARm@900'], r['ARl@900'], r['mAP'], r['note']])
    for suite in ('cdfsod', 'odinw13'):
        rows = [all_rows[(suite, n)] for n in SUITES[suite] if (suite, n) in all_rows]
        if not rows:
            continue
        mean = suite_mean(rows)
        with open(os.path.join(out_root, 'summary', '{}_mean.csv'.format(
                'CDFSOD' if suite == 'cdfsod' else 'ODinW13')), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['AR@100', 'AR@300', 'AR@900', 'ARs@900', 'ARm@900', 'ARl@900'])
            w.writerow([mean['AR@100'], mean['AR@300'], mean['AR@900'],
                        mean['ARs@900'], mean['ARm@900'], mean['ARl@900']])
        print('=== {} mean: AR@100={:.3f} AR@300={:.3f} AR@900={:.3f} ARs={:.3f} ARm={:.3f} ARl={:.3f} ==='.format(
            suite, mean['AR@100'], mean['AR@300'], mean['AR@900'],
            mean['ARs@900'], mean['ARm@900'], mean['ARl@900']), flush=True)
        manifest['{}_mean'.format(suite)] = mean
    with open(os.path.join(out_root, 'summary', 'evaluation_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print('CHAIN_ALL_DONE tag={} csv={}'.format(args.tag, csv_path), flush=True)
if __name__ == '__main__':
    main()
