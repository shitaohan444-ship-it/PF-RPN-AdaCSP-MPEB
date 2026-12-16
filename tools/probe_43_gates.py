"""Read-only probe, phase 4.3, Parts A+B:
A (Fig. 2 data): A0 (fixed CSP) / E2 ep1 / S2 s42 ep3 / Ours s42 best x COCO/DIOR/UODD
  first-10 images: per-layer act / g_mean / ch_std + cascade delta it0..2 + MPEB
  summary (when present).
B (Fig. 3 data): Ours s42 best x DIOR test / COCO val2017 first-50 images:
  16x16 prototype cosine similarity (averaged per image) + P_cos / alpha / active,
  proposal boxes (last-layer sigmoid-normalized cxcywh returned by head.forward)
  matched to GT (IoU>=0.5), binned by the COCO area convention
  S(<32^2) / M(<96^2) / L(>=96^2), per-prototype soft-routing share and Top-1 hit share.
Strictly read-only: loads each model's best checkpoint, zero training, no mmdet/
source modification (runtime patches/hooks only); writes JSONs only under
work_dirs/paper1_fig43_probe/.
"""
import copy
import glob
import json
import os
import traceback
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
DEV = 'cuda:0'
OUT_DIR = 'work_dirs/paper1_fig43_probe'
N_GATE_IMG = 10
N_MPEB_IMG = 50
MODEL_TABLE = {
    'A0': ('a0_config/pf-rpn_coco-imagenet_embedded_cfg.py',
           'checkpoints/baseline_train_12ep/baseline_train_12ep/'
           'best_coco_bbox_AR@1000_epoch_3.pth'),
    'E2': ('configs/pf-rpn/paper1/e2_adacsp_s42.py',
           'checkpoints/e2_adacsp_s42/e2_adacsp_s42/'
           'best_coco_bbox_AR@1000_epoch_1.pth'),
    'S2': ('configs/pf-rpn/paper1/s2_twostage_s42.py',
           'checkpoints/s2_twostage_s42/s2_twostage_s42/'
           'best_coco_bbox_AR@1000_epoch_3.pth'),
    'Ours': ('configs/pf-rpn/paper1/ours_adacsp_mpebv3_difflr_3ep_s42.py',
             'checkpoints/ours_adacsp_mpebv3_difflr_3ep_s42/'
             'ours_adacsp_mpebv3_difflr_3ep_s42/'
             'best_coco_bbox_AR@1000_epoch_3.pth'),
}
DOMAINS = {
    'COCO': ('data/coco/annotations/instances_val2017.json',
             'data/coco/val2017'),
    'DIOR': ('data/cdfsod/DIOR/annotations/test_one_class.json',
             'data/cdfsod/DIOR/test'),
    'UODD': ('data/cdfsod/UODD/annotations/test_one_class.json',
             'data/cdfsod/UODD/test'),
}
K = 16
def first_n(ann_file, n):
    with open(ann_file) as f:
        ann = json.load(f)
    imgs = ann['images']
    assert len(imgs) >= n, '%s < %d' % (ann_file, n)
    return imgs[:n]
def ann_by_id(ann_file):
    with open(ann_file) as f:
        ann = json.load(f)
    return {a['id']: a for a in ann['annotations']}, \
        {i['id']: i for i in ann['images']}
def build_model(cfg_path, ckpt_path, name):
    cfg = Config.fromfile(cfg_path)
    from mmdet.registry import MODELS
    model = MODELS.build(copy.deepcopy(cfg.model)).to(DEV)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    del ckpt
    missing, unexpected = model.load_state_dict(sd, strict=True)
    del sd
    assert (not missing) and (not unexpected), \
        'strict load failed %s: missing=%s unexpected=%s' % (
            name, missing, unexpected)
    model.train()
    model.csp_diag = True
    return model, cfg
def run_gate(model, cfg, domain, img_paths, pipe_cfg):
    """Per-layer act / g_mean + delta; returns dict"""
    g_calls = []
    handle = None
    if getattr(model, 'csp_use_gate', False):
        def _hook(m, i, o):
            g_calls.append(o.detach().sigmoid())
        handle = model.csp_gate.register_forward_hook(_hook)
    levels = {lv: [] for lv in range(4)}
    deltas = []
    P_list = []
    per_branch = {i: [] for i in range(7)}
    captured_P = []
    def _ft(img_feats, text_dict, batch_data_samples=None):
        out = _orig_ft(img_feats, text_dict, batch_data_samples)
        if 'mpeb_prototypes' in text_dict:
            captured_P.append(text_dict['mpeb_prototypes'].detach().clone())
        return out
    _orig_ft = model.forward_transformer
    model.forward_transformer = _ft
    from mmcv.transforms import Compose
    pipeline = Compose(pipe_cfg)
    for p in img_paths:
        captured_P.clear()
        data = pipeline(dict(img_path=p))
        ds = data['data_samples']
        ds.set_metainfo({'batch_input_shape': tuple(ds.img_shape)})
        inp = data['inputs']
        if not torch.is_tensor(inp):
            inp = torch.from_numpy(inp)
        batch = model.data_preprocessor(
            {'inputs': [inp.to(DEV)], 'data_samples': [ds]}, training=True)
        with torch.no_grad():
            model._run_forward(batch, mode='loss')
        if model.use_mpeb:
            assert len(captured_P) == 1, 'P capture=%d' % len(captured_P)
            P_list.append(captured_P[0])
            for i in range(7):
                d = model.bbox_head.cls_branches[i]._mpeb_diag
                assert d is not None, 'branch %d diag missing' % i
                per_branch[i].append(d)
        recs = [r for r in model._csp_diag if 'act' in r]
        assert len(recs) == 12, 'csp recs=%d' % len(recs)
        for r in recs:
            levels[r['lv']].append(r)
        deltas.extend(r['delta'] for r in model._csp_diag if 'delta' in r)
        del batch
    if handle is not None:
        handle.remove()
    out = {'domain': domain, 'n_img': len(img_paths)}
    for lv in (3, 2, 1, 0):
        recs = levels[lv]
        out['lv%d' % lv] = {
            'act': float(np.mean([r['act'] for r in recs])),
        }
        if 'gate_mean' in recs[0]:
            out['lv%d' % lv]['g_mean'] = float(
                np.mean([r['gate_mean'] for r in recs]))
            out['lv%d' % lv]['g_std'] = float(
                np.std([r['gate_mean'] for r in recs]))
            gis = [g for c, g in enumerate(g_calls) if 3 - (c % 4) == lv]
            if gis:
                out['lv%d' % lv]['ch_std'] = float(np.mean(
                    [g.std(dim=2).mean().item() for g in gis]))
    out['delta'] = [float(np.mean(deltas[i::3])) for i in range(3)]
    if model.use_mpeb:
        Pmat = torch.stack(P_list)
        pn = F.normalize(Pmat[:, 0], dim=-1)
        S = torch.bmm(pn, pn.transpose(1, 2))
        off = (1.0 - torch.eye(K, device=S.device)).bool()
        vals = S[:, off]
        acts = [[d['active_protos'] for d in per_branch[i]]
                for i in range(7)]
        uses = [[d['max_usage'] for d in per_branch[i]]
                for i in range(7)]
        out['mpeb'] = {
            'P_cos_m': float(vals.mean()),
            'P_cos_min': float(vals.min()),
            'P_cos_max': float(vals.max()),
            'alpha': float(model.mpeb_alpha.item()),
            'active': float(np.mean([sum(a) / len(a) for a in acts])),
            'max_usage': float(np.mean([sum(u) / len(u) for u in uses])),
        }
    return out
def recompute_routing(vf, mpeb_prototypes, tau):
    """Deterministic recomputation, line-identical to grounding_dino_head.py MPEB v3 routing"""
    x_n = F.normalize(vf, dim=-1)
    p_n = F.normalize(mpeb_prototypes, dim=-1)
    cos = torch.bmm(x_n, p_n.transpose(1, 2))
    logits = (cos - cos.mean(dim=-1, keepdim=True)) / tau
    k = min(4, mpeb_prototypes.size(1))
    _, topk_idx = logits.topk(k, dim=-1)
    keep = torch.zeros_like(logits).scatter_(-1, topk_idx, 1.0)
    logits = logits.masked_fill(keep == 0, float('-inf'))
    return torch.softmax(logits, dim=-1)
def run_mpeb_spec(model, cfg, ann_file, img_dir, n, tag):
    """Fig. 3 data: prototype similarity + per-prototype scale specialization; writes JSON"""
    from mmcv.transforms import Compose
    from mmdet.structures.bbox import bbox_overlaps
    pipeline = Compose(cfg.test_pipeline)
    ann, imgmap = ann_by_id(ann_file)
    imgs = first_n(ann_file, n)
    captured_P = []
    captured_a = []
    captured_coords = []
    def _ft(img_feats, text_dict, batch_data_samples=None):
        out = _orig_ft(img_feats, text_dict, batch_data_samples)
        if 'mpeb_prototypes' in text_dict:
            captured_P.append(text_dict['mpeb_prototypes'].detach().clone())
        return out
    _orig_ft = model.forward_transformer
    model.forward_transformer = _ft
    _orig_hf = model.bbox_head.forward
    def _hf(*args, **kw):
        ret = _orig_hf(*args, **kw)
        captured_coords.append(ret[1][-1].detach().clone())
        return ret
    model.bbox_head.forward = _hf
    b5 = model.bbox_head.cls_branches[5]
    _orig_b5 = b5.forward
    def _b5(vf, tf, ttm, mpeb_prototypes=None):
        a = recompute_routing(vf, mpeb_prototypes, b5.mpeb_tau)
        captured_a.append(a.detach().clone())
        return _orig_b5(vf, tf, ttm, mpeb_prototypes)
    b5.forward = _b5
    bins = {'S': [], 'M': [], 'L': []}
    sims = []
    p_cos = []
    per_branch = {i: [] for i in range(7)}
    ids_used = []
    for img in imgs:
        img_id = img['id']
        p = os.path.join(img_dir, img['file_name'])
        captured_P.clear()
        captured_a.clear()
        captured_coords.clear()
        data = pipeline(dict(img_path=p))
        ds = data['data_samples']
        img_anns = [a for a in ann.values() if a['image_id'] == img_id]
        gt_boxes = [[b[0], b[1], b[0] + b[2], b[1] + b[3]]
                    for b in (a['bbox'] for a in img_anns)]
        gt_areas = [float((b[2] - b[0]) * (b[3] - b[1])) for b in gt_boxes]
        if len(gt_boxes) == 0:
            continue
        ids_used.append(img_id)
        ds.set_metainfo({'batch_input_shape': tuple(ds.img_shape)})
        inp = data['inputs']
        if not torch.is_tensor(inp):
            inp = torch.from_numpy(inp)
        H, W = ds.img_shape
        batch = model.data_preprocessor(
            {'inputs': [inp.to(DEV)], 'data_samples': [ds]}, training=True)
        with torch.no_grad():
            model._run_forward(batch, mode='loss')
        assert len(captured_P) == 1, 'P=%d' % len(captured_P)
        assert len(captured_a) == 1, 'a=%d' % len(captured_a)
        assert len(captured_coords) == 1, 'coords=%d' % len(captured_coords)
        P = captured_P[0][0]
        pn = F.normalize(P, dim=-1)
        S = torch.mm(pn, pn.t())
        off = (1.0 - torch.eye(K, device=S.device)).bool()
        sims.append(S.detach().cpu().numpy())
        p_cos.append(float(S[off].mean()))
        for i in range(7):
            d = model.bbox_head.cls_branches[i]._mpeb_diag
            assert d is not None
            per_branch[i].append(d)
        c = captured_coords[0][0]
        x1 = (c[:, 0] - c[:, 2] / 2) * W
        y1 = (c[:, 1] - c[:, 3] / 2) * H
        x2 = (c[:, 0] + c[:, 2] / 2) * W
        y2 = (c[:, 1] + c[:, 3] / 2) * H
        prop = torch.stack([x1, y1, x2, y2], dim=-1)
        gt = torch.as_tensor(np.array(gt_boxes), dtype=torch.float32,
                             device=prop.device)
        ious = bbox_overlaps(prop, gt)
        pos = ious.max(dim=1)[0] >= 0.5
        if pos.sum() == 0:
            continue
        a = captured_a[0][0]
        gt_areas_t = torch.as_tensor(gt_areas, dtype=torch.float32,
                                     device=prop.device)
        matched_areas = gt_areas_t[ious.argmax(dim=1)].tolist()
        for qi in pos.nonzero(as_tuple=True)[0].tolist():
            ar = matched_areas[qi]
            bin_key = 'S' if ar < 32 * 32 else ('M' if ar < 96 * 96 else 'L')
            bins[bin_key].append((a[qi].detach().cpu().numpy(), float(ar)))
        del batch
    sim_mean = np.mean(sims, axis=0)
    acts = [[d['active_protos'] for d in per_branch[i]] for i in range(7)]
    uses = [[d['max_usage'] for d in per_branch[i]] for i in range(7)]
    result = {
        'tag': tag, 'n_img': len(ids_used), 'img_ids': ids_used,
        'sim_mean': sim_mean.tolist(),
        'P_cos_m': float(np.mean(p_cos)),
        'P_cos_min': float(np.min(p_cos)),
        'P_cos_max': float(np.max(p_cos)),
        'alpha': float(model.mpeb_alpha.item()),
        'active': float(np.mean([sum(a) / len(a) for a in acts])),
        'max_usage': float(np.mean([sum(u) / len(u) for u in uses])),
        'bins': {},
    }
    for bk, rows in bins.items():
        if not rows:
            result['bins'][bk] = {'count': 0}
            continue
        arr = np.stack([r[0] for r in rows])
        soft = arr.mean(axis=0)
        top1 = np.bincount(arr.argmax(axis=1), minlength=K) / len(arr)
        result['bins'][bk] = {
            'count': int(len(rows)),
            'soft_share': soft.tolist(),
            'top1_share': top1.tolist(),
            'gt_area_mean': float(np.mean([r[1] for r in rows])),
        }
    path = os.path.join(OUT_DIR, 'fig2_%s.json' % tag)
    with open(path, 'w') as f:
        json.dump(result, f, indent=1)
    print('WROTE %s (n_img=%d S=%d M=%d L=%d)' % (
        path, result['n_img'],
        result['bins']['S']['count'], result['bins']['M']['count'],
        result['bins']['L']['count']), flush=True)
def main():
    from mmengine.registry import DefaultScope
    DefaultScope.get_instance('probe-43', scope_name='mmdet')
    from mmdet.models.data_preprocessors import DetDataPreprocessor
    from mmdet.models.detectors.pf_rpn import PFRPN
    from mmdet.registry import MODELS
    os.makedirs(OUT_DIR, exist_ok=True)
    np.random.seed(42)
    torch.manual_seed(42)
    cfg_coco_pipe = None
    dom_cfgs = {}
    for dom, (ann_f, img_dir) in DOMAINS.items():
        if dom == 'COCO':
            dom_cfgs[dom] = None
        else:
            c = Config.fromfile(
                'configs/pf-rpn/CDFSOD/%s.py'
                % {'DIOR': 'dior', 'UODD': 'uodd'}[dom])
            dom_cfgs[dom] = c
    gate_results = {}
    for name, (cfg_path, ckpt_path) in MODEL_TABLE.items():
        print('=== MODEL %s ===' % name, flush=True)
        model, cfg = build_model(cfg_path, ckpt_path, name)
        if name == 'A0':
            assert model.csp_mode == 'fixed' and not model.use_mpeb
        elif name == 'E2':
            assert model.csp_mode == 'quantile' and model.csp_use_gate \
                and not model.use_mpeb
        else:
            assert model.csp_mode == 'quantile' and model.csp_use_gate \
                and model.use_mpeb and model.mpeb_version == 'v3'
        gate_results[name] = {}
        for dom, (ann_f, img_dir) in DOMAINS.items():
            imgs = first_n(ann_f, N_GATE_IMG)
            paths = [os.path.join(img_dir, i['file_name']) for i in imgs]
            pipe_cfg = cfg.test_pipeline if dom == 'COCO' \
                else dom_cfgs[dom].test_pipeline
            r = run_gate(model, cfg, dom, paths, pipe_cfg)
            gate_results[name][dom] = r
            print('  [%s/%s] lv3 act=%.4f%s delta=%s%s' % (
                name, dom, r['lv3']['act'],
                (' g_mean=%.4f' % r['lv3']['g_mean'])
                if 'g_mean' in r['lv3'] else '',
                ','.join('%.4f' % d for d in r['delta']),
                (' mpeb P_cos=%.4f alpha=%.4f active=%.1f'
                 % (r['mpeb']['P_cos_m'], r['mpeb']['alpha'],
                    r['mpeb']['active'])) if 'mpeb' in r else ''),
                flush=True)
        if name == 'Ours':
            for dom in ('DIOR', 'COCO'):
                ann_f, img_dir = DOMAINS[dom]
                pipe_cfg = dom_cfgs[dom].test_pipeline if dom == 'DIOR' \
                    else cfg.test_pipeline
                print('  Fig2 %s: running %d images...' % (dom, N_MPEB_IMG),
                      flush=True)
                run_mpeb_spec(model, cfg, ann_f, img_dir, N_MPEB_IMG,
                              dom.lower())
        del model
        torch.cuda.empty_cache()
    with open(os.path.join(OUT_DIR, 'fig1_gates.json'), 'w') as f:
        json.dump(gate_results, f, indent=1)
    print('FIG1_GATES_JSON_DONE', flush=True)
if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        print('PROBE43_GATES_ERROR', flush=True)
        raise
