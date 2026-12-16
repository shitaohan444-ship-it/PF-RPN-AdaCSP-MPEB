"""Phase 4.3 Fig. 3 supplement: the COCO val2017 first-50 images contain very few
small/medium objects (S=1 / M=3). To cover the intended scale bins, scan forward
until small>=50 and medium>=100 (cap 500 images), and dump fig2_coco_supp.json.
The first-50 images still serve the similarity heatmap (as in the original spec);
this supplement only serves the scale-specialization heatmap.
Strictly read-only, same conventions/patches as probe_43_gates.py; no mmdet/ modification.
"""
import copy
import json
import os
import traceback
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
DEV = 'cuda:0'
OUT_DIR = 'work_dirs/paper1_fig43_probe'
CFG = 'configs/pf-rpn/paper1/ours_adacsp_mpebv3_difflr_3ep_s42.py'
CKPT = ('checkpoints/ours_adacsp_mpebv3_difflr_3ep_s42/'
        'ours_adacsp_mpebv3_difflr_3ep_s42/'
        'best_coco_bbox_AR@1000_epoch_3.pth')
ANN = 'data/coco/annotations/instances_val2017.json'
IMG_DIR = 'data/coco/val2017'
START = 50
CAP = 550
NEED_S, NEED_M = 50, 100
K = 16
def recompute_routing(vf, mpeb_prototypes, tau):
    x_n = F.normalize(vf, dim=-1)
    p_n = F.normalize(mpeb_prototypes, dim=-1)
    cos = torch.bmm(x_n, p_n.transpose(1, 2))
    logits = (cos - cos.mean(dim=-1, keepdim=True)) / tau
    k = min(4, mpeb_prototypes.size(1))
    _, topk_idx = logits.topk(k, dim=-1)
    keep = torch.zeros_like(logits).scatter_(-1, topk_idx, 1.0)
    logits = logits.masked_fill(keep == 0, float('-inf'))
    return torch.softmax(logits, dim=-1)
def main():
    from mmengine.registry import DefaultScope
    DefaultScope.get_instance('probe-43-coco-supp', scope_name='mmdet')
    from mmcv.transforms import Compose
    from mmdet.models.data_preprocessors import DetDataPreprocessor
    from mmdet.models.detectors.pf_rpn import PFRPN
    from mmdet.structures.bbox import bbox_overlaps
    from mmdet.registry import MODELS
    np.random.seed(42)
    torch.manual_seed(42)
    cfg = Config.fromfile(CFG)
    model = MODELS.build(copy.deepcopy(cfg.model)).to(DEV)
    sd = torch.load(CKPT, map_location='cpu')
    sd = sd['state_dict'] if 'state_dict' in sd else sd
    missing, unexpected = model.load_state_dict(sd, strict=True)
    del sd
    assert (not missing) and (not unexpected)
    model.train()
    model.csp_diag = True
    with open(ANN) as f:
        ann = json.load(f)
    imgs = ann['images']
    by_id = {}
    for a in ann['annotations']:
        x, y, w, h = a['bbox']
        by_id.setdefault(a['image_id'], []).append([x, y, x + w, y + h])
    captured_P, captured_a, captured_coords = [], [], []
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
    pipeline = Compose(cfg.test_pipeline)
    bins = {'S': [], 'M': [], 'L': []}
    ids_used = []
    n_skipped = 0
    for img in imgs[START:CAP]:
        img_id = img['id']
        gt_boxes = by_id.get(img_id, [])
        if not gt_boxes:
            continue
        n_s = len(bins['S'])
        n_m = len(bins['M'])
        if n_s >= NEED_S and n_m >= NEED_M:
            break
        p = os.path.join(IMG_DIR, img['file_name'])
        captured_P.clear()
        captured_a.clear()
        captured_coords.clear()
        data = pipeline(dict(img_path=p))
        ds = data['data_samples']
        gt_areas = [float((b[2] - b[0]) * (b[3] - b[1])) for b in gt_boxes]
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
        assert len(captured_a) == 1 and len(captured_coords) == 1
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
            n_skipped += 1
            continue
        a = captured_a[0][0]
        gt_areas_t = torch.as_tensor(gt_areas, dtype=torch.float32,
                                     device=prop.device)
        matched_areas = gt_areas_t[ious.argmax(dim=1)].tolist()
        for qi in pos.nonzero(as_tuple=True)[0].tolist():
            ar = matched_areas[qi]
            bk = 'S' if ar < 32 * 32 else ('M' if ar < 96 * 96 else 'L')
            bins[bk].append((a[qi].detach().cpu().numpy(), float(ar)))
        del batch
    result = {
        'tag': 'coco_supp', 'start': START, 'cap': CAP,
        'n_img': len(ids_used), 'n_no_pos': n_skipped,
        'img_ids': ids_used, 'bins': {},
        'note': 'COCO val first-50 lacks S/M; continuous scan from idx 50 '
                'until S>=50 and M>=100 (or cap %d)' % CAP,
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
    with open(os.path.join(OUT_DIR, 'fig2_coco_supp.json'), 'w') as f:
        json.dump(result, f, indent=1)
    print('WROTE fig2_coco_supp.json S=%d M=%d L=%d (n_img=%d)' % (
        result['bins']['S']['count'], result['bins']['M']['count'],
        result['bins']['L']['count'], result['n_img']), flush=True)
    print('COCO_SUPP_DONE', flush=True)
if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        print('PROBE43_COCO_SUPP_ERROR', flush=True)
        raise
