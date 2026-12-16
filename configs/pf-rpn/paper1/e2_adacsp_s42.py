# AdaCSP-only baseline (E2, seed 42): A0 + AdaCSP, uniform lr, 12 epochs, best@ep1.
# Original experiment file: e2_adacsp_s42.py (filename unchanged).
# Single-module ablation of AdaCSP. Produces the stage-1 warm-start checkpoint consumed
# by s2_twostage_s42.py and abl_a_warmstart_3ep_s42.py.

_base_ = ['../../../a0_config/pf-rpn_coco-imagenet_embedded_cfg.py']
model = dict(
    csp_mode='quantile',
    csp_quantile_tau=0.30,
    csp_use_gate=True,
    csp_order='deep_to_shallow',
)
default_hooks = dict(
    checkpoint=dict(
        out_dir='checkpoints/e2_adacsp_s42',
        max_keep_ckpts=3))
work_dir = 'experiments/e2_adacsp_s42'
