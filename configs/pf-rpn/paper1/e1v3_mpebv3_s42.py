# MPEB v3-only baseline (E1v3, seed 42): A0 + Post-Encoder MPEB v3, 12 epochs, best@ep1.
# Original experiment file: e1v3_mpeb_s42.py. Single-module ablation of MPEB v3.

_base_ = ['../../../a0_config/pf-rpn_coco-imagenet_embedded_cfg.py']
model = dict(
    use_mpeb=True,
    mpeb_version='v3',
    mpeb_num_prototypes=16,
    mpeb_tau=0.05,
    mpeb_div_weight=0.5,
    mpeb_div_rho=0.3,
    mpeb_init_scale=0.1,
    csp_mode='fixed',
    csp_use_gate=False,
    csp_order='shallow_to_deep',
)
val_evaluator = dict(
    type='CocoMetric',
    ann_file='data/coco/annotations/instances_val2017_1p_sc.json',
    backend_args=None,
    format_only=False,
    metric='bbox',
    proposal_nums=(100, 300, 1000))
default_hooks = dict(
    checkpoint=dict(
        out_dir='checkpoints/e1v3_mpebv3_s42',
        max_keep_ckpts=12))
work_dir = 'experiments/e1v3_mpebv3_s42'
