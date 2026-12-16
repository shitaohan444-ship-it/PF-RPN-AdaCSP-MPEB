# Naive joint cold-start (A12, seed 42): AdaCSP + MPEB v3, uniform lr = 1e-4, 12 epochs,
# ep1 snapshot. Original experiment file: a12_mpebv3_adacsp_s42.py.
# Shows that joint training without differential LR fails to beat single modules.

_base_ = ['../../../a0_config/pf-rpn_coco-imagenet_embedded_cfg.py']
model = dict(
    csp_mode='quantile',
    csp_quantile_tau=0.30,
    csp_use_gate=True,
    csp_order='deep_to_shallow',
    use_mpeb=True,
    mpeb_version='v3',
    mpeb_num_prototypes=16,
    mpeb_tau=0.05,
    mpeb_div_weight=0.5,
    mpeb_div_rho=0.3,
    mpeb_init_scale=0.1,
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
        out_dir='checkpoints/a12_naive_joint_s42',
        max_keep_ckpts=12))
work_dir = 'experiments/a12_naive_joint_s42'
