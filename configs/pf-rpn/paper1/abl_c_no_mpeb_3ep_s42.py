# Ablation C (seed 42): E2 ep1 warm start + differential LR, MPEB v3 removed (no-MPEB).
# Original experiment file: abl_c_e2_lowlr_3ep_s42.py.
# Isolates the MPEB v3 margin on top of the low-LR regime.

_base_ = ['../../../a0_config/pf-rpn_coco-imagenet_embedded_cfg.py']
model = dict(
    csp_mode='quantile',
    csp_quantile_tau=0.30,
    csp_use_gate=True,
    csp_order='deep_to_shallow',
)
load_from = 'checkpoints/e2_adacsp_s42/e2_adacsp_s42/best_coco_bbox_AR@1000_epoch_1.pth'
val_evaluator = dict(
    type='CocoMetric',
    ann_file='data/coco/annotations/instances_val2017_1p_sc.json',
    backend_args=None,
    format_only=False,
    metric='bbox',
    proposal_nums=(100, 300, 1000))
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(lr=0.00002, type='AdamW', weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys=dict({
            'absolute_pos_embed': dict(decay_mult=0.0),
            'backbone': dict(lr_mult=1.0),
            'backbone.channel_align_layers': dict(lr_mult=1.0),
            'conf_branches': dict(lr_mult=1.0),
            'cls_branches': dict(lr_mult=5.0),
            'csp_gate': dict(lr_mult=0.25),
            'decoder': dict(lr_mult=0.0),
            'learnable_text_embedding': dict(lr_mult=1.0),
            'meta_net': dict(lr_mult=1.0),
            'router': dict(lr_mult=1.0),
        })))
param_scheduler = None
max_epochs = 3
train_cfg = dict(max_epochs=3, type='EpochBasedTrainLoop', val_interval=1)
default_hooks = dict(
    checkpoint=dict(
        out_dir='checkpoints/abl_c_no_mpeb_3ep_s42',
        max_keep_ckpts=3))
work_dir = 'experiments/abl_c_no_mpeb_3ep_s42'
