# Main model config: Ours (AdaCSP + MPEB v3, Single-Stage Differential LR).
# Original experiment file: abl_b_coldstart_layerlr_3ep_s42.py (phases 4.2b/4.2c, seed 42).
# Grounding DINO Swin-B 55949c9c cold start, 3 epochs, differential learning rates
# (mpeb + cls_branches x5.0 = 1e-4; csp_gate x0.25 = 5e-6; shared/backbone-ffn x1.0 = 2e-5;
# decoder x0.0). save_best = coco/bbox_AR@1000. The 11 frozen model keys match the paper.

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
load_from = 'checkpoints/groundingdino_swinb_cogcoor_mmdet-55949c9c.pth'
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
            'mpeb': dict(lr_mult=5.0),
            'router': dict(lr_mult=1.0),
        })))
param_scheduler = None
max_epochs = 3
train_cfg = dict(max_epochs=3, type='EpochBasedTrainLoop', val_interval=1)
default_hooks = dict(
    checkpoint=dict(
        out_dir='checkpoints/ours_adacsp_mpebv3_difflr_3ep_s42',
        max_keep_ckpts=3))
work_dir = 'experiments/ours_adacsp_mpebv3_difflr_3ep_s42'
