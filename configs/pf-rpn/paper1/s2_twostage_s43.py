# Two-stage warm-start (S2, seed 43): stage-1 = e2_adacsp_s43_1ep warm start,
# stage-2 = 3 epochs with differential LR. Original experiment file:
# a12_s2_decoupled_s43.py. Inherits s2_twostage_s42.py via _base_.

_base_ = ['s2_twostage_s42.py']
randomness = dict(seed=43, deterministic=False)
load_from = 'checkpoints/e2_adacsp_s43_1ep/e2_adacsp_s43_1ep/epoch_1.pth'
default_hooks = dict(
    checkpoint=dict(
        out_dir='checkpoints/s2_twostage_s43',
        max_keep_ckpts=3))
work_dir = 'experiments/s2_twostage_s43'
