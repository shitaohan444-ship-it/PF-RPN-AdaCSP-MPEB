# Two-stage warm-start (S2, seed 44): stage-1 = e2_adacsp_s44_1ep warm start,
# stage-2 = 3 epochs with differential LR. Original experiment file:
# a12_s2_decoupled_s44.py. Inherits s2_twostage_s43.py via _base_.

_base_ = ['s2_twostage_s43.py']
randomness = dict(seed=44, deterministic=False)
load_from = 'checkpoints/e2_adacsp_s44_1ep/e2_adacsp_s44_1ep/epoch_1.pth'
default_hooks = dict(
    checkpoint=dict(
        out_dir='checkpoints/s2_twostage_s44',
        max_keep_ckpts=3))
work_dir = 'experiments/s2_twostage_s44'
