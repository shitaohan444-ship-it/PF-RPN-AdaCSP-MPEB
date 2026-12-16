# AdaCSP-only 1-epoch stage-1 run (seed 44); warm-start source for s2_twostage_s44.py.
# Original experiment file: e2_adacsp_s44_1ep.py (filename unchanged).
# Inherits e2_adacsp_s43_1ep.py via _base_.

_base_ = ['e2_adacsp_s43_1ep.py']
randomness = dict(seed=44, deterministic=False)
default_hooks = dict(
    checkpoint=dict(
        out_dir='checkpoints/e2_adacsp_s44_1ep',
        max_keep_ckpts=1))
work_dir = 'experiments/e2_adacsp_s44_1ep'
