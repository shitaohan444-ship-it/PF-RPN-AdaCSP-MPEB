# AdaCSP-only 1-epoch stage-1 run (seed 43); warm-start source for s2_twostage_s43.py.
# Original experiment file: e2_adacsp_s43_1ep.py (filename unchanged).
# Inherits e2_adacsp_s42.py via _base_.

_base_ = ['e2_adacsp_s42.py']
randomness = dict(seed=43, deterministic=False)
max_epochs = 1
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=1, val_interval=1)
default_hooks = dict(
    checkpoint=dict(
        out_dir='checkpoints/e2_adacsp_s43_1ep',
        max_keep_ckpts=1))
work_dir = 'experiments/e2_adacsp_s43_1ep'
