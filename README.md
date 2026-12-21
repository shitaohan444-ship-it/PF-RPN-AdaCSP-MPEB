# Awakening Self-Prompting and Multi-Prototype Specialization for Cross-Domain Prompt-Free Region Proposal Generation

<p align="left">
  <img src="https://img.shields.io/badge/Status-Under%20Review%20(Neurocomputing)-blue" alt="Status">
  <img src="https://img.shields.io/badge/Framework-MMDetection%203.3.0-orange" alt="Framework">
  <img src="https://img.shields.io/badge/PyTorch-2.1-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-Apache--2.0-green" alt="License">
</p>

> **Status: Under review at *Neurocomputing***. Source code, configs and evaluation scripts are released; full training checkpoints will be released upon acceptance.

This repository is the official implementation of our paper, built on the [PF-RPN](https://github.com/tangqh03/PF-RPN) (Prompt-Free Universal Region Proposal Network, CVPR 2026) codebase (MMDetection 3.3.0).

<div align="center">
<img src="assets/Fig1_overall_architecture.png" alt="Overall architecture" width="85%">
</div>

## Abstract

Prompt-free region proposal networks aim to produce class-agnostic object proposals without any textual or visual prompt at inference time, yet cross-domain generalization is constrained by three diagnosed bottlenecks: (i) the original PF-RPN cascade self-prompting (CSP) module remains completely silent under its fixed cosine threshold (`thr = 0.30`, yielding 0.0% mask activation across all 4 pyramid levels); (ii) the original single foreground pseudo-text vector faces a multi-scale capacity bottleneck, while naively expanding it into multiple prototypes before the six-layer Cross-Modality Encoder (Pre-Encoder) causes text self-attention to flatten and collapse all prototypes to a single direction ($P_{\cos} \to 0.9999$); and (iii) jointly training self-prompting gates and multi-prototype representations under a uniform learning rate causes severe optimization-rate mismatch. We propose **AdaCSP**, a per-image per-layer adaptive quantile mask ($\tau = 0.30$) with a deep-to-shallow damped gated residual that stably awakens CSP to a 30.0%–30.1% activation rate, and a **Post-Encoder MPEB v3** with $K=16$ norm-preserving directional prototypes, query-mean-centered Top-4 sparse Softmax routing ($\tau = 0.05$) shared across all 7 classification heads, and a direct diversity regularization that induces spontaneous object-scale specialization (P16 dominates small objects at 41.3%, P2 dominates large objects at 48.2%). A single-stage differential learning-rate schedule trains the combined model in 3 epochs from a plain Grounding DINO cold start (75% fewer epochs than the 12-epoch baseline), adding only +135,425 parameters (+0.100%) and a point-estimate inference latency overhead of +2.80%.

## Key Highlights

- **Three code-grounded diagnoses, resolved**: (1) original fixed-threshold CSP (`thr = 0.30`) is completely silent across all 4 pyramid levels (0.0% mask activation); (2) the single foreground vector limits multi-scale capacity, whereas naive Pre-Encoder multi-prototype expansion collapses under 6-layer text self-attention ($P_{\cos} \to 0.9999$); (3) uniform-LR joint training causes optimization-rate mismatch between self-prompting gates and multi-prototype learning.
- **AdaCSP** (+131,328 parameters): per-image, per-layer quantile mask ($\tau = 0.30$) stably awakens CSP to 30.0%–30.1% activation, with a deep-to-shallow damped gated residual (gate initialized at $g_0 = \sigma(-2.0) = 0.1192$, kept in a low-gain damped regime $g \approx 0.118$ by a $5\times10^{-6}$ learning rate).
- **Post-Encoder MPEB v3** (+4,097 parameters): strictly post-encoder $K=16$ norm-preserving directional prototypes with query-mean-centered Top-4 sparse Softmax routing ($\tau = 0.05$) feeding all 7 classification heads, plus a direct diversity regularization $\mathcal{L}_{\mathrm{div}}$. Spontaneous scale specialization emerges: **P16 (41.3%)** for small objects, **P2 (48.2%)** for large objects.
- **Single-Stage Differential-LR**: 3-epoch cold-start training (75% fewer epochs than the 12-epoch baseline; ~8.4 h on one RTX 3090), total added parameters only **+135,425 / +0.100%**, point-estimate inference latency overhead only **+2.80%**.

## Main Results (19 domains, 3 seeds, Mean ± Std)

All metrics are evaluated under the frozen 19-domain zero-shot protocol. $n=3$ seeds $\in \{42, 43, 44\}$, reported as sample mean ± sample standard deviation ($\mathrm{ddof}=1$). `save_best` selects each run's `best coco/bbox_AR@1000` checkpoint (`Ours`: s42 ep3 / s43 ep3 / s44 ep2; `Two-Stage`: s42 ep3 / s43 ep2 / s44 ep3); `Fixed ep3` forces `epoch_3` for all seeds.

### CD-FSOD (6 domains, 5-domain ARs excludes the single-small-GT ArTaxOr subset)

| Model | AR@100 | AR@300 | AR@900 | 5-domain ARs | ARm | ARl |
|---|---:|---:|---:|---:|---:|---:|
| Reproduced Baseline (A0) | 0.5688 | 0.6222 | 0.6605 | 0.4656 | 0.5815 | 0.7770 |
| AdaCSP-only | 0.5862 | 0.6362 | 0.6707 | 0.4558 | 0.5915 | **0.7963** |
| MPEB v3-only | 0.5875 | 0.6378 | 0.6740 | 0.4568 | 0.5910 | 0.7872 |
| Two-Stage (3-seed) | 0.5914 ± 0.0038 | 0.6413 ± 0.0031 | 0.6761 ± 0.0014 | 0.4747 ± 0.0044 | 0.6001 ± 0.0055 | 0.7851 ± 0.0100 |
| **Ours (save_best, 3-seed)** | 0.6057 ± 0.0013 (+3.69) | 0.6514 ± 0.0004 (+2.92) | 0.6808 ± 0.0011 (+2.03) | 0.4809 ± 0.0019 (+1.53) | 0.6009 ± 0.0041 (+1.94) | 0.7915 ± 0.0021 (+1.45) |
| Ours (Fixed ep3, 3-seed) | **0.6082 ± 0.0054** | **0.6536 ± 0.0037** | **0.6818 ± 0.0026** | **0.4835 ± 0.0059** | **0.6038 ± 0.0087** | 0.7907 ± 0.0008 |

### ODinW13 (13 domains; ARs/ARm/ARl are valid-subset means)

| Model | AR@100 | AR@300 | AR@900 | ARs (8 valid) | ARm (11 valid) | ARl (13 valid) |
|---|---:|---:|---:|---:|---:|---:|
| Reproduced Baseline (A0) | 0.7360 | 0.7680 | 0.7820 | 0.4540 | **0.7220** | 0.8400 |
| AdaCSP-only | 0.7438 | 0.7748 | 0.7865 | 0.4289 | 0.6976 | 0.8492 |
| MPEB v3-only | 0.7367 | 0.7675 | 0.7812 | 0.4191 | 0.6964 | 0.8449 |
| Two-Stage (3-seed) | 0.7480 ± 0.0052 | 0.7774 ± 0.0012 | 0.7891 ± 0.0020 | 0.4462 ± 0.0055 | 0.7143 ± 0.0052 | 0.8483 ± 0.0005 |
| **Ours (save_best, 3-seed)** | 0.7500 ± 0.0052 (+1.40) | 0.7774 ± 0.0033 (+0.94) | 0.7875 ± 0.0021 (+0.55) | **0.4577 ± 0.0093 (+0.37)** | 0.7067 ± 0.0008 (−1.53) | 0.8483 ± 0.0022 (+0.83) |
| Ours (Fixed ep3, 3-seed) | **0.7538 ± 0.0028** | **0.7798 ± 0.0038** | **0.7894 ± 0.0034** | 0.4538 ± 0.0050 | 0.7074 ± 0.0016 | **0.8499 ± 0.0044** |

### COCO source domain (val, maxDets = 1000)

| Model | mAP | AR@1000 | ARs@1000 |
|---|---:|---:|---:|
| Reproduced Baseline (A0) | 0.5480 | 0.7700 | 0.6160 |
| AdaCSP-only | 0.5400 | 0.7740 | 0.6220 |
| MPEB v3-only | 0.5430 | 0.7730 | 0.6230 |
| Two-Stage (3-seed) | **0.5637 ± 0.0015** | 0.7803 ± 0.0023 | 0.6333 ± 0.0035 |
| **Ours (save_best, 3-seed)** | 0.5617 ± 0.0023 (+1.37) | **0.7807 ± 0.0012 (+1.07)** | **0.6337 ± 0.0015 (+1.77)** |
| Ours (Fixed ep3, 3-seed) | **0.5637 ± 0.0012** | 0.7803 ± 0.0006 | 0.6333 ± 0.0012 |

Best values per column are in **bold**. Parentheses on the `Ours (save_best)` row indicate percentage-point (pp) gains over Reproduced Baseline (A0).

### Per-subset 5-domain ARs (the 5-domain ARs above are their mean)

| Subset | Reproduced Baseline (A0) | AdaCSP-only | MPEB v3-only | Ours (save_best, 3-seed) | Δ(Ours − A0) |
|---|---:|---:|---:|---:|---:|
| Clipart1k | 0.617 | 0.601 | 0.575 | 0.6137 ± 0.0163 | −0.33 pp |
| **DIOR** | 0.441 | 0.456 | 0.487 | **0.5183 ± 0.0076** | **+7.73 pp** |
| DeepFish | 0.386 | 0.390 | 0.363 | 0.3920 ± 0.0080 | +0.60 pp |
| NEU-DET | 0.444 | 0.461 | 0.445 | 0.4630 ± 0.0144 | +1.90 pp |
| UODD | 0.440 | 0.371 | 0.414 | 0.4177 ± 0.0191 | −2.23 pp |

**Notes on trade-offs and latency:** the turbid underwater domain UODD (−2.23 pp on ARs) and ODinW13 ARm(11) (−1.53 pp) remain below the baseline. The inference-latency overhead +2.80% is a point estimate (95% CI of the per-measurement difference spans 0 and +3%), not claimed as statistically significant below 3%.

### Efficiency (exact parameter accounting, one RTX 3090)

| Model | Schedule | Params | Added vs A0 | Latency (ms, mean ± std) | FPS |
|---|---|---:|---:|---:|---:|
| Reproduced Baseline (A0) | 12 ep (~33–35 h) | 135,649,955 | — | 333.608 ± 44.796 | 3.00 |
| Ours | **3 ep (~8.4 h)** | 135,785,380 | **+135,425 (+0.100%)** | 342.941 ± 43.678 | 2.92 |

AdaCSP adds 131,328 parameters (+0.097%, one `Linear(512, 256)` gate); Post-Encoder MPEB v3 adds 4,097 parameters (+0.003%, `mpeb_delta (1, 16, 256)` + scalar `mpeb_alpha`).

## Diagnostic Visualizations

<details open>
<summary>Click to expand / collapse diagnostic mechanism figures (Fig. 3 &amp; Fig. 4)</summary>

<div align="center">
<img src="assets/Fig1_adacsp_awakening.png" alt="AdaCSP spatial mask awakening and damped gate stability" width="88%">
</div>

**Fig. 3** — AdaCSP spatial mask awakening (0.0% → 30.0%–30.1%) and damped gate stability ($g \approx 0.118$ under $5\times 10^{-6}$ LR).

<div align="center">
<img src="assets/Fig2_mpeb_specialization.png" alt="Post-Encoder MPEB v3 prototype geometry and scale specialization" width="88%">
</div>

**Fig. 4** — Post-Encoder MPEB v3 prototype geometry ($P_{\cos} = 0.577$, 13.6/16 active) and emergent unsupervised scale specialization (P16: 41.3% Small, P2: 48.2% Large).

</details>

## Repository Structure

```
├── mmdet/                  # 3 modified core files (overlay onto upstream PF-RPN)
│   ├── models/detectors/pf_rpn.py                  # AdaCSP + Post-Encoder MPEB v3 detector
│   ├── models/dense_heads/grounding_dino_head.py   # MPEB v3 Top-4 sparse routing (ContrastiveEmbed)
│   └── engine/hooks/selective_finetune_hook.py     # frozen-layer whitelist + mpeb/csp_gate unfreeze
├── configs/
│   ├── pf-rpn/paper1/      # paper configs (renamed; original experiment names in headers)
│   │   ├── ours_adacsp_mpebv3_difflr_3ep_s{42,43,44}.py   # main model (was abl_b_coldstart_layerlr_3ep_s*)
│   │   ├── e2_adacsp_s{42,43_1ep,44_1ep}.py               # AdaCSP-only + stage-1 warm-start runs
│   │   ├── e1v3_mpebv3_s42.py                             # MPEB v3-only (was e1v3_mpeb_s42.py)
│   │   ├── a12_naive_joint_s42.py                         # naive joint cold start (was a12_mpebv3_adacsp_s42.py)
│   │   ├── s2_twostage_s{42,43,44}.py                     # two-stage warm start (was a12_s2_decoupled_s*)
│   │   ├── abl_a_warmstart_3ep_s42.py                     # ablation A: warm start, no Diff-LR
│   │   └── abl_c_no_mpeb_3ep_s42.py                       # ablation C: Diff-LR, MPEB removed
│   ├── pf-rpn/CDFSOD/, pf-rpn/ODinW13/  # frozen official evaluation configs (identical to upstream)
│   └── _base_/, pf-rpn/grounding_dino_swin-b_pf-rpn_base.py
├── a0_config/pf-rpn_coco-imagenet_embedded_cfg.py  # flattened A0 base config (all paper configs inherit it)
├── tools/
│   ├── eval_19datasets_frozen.py  # 11-key hard-lock 19-domain evaluation driver
│   ├── probe_43_gates.py          # AdaCSP gate + MPEB routing read-only probe (Fig. 3/4 data)
│   └── probe_43_coco_supp.py      # MPEB scale-specialization supplement scan (Fig. 4 data)
├── assets/                 # final paper figures (PNG)
├── LICENSE                 # Apache License 2.0
└── NOTICE                  # upstream PF-RPN MIT notice (applies to the derived mmdet/ files)
```

## Quick Start

### 1. Install the upstream PF-RPN environment (MMDetection 3.3.0 fork, Python 3.10, PyTorch 2.1.0, CUDA 11.8)

```bash
git clone https://github.com/tangqh03/PF-RPN
cd PF-RPN
# create env, e.g.:
#   conda create -n pf_rpn python=3.10 -y && conda activate pf_rpn
#   pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install -v -e .
```

### 2. Overlay modified core files, configs, and tools

```bash
cp <this-repo>/mmdet/models/detectors/pf_rpn.py               mmdet/models/detectors/
cp <this-repo>/mmdet/models/dense_heads/grounding_dino_head.py mmdet/models/dense_heads/
cp <this-repo>/mmdet/engine/hooks/selective_finetune_hook.py   mmdet/engine/hooks/
cp -r <this-repo>/configs/pf-rpn/paper1                        configs/pf-rpn/
cp -r <this-repo>/a0_config                                    .
cp <this-repo>/tools/*.py                                      tools/
```

### 3. Prepare data (as in the upstream PF-RPN README)

```bash
mkdir data && cd data
# COCO 2017 (train/val) -> data/coco/
# CDFSOD benchmark (DIOR, DeepFish, Clipart1k, NEU-DET, UODD, ArTaxOr) -> data/cdfsod/
# ODinW13 subsets -> data/odinw13/
# Grounding DINO Swin-B pretrained weights:
#   checkpoints/groundingdino_swinb_cogcoor_mmdet-55949c9c.pth
```

### 4. Train the main model (single-stage 3-epoch differential LR, one RTX 3090, bs=2, ~8.4 h)

```bash
python tools/train.py configs/pf-rpn/paper1/ours_adacsp_mpebv3_difflr_3ep_s42.py --work-dir work_dirs/ours_s42
```

The differential learning-rate buckets are configured in the config: `mpeb` + `cls_branches` × 5.0 (`1e-4`), `csp_gate` × 0.25 (`5e-6`, damped), shared/backbone-FFN & encoder-FFN × 1.0 (`2e-5`), and `decoder` FFN (24 tensors) held at `lr_mult = 0.0` in the optimizer, while the remaining 635 backbone/neck/attention tensors are frozen (`requires_grad = False`) by `SelectiveFinetuneHook`. The 11 frozen model keys (AdaCSP 4 + MPEB v3 7) are: `csp_mode='quantile'`, `csp_quantile_tau=0.30`, `csp_use_gate=True`, `csp_order='deep_to_shallow'`, `use_mpeb=True`, `mpeb_version='v3'`, `mpeb_num_prototypes=16`, `mpeb_tau=0.05`, `mpeb_div_weight=0.5`, `mpeb_div_rho=0.3`, `mpeb_init_scale=0.1`.

### 5. Frozen 19-domain evaluation (11-key hard lock)

```bash
python tools/eval_19datasets_frozen.py --ckpt <path/to/best_coco_bbox_AR@1000_epoch_3.pth> --suite all
```

Checkpoints are saved under the config's default `out_dir` (or the directory passed via `--work-dir` in Step 4). The driver hard-locks the 11 frozen model keys (any `--cfg-options` touching them aborts), uses the official dataset configs as-is, overrides `proposal_nums=(100, 300, 900)`, and computes the valid-subset ARs/ARm/ARl means with the −1.0 skip convention.

### 6. Read-only probes (Fig. 3/4 diagnostics, zero training)

```bash
python tools/probe_43_gates.py      # AdaCSP activation/gate + MPEB routing, Fig. 3/4 data
python tools/probe_43_coco_supp.py  # MPEB scale-specialization supplement scan
```

## Reproducibility Notes

- **3-seed protocol**: `ours_adacsp_mpebv3_difflr_3ep_s{42,43,44}.py` (and `s2_twostage_s{42,43,44}.py`) reproduce the paper's 3-seed results; the seed is encoded in each config file.
- **Protocol conventions**: CD-FSOD 5-domain ARs excludes ArTaxOr (single-small-GT lottery subset); ODinW13 `ARs(8)`/`ARm(11)`/`ARl(13)` skip subsets without GT at that scale; single-class prompt-free `object` queries, `max_per_img=900`.
- **Checkpoint release**: full training weights will be released upon acceptance. Until then, the checkpoint paths in the probes are placeholders that match the shipped configs' `out_dir`/`work_dir` names (historical experiment directory names are recorded in the config headers).

## License

This repository is released under the [Apache License 2.0](LICENSE). The three files under `mmdet/` are modifications of the upstream [PF-RPN](https://github.com/tangqh03/PF-RPN) codebase (MIT License, © 2026 Qihong Tang et al.); the upstream MIT notice is preserved verbatim in [NOTICE](NOTICE) and applies to those derived files.

## Acknowledgement

This work builds on [PF-RPN: Prompt-Free Universal Region Proposal Network](https://arxiv.org/abs/2603.17554) (CVPR 2026) and the [MMDetection](https://github.com/open-mmlab/mmdetection) toolbox. We thank the authors for open-sourcing their code.
