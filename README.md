# RanPAC Reproduction

Reproduction of **"RanPAC: Random Projections and Pre-trained Models for Continual Learning"** (NeurIPS 2023, [arXiv:2307.02251](https://arxiv.org/abs/2307.02251)) on Split CIFAR-100, with an extension to ImageNet-R.

## 1. Method in brief

RanPAC performs class-incremental learning on top of a pre-trained ViT-B/16 backbone, with no exemplar replay:

1. **Features**: the (frozen) backbone maps an image to a feature vector `F ∈ R^D`, `D = 768`.
2. **Random projection + ReLU**: `H = ReLU(F · W)`, where `W ∈ R^{D×M}` is a fixed random Gaussian matrix (`M = 2500` or `10000`).
3. **Accumulated ridge regression**: for each task, `G ← G + HᵀH` and `C ← C + HᵀY`; the classifier is the closed-form solution `W_out = (G + λI)⁻¹ C`.

Because only `G` and `C` are accumulated, earlier tasks are never revisited and forgetting stays low. **Algorithm 1** (the full method) adds a Phase 1 in which an AdaptFormer is trained on the first task before the backbone is frozen and Phase 2 above is run.

## 2. Results (Split CIFAR-100, 10 tasks, seed 1993)

Final average accuracy over all seen classes, `A_10`:

| # | Method | Setting | Entry point | Reproduced | Paper | Δ |
|:-:|:--|:--|:--|:-:|:-:|:-:|
| 1 | NCM cosine | Frozen ViT + nearest class mean | `notebooks/01_ncm_cosine.ipynb` | **83.38%** | 83.4% (Table 1) | −0.02 pp |
| 2 | Ridge (no RP) | Frozen ViT + ridge regression | `notebooks/02_ridge_no_rp.ipynb` | **87.02%** | 87.0% (Table 1) | +0.02 pp |
| 3 | RanPAC (Table A5) | `M=2500`, ReLU, fixed `λ=100` | `src/run_local.py` (`rp-table-a5`) | **87.68%** | 87.7% (Table A5) | −0.02 pp |
| 4 | RanPAC (Table 1) | `M=10000`, ReLU, per-task CV of `λ` | `notebooks/03_ridge_rp_relu.ipynb` | **88.75%** | 89.0% (Table 1) | −0.25 pp |
| 5 | Algorithm 1 (full) | AdaptFormer Phase 1 + RanPAC Phase 2 | `notebooks/04_ranpac_full.ipynb` | **92.02%** | 92.2% (Table 1) | −0.18 pp |

**ImageNet-R** (Algorithm 1, 10 tasks × 20 classes, seed 1993, authors' preset-7 settings): ours **77.16%**, authors' code 78.02%, paper 77.9% ([details](results/results.md#6-imagenet-r-algorithm-1)).

![Accuracy comparison](results/accuracy_comparison.png)

![Forgetting heatmap](results/forgetting_heatmap.png)

With the Table A5 configuration, accuracy on Task 1 is 90.4% after learning all 10 tasks (96.8% right after Task 1). The full write-up, including ablations, forgetting metrics and the Phase 1 curve, is in [results/results.md](results/results.md).

## 3. Repository layout

```
src/            Core library and runners
  ranpac_core.py        NCM, ridge, lambda selection, class split
  ranpac_data.py        CIFAR-100 loading and embedding cache
  ranpac_colab.py       Phase 2 runner, W&B logging, checkpoints
  ranpac_full.py        Algorithm 1 (AdaptFormer Phase 1 + Phase 2)
  ranpac_imagenetr.py   ImageNet-R dataset support
  ranpac_critique.py    Stress-test runners for Phase 1 bias, class imbalance & backbones
  run_local.py          Local (non-Colab) CLI runner
notebooks/      Reproduction (01-06), ablations (07-10, 13), class imbalance (14),
                a Kaggle version of 06, and the original-code ImageNet-R baseline
scripts/        plot_comparison.py, plot_heatmap.py, rank_sweep_g.py
tests/          CPU unit tests for the Phase 2 protocol
results/        results.md, figures and CSV outputs
docs/           SETUP.md (Colab setup guide)
```

## 4. Running

Requires Python 3.9+; a CUDA GPU is needed for feature extraction and Phase 1.

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**Colab**: choose a notebook from the experiment tables below. Notebooks `01`–`10` and `13` use the Drive source setup described in [docs/SETUP.md](docs/SETUP.md); check each notebook's paths and W&B settings before running.

**Class imbalance (Colab)**: [14_ranpac_limit1_class_imbalance_colab.ipynb](notebooks/14_ranpac_limit1_class_imbalance_colab.ipynb) clones its pinned source revision automatically. Select a T4 GPU, enable the `WANDB_API_KEY` secret (or log in interactively), and run all cells in order. Drive stores caches, results and resume state; keep the same `EXPERIMENT_ID` to resume, or use a new ID for an independent run.

**Kaggle (ImageNet-R)**: [06_ranpac_full_imagenetr_kaggle.ipynb](notebooks/06_ranpac_full_imagenetr_kaggle.ipynb), with a T4 GPU, internet on and the `WANDB_API_KEY` secret enabled.

**Local** (from the repository root):

```powershell
python src/run_local.py --preset rp-table-a5 --wandb_entity <entity> --wandb_project <project> --wandb_mode offline
```

Other presets: `ncm`, `ridge`, `rp-table1`.

**Plots** (read from `ranpac-runs/`, write to `results/`):

```powershell
python scripts/plot_comparison.py
python scripts/plot_heatmap.py
```

**Tests**:

```powershell
python -m unittest discover -s tests
```

## 5. Experiment mapping

Recorded runs are linked below in the W&B project [pnp123/RanPAC-reproduction](https://wandb.ai/pnp123/RanPAC-reproduction). Reproduction results use seed `1993`; notebook `14` is configured for seeds `1993`, `1994` and `1995`.

### 5.1 Reproduction (our code)

| Experiment | Notebook | `A_10` | W&B run |
|:--|:--|:-:|:--|
| NCM cosine | `01_ncm_cosine.ipynb` | 83.38% | [ncm-s1993-main][ncm] |
| Ridge, no RP | `02_ridge_no_rp.ipynb` | 87.02% | [ridge-s1993-main][ridge] |
| RanPAC, Table A5 (`M=2500`, `λ=100`) | `src/run_local.py --preset rp-table-a5` | 87.68% | [rp-table-a5-s1993-tafi][a5] |
| RanPAC, Table 1 (`M=10000`, per-task `λ`) | `03_ridge_rp_relu.ipynb` | 88.75% | [rp-table1-s1993-main][t1] |
| Algorithm 1 (full) | `04_ranpac_full.ipynb` | 92.02% | [full-s1993-main][alg1] |
| `M` sweep | `05_ranpac_m_sweep.ipynb` | 82.38 → 88.75% | M = [300][m300] · [500][m500] · [1000][m1000] · [1250][m1250] · [2500][m2500] · [10000][m10000] |
| Algorithm 1 on ImageNet-R | `06_ranpac_full_imagenetr_kaggle.ipynb` | 77.16% | [full-imagenetr-s1993-kaggle][imr]; earlier Colab run: [full-imagenetr-s1993-main][imr-old] |
| Phase 1 + NCM (Table 1) | `10_ranpac_phase1_ablations.ipynb` | 87.73% | [phase1-ncm-s1993-main][p1ncm] |
| Phase 1 + ridge, no RP (Table 1) | `10_ranpac_phase1_ablations.ipynb` | 90.60% | [phase1-no-rp-s1993-main][p1norp] |

### 5.2 Authors' code (baseline)

| Dataset | Authors' preset | `A_10` | W&B run |
|:--|:--|:-:|:--|
| CIFAR-100 | 2 (NCM) | 83.38% | [preset-2][o-c2] |
| CIFAR-100 | 4 (RanPAC, no Phase 1) | 88.96% | [preset-4][o-c4] |
| CIFAR-100 | 7 (full) | 92.06% | [preset-7][o-c7] |
| ImageNet-R | 7 (full) | 78.02% | [preset-7 (1)][o-r1] · [preset-7 (2)][o-r2] |

### 5.3 Extra experiments

| Experiment | Notebook | What it tests | W&B runs |
|:--|:--|:--|:--|
| Linear RP control | `07_ridge_rp_linear.ipynb` | Property 2: without ReLU, `H = FW` gives `rank(G) ≤ 768`, so a larger `M` should not help. | linear: [768][l768] · [1250][l1250] · [2500][l2500] · [5000][l5000] · [10000][l10000]; ReLU: [768][r768] · [1250][r1250] · [2500][r2500] · [5000][r5000] · 10000 (crashed, [run][r10000]) |
| `λ` sensitivity | `08_ranpac_lambda_and_table_a5.ipynb` | How accuracy changes with a fixed `λ` against per-task selection. | not run yet |
| Activation ablation | `09_ranpac_activation_ablation.ipynb` | `linear`, `relu`, `leaky_relu`, `gelu`, `tanh` and `abs` after the projection. | not run yet |
| Backbone sensitivity | `13_ranpac_backbone_sensitivity.ipynb` | IN-21K vs IN-1K, DINO and ViT-Tiny backbones. | not run yet |
| Limitation 1: class imbalance | [14_ranpac_limit1_class_imbalance_colab.ipynb](notebooks/14_ranpac_limit1_class_imbalance_colab.ipynb) | NCM vs RanPAC vs inverse-frequency weighted RanPAC (`1/n_k` in both `G` and `C`, with a separate λ search). Frozen backbone, no Phase 1; step and long-tail imbalance, ρ ∈ {1, 2, 5, 10, 20, 50}, seeds 1993/1994/1995. | Configured for 108 settings in one resumable W&B run: [lim1-colab-3seeds][lim1-3seeds]. |

**Earlier class-imbalance results (1 seed):** [lim1-classifier-vs-imbalance][lim1] contains 36 settings comparing NCM, ridge without RP and RanPAC under step and long-tail imbalance. At ρ = 50 (step), minority accuracy was 39.38% for RanPAC and 75.20% for NCM. The exported [CSV](results/lim1_imbalance_s1993.csv) and [figure](results/lim1_minority_vs_rho.png) are retained; they are not results from the current 3-seed notebook `14`.

[ncm]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/f4e121b65a8845ff94eabba6c5f46501
[ridge]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/234796d5b67948f5a8353592ca8378ce
[a5]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/c7eac7dfccda4fa4b1d1e8999f34dab5
[t1]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/215e4584a3b94987819581865b9dcf0a
[alg1]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/bef9cf95dcd548399e0f50de9704d295
[m300]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/b6351d20a6d74953840f780902f06cf9
[m500]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/58bc53ecdc244b24999e158646fccfab
[m1000]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/42bf8909d11841399a0a3e0e3bb67225
[m1250]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/531cb276c09149daa132daae5806e1fc
[m2500]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/dba848d796e94e7f9b7c908ff692adc4
[m10000]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/8e1e4f980a1f4e7d96ec85949c1efc71
[imr]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/ecad3a7d060a474798a41d0e98fe11d8
[imr-old]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/0e574da1bfaf4a6eb975dcf32dc4ddf6
[p1ncm]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/d13a31f1f1e34ed28c264b4ef8ec6f5f
[p1norp]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/b3d61ad272884b25a1192e9461b42e15
[o-c2]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/809bd420bc1f
[o-c4]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/170984f396b6
[o-c7]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/62500743e2db
[o-r1]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/2990828ac98b
[o-r2]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/a0c29b56b5c7
[l768]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/lh6b3ogd
[l1250]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/w4rtr28e
[l2500]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/4imvpo5u
[l5000]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/s96rf9ti
[l10000]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/z90hxnmv
[r768]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/dbfskt7z
[r1250]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/6tvf2mga
[r2500]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/37oezcjo
[r5000]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/uzrr9h0y
[r10000]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/50cvla1z
[lim1]: https://wandb.ai/pnp123/RanPAC-reproduction/runs/oo31hjmd
[lim1-3seeds]: https://forge.coreweave.com/wandb/pnp123/RanPAC-reproduction/runs/7dc98675

## 6. Reproducibility, dependencies and reuse

- **Seeds**: reproduction runs use seed `1993`; per-task `λ` selection uses `1993 + task`; Phase 1 data order uses `1993 + epoch`. Notebook `14` varies class order, subsampling, random projection and validation split across seeds `1993`, `1994` and `1995`, and records its configuration in a Drive manifest and W&B.
- **Standard stack**: `numpy`, `torch`, `torchvision`, `Pillow`.
- **Extra libraries**: `timm` supplies the pre-trained ViT-B/16 weights and blocks (re-implementing and re-training ImageNet-21K weights is out of scope); `wandb` logs every run to [pnp123/RanPAC-reproduction](https://wandb.ai/pnp123/RanPAC-reproduction); `datasets` downloads CIFAR-100 from the Hugging Face Hub.
- **Own implementation**: random projection, accumulated ridge regression, `λ` selection, NCM, the AdaptFormer adapters and the two-phase loop were written from the paper's description. The authors' code was only run to compare outputs (ImageNet-R baseline notebook), never copied.
- **Reused**: ViT backbone and pre-trained weights from `timm`, image transforms from `torchvision`, CIFAR-100 from the Hugging Face Hub.

## 7. Data and backbone

- **Dataset**: CIFAR-100, loaded at run time from the Hugging Face Hub ([`uoft-cs/cifar100`](https://huggingface.co/datasets/uoft-cs/cifar100)) with no manual preparation, and split into 10 tasks with seed `1993`. `scripts/check_cifar100_hf.py` confirms that this copy is identical to the original CIFAR-100 release (same pixels, labels and order for all 60,000 images), so earlier runs that used the original files give the same results. ImageNet-R (the authors' train/test split, re-hosted for this project) is loaded at run time from [`lmcu000/imagenet-r-split`](https://huggingface.co/datasets/lmcu000/imagenet-r-split) on the Hugging Face Hub; see [docs/SETUP.md](docs/SETUP.md).
- **Backbone** (through `timm`): `vit_base_patch16_224.augreg_in21k` with AdaptFormer for CIFAR-100; `vit_base_patch16_224.augreg_in21k_ft_in1k` with SSF for ImageNet-R, as in the authors' preset 7.

## 8. Citation

```bibtex
@inproceedings{mcdonnell2023ranpac,
  title={RanPAC: Random Projections and Pre-trained Models for Continual Learning},
  author={McDonnell, Mark D and Gong, Dong and Parvaneh, Amin and Ehsan, Mohammad Reza and Abbasnejad, Ehsan and van den Hengel, Anton},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2023}
}
```
