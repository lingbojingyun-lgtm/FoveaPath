# FoveaPath: Physics-First Pretraining for Subcellular Spatial Pathology

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](requirements.txt)
[![Preprint](https://img.shields.io/badge/bioRxiv-PENDING-b31b1b.svg)](preprint/foveapath_preprint.tex)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25637992.svg)](https://doi.org/10.5281/zenodo.25637992)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/gkleft/FoveaPath)

**Official code, 22M from-scratch pretrained weights, and complete reproducible benchmark tables for:**
> **Physics-First Pretraining for Subcellular Spatial Pathology: Emergent Foveal Attention, Subspace-Decoupled Anti-Collapse, and Zero-Shot Magnification Extrapolation**

---

## Key Highlights

Using **only 22M parameters (`ViT-S/16`)** and **120 multi-organ human HEST slides** (159,422 patches, `test_overlap_count = 0`), strictly compute-matched four-arm from-scratch pretraining (`Scratch-A → B1 → B2 → B3`) establishes five core findings:

1. **22M FoveaPath (`Scratch-B3`) Beats 30× Larger Commercial Giants on Unseen Cross-Organ 8 µm Spatial Transcriptomics** (`Lung_HD`, `Pancreas_HD`, `Lung_Xen5k`, `Breast_Xen`; $n = 484$ genes paired Wilcoxon):
   - **`Full112` (112×112 µm native `0.50 µm/px`)**: **`0.0608`** vs `Scratch-A 0.0143` (**4.25×**, $P = 4.98 \times 10^{-38}$), `Virchow2-632M 0.0258` (**2.36×**, $P = 1.89 \times 10^{-19}$), and `UNI2-h-681M 0.0237` (**2.57×**, $P = 6.43 \times 10^{-20}$). On `Lung_Xen5k`, `FoveaPath` reaches **`0.1172`** (**4.41×** Virchow2-632M); on `Breast_Xen` (only 2 breast slides in pretraining), **`0.0940`** (**16.8×** `Scratch-A`, **2.52×** `UNI2-h`).
   - **`Zoomed24` (`0.107 µm/px`, 4.7× OOD)**: **`0.0854`** 4-organ mean (beating `Scratch-A` at $P = 1.58 \times 10^{-9}$, matching `681M UNI2-h`), and **`0.1593` #1 overall on `Lung_Xen5k`** ($P = 7.09 \times 10^{-7}$ vs `Virchow2-632M`, $P = 1.73 \times 10^{-7}$ vs `UNI2-h-681M`).
   - **Optical Purity Across 4/4 Unseen Organs**: 4-organ mean `Full112` optical leakage reduced to **`13.0%`** (lowest of all 6 models; `< 1/3` of `Virchow2 42.9%` and `< 1/2` of `UNI2-h 26.6%`).
2. **Emergent Foveal Biological Microscope (Zero Explicit Center Supervision)**:
   - Standard `RandomResizedCrop` (`Scratch-A`) drives `[CLS]` attention *away* from the center toward patch corners (`0.73×` center/periphery density ratio), collapsing `CLS-only` prediction (`0.0199` on `Lung_Xen5k`).
   - Constant-`0.50 µm/px` dual global-view integer-token shift (`192×192` inside `224×224`) spontaneously induces **`4.55×` center-to-periphery foveal focusing** (`28.8%` of `[CLS]` attention inside the central `32 µm` and `11.1%` inside the central `16 µm` single-cell core = `5.4×` uniform), elevating `CLS-only` **`6.1×–10.7×`** (`0.1218` Lung, `0.0996` Breast) while retaining `71%` surrounding microenvironment context.
3. **Zero-Shot Physical Magnification Extrapolation Resonance (`Odd-Symmetric AdaLN(log mpp)`)**:
   - Trained *strictly* on native `0.50 µm/px` and coarser `0.875 µm/px` downsampling (**never** exposed to `< 0.50 µm/px` zoomed images), querying the frozen `B3` weights at finer unseen scale `0.350 µm/px` boosts zero-shot `Zoom24` accuracy by **`+18.9%`** (`0.0533 → 0.0634`, **`89.9%` retention**) while locking the spectral exponent directly onto the theoretical critical power law **$\alpha = 0.993$** (`Erank = 57.1`, `Leak = 6.90%`).
4. **Micron-Scale Tumor–CAF–Immune Frontier Resolution Under Native Wide-Field H&E (`results/eval_boundary_summary.csv`)**:
   - Across unseen `8 µm` Xenium invasive frontiers (`|d| ≤ 24 µm` from real Xenium tumor–stroma contours), removing optical stain covariates via FWL collapses **632M `Virchow2`** (`0.47–0.49`), **681M `UNI2-h`** (`0.47–0.54`), and **22M `Scratch-A`** (`0.44–0.51`) to pure chance.
   - **22M `FoveaPath`** maintains **`0.7637`** (`Lung_Xen5k`, raw `0.8063`) and **`0.7054`** (`Breast_Xen`, raw `0.7475`) stain-debiased boundary localization, preserves **`70.7%`** of the `8 µm` epithelial cliff and **`44.5%`** of the CAF barrier cliff (`FAP+POSTN`, vs `1.5% / 2.1%` for `Virchow2`), eliminates `32 µm` boundary bleed (`AC = -0.037 / 0.027`), and achieves **`4.93×`** higher 121-gene frontier decoding on lung Xenium ($P = 4.13 \times 10^{-15}$).
5. **Four Mechanistic & Clinical Stress-Test Proofs (`Fig. 6`, `Table S4`, `results/eval_{causal_center_occlusion,subspace_surgical_ablation,stain_drift_grayscale,throughput_vram_rtx5080}.csv`)**:
   - **Counterfactual Center-Occlusion Causality**: Masking just the central **`16 µm` (`2.0%` pixel area)** halves `FoveaPath` decoding (`-47.3%` Lung, `-67.9%` Breast) and masking **`32 µm` (`8.2%`)** collapses its `±24 µm` boundary AUROC to pure chance (`0.496`); conversely, masking **`91.8%` of the periphery** still preserves **`97.2%`** of `Lung_Xen5k` boundary AUROC (`0.709` vs `0.729`), whereas masking the periphery *rescues* `Scratch-A` (`0.401 → 0.632`), proving periphery shortcuts actively blind RRC models.
   - **15%/85% Subspace Surgical Ablation**: Removing the 15% Macro shield (`116-d`) drops `CRC-VAL-HE-7K` macro tissue accuracy by **`-2.64 pp`** (`90.01% → 87.37%`) while leaving `±24 µm` frontier AUROC and optical leakage intact (`0.729 → 0.728`, `14.66% → 14.59%`), vs **`0.00 pp`** in `Scratch-A` (`90.79% → 90.79%`).
   - **100% Pure-Grayscale Color-Free Robustness**: Stripping **100% of H&E color** (`L4` pure grayscale) leaves `FoveaPath` at **`101.9%`** (`Lung_Xen5k`, `0.1153`) and **`102.5%`** (`Breast_Xen`, `0.0974`; boundary FWL AUROC `0.722 / 0.716`), whereas `Scratch-A` collapses **`-67.9%`** on Breast (`32.1%` retention) — proving `FoveaPath` decodes pure cellular geometry rather than stain color.
   - **Single-GPU Clinical WSI Throughput (`RTX 5080`, BF16)**: **`2,529.2 spots/s`** (**`39.5 s`** per 100,000-spot `8 µm` WSI, **`0.79 GB` peak VRAM**) — **`19.2×` faster** than `ViT-H/14` (`131.8 spots/s`, `12.65 min`, `3.09 GB`).

<p align="center">
  <img src="figures/fig1_foveapath_architecture.png" width="96%" alt="FoveaPath Physics-First Pretraining Architecture"/>
</p>

<p align="center">
  <img src="figures/fig3_crossorgan_and_foveal_mechanism.png" width="96%" alt="FoveaPath Cross-Organ Performance & Emergent Foveal Attention"/>
</p>

<p align="center">
  <img src="figures/fig4_zeroshot_mpp_extrapolation.png" width="84%" alt="Zero-Shot Magnification Extrapolation Resonance Curve"/>
</p>

<p align="center">
  <img src="figures/fig5_tumor_caf_boundary_proof.png" width="96%" alt="Micron-Scale Tumor-CAF-Immune Frontier Proof"/>
</p>

<p align="center">
  <img src="figures/fig6_causal_subspace_stain_speed.png" width="96%" alt="Causal Occlusion, 15/85 Subspace Surgery, Pure-Grayscale Robustness & Clinical Throughput"/>
</p>

---

## Core Results Summary

### Table 1: Compute-Matched Four-Arm From-Scratch CRC Benchmark (12,000 steps, 22M `ViT-S/16`, `results/eval_scratch_main.csv`)

| Arm | `COAD8 r_within` | `COAD8 f_intra` | `Biopsy600` | `LOPO8 Full112` | `LOPO16 RawZoom24` | `ZS8 Pos32` (Retention) | `ZS8 Zoom24` | `Full112 Erank / Leak` | `Ext7K (%)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Scratch-A` (Var-Scale RRC) | `0.1012` | `0.1795` | `0.0581` | `0.0628` | `0.1106` | `0.0652` (`85.7%`) | `0.0763`* | `29.7` / `7.85%` | `91.17` |
| `Scratch-B1` (Const `0.50`) | `0.1008` | `0.1711` | `0.0564` | `0.0470` | `0.1006` | `0.0669` (`94.9%`) | `0.0448` | `54.9` / `4.66%` | `89.78` |
| `Scratch-B2` (+15/85 Route 2) | `0.1030` | `0.1772` | **`0.0629`** | `0.0516` | `0.1033` | **`0.0732` (`96.2%`)** | `0.0613` | `56.3` / **`4.12%`** | `89.64` |
| **`Scratch-B3` (`FoveaPath`)** | **`0.1072`** | **`0.1881`** | `0.0622` | **`0.0708`** | **`0.1135`** (`0.1143`@0.20) | `0.0637` | **`0.0634`** (@0.35, `89.9%`) | **`59.1`** / `5.80%` | `89.25` |

*\*`Scratch-A` exposes 2× digitally enlarged views (`0.25–0.50 µm/px`) during `RandomResizedCrop` training; `B1/B2/B3` never see any patch finer than `0.50 µm/px`.*

### Table 2: Unseen Cross-4-Organ 8 µm Xenium / Visium HD (`n = 484` genes, `results/eval_scratch_crossorgan_8um.csv`)

| Model (Params / Slides) | `Full112` (4-Organ Mean) | `Full112+224` | `Pos32` | `Zoomed24` | `Lung_Xen5k Full112` | `Lung_Xen5k Zoom24` | `Breast_Xen Full112` | `Full112 Leak` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Virchow2_Orig` (632M / 3M) | `0.0258` | `0.0291` | `0.0868` | `0.0829` | `0.0266` | `0.1443` | `0.0520` | `42.9%` |
| `UNI2-h_Orig` (681M / 350k) | `0.0237` | `0.0249` | `0.0740` | `0.0878` | `0.0270` | `0.1376` | `0.0373` | `26.6%` |
| `Scratch-A` (22M / 120) | `0.0143` | `0.0156` | `0.0614` | `0.0789` | `0.0338` | `0.1444` | `0.0056` | `31.6%` |
| `Scratch-B1` (22M / 120) | `0.0174` | `0.0168` | `0.0576` | `0.0739` | `0.0388` | `0.1433` | `0.0097` | `18.6%` |
| `Scratch-B2` (22M / 120) | `0.0111` | `0.0110` | `0.0530` | `0.0732` | `0.0377` | `0.1408` | `-0.0091` | `17.2%` |
| **`Scratch-B3` (22M / 120)** | **`0.0608`** | **`0.0571`** | **`0.0677`** | **`0.0854`** | **`0.1172`** | **`0.1593`** | **`0.0940`** | **`13.0%`** |

### Table 3: Micron-Scale Tumor–CAF–Immune Frontier Proof (`|d| ≤ 24 µm`, Native `Full112`, `results/eval_boundary_summary.csv`)

| Organ | Model | `±24 µm` Epi AUROC (Raw) | `±24 µm` De-Stained FWL AUROC | `±24 µm` CAF AUROC | `8 µm` Cliff (`Epi / CAF`) | Frontier 121g `r` | Frontier T-Cell `r` | `32 µm` Blur `AC` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Lung_Xen5k` | `Virchow2` (632M) | `0.4575` | `0.4693` | `0.5434` | `1.5% / 2.1%` | `0.0326` | `-0.0367` | `0.373` |
| `Lung_Xen5k` | `UNI2-h` (681M) | `0.5019` | `0.5350` | `0.4433` | `14.9% / 3.0%` | `0.0333` | `-0.0274` | `0.276` |
| `Lung_Xen5k` | `Scratch-A` (22M) | `0.4709` | `0.4374` | `0.5424` | `2.1% / -15.5%` | `0.0049` | `+0.0450` | `0.206` |
| `Lung_Xen5k` | **`FoveaPath` (22M)** | **`0.8063`** | **`0.7637`** | **`0.6776`** | **`70.7% / 44.5%`** | **`0.1610`** | **`+0.1199`** | **`-0.037`** |
| `Breast_Xen` | `Virchow2` (632M) | `0.6201` | `0.4885` | **`0.6784`** | `2.5% / 16.9%` | `0.0607` | `+0.0213` | `0.223` |
| `Breast_Xen` | `UNI2-h` (681M) | `0.5613` | `0.4701` | `0.5940` | `-0.6% / 6.2%` | `0.0393` | **`+0.0596`** | `0.185` |
| `Breast_Xen` | `Scratch-A` (22M) | `0.5710` | `0.5136` | `0.5603` | `2.1% / -10.1%` | `0.0167` | `-0.0677` | `0.207` |
| `Breast_Xen` | **`FoveaPath` (22M)** | **`0.7475`** | **`0.7054`** | `0.6124` | **`45.0% / 26.6%`** | **`0.0892`** | `+0.0345` | **`0.027`** |

### Table 4: Causal Occlusion, 15%/85% Subspace Surgery, Pure-Grayscale Robustness & Clinical Throughput (`Fig. 6`, `Table S4`)

| Proof / CSV | Condition / Model | `Lung_Xen5k` | `Breast_Xen` | Macro / Purity / VRAM | Key Finding |
|---|---|---|---|---|---|
| **Causal Occlusion** ([CSV](results/eval_causal_center_occlusion.csv)) | `FoveaPath`: Clean → Mask Ctr `16 µm` (**`2.0%`**) | `0.1131 → 0.0596` (**`-47.3%`**) | `0.0950 → 0.0305` (**`-67.9%`**) | `cos = 0.868 / 0.847` | Single-nucleus mask halves signal |
| **Causal Occlusion** | `FoveaPath`: Mask Ctr `32 µm` (`8.2%`) | `0.0236` / AUC **`0.496`** | `0.0071` (**`-92.5%`**) | `cos = 0.765 / 0.721` | Center mask collapses boundary to chance |
| **Causal Occlusion** | `FoveaPath`: Mask Periphery **`91.8%`** | `0.0980` / AUC **`0.709`** | `0.0334` / AUC `0.611` | **`97.2%`** Lung AUC retained | Central `32 µm` drives frontier decoding |
| **15/85 Subspace** ([CSV](results/eval_subspace_surgical_ablation.csv)) | `FoveaPath`: Full `768-d` → Micro `85%` (`652-d`) | AUC `0.729 → 0.728` | Leak `11.0% → 11.1%` | `Ext7K`: `90.01 → 87.37%` (**`-2.64 pp`**) | Removing 15% shield hurts macro (`0.00 pp` in `Scratch-A`) |
| **Stain & Grayscale** ([CSV](results/eval_stain_drift_grayscale.csv)) | **`FoveaPath`: 100% Pure Grayscale (`L4`)** | **`0.1153` (`101.9%`)** / AUC `0.722` | **`0.0974` (`102.5%`)** / AUC `0.716` | `cos = 0.919 / 0.926` | Pure cellular geometry, zero color reliance |
| **Stain & Grayscale** | `Scratch-A`: 100% Pure Grayscale (`L4`) | `0.0295` (`88.9%`) / AUC `0.360` | `0.0017` (**`32.1%`**) / AUC `0.494` | `Breast -67.9%` drop | Color shortcuts collapse under grayscale |
| **WSI Throughput** ([CSV](results/eval_throughput_vram_rtx5080.csv)) | **`FoveaPath ViT-S/16`** vs `ViT-H/14` (`RTX 5080`) | **`2,529.2 spots/s`** vs `131.8` | **`39.5 s`** vs `758.7 s` / 100k | **`0.79 GB`** vs `3.09 GB` VRAM | **`19.2×` faster** single-pass WSI scanning |

---

## 10-Line Quickstart Inference

Download `foveapath_vits16_scratch_b3.pt` (~85 MB) from [HuggingFace Hub (`gkleft/FoveaPath`)](https://huggingface.co/gkleft/FoveaPath) or [GitHub Releases](https://github.com/lingbojingyun-lgtm/FoveaPath/releases) and run:

```python
import math, torch
from foveapath import load_foveapath_checkpoint, normalize_imagenet_gpu

model, mode = load_foveapath_checkpoint("release_weights/foveapath_vits16_scratch_b3.pt", device="cuda")
x = normalize_imagenet_gpu(torch.rand(1, 3, 224, 224, device="cuda"))  # 0.50 um/px RGB patch in [0, 1]
log_mpp = torch.tensor([[math.log(0.50)]], device="cuda")              # use 0.35 for OOD zoomed patches
emb_768, attn_14x14 = model.extract_cls_attention_map(x, log_mpp=log_mpp)
print(emb_768.shape, attn_14x14.shape)  # (1, 768), (1, 14, 14)
```

Or run the CLI demo:
```bash
python examples/quickstart_inference.py --ckpt release_weights/foveapath_vits16_scratch_b3.pt --mpp 0.50
```

---

## Reproduction & Verification

```bash
pip install -r requirements.txt

# 1. Run all 8 unit tests (pos_embed 0-error slice, 15/85 subspace grad=0, odd-symmetric AdaLN, zero-leakage blacklist)
pytest -q tests/test_foveapath_units.py

# 2. Reproduce publication figures (Fig 1-4) directly from verified raw CSVs in results/
python scripts/generate_paper_figures.py

# 3. Reproduce Stage 1 Tumor-CAF-Immune ±24 um boundary resolution benchmark (Fig 5 / Table 3)
python scripts/eval_tumor_caf_boundary.py \
  --s47_dir data/crossorgan_s47 \
  --patch_cache_dir data/crossorgan_8um_cache \
  --weights_dir release_weights \
  --out_dir results

# 4. Reproduce the 4 mechanistic & clinical stress-test proofs (Fig 6 / Table 4 / Table S4)
#    (Add --exp4_only for instant single-GPU throughput benchmarking, or --replot_only to replot Fig 6 from CSVs)
python scripts/eval_causal_subspace_stain_speed.py \
  --weights_dir release_weights \
  --out_dir results \
  --exp4_only

# 5. Train FoveaPath (Scratch-B3) from scratch on zero-leakage HEST pool
python scripts/train_from_scratch.py \
  --mode scratch_b3 \
  --index_npz data/hest_train/scratch_train_index.npz \
  --out_dir runs/scratch_b3 \
  --steps 12000 --slides_per_batch 4 --spots_per_slide 128 \
  --n_prototypes 2048 --r2_min_slide 40.0 --tau_leak 0.025 --compile --seed 42
```

---

## Released Weights (`release_weights/`)

All four compute-matched 22M `ViT-S/16` checkpoints (~85 MB each, containing sanitized inference weights `teacher_vit`, optional `teacher_adaln`, and training metadata) are released under **Apache-2.0** alongside `sha256sums.txt`:
- `foveapath_vits16_scratch_a.pt` — Standard variable-scale `RandomResizedCrop` baseline
- `foveapath_vits16_scratch_b1.pt` — Constant `0.50 µm/px` exact subgrid alignment
- `foveapath_vits16_scratch_b2.pt` — Constant `0.50 µm/px` + 15%/85% subspace-decoupled anti-collapse
- `foveapath_vits16_scratch_b3.pt` — **Full `FoveaPath`** (DualShift + Area-Pooled `0.50↔0.875` Distillation + Exact-Odd `AdaLN(log mpp)` + 15/85 Route 2)

---

## Scaling & Cross-Disciplinary Collaboration

Our 120-slide 22M `FoveaPath` prototype demonstrates that physics-first pretraining outperforms 30× larger commercial encoders on 8 µm subcellular spatial decoding across four unseen organs, while our cross-scanner ORION-CRC 19-plex mIF benchmark (`results/eval_scratch_orion_6slides.csv`) honestly delineates the physical boundary of 120-slide pretraining on rare clinical structures (tertiary lymphoid structures). Beyond histopathology, the underlying primitives—constant-scale fixational shifts inducing an unsupervised `4.55×` biological fovea on strictly translation-invariant uniform grids, `15%/85%` optical-bias decoupling (`101.9%–102.5%` accuracy in 100% pure grayscale), and exact-odd `AdaLN(log scale)` zero-shot magnification extrapolation (`+18.9%` at `α = 0.993`)—generalize naturally to calibrated scientific imaging. We welcome collaborations with groups working on:
- **Foundation-Scale Clinical Pathology & Immunotherapy**: **100k+ multi-scanner clinical WSI cohorts, immunotherapy (ICI) biopsy cohorts, and H100/H800 compute** to scale `FoveaPath-v2` to `ViT-L/H` for virtual 8 µm single-cell spatial omics and immune-exclusion biomarker discovery;
- **Calibrated Scientific Microscopy & NeuroAI**: **live-cell super-resolution fluorescence microscopy (`nm/px`), Cell Painting / subcellular proteomics, Cryo-ET (`Å/voxel`), and biologically inspired foveated vision (`FOVI` / steerable saccades)**.

**Contact**: Bojingyun Ling (`2026221264@mails.szu.edu.cn`, Shenzhen University) | Repository: [github.com/lingbojingyun-lgtm/FoveaPath](https://github.com/lingbojingyun-lgtm/FoveaPath) | See [CITATION.cff](CITATION.cff) for citation metadata.
