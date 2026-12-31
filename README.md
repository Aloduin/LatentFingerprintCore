# LatentFingerprintCore

[Experiment plans and agent handoffs / 实验计划与交接](docs/experiments/README.md)

Extensible biometric matching framework designed to start cleanly on **SOCOFing** and expand seamlessly to multi-sensor fingerprints, **latent fingerprints**, and **palmprints** (e.g., Neurotechnology UareU/CrossMatch, MINEX, Birjand Mobile Palmprint, Tsinghua Palmprint, CASIA-PalmprintV1, NIST).

## Key Design Principles

1. **Unified Multi-Dataset & Multi-Modality Schema** (`src/latent_fingerprint_core/data/schema.py`)
   Every sample across all datasets maps into a single record format containing `modality`, `domain`, `sensor`, `dpi`, `is_latent`, `subject_id`, `finger_uid`, `alteration`, `difficulty`, `width`, `height`, `bpp`, and `split`.
2. **Leak-Free Open-Set Evaluation** (`src/latent_fingerprint_core/data/splits.py`)
   - Splits are strictly **subject-disjoint** (`train: 400`, `val: 80`, `test: 120` subjects on SOCOFing).
   - Fixed 1:1 verification pairs include *hard impostors* (same subject different finger, and same finger type different subject).
   - Fixed 1:N identification protocol uses `Real` images as gallery and stratified `Altered` images as probes.
   - All methods write aligned score files so metrics, plots, and score fusion are strictly apples-to-apples.
3. **Three-Track Matching Pipeline**
   - **Classical local descriptors**: CLAHE / Gabor enhancement + SIFT / ORB + Lowe ratio + RANSAC geometric verification.
   - **Minutiae pipeline**: Ridge orientation field + coherence + segmentation + Gabor enhancement + skeletonization + Crossing-Number minutiae extraction + pruning + rotation/translation-invariant local-star descriptor matching (with pluggable `MinutiaeExtractorBase` ready for **FingerNet**).
   - **Deep metric learning**: Configurable `timm`/`torchvision` backbone + GeM/BNNeck + L2-normalized embedding + **ArcFace / CosFace / Sub-center ArcFace / SupCon** loss, trained with latent-oriented degradations (rotation, blur, smudge occlusion, partial crop, contrast fade, noise).
   - **Score-level fusion**: Calibration (`minmax` / `zscore` / `quantile`) + weighted combination optimized on validation and evaluated on test.

## SOCOFing Findings & Notes

- Root path (Windows / WSL): `D:\Dataset\archive\SOCOFing` / `/mnt/d/Dataset/archive/SOCOFing`
- **Duplicate extraction handled**: Top-level `Real/` + `Altered/` duplicates `SOCOFing/Real/` + `SOCOFing/Altered/`. The adapter reads the top-level set only (`55,270` unique BMPs).
- **Resolution outliers handled**: `5,956` `Real` images are `96x103` (32-bit BMP) and `44` are `241x298` (24-bit BMP). Across all `55,270` images: `54,837` are `96x103` and `433` are `241x298` (`49,270` altered images are 8-bit BMP). All images are safely converted to grayscale and aspect-ratio-preservingly normalized.
- **Gender skew**: Male `4,770` (79.5%) / Female `1,230` (20.5%).

## Initial Open-Set SOCOFing Baselines (4,500 Test Pairs)

Protocol: strictly subject-disjoint (`400 / 80 / 120` subjects, stratified by gender), 4,500 balanced verification pairs (`2,250` genuine / `2,250` impostor with 50% hard negatives: same-subject different-finger & different-subject same-finger).

| Method | Overall EER ↓ | AUC ↑ | TAR@1e-2 ↑ | TAR@1e-3 ↑ | Easy EER | Medium EER | Hard EER | Hardest Alt |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Classical SIFT + Gabor + RANSAC | **0.18%** | 1.0000 | 99.96% | 99.38% | 0.00% | 0.00% | 0.27% | Obl (0.33%) |
| Minutiae CN + LocalStar | **10.36%** | 0.9523 | 81.42% | 74.36% | 2.53% | 9.47% | 16.80% | CR (14.93%) |

> **Research takeaway**: Because SOCOFing `Altered` images are synthetic edits of the exact same pixel capture as `Real`, SIFT matches pixel-exact patches effortlessly. By contrast, classical skeleton Crossing-Number minutiae degrades strongly under low-resolution central rotation (`CR`, 14.93% EER) and `Hard` distortions (16.80% EER). Real cross-impression / cross-sensor / latent datasets are essential for meaningful algorithm innovation.

## Expanded Archive Datasets & Baselines (`D:\Dataset\archive`)

> Detailed dataset provenance, sensor specs, academic citations (BibTeX), naming rules, quirks, and recommended latent-fingerprint benchmarks are documented in **[docs/DATASETS.md](docs/DATASETS.md)**.

All newly added datasets are registered in `src/latent_fingerprint_core/data/adapters/multi_dataset.py` and prepared with `scripts/prepare_archive_datasets.py`:

| Dataset | Modality | Images | Subjects / IDs | Resolution / DPI | Notes |
|---|---|---:|---:|---|---|
| `CrossMatch_Sample_DB` | Fingerprint | 408 | 9 subj / 51 fingers | `504×480` / 500 dpi (palette TIFF) | 8 scans/finger. 7 subject IDs and 39 finger keys overlap with UareU. Cross-database identities remain unverified. |
| `UareU_sample_DB` | Fingerprint | 520 | 7 subj / 65 fingers | `326×357` / 500 dpi (palette TIFF) | 8 scans/finger; real cross-sensor pairs with CrossMatch |
| `DB1_B`–`DB4_B` (FVC) | Fingerprint | 320 | 40 fingers (10×4 DBs) | `640×480` / `328×364` / `300×480` / `288×384` | Multi-impression wet/dry/elastic/synthetic |
| `fingerprint_bitmaps` | Fingerprint | 168 | 21 fingers | `256×256` RGB BMP | 8 scans/finger |
| `THUPALMLAB` | Palmprint | 1,280 | 80 subj / 160 palms | `2040×2040` L BMP | High-res 500 dpi palmprints |
| `BMPD` | Palmprint | 1,612 | 41 subj / 81 palms | Mobile RGB JPG (up to `3264×2448`) | **Cross-session**: Session 1 (`F`: 810) vs Session 2 (`S`: 802) |

### Real Multi-Impression & Cross-Sensor Baselines (naive `256×256` canvas, `scripts/eval_protocols.py`)

| Protocol | Pairs | SIFT+Gabor EER ↓ | SIFT TAR@1e-3 | Minutiae CN EER ↓ | Minutiae TAR@1e-3 |
|---|---:|---:|---:|---:|---:|
| `fingerprint_bitmaps` | 1,176 | **10.20%** | 14.63% | 17.35% | **46.09%** |
| `uareu` (intra-sensor) | 2,400 | **12.42%** | 18.08% | 27.58% | **25.83%** |
| `crossmatch` (intra-sensor) | 2,400 | **17.33%** | 11.67% | 27.58% | 6.25% |
| `fvc_all` (`DB1_B`–`DB4_B`) | 2,240 | 38.12% | 5.36% | 39.46% | 0.18% |
| `cross_sensor_cm_uu` | 2,400 | 46.12% | 0.17% | 45.46% | 0.42% |

FVC per-DB EER breakdown: `DB1_B` (44.11% / 42.50%), `DB2_B` (33.21% / 36.07%), `DB3_B` (23.21% / 32.50%), `DB4_B` (50.71% / 38.93%).

> **Critical diagnostic insights**:
> 1. **Scale hypothesis**. The 256-pixel canvas introduces a relative scale difference of about 41%. In the [E02 pilot](docs/experiments/runs/E02-pilot-20261230T064000Z-01.md), preserving native pixels improved provisional cross-sensor SIFT scores but hurt UareU verification. The cause remains open.
> 2. **High-security regime (`TAR@FAR=1e-3`)**: Even with higher overall EER, `Minutiae CN` already beats `SIFT` at `FAR=1e-3` on `fingerprint_bitmaps` (`46.09%` vs `14.63%`) and `uareu` (`25.83%` vs `18.08%`), confirming the importance of minutiae/ridge geometry + learned latent extractors (FingerNet).

## Quickstart

```bash
# Activate environment (created outside /mnt/d for fast WSL I/O)
source /home/administrator/.venvs/latent-fingerprint-core/bin/activate

# 1. Build unified manifest, open-set splits, fixed protocols, and EDA summary
python scripts/prepare_socofing.py --config configs/socofing_base.yaml

# 2. Run classical local-descriptor baseline (SIFT / ORB)
python scripts/run_classical_baseline.py --config configs/baseline_local.yaml

# 3. Run minutiae baseline (Gabor + Crossing-Number + Local Star matcher)
python scripts/run_minutiae_baseline.py --config configs/socofing_base.yaml

# 4. Train deep metric learning baseline (ResNet34 + ArcFace)
python scripts/train_deep.py --config configs/train_arcface.yaml

# 5. Evaluate deep model & fuse scores across all tracks
python scripts/eval_deep.py --config configs/train_arcface.yaml --checkpoint outputs/arcface_resnet34/best.pt
python scripts/run_fusion.py --config configs/fusion_eval.yaml
```

## Research Roadmap: Toward Latent Fingerprint Innovation

1. **Mainstream baselines on SOCOFing** (current phase): SIFT/ORB, Minutiae, ArcFace, Score Fusion.
2. **Dataset expansion**: Add adapters in `src/latent_fingerprint_core/data/adapters/` for UareU, CrossMatch, MINEX, BMPD, Tsinghua Palmprint, CASIA-PalmprintV1, and (if obtained) NIST SD4/SD27/SD302.
3. **Latent-specific innovations**:
   - Orientation-guided enhancement & FingerNet-style learned minutiae extraction under low SNR.
   - Partial-overlap & occlusion-aware local matching (e.g., dense/learned keypoints + attention matcher).
   - Synthetic-to-real latent degradation modeling & cross-sensor/cross-resolution domain generalization.
   - Uncertainty-weighted global + minutiae fusion (adaptive weighting by image quality / coherence).
