# Automated Diabetic Retinopathy Grading and Similar-Case Retrieval

Pattern Recognition course project (Master 2 I2A): a complete, reproducible pipeline
from raw fundus photos to interpreted results for **5-grade diabetic retinopathy (DR)
grading** (ICDR 0–4), a binary **referable-DR** decision (grade ≥ 2), and
**content-based image retrieval (CBIR)** of similar graded cases.

Trained/tuned **only on DDR** (China); **Messidor-2** (France) and **APTOS** (India)
are zero-shot external tests, never used for training, selection or thresholds.

## Final model and headline results

Fine-tuned **DINOv2 ViT-L @336 px, 3 seeds** (probabilities averaged, temperature and
referable threshold 0.342 fitted on DDR val only). QWK = quadratic weighted kappa.

| Set | n | QWK [95% CI] | AUROC referable | Sensitivity | Specificity |
|---|---|---|---|---|---|
| DDR val | 2,503 | 0.930 [0.918, 0.940] | 0.996 | 0.978 | 0.967 |
| DDR test | 3,759 | **0.902 [0.890, 0.913]** | 0.980 | 0.875 | 0.971 |
| Messidor-2 | 1,744 | 0.766 [0.730, 0.802] | 0.956 | 0.869 | 0.897 |
| APTOS | 3,662 | 0.867 [0.857, 0.876] | 0.955 | 0.999 | 0.810 |

Ladder (DDR test / Messidor-2 / APTOS QWK): classical descriptors + LogReg
0.572/0.308/0.492 → frozen DINOv2 linear probe 0.741/0.597/0.803 → stacking on frozen
features 0.776/0.586/0.769 → fine-tuned DINOv2@224 0.861/0.698/0.860 →
**fine-tuned DINOv2@336 0.902/0.766/0.867**. Retina-specific RETFound did *not* beat
the generalist DINOv2 (+0.020 [0.008, 0.032] for DINOv2 on DDR test); DINOv3 gave no
gain either. CBIR with the fine-tuned features + metric head: mAP@10 0.812 (DDR test).
Full tables: `results/master_table.csv`, `results/final_model_metrics.csv`,
`results/final_summary.md`. Full narrative, methods and problems fixed:
`Automated Diabetic Retinopathy — Project Plan (1).md`.

## Repository structure

```
├── README.md                  # this file
├── requirements.txt
├── configs/                   # one YAML per experiment (backbone, seeds, LR, loss, ...)
│   ├── classical_baseline.yaml, linear_probes.yaml, ensembles.yaml, cbir.yaml
│   ├── finetune_DINOv2_ce.yaml, finetune_DINOv2_ce_img336.yaml   (final run)
│   ├── finetune_RETFound-DINOv2_ce.yaml, finetune_DINOv3_ce_img336.yaml
│   └── finetune_DINOv2_mse.yaml, finetune_DINOv2_ce_ema_augstrong.yaml (1-seed ablations)
├── data/
│   ├── manifests/             # FROZEN splits - committed to Git, never re-split
│   │   ├── ddr_train.csv (6,260) · ddr_val.csv (2,503) · ddr_test.csv (3,759)
│   │   ├── messidor2.csv (1,744, external) · aptos.csv (3,662, external)
│   │   └── all.csv (17,928 combined, same rows) · ddr.csv (same split columns)
│   └── README.md              # licences, citations, download steps (no images in Git)
├── src/
│   ├── preprocess/data_pipeline.py     # stage 01: crop/resize cache, dedup audit, manifests
│   ├── features/classical_baseline.py  # stage 02: 414 hand-crafted descriptors + LR/SVM
│   ├── models/linear_probes.py         # stage 03: frozen embeddings + linear probes (Family 1)
│   ├── models/finetune.py              # stage 04: full fine-tuning, 3 seeds (Family 1)
│   ├── ensembles/ensembles.py          # stage 05: bagging/OOB, boosting, stacking (Family 2)
│   ├── cbir/cbir.py                    # stage 06: metric head, retrieval metrics, hashing (Family 3)
│   └── eval/final_analysis.py          # stage 07: master table, Grad-CAM, robustness, demo builder
├── notebooks/                 # 01–08 executed notebooks (record of the Kaggle runs; see notebooks/README.md)
│   └── archive/               # per-version Kaggle outputs (embeddings, logs) - NOT in Git (.gitignore)
├── results/                   # metrics CSVs (bootstrap CIs), final_summary.md
│   ├── figures/               # confusion matrices, CBIR galleries, error galleries, Grad-CAM, ...
│   └── finetune/<run>/seed_<s>/{done.json, history.csv, metrics.csv, probs.npz}
├── app/                       # Gradio demo (stage 08)
│   ├── dr_demo.py             # built by stage 07
│   ├── launch_demo.py         # stage 08 launcher
│   ├── demo_config.json       # seed dirs, img_size 336, referable thr 0.342, k-NN vote k=20
│   └── index/                 # CBIR index (train+val vectors + metric head) - NOT in Git, rebuilt by stage 06/07
└── archive/                   # toClaud.zip snapshot of results+figures - NOT in Git
```

The course brief is in `Projet_RFVI_EN V2.pdf`.

## Setup

The pipeline was run on **Kaggle with 2× Tesla T4 GPUs** (internet on, datasets/models
attached as inputs); the `src/` scripts keep their original `/kaggle/input/...` and
`/kaggle/working/...` paths. Locally:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Access needed before running:
- **RETFound** checkpoints are gated on Hugging Face — each member registers, submits
  the access form and logs in (`HF_TOKEN`); weights used: `RETFound_dinov2_meh`,
  `RETFound_mae_meh`. DINOv2/DINOv3 come from `timm` (DINOv3 may require accepting its
  HF licence and setting `HF_TOKEN`).
- **Messidor-2 images** require the consortium licence form — request in week 0.

## Data

DDR is the only training/tuning set. Grade 5 (ungradable) images are dropped
(1,151 in DDR); Messidor-2 grades are the Krause adjudicated labels (the official
release has no grades). Splits are frozen in `data/manifests/` — do not re-split.
One shared preprocessing (background-aware crop to the fundus disc, pad to square,
512 px JPEG cache) is applied to every dataset. See `data/README.md` for sources,
licences, download steps and the duplicate audit.

## Reproducing the results

Run the stages in order, attaching the previous stage's output as input
(on Kaggle: *Add Input → Your Work*). Canonical code is in `src/`
(extracted verbatim from the notebooks in `notebooks/`); hyperparameters are in
`configs/`. All model selection (epoch, C, temperature, thresholds) uses DDR val only;
Messidor-2/APTOS are evaluated once, zero-shot.

| Stage | Code | Config | Produces (in `results/` unless noted) |
|---|---|---|---|
| 01 data pipeline | `src/preprocess/data_pipeline.py` | — | `data/manifests/*.csv`, 512 px cache, EDA figures |
| 02 classical baseline | `src/features/classical_baseline.py` | `configs/classical_baseline.yaml` | `classical_baseline.csv`, `classical_ablation.csv`, confusion matrices (`figures/`) |
| 03 embeddings + probes | `src/models/linear_probes.py` | `configs/linear_probes.yaml` | `linear_probe.csv`, `label_efficiency.csv`, embedding `.npz` files (not in Git) |
| 04 fine-tuning | `src/models/finetune.py` | `configs/finetune_*.yaml` | `results/finetune/<run>/seed_*/{done.json,metrics.csv,probs.npz}` |
| 05 ensembles (Family 2) | `src/ensembles/ensembles.py` | `configs/ensembles.yaml` | `family2_all_models.csv`, `bagging_oob.csv`, `stacking_*.csv` |
| 06 CBIR (Family 3) | `src/cbir/cbir.py` | `configs/cbir.yaml` | `cbir_main.csv`, `cbir_knn_classification.csv`, galleries; demo index in `app/index/` |
| 07 final analysis | `src/eval/final_analysis.py` | `configs/final_model.yaml` | `master_table.csv`, `final_model_metrics.csv`, explainability/robustness CSVs, figures, `app/dr_demo.py` |
| 08 demo | `app/launch_demo.py` | `app/demo_config.json` | Gradio app: grade + probabilities, referable flag, Grad-CAM, top-5 retrieved cases |

Fine-tuning budget: ≤12 h total (per-seed time gate in stage 04); frozen-embedding
stages (probes, ensembles, CBIR) then run in minutes on CPU/GPU from the saved `.npz`.

## Protocol / leakage checklist

- [x] Split manifests fixed in `data/manifests/` before any training
- [x] Scalers/PCA fitted on DDR train only; stacking meta-learner on out-of-fold predictions only
- [x] CBIR database = DDR train (evaluation) / train+val (demo index); test images excluded
- [x] Duplicate audit within and across datasets; DDR test also reported without train duplicates
- [x] No backbone pre-trained on DDR/Messidor-2/APTOS (RETFound-Green and FLAIR excluded for contamination)
- [x] Images, embeddings, CBIR vectors and checkpoints are **not** in Git (see `.gitignore`)

## Known limitations

- External drop is large for Messidor-2 (−0.136 QWK vs DDR test); grade-1 recall is
  low everywhere (0.44 DDR/Messidor-2, 0.03 APTOS) and grade-4 recall falls to ~0.3 externally.
- Family-1 pieces named in the brief but **not built**: a convolutional autoencoder and
  an own self-supervised run (SimCLR/BYOL/…) — shipped Family 1 is pre-trained encoders,
  probed then fine-tuned. State this explicitly in the report if not added.
- Skipped runs: RETFound-DINOv2 @336 px, 448 px, MSE loss @336 px, RETFound LR check;
  DINOv3 fine-tuning is 1 seed only.
- Demo tested on synthetic black-frame photos, not real camera photos; Grad-CAM is
  coarse and barely points at early (grade-1) lesions.

## Suggested Git setup (not yet initialised)

```bash
git init && git add -A && git commit -m "DR grading pipeline: stages 01-08, frozen manifests, results"
# archive/ (snapshot zip) and notebooks/archive/ (Kaggle version outputs) stay untracked via .gitignore
```

`Automated Diabetic Retinopathy — Project Plan (1).md` is the project logbook
(plan, literature/contamination check, per-stage results, problems found and fixed).
