# Automated Diabetic Retinopathy — Project Plan

Dec 8, 2026 · @imad

## What the project requires

The module grades one complete, reproducible pipeline — raw fundus images to interpreted results — that uses at least three course families and justifies every choice. Your topic (DR grading on DDR, external tests on Messidor-2 and APTOS, CBIR as the specialized module) satisfies all of it if you build the pieces below.

| Requirement (from the brief) | What it means for this project |
| --- | --- |
| Instructor approval before starting | Send a one-page proposal: problem, datasets, three families, evaluation plan (sections 2–8 of this doc are that content) |
| Group of 5–6, each with a primary role | Roles: data, representations, ensembles, CBIR, evaluation, interface + report (section 9) |
| Git repo with regular commits | Commit from week 1; empty repo or last-minute commits are penalized |
| Real, non-toy problem with justified difficulty | DR screening is a leading cause of preventable blindness; difficulty argued in section 2 |
| A few hundred images per class, clear license | DDR's weakest class (severe NPDR) has 236 images — borderline; justify it and also report binary referable DR |
| Train/val/test fixed once, no leakage | Use DDR's official split; Messidor-2 and APTOS are 100% test, never used for tuning |
| Classical descriptor baseline | Hand-crafted features (colour, LBP, GLCM, HOG) + SVM/LR before any deep model |
| Family 1 — learned representations | Autoencoder + pre-trained encoders (RETFound, DINOv2) + your own self-supervised run, evaluated by linear probing and fine-tuning |
| Family 2 — advanced ensembles | Bagging with OOB error, boosting (XGBoost/LightGBM), stacking with out-of-fold predictions |
| Family 3 — specialized module | Content-based image retrieval (CBIR) of similar graded cases |
| Visualize | PCA/UMAP of embeddings, confusion matrices, error galleries, attention maps |
| Deliverables | Repo (README, requirements.txt), 15–20 page report, 15-minute defense with a working demo |

Family 1 in the brief names three sub-parts: autoencoders, pre-trained encoders, and self-supervised learning (SimCLR, MoCo, BYOL, MAE, DINO). Using RETFound alone covers the second; plan small experiments for the other two.

## Problem statement and why it is hard

Proposed title: **Generalizable diabetic retinopathy grading and similar-case retrieval with retinal foundation models — trained on DDR (China), tested on Messidor-2 (France) and APTOS (India).**

Task: predict the 5-level ICDR grade (0 no DR, 1 mild, 2 moderate, 3 severe NPDR, 4 proliferative) from one colour fundus photo, plus a binary *referable DR* decision (grade ≥ 2), and retrieve the most similar graded cases for a query image.

Why it is difficult — each point maps to a challenge the brief lists:

- **Imbalanced classes.** In DDR, no DR has 6,265 images but severe NPDR only 236 — a 26× gap.
- **Ordinal, ambiguous labels.** Adjacent grades differ by a few lesions; even retina specialists disagree, which is why Google's team re-graded Messidor-2 by adjudication (Krause et al.).
- **Tiny lesions, low input resolution.** Microaneurysms span a few pixels in a \~3000 px image, but foundation models take 224×224 input.
- **Noise and quality.** DDR includes an "ungradable" class; images come from 147 hospitals with varied cameras and exposure.
- **Domain shift.** Different countries, cameras and grading protocols: an APTOS-trained model dropped from QWK 0.896 in-domain to 0.642 on Messidor-2 in a 2026 study.

Why course methods fit: self-supervised foundation models give label-efficient, transferable features; ensembles stabilize decisions on rare grades; CBIR gives clinicians interpretable evidence ("here are 5 confirmed cases that look like this").

## Datasets

DDR is the only dataset you train or tune on; Messidor-2 and APTOS are evaluated once, zero-shot, at the end.

| Dataset | Role | Images used | Origin | Grades 0 / 1 / 2 / 3 / 4 | Split | Access |
| --- | --- | --- | --- | --- | --- | --- |
| [DDR (OIA-DDR)](https://github.com/nkicsl/DDR-dataset) | Train / val / in-domain test | \~12,500 gradable of 13,673 (9,598 patients); published counts differ (12,522 vs 12,582), so recount after download | China, 147 hospitals | 6,265 / 630 / 4,477 / 236 / 913 | Official 6,835 / 2,733 / 4,105 → 6,320 / 2,503 / 3,759 after dropping ungradable | GitHub → Google Drive or Baidu; zip in 10 chunks |
| Messidor-2 + [Krause adjudicated grades](https://www.kaggle.com/google-brain/messidor2-dr-grades) | External test 1 | 1,744 gradable of 1,748 | France, 3 centres, Topcon TRC NW6 | 1,017 / 270 / 347 / 75 / 35 | All test | Images from the Messidor consortium under a licence form (start early); grades on Kaggle |
| APTOS 2019 | External test 2 | 3,662 labelled (of 5,590) | India, Aravind Eye Hospital | 1,805 / 370 / 999 / 193 / 295 | All test | Kaggle competition — check the rules permit academic use |

Bonus asset: DDR also ships pixel-level lesion masks for 757 images (microaneurysms, haemorrhages, hard and soft exudates). Use them to check whether attention maps point at real lesions.

Pitfalls to handle in week 1:

- **Drop DDR class 5 (ungradable)** from the grading task, but keep the count for the report.
- **Use the Krause grades for Messidor-2**, because the official Messidor-2 release contains no DR grades. Take them from Google's release linked above, not from re-uploaded Kaggle mirrors: their label origin is undocumented and they redistribute licensed images. Exclude the 4 images marked ungradable.
- **Deduplicate.** Messidor-2 contains duplicate images stored under different names (noted by the MAPLES-DR authors), and a 2026 audit of APTOS found 221 near-duplicate pairs inside its training split, 52 of them with different grades. Since all 3,662 APTOS images are your test set, report duplicates and conflicting labels. Run a perceptual-hash check within and across all three sets.
- **Freeze the split as CSV manifests** committed to Git (image id, grade, split). Never re-split.
- **Expect label-distribution shift.** Messidor-2 has only 35 proliferative images, so per-class metrics there will have wide confidence intervals.

* **Apply one preprocessing function to all three datasets**, including channel order (OpenCV loads BGR; convert to RGB). In a 2026 APTOS → Messidor-2 study, skipping the training-time CLAHE step on the external set alone cost 0.129 QWK.

## Latest research findings

Within-dataset DR grading is close to saturated (QWK \~0.85–0.93 on DDR); the open problem — and your best contribution — is generalization to new hospitals and countries.

**In-domain DDR results (5-class, QWK).** A plain cross-entropy baseline reaches 0.855 and an evidential prototype method 0.897 ([EviProto-DR, Dec 2026](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1941228/full)). MAFNet reports 0.934 on DDR, 0.917 on Messidor-2 and 0.936 on APTOS, each trained and tested on the same dataset ([Sci. Rep. 2025](https://www.nature.com/articles/s41598-025-17158-z)). Mild DR remains the weakest grade almost everywhere.

**Cross-dataset results collapse.** APTOS → Messidor-2 fell from QWK 0.896 to 0.642 even with calibrated thresholds ([ORDER-DR, Aug 2026](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13477890/)). A leave-one-domain-out study over six public DR datasets reached a mean QWK of 0.761 ([lesion prototypes, 2026](https://arxiv.org/html/2611.33671)). Report external numbers next to in-domain ones and expect a large gap.

A plain baseline shows the size of the problem: an EfficientNet-B0 trained on APTOS fell from QWK 0.873 to 0.455 on Messidor-2 (four-seed mean 0.410), with referable-DR sensitivity dropping from 92.7% to 35.0% ([Boumeshed et al., Diagnostics 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13761502/)).

**Frozen RETFound transfers poorly.** With frozen encoders trained on APTOS and tested on Messidor-2, RETFound reached referable-DR AUC 0.697 — below ImageNet EfficientNet-B0 (0.745) and far below MedSigLIP (0.915). Every frozen encoder scored F1 ≈ 0 on mild DR externally ([Poyrazer et al., Front. Med. 2026](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1815982/full)). The same paper notes fine-tuned RETFound reaches about 0.82 AUROC on this transfer.

**Foundation models: specialist vs generalist is contested.**

- [RETFound](https://www.nature.com/articles/s41586-023-06555-x) (Nature, 2023): ViT-Large, MAE self-supervision on 904,170 fundus photos.
- RETFound-DINOv2 (2025): same 904K retinal images, initialised from DINOv2 ViT-L.
- The RETFound authors' 2025 benchmark of DINOv2/DINOv3 vs RETFound concluded that retina-specific models remain the better choice ([Zhou et al.](https://arxiv.org/abs/2509.03421)).
- An independent study found DINOv2 beat RETFound on most ocular-disease tasks, including IDRiD → APTOS transfer (AUROC 0.783–0.808 vs 0.752), while RETFound won on systemic-disease prediction ([Ophthalmology Science, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12548085/)).
- A systematic benchmark found compact ImageNet models match RETFound on most retinal tasks — **except 5-class DR grading**, where RETFound-DINOv2 ranked first (71.15% accuracy, +1.54 points over SwinV2-tiny) ([Isztl et al.](https://arxiv.org/html/2511.22001)).
- [RETFound-Green](https://pmc.ncbi.nlm.nih.gov/articles/PMC12297332/) (Nat. Commun. 2025): ViT-Small, 384-dim embeddings, 392 px input; with only a linear probe it matched fully fine-tuned RETFound, and its embeddings gave the cleanest unsupervised separation of DR severity.

**Retrieval.** Recent vision-language retinal models such as RetiZero support image-to-image retrieval, and the RETFound-Green authors suggest its embeddings suit vector search. Older DR CBIR work used deep supervised hashing and Siamese CNNs. Benchmarking foundation-model embeddings for ordinal DR retrieval across datasets is a reasonable, under-explored angle for a student project.

What this means for you: compare a specialist (RETFound) against a generalist (DINOv2) under an honest external test. Either outcome is a defensible finding.

## Backbone for Family 1: RETFound verified, plus a recommendation

**Use RETFound-DINOv2 (`RETFound_dinov2_meh`) as the main backbone, RETFound-MAE (the Nature model) as the specialist comparison, and DINOv2 as the generalist control. Do not use RETFound-Green as a headline model: it was pre-trained on all of DDR, including your test images.**

### RETFound — what checks out

- Real and peer-reviewed: Zhou et al., *Nature* 622, 156–163 (2023), open access.
- Architecture: ViT-Large (\~300M parameters), 1024-dim embeddings, 224×224 input.
- Pre-training: MAE on ImageNet-1k, then 904,170 fundus photos — 90.2% from Moorfields (MEH-MIDAS), 9.8% from Kaggle EyePACS. A separate model covers OCT; use the CFP one.
- Maintained: the [official repo](https://github.com/rmaphoh/RETFound) now ships six ViT-L checkpoints on Hugging Face (MAE and DINOv2 variants), plus DINOv2/DINOv3 in the same pipeline, with `finetune` and `lp` (linear probe) modes, Python 3.11 and PyTorch 2.5.
- Access: gated on Hugging Face — each member registers, fills the access form, and logs in with a token. Request in week 0.

### Data-contamination check

A backbone whose self-supervised pre-training saw your test images inflates results, even without labels. This table is the leakage argument for your report.

| Backbone | Size | Pre-training data | Saw DDR? | Saw Messidor-2 / APTOS? | Verdict |
| --- | --- | --- | --- | --- | --- |
| RETFound-DINOv2 (`dinov2_meh`) | ViT-L, \~300M | 904K Moorfields (AlzEye) images, DINOv2 init | No | No | **Main backbone** — best on DR grading in an independent benchmark |
| RETFound-MAE (`mae_natureCFP`) | ViT-L, \~300M | MEH-MIDAS + Kaggle EyePACS | No | No | Specialist comparison (MAE vs DINOv2 self-supervision) |
| DINOv2 / DINOv3 | ViT-S/B, 21–86M | Natural images (LVD-142M for DINOv2) | No | No | Generalist control; cheap to run |
| ImageNet ResNet-50 or EfficientNet-B0 | 5–25M | ImageNet | No | No | CNN baseline |
| RETFound-Green | ViT-S | AIROGS + **all of DDR** + ODIR-2019 | **Yes** | No | Contaminated for DDR test — skip, or use only as a labelled ablation |
| FLAIR (CLIP-style) | ResNet-50 | Includes APTOS, IDRiD and DDR | **Yes** | **APTOS yes** | Contaminated for DDR and APTOS — do not use |

EyePACS shares no images with your three datasets, so RETFound-MAE stays clean, but mention it as a caveat.

### Why this combination

- RETFound-DINOv2 is the only model with evidence of an advantage on exactly your task (5-class DR grading).
- RETFound-MAE vs RETFound-DINOv2 isolates the self-supervision method on identical retinal data — a direct course topic (MAE vs DINO).
- RETFound vs DINOv2 answers the open question from section 4: is retina-specific pre-training worth 10× the parameters?

Plan to fully fine-tune RETFound-DINOv2: frozen RETFound features generalized worst of three encoders in the 2026 frozen benchmark (section 4). Linear probes stay in the plan as the representation comparison, not as the final model.

### Two extra Family 1 pieces the brief expects

- **Autoencoder.** A convolutional autoencoder trained on DDR train images only; probe its latent vector and plot it with PCA. It will likely score far below the foundation models — that comparison is itself a result.
- **Your own self-supervised run.** SimCLR, BYOL or DINO continued pre-training of an ImageNet ResNet-50 or ViT-S on DDR *train* images only (no labels), then linear-probe it. This shows you can run SSL, not only download it.

### Compute

Fine-tuning a ViT-L at 224 px fits a 16 GB GPU (Kaggle T4 or P100) with batch \~16 and mixed precision, but is slow. Extract frozen embeddings once per backbone and save them as `.npy`: linear probes, ensembles and CBIR all run on those in seconds on a laptop. Reserve full fine-tuning for the 1–2 best backbones.

## Pipeline design

Every method reads the same frozen DDR split and the same saved embeddings, so results are comparable and the external sets stay untouched until the final run.

*Diagram: One frozen split feeds every family; external sets are scored once (project pipeline · data to demo, three course families)*

Read it top to bottom: one preprocessing step, one embedding bank per backbone, three consumers of those embeddings, one evaluation.

**Preprocessing and training choices to justify in the report**

- Crop to the fundus circle and pad to square before resizing, so images are not squashed. Use 224 px for all ViTs for a fair comparison.
- Augmentations: rotation and flips (a fundus has no fixed orientation beyond left/right eye), mild brightness, contrast and colour jitter (camera variation), random resized crop at 80–100% scale so lesions are not cut away.
- Imbalance: class-balanced sampling or class-weighted loss; never oversample the val or test sets.

**Classical baseline.** Green-channel LBP histograms, GLCM texture statistics, HSV colour histograms and HOG, concatenated and standardized → SVM (RBF) and logistic regression with class weights. Optionally add simple lesion proxies (count of bright and dark spots after a morphological top-hat).

**Family 2 details.**

- Inputs: frozen embeddings (1024-dim for ViT-L), optionally PCA-reduced to \~128 dimensions for tree models.
- Bagging: random forest with OOB scoring; compare OOB error against DDR val error and discuss when they diverge.
- Boosting: XGBoost or LightGBM with early stopping on DDR val.
- Stacking: base models such as LR on RETFound-DINOv2, LR on RETFound-MAE, LR on DINOv2, XGBoost, and the CBIR k-NN vote; 5-fold stratified out-of-fold predictions on DDR train feed a logistic-regression meta-learner, evaluated on val and test.

## CBIR module (Family 3)

The CBIR system returns the k most similar graded DDR images for any query fundus photo, and is evaluated with ordinal-aware retrieval metrics both in-domain and across datasets.

**Design**

1. **Database.** Embeddings of DDR train + val images (\~8,800 vectors), L2-normalized.
2. **Similarity.** Cosine similarity (inner product on normalized vectors), indexed with FAISS `IndexFlatIP`. At this size exact search takes milliseconds; no approximate index is needed. Justify cosine: ViT embedding magnitude carries little semantic information.
3. **Queries.** DDR test (in-domain), then Messidor-2 and APTOS (cross-domain: a French or Indian photo searching a Chinese database).
4. **Variants to compare.** (a) Frozen embeddings from each backbone; (b) PCA-whitening; (c) a small projection head trained with supervised contrastive or triplet loss on DDR train, with a margin that grows with grade distance; (d) optional binary hashing (e.g., ITQ, 64–256 bits) to show the compactness vs accuracy trade-off.
5. **Retrieval-as-classification.** Predict a grade by weighted vote of the top-k neighbours; compare its QWK with the linear probe.

**Relevance and metrics.** Grades are ordinal, so a moderate case retrieved for a severe query is partly right.

| Metric | Relevance definition | Why |
| --- | --- | --- |
| Precision@k, mAP@10 | Same grade | Standard, strict |
| Precision@k (referable) | Same referable status (grade ≥ 2 or not) | Clinically meaningful |
| nDCG@10 | Graded: 2 if same grade, 1 if one grade apart, 0 otherwise | Rewards near misses |
| Mean grade error of top-k | \|query grade − neighbour grade\| | Easy to explain at the defense |

**Analyses worth showing**

- A query gallery: query + top-5 neighbours with their grades, including failures.
- A domain check: for external queries, do neighbours match on pathology, or only on camera colour and field of view? Compare retrieval with and without colour normalization.
- Per-grade mAP: retrieval for severe NPDR will be hardest because only \~160 training examples exist in the database.

**Demo for the defense.** A Gradio app: upload a fundus photo → predicted grade with class probabilities, referable flag, an attention or Grad-CAM map, and the top-5 most similar DDR cases with their grades.

## Evaluation protocol

Quadratic weighted kappa (QWK) is the primary metric, every number gets a bootstrap 95% confidence interval, and all tuning — including decision thresholds — happens on DDR val only.

**Metrics**

- 5-class grading: QWK (primary), accuracy, macro-F1, balanced accuracy, per-class recall, confusion matrix.
- Referable DR (grade ≥ 2): AUROC, plus sensitivity and specificity at a threshold fixed on DDR val.
- Calibration: expected calibration error (ECE), Brier score and a reliability plot. Fit temperature scaling on DDR val only; expect it not to fix external miscalibration, and report that.
- Retrieval: the metrics in section 7.

**Rigour**

- Bootstrap the test set 1,000 times for confidence intervals; compare two models with paired bootstrap differences on the same resamples. On Messidor-2, resample patients, not images: each patient contributes two eyes, so use the official eye-pairing file.
- Fine-tuned models: 3 seeds, report mean ± standard deviation. Log seed, hyperparameters, commit hash and backbone checkpoint for every run.
- External sets: zero-shot, no retraining, no threshold change. If you also show a recalibrated variant, label it clearly as such.

**Experiments that make the report**

1. Classical baseline vs autoencoder vs own SSL vs foundation models, all as linear probes on frozen features.
2. Label efficiency: linear probe with 1%, 10% and 100% of DDR train labels — the standard way to evaluate self-supervised features.
3. Linear probe vs full fine-tuning for the best 1–2 backbones.
4. Ordinal-aware loss (regression with learned thresholds, or CORAL) vs plain cross-entropy.
5. Ensembles: single best model vs bagging, boosting and stacking.
6. Optional ablations: preprocessing (with vs without Ben Graham contrast enhancement), input resolution.

**Error analysis**

- Which grades are confused (expect mild ↔ no DR, severe ↔ moderate/proliferative); show 10–20 misclassified images per pattern with image-quality notes.
- Do attention or Grad-CAM maps overlap DDR's 757 lesion masks? A simple "pointing game" score turns this into a number.
- Where does the external drop come from: grade distribution, camera colour, or label-protocol differences?

**Leakage checklist**

- [ ] Split manifests fixed and committed before any training
- [ ] Normalization statistics, PCA and scalers fitted on train only
- [ ] Stacking meta-learner trained on out-of-fold predictions only
- [ ] CBIR database excludes test images
- [ ] Duplicate audit done within and across datasets
- [ ] No backbone pre-trained on DDR, Messidor-2 or APTOS (section 5)

**Results table to fill**

| Method | DDR QWK | Messidor-2 QWK | APTOS QWK | Referable AUROC (DDR / M2 / APTOS) | CBIR mAP@10 (DDR) |
| --- | --- | --- | --- | --- | --- |
| Classical features + SVM |  |  |  |  |  |
| Autoencoder + LR |  |  |  |  |  |
| Own SSL (ResNet-50) + LR |  |  |  |  |  |
| DINOv2 + LR |  |  |  |  |  |
| RETFound-MAE + LR |  |  |  |  |  |
| RETFound-DINOv2 + LR |  |  |  |  |  |
| RETFound-DINOv2 fine-tuned |  |  |  |  |  |
| Stacking ensemble |  |  |  |  |  |

## Step-by-step plan

The plan assumes about 12 weeks to the defense; compress or stretch the phases to your real deadline, but keep the order — data and baseline first, externals last.

1. **Week 0–1 — Approval and setup.** Send the one-page proposal to the instructor. Assign roles. Create the Git repo with the structure in section 10. Request Messidor-2 images and RETFound Hugging Face access now — both can take days.
2. **Week 1–2 — Data pipeline.** Download DDR, Messidor-2 + Krause grades, APTOS. Drop ungradable images, run the duplicate audit, crop black borders and resize (e.g., 512 px cache). Commit split manifests. EDA: class counts per dataset, sample grids per grade, image-size and quality stats.
3. **Week 2–3 — Classical baseline.** Green-channel LBP, GLCM texture, HSV colour histograms, HOG → SVM and logistic regression with class weights. Evaluate on DDR val/test with the full metric set. This fixes the bar every later model must beat.
4. **Week 3–5 — Family 1, representations.** Extract frozen embeddings for every backbone on all three datasets and save them. Run linear probes, the label-efficiency curves, the autoencoder, and your own SSL run. Plot PCA/UMAP coloured by grade and by dataset.
5. **Week 5–7 — Fine-tuning.** Fine-tune the best 1–2 backbones with class-balanced sampling and an ordinal loss vs cross-entropy, 3 seeds each.
6. **Week 7–8 — Family 2, ensembles.** Random forest / bagging on embeddings with OOB error vs val error; XGBoost or LightGBM; stacking of 4–5 base models using 5-fold out-of-fold predictions on DDR train and a logistic-regression meta-learner.
7. **Week 8–9 — Family 3, CBIR.** Build the FAISS index, compute retrieval metrics per backbone, train the metric-learning head, build query galleries.
8. **Week 9–10 — Final evaluation.** Run the frozen best models once on Messidor-2 and APTOS. Bootstrap CIs, calibration, error analysis, attention vs lesion masks.
9. **Week 10–11 — Demo and report.** Gradio demo; 15–20 page report: context, state of the art, methodology, results, analysis, limitations, bibliography.
10. **Week 12 — Defense.** 15-minute talk with live demo; rehearse twice and prepare answers on leakage, the external drop, and why RETFound.

**Roles (6 people; merge the last two if you are 5)**

| Role | Owns | Main deliverables |
| --- | --- | --- |
| Data lead | Download, cleaning, dedup, splits, preprocessing, EDA | `data/` manifests, EDA notebook, dataset section of report |
| Representation lead | Family 1: embeddings, AE, own SSL, linear probes, fine-tuning | Embedding files, probe and fine-tune results |
| Ensemble lead | Family 2 + classical baseline | Bagging/OOB, boosting, stacking results |
| CBIR lead | Family 3 | FAISS index, retrieval metrics, galleries, metric-learning head |
| Evaluation lead | Metrics library, bootstrap, external tests, error analysis | `eval/` module, results tables, figures |
| Interface + report lead | Demo app, report integration, slides | Gradio app, report, defense deck |

Everyone must be able to explain the whole pipeline at the defense, not just their part.

## Progress log (9 December 2026)

Notebooks 01 to 07 have run on Kaggle. Fine-tuned DINOv2 is the best model so far, and every model scores far lower on Messidor-2 than on DDR.

**Notebooks**

| Notebook | What it does | Status |
| --- | --- | --- |
| 01 data pipeline | Loads DDR, Messidor-2 and APTOS; one shared crop and resize to 512 px; duplicate audit; frozen manifest `manifests/all.csv`; backbone loading check | Run |
| 02 classical baseline | Hand-crafted descriptors with LogReg and SVM-RBF; saves `features/classical.npz` | Run |
| 03 embeddings and linear probes | Frozen RETFound-DINOv2, DINOv2, RETFound-MAE and DINOv3 embeddings; linear probe, pooling ablation, label efficiency, domain probe | Run; re-run with DINOv3 added (its extraction took 523 s) |
| 04 fine-tuning | Full fine-tuning of one backbone (DINOv2, RETFound-DINOv2 or DINOv3) with 3 seeds and a 12 h time gate; switches for loss (ce, coral, mse), image size, EMA and stronger augmentation | Run, including the 336 px, MSE and EMA ablations and a DINOv3 336 px run (1 seed, 2.60 h) |
| 05 ensembles (Family 2) | Bagging (random forest, OOB score), boosting (XGBoost), stacking on out-of-fold predictions, plus backbone ensemble and expected-grade decoding of the fine-tuned models | Run; patched afterwards (Part C, convergence check), patched version re-run, scores unchanged; run once more with DINOv3 added (0 convergence warnings) |
| 06 CBIR (Family 3), 07 final comparison and demo | Retrieval module, Grad-CAM, Gradio demo, report figures | 06 run; 07 run (14 minutes on 2 GPUs); notebook 08 launches the demo |

**Decisions fixed so far**

- Split: the official DDR train, val and test split, frozen in the manifest (train 6,260, val 2,503, test 3,759 after removing 1,151 ungradable images). Messidor-2 (1,744 gradable images, 874 exams) and APTOS (3,662 images) are external test sets, never used for training or selection.
- Preprocessing: one function for every dataset. It crops to the retina disc using the background colour read from the image border, blacks out everything outside the disc and pads to a square. After the fix, 1 of 17,928 cached images has non-black corners.
- Duplicate audit: near-duplicates are found on a high-pass green-channel fingerprint with the top-10 shared components removed. It found 179 duplicate pairs inside DDR (4 with different grades), 148 inside APTOS (43 with different grades) and 4 inside Messidor-2. 11 DDR test images and 15 DDR val images duplicate a DDR train image; DDR test is therefore also reported without them.
- Model selection uses DDR val only: best epoch, temperature scaling and the referable-DR threshold. External sets are used for reporting only.

**Fine-tuning results (3 seeds, probabilities averaged; 95% intervals are in `results/` and not shown here)**

| Backbone | DDR test QWK | DDR test AUC referable | Messidor-2 QWK | APTOS QWK | Run time |
| --- | --- | --- | --- | --- | --- |
| DINOv2 | 0.861 | 0.965 | 0.698 | 0.860 | 3.45 h |
| RETFound-DINOv2 | 0.841 | 0.959 | 0.616 | 0.789 | 2.98 h |

DINOv2 has the higher point estimate on every set, which contradicts the earlier expectation that the retinal backbone would win; the paired bootstrap in notebook 05 will say whether the DDR test gap is significant. Per-seed scores vary most on Messidor-2 (QWK standard deviation 0.025 for DINOv2 and 0.071 for RETFound-DINOv2). Best epochs differ a lot between seeds (DINOv2: 12, 10, 8; RETFound-DINOv2: 17, 3, 19), while the DDR val QWK is almost the same (0.909 to 0.918), so the stopping epoch is noisy and 20 epochs are enough. Temperature scaling lowers the DDR test ECE (DINOv2 0.050 to 0.030, RETFound-DINOv2 0.102 to 0.043) but not on Messidor-2 for DINOv2 (0.054 to 0.057).

The RETFound weights in use are `RETFound_dinov2_meh`; the MAE variant used for the probes is `RETFound_mae_meh`.

**Problems found and fixed**

- Review of notebook 05 for score-lowering mistakes: no bug found. Frozen-feature models stay below fine-tuning by design, and the same gap between DDR val and DDR test appears for every model, including the classical ones, so it is not a notebook 05 effect. Two changes were made: the logistic regressions now use max\_iter 3000 (as in notebook 03; it was 1000, and convergence warnings were hidden) and print a convergence-warning count per base model, and a new Part C fits a small blend on DDR val, scored by 5-fold cross-validation inside val. The patched notebook was re-run: 0 convergence warnings in all base models, so max\_iter was not the cause and the earlier scores are unchanged. The val blends reach 0.951 to 0.963 cross-validated on DDR val but only 0.892 to 0.906 on DDR test and 0.700 to 0.721 on Messidor-2, against 0.902 and 0.765 for the plain 3-seed 336 px classifier, so they are not used.
- DDR val scores above DDR test for all models because val is closer to train than test is (measured in notebook 07, see below), so DDR test is the headline number.

* The first duplicate method flagged thousands of false pairs from shared dust and lighting patterns; fixed by removing the top-10 shared components and adding a suspect-cluster rule.
* Images with grey or white backgrounds were cropped wrongly; fixed with the background-aware crop.
* Notebook 03 could not follow symlinked Kaggle input folders; the file search now follows them.

**Ablations on DINOv2 (one change at a time against the default 224 px run)**

| Run | Seeds | DDR test QWK | Messidor-2 QWK | APTOS QWK | DDR test AUC referable | Hours per seed |
| --- | --- | --- | --- | --- | --- | --- |
| Default, 224 px | 3 | 0.859 | 0.698 | 0.856 | 0.963 | 1.1 |
| MSE loss | 1 | 0.872 | 0.730 | 0.853 | 0.961 | 1.3 |
| EMA + strong augmentation | 1 | 0.855 | 0.717 | 0.861 | 0.962 | 1.4 |
| 336 px | 3 | 0.898 | 0.757 | 0.864 | 0.978 | 2.7 |

336 px raises DDR test QWK by 0.038 and Messidor-2 QWK by 0.059, against seed standard deviations of 0.010 and 0.025 for the default run (0.006 and 0.002 at 336 px). The 3-seed ensemble at 336 px reaches 0.902, 0.765 and 0.867 on DDR test, Messidor-2 and APTOS. APTOS QWK is unchanged within noise and its referable AUC is lower (0.964 to 0.952). MSE and EMA with strong augmentation, one seed each, stay inside the default run's seed noise. MSE also gives poorly calibrated probabilities: temperature scaling raised the DDR test ECE from 0.076 to 0.087.

**Family 2: ensembles on frozen features, and fine-tuned ensembles (notebook 05, QWK)**

| Method | DDR test | Messidor-2 | APTOS |
| --- | --- | --- | --- |
| Logistic regression on the 414 classical descriptors (baseline) | 0.572 | 0.308 | 0.492 |
| Linear probe, frozen DINOv2 (best single frozen model) | 0.741 | 0.597 | 0.803 |
| Bagging: random forest on PCA-128 of RETFound-DINOv2 | 0.549 | 0.454 | 0.782 |
| Boosting: XGBoost on PCA-128 of RETFound-DINOv2 | 0.656 | 0.540 | 0.803 |
| Stacking, 3 linear probes | 0.788 | 0.592 | 0.752 |
| Stacking, 5 base models (no classical) | 0.775 | 0.579 | 0.774 |
| Stacking, 6 base models (with classical) | 0.776 | 0.586 | 0.769 |
| Fine-tuned RETFound-DINOv2, 224 px | 0.841 | 0.616 | 0.789 |
| Fine-tuned DINOv2, 224 px | 0.861 | 0.698 | 0.860 |
| Fine-tuned DINOv2 + RETFound-DINOv2, averaged | 0.863 | 0.703 | 0.854 |
| Fine-tuned DINOv2, 336 px | 0.902 | 0.765 | 0.867 |

On frozen features, stacking beats the best single linear probe on DDR test (+0.034 to +0.047, intervals exclude 0), but it does not help on Messidor-2 or APTOS, and every frozen-feature model stays far below fine-tuning. The random forest is the weakest ensemble. For its best version the out-of-bag QWK (0.691) is close to DDR val (0.742), while DDR test is much lower (0.549); fine-tuned models show the same val-to-test drop (0.92 to 0.86), so it is not specific to the forest.

On the fine-tuned models, DINOv2 beats RETFound-DINOv2 on DDR test by 0.020 QWK (interval \[0.008, 0.032\]). Averaging the two backbones gains nothing (+0.002, interval \[-0.007, 0.011\]), and averaging all three runs (0.881) is worse than the 336 px run alone, which is the best model on DDR test by 0.041 QWK over the default DINOv2 (interval \[0.031, 0.051\]).

Expected-grade decoding with cut-points tuned on DDR val raises DDR test QWK (DINOv2 336 px: 0.902 to 0.917) but lowers it on Messidor-2 (0.765 to 0.740) and APTOS (0.867 to 0.852), so the cut-points do not transfer; it is not used for the headline results. Adding the classical descriptors to the stack changes nothing (0.775 to 0.776 on DDR test). Across the project the DDR test QWK climbs from 0.572 (classical descriptors) to 0.741 (frozen DINOv2 probe), 0.861 (fine-tuned DINOv2, 224 px) and 0.902 (336 px).

**Family 3: CBIR module (notebook 06, run on Kaggle in 11 minutes on 2 GPUs)**

- Database and queries: the database is DDR train (6,260 images). Queries are DDR val (every choice is made on it), DDR test without the 11 images that duplicate a train image, Messidor-2 and APTOS. The train + val index is saved for the demo and evaluated once to measure the effect of database size. This differs from the plan above, which put train + val in the database.
- Representations compared: classical descriptors, frozen RETFound-DINOv2, DINOv2 and RETFound-MAE embeddings, and the features of the best fine-tuned DINOv2 336 px seed (chosen on DDR val). The fine-tuned features were trained on the database images, so database vectors are tighter than query vectors.
- Processing compared on each representation: raw cosine, centred on the database mean, PCA-whitening to 128 dimensions, per-dataset centring, and a metric head (MLP to 128 dimensions, batch-hard triplet loss with a margin of 0.15 per grade step, 3 seeds). Per-dataset centring uses the mean of each unlabelled query set, so it is transductive; it replaces the colour-normalisation check of the plan, which would need every embedding extracted again.
- Metrics: P@k and mAP@10 for the same grade, P@10 for the same referable status, nDCG@10 with gains 2, 1 and 0 for same grade, one grade apart and further, and the mean grade error of the top 10. Intervals use the shared 1,000 bootstrap resamples (Messidor-2 by patient), so configurations are compared in pairs. A random ranking is the reference.
- Also computed: a weighted k-NN vote as a classifier (QWK and referable AUC, next to the linear probe), per-grade mAP, ITQ hashing at 32 to 256 bits, a database-size curve and query galleries including failures.

The retrieval metric code matches a brute-force implementation on 30 test queries. Related work: [Denner et al. 2024](https://arxiv.org/abs/2403.06567) use off-the-shelf foundation-model embeddings for radiology retrieval without training, the baseline idea behind the frozen rows here. [Fang et al. 2023](https://unnc.globalimpact.cn/en/publications/deep-metric-learning-with-mirror-attention-and-fine-triplet-loss-/) train a mirror-attention network with a triplet loss that uses relevance degrees for fundus retrieval; notebook 06 uses a plain MLP head with a margin that grows with the grade distance. To run it, attach the outputs of notebooks 01, 02, 03, 05 and the 336 px fine-tuning run, with a GPU for the one-time feature extraction.

**CBIR results (database DDR train; mAP@10 and nDCG@10; intervals are in `results/cbir_main.csv`)**

| Configuration | mAP@10 DDR test | mAP@10 Messidor-2 | mAP@10 APTOS | nDCG@10 DDR test | nDCG@10 Messidor-2 | nDCG@10 APTOS |
| --- | --- | --- | --- | --- | --- | --- |
| Random ranking | 0.230 | 0.231 | 0.218 | 0.434 | 0.470 | 0.435 |
| Classical descriptors, raw cosine | 0.463 | 0.301 | 0.315 | 0.594 | 0.553 | 0.540 |
| Frozen RETFound-MAE, raw | 0.438 | 0.302 | 0.297 | 0.576 | 0.528 | 0.500 |
| Frozen DINOv2, raw | 0.508 | 0.381 | 0.412 | 0.635 | 0.611 | 0.627 |
| Frozen RETFound-DINOv2, raw | 0.525 | 0.360 | 0.389 | 0.653 | 0.600 | 0.609 |
| Frozen DINOv2 + metric head | 0.624 | 0.492 | 0.576 | 0.724 | 0.695 | 0.736 |
| Frozen RETFound-DINOv2 + metric head | 0.637 | 0.488 | 0.580 | 0.737 | 0.682 | 0.736 |
| Fine-tuned DINOv2 336 px, raw | 0.805 | 0.623 | 0.714 | 0.884 | 0.805 | 0.835 |
| Fine-tuned DINOv2 336 px + metric head (selected on DDR val) | 0.812 | 0.635 | 0.715 | 0.886 | 0.811 | 0.835 |

The fine-tuned features retrieve far better than any frozen representation (DDR test mAP@10 0.805 against 0.525 for the best raw frozen one). The metric head adds 0.05 to 0.13 nDCG@10 to every frozen backbone representation (all intervals exclude 0) but nothing on the fine-tuned features (+0.001 on DDR test, interval \[-0.001, 0.004\]), which is why the selected configuration, chosen on DDR val, is only marginally ahead of the raw fine-tuned vectors. Centring, PCA-whitening and per-dataset centring change nDCG@10 by between -0.07 and +0.04, with no consistent direction: per-dataset centring helps APTOS (+0.027 for RETFound-DINOv2) but hurts Messidor-2 (-0.031 for DINOv2), so the domain shift is not a simple global offset.

As a classifier, a weighted k-NN vote on the fine-tuned features gives QWK 0.887 on DDR test, 0.760 on Messidor-2 and 0.859 on APTOS (0.891, 0.772 and 0.865 with the head), against 0.902, 0.765 and 0.867 for the 3-seed classifier; the k-NN uses one seed's features. For the frozen RETFound-DINOv2 features the head lifts the k-NN QWK from 0.604 to 0.714 on DDR test, against 0.736 for the linear probe. Per-grade mAP@10 of the selected configuration on DDR test is 0.958 for grade 0, 0.211 for grade 1, 0.702 for grade 2, 0.479 for grade 3 and 0.850 for grade 4; on Messidor-2 and APTOS grade 4 falls to 0.285 and 0.293 and grade 1 to 0.204 and 0.015.

The database can shrink to 314 images (5%) with nDCG@10 on DDR test falling only from 0.886 to 0.877; adding the val images changes nothing (0.888). The fine-tuned features were learned from all train labels, so this curve is not a label-efficiency result. Binary ITQ codes of 128 bits (16 bytes, 32 times smaller than the 128 float32 values) lose 0.007 to 0.009 nDCG@10 (DDR test 0.877, Messidor-2 0.802, APTOS 0.828); 32 bits lose 0.016 to 0.023. The saved demo index uses the selected configuration with a k-NN vote of k = 20, tau = 0.02.

**Final model and analysis (notebook 07)**

Fine-tuned DINOv2 at 336 px, mean of 3 seeds, temperature and referable threshold (0.342) fitted on DDR val.

| Set | n | QWK \[95% CI\] | AUROC referable | Sensitivity | Specificity | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| DDR val | 2503 | 0.930 \[0.918, 0.940\] | 0.996 | 0.978 | 0.967 | 0.020 |
| DDR test | 3759 | 0.902 \[0.890, 0.913\] | 0.980 | 0.875 | 0.971 | 0.028 |
| Messidor-2 | 1744 | 0.766 \[0.730, 0.802\] | 0.956 | 0.869 | 0.897 | 0.044 |
| APTOS | 3662 | 0.867 \[0.857, 0.876\] | 0.955 | 0.999 | 0.810 | 0.120 |

- DDR val versus test: on frozen features a linear classifier separates train from val with AUC 0.68 (DINOv2) and 0.71 (RETFound-DINOv2), and train from test with 0.76 for both. 1-nearest-neighbour QWK to train is 0.70 and 0.68 for val against 0.54 and 0.57 for test. Near-duplicates (cosine above 0.95) are rare for val (0.5%) and test (0.3%) but reach 2.2% inside train, which makes out-of-fold and out-of-bag scores optimistic.
- External drop: Messidor-2 loses 0.136 QWK against DDR test, of which only 0.020 is the different grade mix; APTOS loses 0.035.
- Grade 1 is the weak class: recall 0.44 on DDR test and Messidor-2, 0.03 on APTOS. Grade 4 recall is 0.90 on DDR test but 0.29 on Messidor-2 and 0.32 on APTOS.
- Temperature scaling did not lower ECE on DDR (test 0.018 to 0.028, val 0.014 to 0.020) and helped slightly on Messidor-2 (0.046 to 0.044) and APTOS (0.131 to 0.120).
- Grad-CAM pointing game on 328 DDR val and test images with lesion masks: the map maximum falls on a lesion in 11.6% of images (random point 1.0%), and within 16 px of one in 38.1% (random 13.6%, image centre 14.0%). The share of map mass on lesions is 1.17 times uniform. By true grade (16 px tolerance): grade 1 3.6% against 1.9% random, grade 2 40.7% against 12.1%, grades 3-4 66.0% against 34.6%.
- Deletion curve on 200 DDR test images: removing the 20% most highlighted patches lowers the predicted-grade probability from 0.89 to 0.50, against 0.81 when removing random patches (area 0.252 against 0.392). The maps follow what the model uses but are coarse and hardly point at early lesions.
- Robustness (400 DDR test images, one seed): QWK 0.889 clean, 0.894 darker, 0.890 brighter, 0.879 blur sigma 2, 0.768 blur sigma 4, 0.773 noise sd 10, 0.721 JPEG quality 20.
- Cost: 303.6 M parameters, 607 MB fp16 checkpoint, 59 ms per image on GPU at batch 1 with flip averaging, 52 ms in a batch of 16, Grad-CAM 35 ms.
- Demo: the retrieval index of notebook 06 matches the checkpoint (minimum cosine 1.0000); five test images placed on a larger black camera frame and sent through the full upload path (crop, resize, JPEG round trip) differ from their cached versions by at most 0.055 in class probability (real camera photos were not tested).

**Remaining experiments (one seed each; 336 px is now the default)**

DINOv3 (ViT-L/16, timm `vit_large_patch16_dinov3.lvd1689m`) is added as a frozen backbone in notebooks 03, 05 and 06 and as a fine-tuning option in notebook 04 (same recipe; at 336 px it gives 441 tokens, fewer than DINOv2's 576, and one seed took 2.60 h (7 min per epoch, early stop at epoch 20)). Notebooks 06, 07 and the demo read the backbone from each checkpoint, so `FT_RUN=DINOv3_ce_img336` switches the final model if it wins on DDR val and test. Result: DINOv3 does not beat DINOv2. Frozen linear probe, DDR test QWK 0.743 vs 0.741 (Messidor-2 0.569 vs 0.597, APTOS 0.810 vs 0.803). Fine-tuned at 336 px with one seed: DDR val 0.940, DDR test 0.896, Messidor-2 0.700, APTOS 0.859, against 0.902, 0.765 and 0.867 for the 3-seed DINOv2 model; on DDR test the difference to DINOv2 336 is −0.006 \[−0.015, 0.003\]. The equal-weight DINOv2 336 + DINOv3 336 ensemble scores 0.906 on DDR test (+0.004 \[−0.003, 0.011\] vs DINOv2 336), 0.747 on Messidor-2 and 0.867 on APTOS, so it adds nothing significant and the final model stays DINOv2 336 px with 3 seeds. If the weight download is refused, accept the licence on the model's Hugging Face page and add a Kaggle secret `HF_TOKEN`.

1. 336 px with the MSE loss (about 2.7 h).
2. RETFound-DINOv2 at 336 px, to check whether the backbone ranking holds at higher resolution.
3. 448 px with fewer epochs (estimated 4 to 5 h per seed, not measured).
4. Learning-rate check for RETFound-DINOv2, since both backbones use the same learning rate.

Any setting that wins gets a 3-seed run.

## Risks, repository and sources

**Risks and fallbacks**

| Risk | Fallback |
| --- | --- |
| Messidor-2 image access is slow or refused | Keep APTOS as the external test; add IDRiD (open access, India) as a second external set |
| RETFound Hugging Face access delayed | Start with DINOv2/DINOv3 (open weights) so the pipeline runs; swap in RETFound later |
| GPU time runs out | Rely on frozen embeddings + linear probes; fine-tune only the last ViT blocks or use LoRA |
| Severe NPDR too rare to learn | Class-balanced sampling, ordinal loss, and lead with referable-DR and macro-F1 results |
| External results look poor | That is the expected finding (section 4) — analyse it rather than hide it |

**Repository structure**

```
dr-project/
├── README.md            # setup, data download steps, how to reproduce each table
├── requirements.txt
├── configs/             # one YAML per experiment (backbone, seed, lr, loss)
├── data/
│   ├── manifests/       # ddr_train.csv, ddr_val.csv, ddr_test.csv, messidor2.csv, aptos.csv
│   └── README.md        # licences, citations, where to download (no images in Git)
├── src/
│   ├── preprocess/      # cropping, resizing, dedup audit
│   ├── features/        # classical descriptors, embedding extraction
│   ├── models/          # autoencoder, SSL, linear probe, fine-tuning
│   ├── ensembles/       # bagging/OOB, boosting, stacking (OOF)
│   ├── cbir/            # FAISS index, metric-learning head, retrieval metrics
│   └── eval/            # QWK, bootstrap, calibration, plots
├── notebooks/           # EDA and figures only
├── results/             # metrics JSON per run, figures
└── app/                 # Gradio demo
```

**Sources** (as of 8 December 2026)

- Zhou et al., [A foundation model for generalizable disease detection from retinal images](https://www.nature.com/articles/s41586-023-06555-x), Nature 2023
- [RETFound official repository](https://github.com/rmaphoh/RETFound) (checkpoints, fine-tuning and linear-probe code)
- Zhou et al., [Generalist versus specialist vision foundation models for ocular disease and oculomics](https://arxiv.org/abs/2509.03421), arXiv 2025
- Engelmann & Bernabeu, [RETFound-Green](https://pmc.ncbi.nlm.nih.gov/articles/PMC12297332/), Nature Communications 2025 (pre-training datasets listed in Methods)
- [Can a natural image-based foundation model outperform a retina-specific model?](https://pmc.ncbi.nlm.nih.gov/articles/PMC12548085/), Ophthalmology Science 2025
- Isztl et al., [When do domain-specific foundation models justify their cost?](https://arxiv.org/html/2511.22001), arXiv 2025
- [RetBench: benchmarking RETFound, VisionFM, RetiZero and DINORET](https://arxiv.org/html/2508.11721v1), arXiv 2025
- [ReVision retinal foundation model](https://arxiv.org/pdf/2512.14499) (notes FLAIR's pre-training on APTOS and IDRiD)
- [OIA-DDR dataset](https://github.com/nkicsl/DDR-dataset); Li et al., Information Sciences 501 (2019)
- [SSiT](https://arxiv.org/pdf/2210.10969) (DDR, Messidor-2 and APTOS split sizes)
- [Domain adaptive DR grading](https://arxiv.org/pdf/2412.01203) (grade distributions of DDR, Messidor-2, APTOS)
- Krause et al., [Grader variability and the importance of reference standards](https://arxiv.org/abs/1710.01711v2); [Messidor-2 adjudicated grades](https://www.kaggle.com/google-brain/messidor2-dr-grades)
- [MAPLES-DR](https://arxiv.org/html/2402.04258v1) (duplicates in Messidor-2)
- [Modular DR framework, APTOS → Messidor-2](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13761502/) (APTOS duplicate audit)
- [ORDER-DR](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13477890/), Frontiers in Endocrinology 2026
- [EviProto-DR](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1941228/full), Frontiers in AI 2026
- [MAFNet](https://www.nature.com/articles/s41598-025-17158-z), Scientific Reports 2025
- [Lesion prototypes for domain-generalized DR grading](https://arxiv.org/html/2611.33671), arXiv 2026

* Boumeshed et al., [Cross-dataset external validation from APTOS to Messidor-2](https://pmc.ncbi.nlm.nih.gov/articles/PMC13761502/), Diagnostics 2026 (seed variability, CLAHE ablation, duplicate audit)
* Poyrazer et al., [How well do frozen foundation models transfer?](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1815982/full), Frontiers in Medicine 2026 (frozen RETFound vs EfficientNet vs MedSigLIP; FLAIR contamination audit)

# Project summary: journey, results and problems fixed

The final model is a fine-tuned DINOv2 ViT-L at 336 px, 3 seeds, probabilities averaged after temperature scaling: QWK 0.902 on DDR test, 0.766 on Messidor-2 and 0.867 on APTOS, against 0.572, 0.308 and 0.492 for the classical baseline. DINOv3 was tried last and added nothing, so the final model stays on DINOv2.

## Journey

The course project is a complete pattern-recognition pipeline for 5-grade diabetic retinopathy (DR) grading: DDR is the only training and tuning set, Messidor-2 and APTOS are zero-shot tests, and the three families are representations (1), ensembles (2) and retrieval (3).

| Stage | What was done | Outcome |
| --- | --- | --- |
| Plan | Requirements read from the brief; literature and backbone check; contamination table (RETFound-Green and FLAIR excluded because they saw DDR or APTOS) | Main backbone RETFound-DINOv2, specialist comparison RETFound-MAE, generalist control DINOv2 |
| 01 data pipeline | One crop and resize to 512 px for all three datasets; duplicate audit; frozen manifest `manifests/all.csv` | DDR train 6,260 / val 2,503 / test 3,759 (1,151 ungradable removed); Messidor-2 1,744 images; APTOS 3,662 images; 17,928 cached images |
| 02 classical baseline | 414 hand-crafted descriptors (colour, LBP, GLCM, HOG) with logistic regression and SVM-RBF | DDR test QWK 0.572 (LogReg), 0.495 (SVM) |
| 03 embeddings and linear probes | Frozen RETFound-DINOv2, DINOv2, RETFound-MAE (later DINOv3) embeddings; probes, pooling ablation, label efficiency, domain probe | Frozen DINOv2 is the best single frozen probe: DDR test 0.741 |
| 04 fine-tuning | Full fine-tuning, 3 seeds, fp16 on 2 T4 GPUs; ablations on loss, EMA and augmentation, image size | 336 px DINOv2 is the best model: 0.902 on DDR test |
| 05 ensembles (Family 2) | Bagging with OOB score, boosting, stacking on out-of-fold predictions, fine-tuned ensembles, expected-grade decoding, val-fitted blends | Stacking helps frozen features on DDR test only; nothing beats the single 336 px fine-tuned model on external sets |
| 06 retrieval (Family 3) | FAISS index, five processing variants, metric head, k-NN vote, hashing, database-size curve | Fine-tuned DINOv2 336 px features with a metric head selected on DDR val |
| 07 final analysis and 08 demo | Final model metrics with bootstrap intervals, error analysis, Grad-CAM against lesion masks, robustness, cost, Gradio demo | Reported in the next sections |
| DINOv3 test (16 December) | Added as frozen backbone and as a fine-tuning option in notebooks 03 to 07 and the demo | No gain over DINOv2; the final model is unchanged |

## Method details for the report

These settings are read from the notebook code, not from memory.

### Classical baseline (notebook 02)

- **Descriptors, 414 per image**, computed inside the fundus disc on a 256 px copy, with CLAHE (clip limit 2.0, 8 by 8 tiles) on the green channel:
  - colour, 38 values: HSV histograms (16 hue, 8 saturation and 8 value bins) and RGB mean and standard deviation;
  - texture, 40 values: LBP histograms at two scales (8 points radius 1, 16 points radius 2) and GLCM statistics (6 properties, 2 distances, averaged over 4 angles);
  - shape, 324 values: HOG on the green channel (128 px, 9 orientations, 32 px cells, 2 by 2 blocks);
  - lesion proxies, 12 values: mean, standard deviation and the share of pixels above 20 and above 40 of the morphological top-hat (bright spots), black-hat with a 7 px kernel (dark spots) and black-hat with a 15 px kernel (vessels).
- **Classifiers:** standardised features, then logistic regression or an RBF SVM (Platt-scaled probabilities, 3-fold calibration), both with balanced class weights. C is tuned on DDR val (grid 0.001 to 1 for logistic regression, 0.3 to 10 for the SVM).

### Fine-tuning recipe (notebook 04)

- **Model:** timm ViT-L (DINOv2 with patch 14, DINOv3 with patch 16, or RETFound-DINOv2 from its checkpoint); the output is the mean of the patch tokens after the final norm, followed by a linear layer with 5 outputs (a ViT-L is 303 M parameters).
- **Optimiser:** AdamW (betas 0.9 and 0.999), base learning rate 5e-3 times batch size over 256, which is 6.25e-4 for an effective batch of 32; layer-wise learning-rate decay 0.65; weight decay 0.05 (none on one-dimensional parameters such as biases and norms, nor on the class and register tokens and the layer-scale gains); drop path 0.2; 3 warm-up epochs then cosine decay to 1e-6; 20 epochs with early stopping after 6 epochs without a better DDR val QWK.
- **Imbalance:** square-root class-balanced sampling (rare grades are drawn 2 to 7 times more often, not 26 times).
- **Augmentation:** random crop of 80 to 100% of the image, horizontal and vertical flips, rotation up to 180 degrees, mild colour jitter (brightness and contrast 0.2, saturation 0.1, hue 0.02). The strong option adds stronger jitter, autocontrast, blur and per-channel gain.
- **Training setup:** fp16 on two T4 GPUs; the per-GPU batch is 16 at 224 px, 8 at 336 px and 4 at 448 px, with gradient accumulation keeping the effective batch at 32. Cross-entropy loss, with CORAL and MSE as options.
- **Protocol:** train on DDR train only; the best epoch, the temperature and the referable-DR threshold come from DDR val; horizontal-flip averaging of the logits at test time; 3 seeds, probabilities averaged.
- **Choices that differ from the RETFound recipe:** 20 epochs and 3 warm-up epochs instead of 50 and 10, to fit the 12 h budget, and a class-balanced sampler.

### Retrieval head (notebook 06)

An MLP (input, 512 hidden units with GELU and dropout 0.1, 128 outputs) trained on DDR train only with a batch-hard triplet loss in which the margin grows with the grade distance (0.15 per grade step); 30 epochs of 60 iterations, learning rate 1e-3, weight decay 1e-2, 3 seeds.

## Results

Final model: fine-tuned DINOv2 ViT-L, 336 px, mean of 3 seeds, temperature and referable threshold (0.342) fitted on DDR val only. DDR test is the headline set; the bootstrap uses 1,000 resamples, with Messidor-2 resampled by patient.

| Set | n | QWK \[95% CI\] | AUROC referable | Sensitivity | Specificity | ECE | Accuracy | Macro-F1 | Within 1 grade |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DDR val | 2,503 | 0.930 \[0.918, 0.940\] | 0.996 | 0.978 | 0.967 | 0.020 | 0.857 | 0.683 | 0.977 |
| DDR test | 3,759 | 0.902 \[0.890, 0.913\] | 0.980 | 0.875 | 0.971 | 0.028 | 0.853 | 0.698 | 0.948 |
| Messidor-2 | 1,744 | 0.766 \[0.730, 0.802\] | 0.956 | 0.869 | 0.897 | 0.044 | 0.734 | 0.617 | 0.942 |
| APTOS | 3,662 | 0.867 \[0.857, 0.876\] | 0.955 | 0.999 | 0.810 | 0.120 | 0.744 | 0.498 | 0.945 |

The ladder below shows where each step of the project moved the QWK. All rows are zero-shot on the external sets.

| Method | DDR test | Messidor-2 | APTOS |
| --- | --- | --- | --- |
| Classical descriptors, logistic regression | 0.572 | 0.308 | 0.492 |
| Classical descriptors, SVM-RBF | 0.495 | 0.282 | 0.561 |
| Frozen RETFound-MAE, linear probe | 0.686 | 0.333 | 0.596 |
| Frozen RETFound-DINOv2, linear probe | 0.737 | 0.546 | 0.551 |
| Frozen DINOv2, linear probe | 0.741 | 0.597 | 0.803 |
| Frozen DINOv3, linear probe | 0.743 | 0.569 | 0.810 |
| Bagging: random forest, PCA-128 RETFound-DINOv2 | 0.549 | 0.454 | 0.782 |
| Boosting: XGBoost, PCA-128 RETFound-DINOv2 | 0.656 | 0.540 | 0.803 |
| Stacking, 4 linear probes (out-of-fold) | 0.793 | 0.603 | 0.789 |
| Stacking, 7 base models | 0.782 | 0.601 | 0.790 |
| Fine-tuned RETFound-DINOv2, 224 px, 3 seeds | 0.841 | 0.616 | 0.789 |
| Fine-tuned DINOv2, 224 px, 3 seeds | 0.861 | 0.698 | 0.860 |
| Fine-tuned DINOv2 + RETFound-DINOv2, 224 px, averaged | 0.863 | 0.703 | 0.854 |
| Fine-tuned DINOv3, 336 px, 1 seed | 0.896 | 0.700 | 0.859 |
| Fine-tuned DINOv2 336 px + DINOv3 336 px, averaged | 0.906 | 0.747 | 0.867 |
| Retrieval k-NN vote on fine-tuned DINOv2 336 px features, metric head | 0.891 | 0.772 | 0.865 |
| **Fine-tuned DINOv2, 336 px, 3 seeds (final model)** | **0.902** | **0.766** | **0.867** |

The external drop is large for Messidor-2 (0.136 QWK below DDR test, of which only 0.020 is the different grade mix) and small for APTOS (0.035). Grade 1 is the weak class: recall 0.44 on DDR test and Messidor-2, 0.03 on APTOS. Grade 4 recall is 0.90 on DDR test but 0.29 on Messidor-2 and 0.32 on APTOS.

## What each family showed

### Family 1: representations and fine-tuning

- **Frozen probes.** Linear probes reach DDR val QWK 0.840 (DINOv2, C 0.01), 0.839 (DINOv3, C 0.01), 0.835 (RETFound-DINOv2, C 0.03) and 0.812 (RETFound-MAE, C 0.003). Concatenating the class token and the mean of patch tokens was best for every backbone (DINOv2 0.840, against 0.835 for the class token alone and 0.825 for the mean).
- **Retinal pre-training did not win.** On DDR test, RETFound-DINOv2 minus DINOv2 is −0.004 \[−0.021, 0.013\], on Messidor-2 −0.051 \[−0.093, −0.010\] and on APTOS −0.252 \[−0.273, −0.231\]. DINO-style pre-training on the same retinal images beat MAE: RETFound-DINOv2 minus RETFound-MAE is +0.051 \[0.034, 0.069\] on DDR test and +0.213 on Messidor-2.
- **Shift is large.** A classifier predicts the dataset of an image from frozen embeddings with balanced accuracy 0.973 to 0.992 (classical descriptors 0.915).
- **Fine-tuning beats every frozen model.** With 3 seeds at 224 px, DINOv2 reaches 0.861 / 0.698 / 0.860 (DDR test / Messidor-2 / APTOS, 3.45 h) and RETFound-DINOv2 0.841 / 0.616 / 0.789 (2.98 h); DINOv2 is ahead on DDR test by 0.020 \[0.008, 0.032\]. Seed noise is largest on Messidor-2 (QWK standard deviation 0.025 for DINOv2, 0.071 for RETFound-DINOv2), and best epochs vary a lot (DINOv2: 12, 10, 8; RETFound-DINOv2: 17, 3, 19) while DDR val QWK is almost the same (0.909 to 0.918).

Label efficiency on DDR test (linear probe, QWK; 1% is 62 training images, 10% is 627, 100% is 6,260):

| Backbone | 1% | 10% | 100% |
| --- | --- | --- | --- |
| DINOv2 | 0.532 | 0.650 | 0.741 |
| DINOv3 | 0.521 | 0.657 | 0.743 |
| RETFound-DINOv2 | 0.550 | 0.675 | 0.737 |
| RETFound-MAE | 0.452 | 0.616 | 0.686 |

Ablations on DINOv2, one change at a time against the 224 px default:

| Run | Seeds | DDR test QWK | Messidor-2 QWK | APTOS QWK | DDR test AUROC | Hours per seed |
| --- | --- | --- | --- | --- | --- | --- |
| Default, 224 px | 3 | 0.859 | 0.698 | 0.856 | 0.963 | 1.1 |
| MSE loss | 1 | 0.872 | 0.730 | 0.853 | 0.961 | 1.3 |
| EMA + strong augmentation | 1 | 0.855 | 0.717 | 0.861 | 0.962 | 1.4 |
| 336 px | 3 | 0.898 | 0.757 | 0.864 | 0.978 | 2.7 |

336 px raises DDR test QWK by 0.038 and Messidor-2 by 0.059 against seed standard deviations of 0.010 and 0.025; MSE and EMA with strong augmentation stay inside seed noise, and MSE gives worse-calibrated probabilities. The 3-seed 336 px ensemble is the final model. The brief also names an autoencoder and an own self-supervised run as parts of Family 1; neither was built.

### Family 2: ensembles

- **Bagging (random forest, PCA-128).** For RETFound-DINOv2 the out-of-bag QWK is 0.691, DDR val 0.742 and DDR test 0.549; DINOv2, RETFound-MAE, DINOv3 and the classical descriptors reach 0.494, 0.457, 0.498 and 0.407 on DDR test. The forest is the weakest ensemble.
- **Boosting (XGBoost with early stopping on DDR val).** DDR test 0.656 (RETFound-DINOv2, 626 rounds), 0.642 (DINOv2), 0.608 (RETFound-MAE), 0.659 (DINOv3) and 0.482 (classical).
- **Stacking (5-fold out-of-fold, logistic-regression meta-learner).** Stacking beats the best single frozen probe on DDR test by +0.041 to +0.052 (all intervals exclude 0), but not on Messidor-2 or APTOS, and every frozen-feature model stays far below fine-tuning. Adding the classical descriptors changes nothing.
- **Fine-tuned ensembles.** Averaging DINOv2 and RETFound-DINOv2 at 224 px gains +0.002 \[−0.007, 0.011\]. Averaging every fine-tuned run (0.894) is no better than the 336 px run alone (−0.008 \[−0.017, 0.001\]).
- **Expected-grade decoding** with cut-points tuned on DDR val raises DDR val from 0.930 to 0.955 and DDR test from 0.902 to 0.917, but lowers Messidor-2 (0.765 to 0.740) and APTOS (0.867 to 0.852), so it is not used.
- **Blends fitted on DDR val** reach 0.967 cross-validated on val but only 0.898 on DDR test and 0.679 on Messidor-2, so they are not used.
- **Val versus test.** DDR val scores above DDR test for every model, including the classical ones (fine-tuned 0.92 to 0.86). A linear classifier separates train from val with AUC 0.68 to 0.71 and train from test with 0.76; 1-nearest-neighbour QWK to train is 0.70 and 0.68 on val against 0.54 and 0.57 on test. Near-duplicates (cosine above 0.95) are 0.5% on val, 0.3% on test and 2.2% inside train, which makes out-of-fold and out-of-bag scores optimistic.

### Family 3: retrieval

The database is DDR train (6,260 images); queries are DDR val, DDR test without its 11 train duplicates, Messidor-2 and APTOS. The train + val index (8,763 cases) is saved for the demo.

| Representation | mAP@10 DDR test | nDCG@10 DDR test | nDCG@10 Messidor-2 | nDCG@10 APTOS |
| --- | --- | --- | --- | --- |
| Random ranking | 0.230 | 0.434 | 0.470 | 0.435 |
| Classical descriptors, raw cosine | 0.463 | 0.594 | 0.553 | 0.540 |
| Frozen DINOv2, raw | 0.508 | 0.635 | 0.611 | 0.627 |
| Frozen DINOv2 + metric head | 0.624 | 0.724 | 0.695 | 0.736 |
| Frozen RETFound-DINOv2, raw | 0.525 | 0.653 | 0.600 | 0.609 |
| Frozen RETFound-DINOv2 + metric head | 0.637 | 0.737 | 0.682 | 0.736 |
| Fine-tuned DINOv2 336 px, raw | 0.805 | 0.884 | 0.805 | 0.835 |
| **Fine-tuned DINOv2 336 px + metric head (selected on DDR val)** | **0.812** | **0.886** | **0.811** | **0.835** |

- Fine-tuned features retrieve far better than any frozen representation. The metric head (MLP to 128 dimensions, batch-hard triplet loss, margin 0.15 per grade step) adds 0.05 to 0.13 nDCG@10 to every frozen backbone but nothing significant to the fine-tuned features (+0.001).
- As a classifier, a weighted k-NN vote gives QWK 0.891 / 0.772 / 0.865 (DDR test / Messidor-2 / APTOS) against 0.902 / 0.765 / 0.867 for the 3-seed classifier.
- A database of 314 images (5%) costs only 0.009 nDCG@10 on DDR test (0.886 to 0.877). 128-bit ITQ codes (16 bytes per image, 32 times smaller) lose 0.007 to 0.009; 32-bit codes lose 0.016 to 0.023.
- Per-grade mAP@10 on DDR test: 0.958, 0.211, 0.702, 0.479 and 0.850 for grades 0 to 4. On Messidor-2 and APTOS, grade 4 falls to 0.285 and 0.293.
- Per-dataset centring is not a fix for the shift: it helps APTOS (+0.027 for RETFound-DINOv2) and hurts Messidor-2 (−0.031 for DINOv2).

### Explainability, robustness and cost (notebook 07)

- **Grad-CAM against lesion masks** (328 DDR val and test images): the map maximum hits a lesion in 11.6% of images (random point 1.0%), and within 16 px in 38.1% (random 13.6%, image centre 14.0%); the map mass on lesions is 1.17 times uniform. By true grade (16 px tolerance): grade 1 3.6% against 1.9% random, grade 2 40.7% against 12.1%, grades 3 and 4 66.0% against 34.6%.
- **Deletion curve** (200 DDR test images): removing the 20% most highlighted patches lowers the predicted-grade probability from 0.89 to 0.50, against 0.81 for random patches (area 0.252 against 0.392). The maps follow what the model uses but are coarse and barely point at early lesions.
- **Robustness** (400 DDR test images, one seed): QWK 0.889 clean, 0.894 darker, 0.890 brighter, 0.879 blur sigma 2, 0.768 blur sigma 4, 0.773 noise sd 10, 0.721 JPEG quality 20.
- **Errors on DDR test:** 4.15% of images are under-graded by 2 or more grades, 1.01% over-graded by 2 or more, and 6.84% are referable cases predicted as non-referable. On Messidor-2, 4.42% are referable missed and 5.96% false referable.
- **Cost:** 303.6 M parameters, 607 MB fp16 checkpoint, 59 ms per image on GPU at batch 1 with flip averaging, 52 ms in a batch of 16, Grad-CAM 35 ms.
- **Calibration:** temperature scaling did not lower ECE on DDR (test 0.018 to 0.028) and helped only slightly on Messidor-2 (0.046 to 0.044) and APTOS (0.131 to 0.120).

## DINOv3 test (16 December)

The last experiment asked whether DINOv3 (ViT-L/16, timm `vit_large_patch16_dinov3.lvd1689m`, 303.08 M parameters, rotary position embeddings and 4 register tokens) beats DINOv2. It does not, so the final model is unchanged.

- **Integration.** DINOv3 was added as a frozen backbone in notebooks 03, 05 and 06 and as a fine-tuning option in notebook 04 (same recipe). Notebooks 06, 07 and the demo now read the architecture from each checkpoint. At 336 px DINOv3 gives 441 tokens, against 576 for DINOv2, because its patch size is 16.
- **Frozen.** The linear probe has DDR val QWK 0.839 and DDR test 0.743 / 0.569 / 0.810 (DDR test / Messidor-2 / APTOS), against 0.741 / 0.597 / 0.803 for DINOv2. Boosting gives 0.659 and bagging 0.498 on DDR test. Retrieval nDCG@10 on DDR test is 0.636 raw and 0.720 with the metric head, against 0.635 and 0.724 for DINOv2. Extraction took 523 s on a T4.
- **Fine-tuned at 336 px, 1 seed.** One seed took 2.60 h (7 min per epoch; the estimate was about 2 h), best epoch 14 with val QWK 0.9348, early stop at epoch 20, temperature 1.10.

| Model | DDR val | DDR test | Messidor-2 | APTOS | AUROC DDR test |
| --- | --- | --- | --- | --- | --- |
| DINOv3 336 px, 1 seed | 0.940 | 0.896 | 0.700 | 0.859 | 0.967 |
| DINOv2 336 px, 3 seeds (final) | 0.930 | 0.902 | 0.765 | 0.867 | 0.980 |
| DINOv2 336 px + DINOv3 336 px, averaged | 0.940 | 0.906 | 0.747 | 0.867 |  |

- **Verdict.** On DDR test, DINOv3 minus DINOv2 336 px is −0.006 \[−0.015, 0.003\] and the averaged pair is +0.004 \[−0.003, 0.011\], so neither is significant. The pair is lower on Messidor-2 (0.747 against 0.765). DINOv3 was run with one seed only, so the Messidor-2 gap compares one seed with three.
- **Rerun of notebooks 06 and 07 with DINOv3.** It kept the same selected retrieval configuration and changed only small numbers (the head is retrained on each run; k-NN vote tau 0.02 became 0.05). The original 06 and 07 outputs stay as the reference.

## Problems found and fixed

| Area | Problem | Evidence or cause | Fix or decision |
| --- | --- | --- | --- |
| Data | DDR contains ungradable images | 1,151 of 13,673 images are class 5 | Removed from grading; count kept for the report. Split is train 6,260 / val 2,503 / test 3,759 |
| Data | Messidor-2 has no official DR grades | The release has images only; Kaggle mirrors have unknown label origin | Used the Krause adjudicated grades from Google’s release, excluded the 4 ungradable images (1,744 images, 874 exams) and resampled by patient in the bootstrap |
| Data | First duplicate method flagged thousands of false pairs | Shared dust and lighting patterns | High-pass green-channel fingerprint with the top-10 shared components removed, plus a suspect-cluster rule. Found 179 pairs inside DDR (4 with different grades), 148 inside APTOS (43 with different grades) and 4 inside Messidor-2 |
| Leakage | DDR val and test images duplicate train images | 15 val and 11 test images have a near-duplicate in train | DDR test is also reported without them (3,748 images); every external image is outside train by construction |
| Leakage | Backbones that saw the test sets | RETFound-Green saw all of DDR; FLAIR saw DDR and APTOS | Both excluded from the study |
| Data | Images with grey or white backgrounds were cropped wrongly | The first crop did not account for the background colour | Background colour is read from the image border; only 1 of 17,928 cached images now has non-black corners |
| Environment | Notebook 03 could not follow symlinked Kaggle input folders | Kaggle input folders are symlinks | File search follows symlinks |
| Results | DDR val scores above DDR test for every model | Val is closer to train: domain AUC 0.68 to 0.71 against 0.76; near-duplicates 0.5% on val, 0.3% on test, 2.2% inside train | DDR test is the headline; out-of-fold and out-of-bag scores are marked optimistic |
| Results | Retinal backbone did not beat DINOv2 | Paired bootstrap on three sets | Reported as a finding: DINOv2 ahead by 0.020 \[0.008, 0.032\] on DDR test after fine-tuning |
| Results | Low accuracy at 224 px | Small lesions lost at low resolution | 336 px: +0.038 on DDR test, +0.059 on Messidor-2; 3-seed ensemble is the final model |
| Results | Stopping epoch is noisy between seeds | Best epochs 12, 10, 8 and 17, 3, 19 with almost equal val QWK | 20 epochs with patience 6; best epoch, temperature and threshold chosen on DDR val |
| Notebook 05 | Suspected score-lowering mistake | Frozen models score below fine-tuning by design; same val-to-test gap for all models | Reviewed, no bug. Logistic regression max\_iter 1000 to 3000, convergence-warning counter added (0 warnings after re-run), val blends tried and rejected (0.898 on DDR test, 0.679 on Messidor-2) |
| Calibration | Temperature scaling does not fix external miscalibration | ECE on APTOS 0.131 to 0.120, Messidor-2 0.046 to 0.044 | Reported as is; MSE loss rejected also for worse calibration |
| Results | Expected-grade decoding does not transfer | Cut-points tuned on DDR val raise DDR test to 0.917 but lower Messidor-2 to 0.740 and APTOS to 0.852 | Not used for headline numbers |
| Results | Weak classes | Grade 1 recall 0.44 on DDR test and Messidor-2, 0.03 on APTOS; grade 4 recall 0.29 on Messidor-2 | Documented as a limitation, not fixed |
| Explainability | Grad-CAM is coarse | Maps hit a lesion within 16 px in 38.1% of images against 13.6% random; grade 1 barely above random | Documented; deletion curve shows the maps still follow what the model uses |
| Notebook 07 tests | Not-a-number values in debug runs with partial coverage | Missing probabilities for some images | Coverage mask restricts the sets and rebuilds the bootstrap |
| Notebook 07 tests | Synthetic 64 px images broke the overlay code | Cache images assumed 512 px | Images are resized on read; the demo module upsamples to the real image size |
| Demo | Upload path differs slightly from the cache path | Crop, resize and JPEG round trip give up to 0.055 probability difference | Accepted; tested on a synthetic black-frame photo only, so real camera photos are untested |
| DINOv3 | Fine-tuning crashed in a test with a `fc_norm` argument | The DINOv3 model class does not accept it | Argument omitted for DINOv3 in notebooks 04 and 06 and in the demo |
| DINOv3 | Pipeline hard-coded DINOv2 in notebooks 06, 07 and the demo | Architecture was fixed in code | Architecture read from `done.json` (older runs: from the folder name); labels derived from the run name |
| DINOv3 | Download may be gated | Hugging Face asks for a token | Notes added: accept the licence and add a Kaggle secret `HF_TOKEN`; the download worked unauthenticated in the real run |
| Notebook 06 | A re-run lost the fine-tuned features | Neither the earlier 06 output nor the 04 DINOv2 336 px run was attached, so a frozen configuration was selected and the demo index was rebuilt without the head | The correct 06 output was used; 06 now stops with a clear message if the features are missing and re-saves them, and 07 warns when 06 picked a frozen configuration |
| Notebook 07 | New 07 run lacked the DINOv3 linear-probe row | Probably an older notebook 03 output was also attached | Attach only the newest notebook 03 output |
| Logs | libjpeg warnings about extra bytes in some JPEGs | Appeared during the lesion-mask step | Harmless; the run completed |

## This chat step by step

Working method: each notebook is run on Kaggle (2 T4 GPUs, internet on) and its log pasted back; Claude delivers `.ipynb` files for Kaggle and `.py` files for Git and keeps the plan doc up to date. Time gate for fine-tuning: at most 12 h (the notebook uses 11.5 h). Numbers in the doc are checked against logs, and replies are short.

1. **Notebook 05 review.** Asked to check notebook 05 for mistakes that lower scores, Claude found none (frozen-feature models sit below fine-tuning by design and the val-to-test gap is the same for every model). It raised the logistic-regression iteration limit to 3000, added a convergence counter and a blend fitted on DDR val; the Kaggle re-run showed 0 convergence warnings and unchanged scores, and the blends were rejected.
2. **Notebook 06 (retrieval) built and verified**, then **notebook 07** (final comparison, Grad-CAM, robustness, cost, demo) and **notebook 08**, which launches the Gradio demo from the 07, 04 and 01 outputs. The demo code lives in `demo/dr_demo.py` and is inlined into `07_final.py` by a build script.
3. **Input questions.** Which outputs notebook 05 needs, and what to attach for notebook 07.
4. **Notebook 07 real run** (14 minutes on 2 GPUs): final model QWK 0.902 on DDR test, 0.766 on Messidor-2 and 0.867 on APTOS; the demo index matched the checkpoint (minimum cosine 1.0000). The doc was updated with these results.
5. **Problems list.** The user asked which problems were found in the project and the datasets and how they were solved; the answer became the “Problems found and fixed” section of the doc.
6. **DINOv3 (16 December).** The user asked to try DINOv3. Claude checked the model in the sandbox (timm `vit_large_patch16_dinov3`, 303.08 M parameters, image size a multiple of 16, no `fc_norm` argument), patched notebooks 03 to 07 and the demo, tested on synthetic and debug data, and delivered the files with a run order.
7. **User runs.** Notebook 03 (DINOv3 extraction 523 s; frozen probe 0.743 on DDR test), notebook 04 (DINOv3 336 px, 1 seed, 2.60 h, DDR test 0.896) and notebook 05 (DINOv2 336 px + DINOv3 336 px ensemble 0.906, not significantly different from 0.902). Verdict: no gain; final model stays DINOv2 336 px with 3 seeds. The doc was updated.
8. **Notebook 06 re-run.** It kept the same selected configuration (fine-tuned DINOv2 336 px with the metric head) and showed frozen DINOv3 retrieval equal to DINOv2. A second 06 run lost the fine-tuned features and selected a frozen configuration, which carried into a new 07 run (Family 3 row 0.699 and a demo index without the head). Claude explained the cause, delivered patched 06 and 07 notebooks with a guard and a warning, and told the user to re-run 07 with the correct 06 output.
9. **Decision.** The user judged the DINOv3 re-runs to give no gain and asked to move on: no more DINOv3 runs, and this summary was requested.

## Where the project stands and what remains

All experiments are finished: notebooks 01 to 08 have run, the final model is fixed (fine-tuned DINOv2, 336 px, 3 seeds), and the Gradio demo works from the notebook 07 outputs. What is left is packaging and presenting.

- **Git repository.** The working folder is not a Git repository yet, so no commits exist and the course penalises an empty or last-minute history. It should hold the code, split CSVs, results CSVs and figures, with a README, `requirements.txt` and `.gitignore`. It must not hold images, embeddings, retrieval vectors or `best_fp16.pt` weights (Messidor-2 images and gated weights cannot be redistributed).
- **Report (15 to 20 pages)** and **defense (15 minutes with a live demo)**. Both need the numbers above, plus answers on leakage, the external drop and why RETFound did not win.
- **Family 1 gap.** The brief lists an autoencoder and an own self-supervised run next to the pre-trained encoders; neither was built. Either add a small version or state in the report that the pre-trained, probed and fine-tuned encoders cover Family 1.
- **Skipped experiments.** 336 px with the MSE loss, RETFound-DINOv2 at 336 px, 448 px and a learning-rate check for RETFound-DINOv2 were left out because they were unlikely to change the final model; more DINOv3 seeds were dropped for the same reason.
- **Known limits to state.** DINOv3 has one seed only. The demo was tested on a synthetic black-frame photo, not real camera photos. Grad-CAM is coarse and barely points at early lesions. Grade 1 recall is low and grade 4 recall drops on the external sets. DINOv3 weights fall under Meta’s DINOv3 licence, which requires acknowledgement in publications.
- **Next step.** Attach the small outputs of notebooks 01 to 07 (manifests, `results/`, `reports/`, `final_summary.md`, `demo/demo_config.json`, and per-seed `done.json`, `history.csv`, `metrics.csv` and `probs.npz` from notebook 04, no checkpoints) so the repository, the report draft and the slides can be built from them.
