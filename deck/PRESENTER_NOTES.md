# 15-minute defense run-of-show (45-slide deck)

The deck is deliberately long and includes backup/supporting slides. Do **not** present all 45 at equal depth in a 15-minute defense. Main path: slides 1–2 (0:30), 3–6 (1:15), 7–16 (3:00, dwell on leakage slides 12–16), 17–23 (2:30), 24–27 (1:45), 28–36 (4:00), 37–45 (2:00 including demo/Q&A handover). Skip/refer to backup details if time is tight.

## High-priority lines to say
- "Messidor-2 and APTOS were held out completely: no fitting, no tuning, no threshold changes."
- "We audit duplicate images and backbone pre-training contamination, not just label leakage."
- "The RETFound-specific model did not win; the generalist DINOv2 did. We report that rather than selecting the expected answer."
- "The largest gain came from 336px resolution (+0.038 DDR QWK, +0.059 Messidor-2), consistent with small retinal lesions."
- "Our external drop is real: only 0.020 of Messidor-2's 0.136 QWK gap is grade-mix shift."
- "The demo is decision support, not a clinical device; real camera deployment requires external prospective validation."

## Data issue -> fix answers
1. DDR has 1,151 ungradable grade-5 images -> remove from grading; preserve count; official split counts in manifests.
2. Messidor-2 lacks official grades -> use Krause adjudicated labels; remove 4 ungradable; bootstrap by patient/eye-pair.
3. Exact/near-duplicate leakage: 15 val + 11 test images duplicate DDR train -> perceptual audit; report DDR test without 11; CBIR excludes duplicates.
4. Duplicate false positives from dust/lighting -> high-pass green fingerprint, project out top-10 shared patterns, suspect-cluster rule.
5. RETFound-Green and FLAIR pre-training contamination -> exclude because their pretraining includes DDR (and APTOS for FLAIR).
6. Grey/white photo backgrounds -> read background colour from image border before fundus crop; shared preprocessing for all data.
7. Unequal patient eyes in Messidor-2 -> patient-level bootstrap, not independent image resampling.

## Likely questions
- **Why QWK?** Ordinal penalty; a two-grade miss is worse than a one-grade miss. Also report AUROC, sensitivity/specificity, macro-F1 and per-grade recall.
- **Why does RETFound lose?** It is a test result, not a premise. Frozen features and fine-tuned ranking differ; DINOv2 transfers better in these settings. Paired bootstrap on DDR: +0.020 [0.008, 0.032].
- **Why no medical claim?** Retrospective public datasets, domain shift, weak mild-grade recall, no prospective reader study. Prototype only.
- **Why did you use the same 336px for all?** Fine-tuning ablation showed small lesions benefit. Frozen backbone comparison is at 224px for fair comparison; state these are different experiment stages.
- **Why did the external threshold sensitivity shift?** Threshold tuned on DDR val, intentionally frozen; distribution/calibration shift changes operating point. AUROC is threshold-free.
- **Why do val results exceed test?** Manifests are fixed, but diagnostics show train-to-test is more separable from train than train-to-val (domain AUC 0.76 vs 0.68–0.71, plus 2.2% train near-neighbours). Every family shares this; DDR test is the headline.
- **What is missing?** From-scratch autoencoder and own SSL run. Brief lists them; state as scope limitation/future work.
- **How was retrieval leakage prevented?** Evaluation database = DDR train only; test twins dropped; demo train+val index is only a demonstration asset, not used to score test queries.

## Demo path
Use `app/launch_demo.py` or notebook 08 with model weights and index attached. Upload one clean fundus photo, show grade/probabilities, referable flag, Grad-CAM and top-5 neighbours. Disclose synthetic upload test only; no real camera photos yet.
