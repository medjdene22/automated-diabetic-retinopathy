# Notebooks

`01`–`08` at this level are the **executed pipeline notebooks** from the Kaggle runs
(2× T4), kept as the execution record. Their code now also lives, verbatim, in `src/`
(one script per stage — see the root `README.md` reproduction table), which is the
canonical source for the Git history.

- EDA/figure cells: stage 01 §5–7 (duplicate check, crop check, class distribution,
  per-grade samples), stage 03 §8 (embedding maps), stage 07 §4–5 (Grad-CAM, errors).
  Exported figures are in `../results/figures/`.
- `archive/` — per-version Kaggle outputs (embeddings `.npz`, logs, CBIR/demo indexes,
  intermediate result copies). Local bulk (~800 MB); **excluded from Git** via
  `.gitignore`. Do not attach more than one version of a stage at a time when re-running
  (a stale notebook-03/06 output once made stage 07 build the demo without the metric head).
- `DOWNLOAD_MANIFEST.json` — bookkeeping from the Kaggle download step.
