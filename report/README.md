# Report

- **`report.pdf` / `report.tex` — FINAL report (20 pages, A4)** — set from
  `~/Downloads/report.tex` exactly as supplied; figures in `fig/`.
  Compile: `cd report && pdflatex report.tex` twice.
  Covers the full brief: introduction/problem statement, dataset and
  preparation with leak-free protocol, state of the art and rationale,
  methodology (classical baseline + three families), experimentation and
  results, critical analysis, limitations, future work, conclusion,
  references and reproducibility appendix.
- `report_revised.pdf` / `.tex` — previous revised 17-page version.
- `report_20p.pdf` / `.tex`, `report_19p_backup.*` — earlier drafts kept for reference.
- `report_dune.pdf` — defense deck build, unchanged.

Key verified results: QWK 0.902 DDR test / 0.766 Messidor-2 / 0.867 APTOS;
referable AUROC 0.980/0.956/0.955; CBIR mAP@10 0.812 (DDR test).
The autoencoder and from-scratch SSL runs are explicitly listed as not
completed (limitations/future work), not as results.
