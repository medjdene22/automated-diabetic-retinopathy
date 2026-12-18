# Revised report (maximum 20 pages)

- **`report_revised.pdf` — revised 17-page A4 report**, including cover. The cover follows the attached draft's four-member roster and matricules, with a refreshed fundus-photo design. Content follows the course brief: introduction/problem statement, dataset and preparation, literature/rationale, complete methodology and three families, reproducible experiments/results, critical analysis, limitations, conclusion, references and reproducibility appendix.
- **`report_revised.tex` — source** for that PDF. Figures are in `figs/`; external-image licence details are in `../assets/external/CREDITS.md`. Compile from this directory with `pdflatex report_revised.tex` twice.
- The attached 40-page draft was used as input for detailed project context, roster, technical parameters and reference topics. Key final scores and data counts were checked against `../results/` CSVs and the committed manifests. Main reported final metrics: QWK 0.902 DDR test, 0.766 Messidor-2, 0.867 APTOS; referable AUROC 0.980/0.956/0.955.
- The report identifies data and protocol issues (ungradable images, missing Messidor-2 labels, duplicate leakage, pretraining contamination, class ambiguity and domain shift) and their project-level handling. It does not describe personal/internal execution mistakes.
- The from-scratch autoencoder and self-supervised training run are explicitly marked as not completed and left for future work.

Previous drafts are retained for reference: `report_20p.pdf` (earlier 17-page layout), `report.pdf`, `report_19p_backup.pdf`, and `report_dune.pdf`.
