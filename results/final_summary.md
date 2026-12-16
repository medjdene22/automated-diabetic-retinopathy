# Final summary (DINOv2_ce_img336, 3 seeds, temperature-scaled mean)

| set | n | QWK [95% CI] | AUROC referable | sensitivity | specificity | ECE | within 1 grade |
|---|---|---|---|---|---|---|---|
| DDR val | 2503 | 0.930 [0.918, 0.940] | 0.996 [0.995, 0.997] | 0.978 | 0.967 | 0.020 | 0.977 |
| DDR test | 3759 | 0.902 [0.890, 0.913] | 0.980 [0.976, 0.983] | 0.875 | 0.971 | 0.028 | 0.948 |
| Messidor-2 | 1744 | 0.766 [0.730, 0.802] | 0.956 [0.945, 0.967] | 0.869 | 0.897 | 0.044 | 0.942 |
| APTOS | 3662 | 0.867 [0.857, 0.876] | 0.955 [0.949, 0.961] | 0.999 | 0.810 | 0.120 | 0.945 |

Pointing game (328 DDR val/test images with lesion masks): hit 0.116 exact, 0.381 with 16 px tolerance (random point 0.136, centre 0.140); lift 1.17.

Deletion-curve AUC: Grad-CAM 0.252 vs random 0.392 (lower is better).