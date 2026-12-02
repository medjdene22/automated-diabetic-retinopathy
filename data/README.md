# Data — sources, licences, frozen splits

No images are stored in this repository (licence + size). This folder holds only the
**frozen split manifests** (`manifests/*.csv`) that define the experiment. Download
the images from the sources below, then run stage 01 (`src/preprocess/data_pipeline.py`)
to build the 512 px cache and verify the manifests.

## Datasets

| Dataset | Role | Images used | Origin | Grades 0/1/2/3/4 | Access |
|---|---|---|---|---|---|
| DDR (OIA-DDR) | Train/val/test | 12,522 gradable of 13,673 | China, 147 hospitals | 6,266 / 630 / 4,477 / 236 / 913 | https://github.com/nkicsl/DDR-dataset (GitHub → Drive/Baidu) |
| Messidor-2 | External test | 1,744 gradable of 1,748 | France, 3 centres | 1,017 / 270 / 347 / 75 / 35 | Messidor consortium licence form; grades: Krause et al. adjudicated release on Kaggle (`google-brain/messidor2-dr-grades`) |
| APTOS 2019 | External test | 3,662 labelled | India, Aravind Eye Hospital | 1,805 / 370 / 999 / 193 / 295 | Kaggle competition dataset — check rules permit academic use |

Notes:
- DDR class 5 (ungradable, 1,151 images) is **dropped** from grading; the official DDR
  split is kept (train 6,260 / val 2,503 / test 3,759 after dropping).
- Messidor-2 ships **no DR grades** officially — use the Krause adjudicated grades and
  exclude the 4 ungradable images; do not use re-uploaded mirrors of unknown origin.
- Messidor-2 patient ids come from the official eye-pairing file (874 exams); the
  bootstrap resamples patients, not images.
- All 3,662 APTOS images form one external test set (the mirror's own split is ignored).

## Manifests (`manifests/`)

- `ddr_train.csv`, `ddr_val.csv`, `ddr_test.csv` — DDR by official split
- `messidor2.csv`, `aptos.csv` — external sets (`split=external`)
- `all.csv` — all 17,928 rows combined (the file the stages actually read);
  `ddr.csv` — DDR rows with the `split` column (source of the three files above)

Columns: `uid, dataset, image_id, split, grade, patient_id, dup_of_ddr_train,
dup_group_size, cache_path, path, referable, vtdr`. `path`/`cache_path` are Kaggle
paths from the original runs — rewrite them to your local/Kaggle attachment roots when
re-running. **Never re-split**: commit changes to these files only to fix errors.

## Preprocessing (one function for all datasets, stage 01)

Read → RGB (OpenCV loads BGR, convert) → crop to the fundus disc (background colour
read from the image border; grey/white backgrounds handled) → black out outside the
disc → pad to square → resize, cached as 512 px JPEG (q=95). After the fix, only
1 of 17,928 cached images has non-black corners.

## Duplicate audit (stage 01)

High-pass green-channel fingerprint (128×128 minus local mean, disc rim masked, top-10
shared collection patterns projected out) + suspect-cluster rule. Found 179 duplicate
pairs inside DDR (4 with different grades; 26 val/test images duplicate a train image),
148 inside APTOS (43 with different grades) and 4 inside Messidor-2.
