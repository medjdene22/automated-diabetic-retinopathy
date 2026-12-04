"""Stage 02 - classical baseline (414 hand-crafted descriptors + LogReg/SVM).

Extracted verbatim (code cells concatenated in order, markdown cells kept as
banners) from notebooks/02-classical-baseline.ipynb so the pipeline code lives in src/ as planned.
The notebooks remain the executed record (notebooks/); this script is the
canonical runnable source. It was written for Kaggle (2 x T4, inputs attached):
paths such as /kaggle/input/... and /kaggle/working/... inside are unchanged.
See README.md ("Reproducing the results") for inputs/outputs of this stage.
"""


# ------------------------------------------------------------------------
# # 02 — Classical baseline: hand-crafted descriptors + LR / SVM
# 
# Input: the output of notebook 01 (Add Input -> Your Work -> 01 data pipeline). CPU only.
# Train on DDR train, choose hyper-parameters on DDR val, report once on DDR test and on the
# two external sets (Messidor-2, APTOS). Runtime: about 20-30 minutes on Kaggle CPU.
# 
# Descriptors (computed inside the fundus disc only):
#   colour   - HSV histograms, RGB mean/std
#   texture  - LBP histograms (2 scales), GLCM statistics
#   shape    - HOG on the green channel
#   lesion   - bright (exudate-like) and dark (haemorrhage/MA-like) pixel fractions from
#              morphological top-hat / black-hat, and a vessel-density proxy
# 
# Output in /kaggle/working/:
#   features/classical.npz          <- reused by the ensemble notebook (Family 2)
#   results/classical_baseline.csv  <- every metric with 95% bootstrap CI
#   results/*.png                   <- confusion matrices for the report
# ------------------------------------------------------------------------


# %% cell 1
import os
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops, hog
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, roc_auc_score, confusion_matrix

SEED = 42
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
FEATS, RESULTS = WORK / "features", WORK / "results"
for d in (FEATS, RESULTS):
    d.mkdir(parents=True, exist_ok=True)

hits = sorted(INPUT_ROOT.glob("**/manifests/all.csv"))
assert hits, "attach the output of notebook 01 as an input"
BASE = hits[0].parent.parent
allm = pd.read_csv(hits[0], keep_default_na=False)
allm["abs_path"] = [str(BASE / p) for p in allm["cache_path"]]
assert os.path.exists(allm["abs_path"][0]), "cache512 not found next to manifests/"
print("notebook 01 output:", BASE, "|", len(allm), "images")
print(allm.groupby(["dataset", "split"]).size())


# ------------------------------------------------------------------------
# ## 1. Feature extraction
# ------------------------------------------------------------------------


# %% cell 3
SIZE = 256
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def disc_mask(bgr):
    m = (bgr.max(axis=2) > 15).astype(np.uint8)
    return cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)


def lbp_hist(gray, mask, P, R):
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    h, _ = np.histogram(lbp[mask], bins=P + 2, range=(0, P + 2))
    return h / max(h.sum(), 1)


def glcm_feats(gray, mask):
    q = (gray // 8).astype(np.uint8)                 # 32 grey levels
    q[~mask] = 0
    g = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=32, symmetric=True, normed=False).astype(np.float64)
    g[0, :, :, :] = 0                                 # ignore pairs touching the black background
    g[:, 0, :, :] = 0
    g /= np.maximum(g.sum(axis=(0, 1), keepdims=True), 1)
    out = []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        out.extend(graycoprops(g, prop).mean(axis=1))   # average over angles -> 2 distances
    return np.array(out)


def lesion_feats(green, mask):
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bright = cv2.morphologyEx(green, cv2.MORPH_TOPHAT, k15)      # small bright spots (exudates)
    dark = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, k7)       # small dark spots (MA, haemorrhage)
    vessels = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, k15)   # elongated dark structures
    out = []
    for img in (bright, dark, vessels):
        v = img[mask].astype(np.float32)
        out += [v.mean(), v.std(), (v > 20).mean(), (v > 40).mean()]
    return np.array(out)


def extract(path):
    bgr = cv2.resize(cv2.imread(path, cv2.IMREAD_COLOR), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mask = disc_mask(bgr)
    if mask.sum() < 100:
        mask[:] = True
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    f_color = np.concatenate([
        np.histogram(hsv[..., 0][mask], 16, (0, 180))[0] / mask.sum(),
        np.histogram(hsv[..., 1][mask], 8, (0, 256))[0] / mask.sum(),
        np.histogram(hsv[..., 2][mask], 8, (0, 256))[0] / mask.sum(),
        bgr[mask].mean(axis=0) / 255, bgr[mask].std(axis=0) / 255,
    ])
    green = CLAHE.apply(bgr[..., 1])
    f_tex = np.concatenate([lbp_hist(green, mask, 8, 1), lbp_hist(green, mask, 16, 2), glcm_feats(green, mask)])
    f_hog = hog(cv2.resize(green, (128, 128), interpolation=cv2.INTER_AREA), orientations=9,
                pixels_per_cell=(32, 32), cells_per_block=(2, 2), feature_vector=True)
    f_les = lesion_feats(green, mask)
    return np.concatenate([f_color, f_tex, f_hog, f_les]).astype(np.float32)


t0 = time.time()
with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
    X = np.stack(list(ex.map(extract, allm["abs_path"], chunksize=32)))
X = np.nan_to_num(X)
n_color, n_tex, n_les = 16 + 8 + 8 + 6, 10 + 18 + 12, 12
groups = {"color": (0, n_color), "texture": (n_color, n_color + n_tex),
          "hog": (n_color + n_tex, X.shape[1] - n_les), "lesion": (X.shape[1] - n_les, X.shape[1])}
print(f"features {X.shape} in {time.time() - t0:.0f}s | groups:", {k: b - a for k, (a, b) in groups.items()})
np.savez_compressed(FEATS / "classical.npz", X=X, uid=allm["uid"].values,
                    groups=json.dumps(groups))


# ------------------------------------------------------------------------
# ## 2. Metrics with bootstrap confidence intervals
# QWK (primary), accuracy, macro-F1 on the 5 grades; AUC for referable DR (grade >= 2) using
# P(grade >= 2) = sum of the class probabilities for grades 2-4.
# 95% CI from 1000 bootstrap resamples. Messidor-2 is resampled by patient (two eyes per patient).
# ------------------------------------------------------------------------


# %% cell 5
def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic", labels=[0, 1, 2, 3, 4])


def metrics(y, proba):
    pred = proba.argmax(1)
    ref = (y >= 2).astype(int)
    pref = proba[:, 2:].sum(1)
    return {"qwk": qwk(y, pred), "acc": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1, 2, 3, 4], zero_division=0),
            "auc_referable": roc_auc_score(ref, pref) if 0 < ref.sum() < len(ref) else np.nan}


def bootstrap(y, proba, groups=None, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    if groups is None:
        units = [np.array([i]) for i in range(len(y))]
    else:
        units = [np.where(groups == g)[0] for g in pd.unique(groups)]
    stats = []
    for _ in range(n):
        idx = np.concatenate([units[k] for k in rng.integers(0, len(units), len(units))])
        stats.append(metrics(y[idx], proba[idx]))
    df = pd.DataFrame(stats)
    return df.quantile(0.025), df.quantile(0.975)


# ------------------------------------------------------------------------
# ## 3. Train LR and SVM on DDR train, tune C on DDR val
# ------------------------------------------------------------------------


# %% cell 7
tr = ((allm["dataset"] == "ddr") & (allm["split"] == "train")).values
va = ((allm["dataset"] == "ddr") & (allm["split"] == "val")).values
y = allm["grade"].astype(int).values

candidates = {
    "LogReg": lambda C: make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=3000, random_state=SEED)),
    # SVC gives no probabilities by itself: Platt scaling with internal 3-fold CV on the training set
    "SVM-RBF": lambda C: make_pipeline(StandardScaler(), CalibratedClassifierCV(
        SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced", random_state=SEED),
        method="sigmoid", cv=3, ensemble=False)),
}
grids = {"LogReg": [0.001, 0.01, 0.1, 1.0], "SVM-RBF": [0.3, 1.0, 3.0, 10.0]}

best = {}
for name, build in candidates.items():
    scores = []
    for C in grids[name]:
        t0 = time.time()
        m = build(C).fit(X[tr], y[tr])
        s = qwk(y[va], m.predict_proba(X[va]).argmax(1))
        scores.append((s, C, m))
        print(f"{name} C={C}: val QWK {s:.3f} ({time.time() - t0:.0f}s)")
    s, C, m = max(scores, key=lambda t: t[0])
    best[name] = m
    print(f"-> {name} best C={C} (val QWK {s:.3f})\n")


# ------------------------------------------------------------------------
# ## 4. Final evaluation (run once): DDR test, Messidor-2, APTOS
# ------------------------------------------------------------------------


# %% cell 9
eval_sets = {
    "DDR test": (allm["dataset"] == "ddr") & (allm["split"] == "test"),
    "DDR test (no dup of train)": (allm["dataset"] == "ddr") & (allm["split"] == "test") & (allm["dup_of_ddr_train"] == 0),
    "Messidor-2": allm["dataset"] == "messidor2",
    "APTOS": allm["dataset"] == "aptos",
}
rows = []
for name, model in best.items():
    for set_name, sel in eval_sets.items():
        sel = sel.values
        proba = model.predict_proba(X[sel])
        point = metrics(y[sel], proba)
        grp = allm["patient_id"].values[sel] if set_name == "Messidor-2" else None
        lo, hi = bootstrap(y[sel], proba, grp)
        row = {"model": name, "eval_set": set_name, "n": int(sel.sum())}
        for k, v in point.items():
            row[k] = round(v, 4)
            row[f"{k}_ci"] = f"[{lo[k]:.3f}, {hi[k]:.3f}]"
        rows.append(row)
        if set_name != "DDR test (no dup of train)":
            cm = confusion_matrix(y[sel], proba.argmax(1), labels=[0, 1, 2, 3, 4])
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(cm, cmap="Blues")
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, v, ha="center", va="center", fontsize=8,
                        color="white" if v > cm.max() / 2 else "black")
            ax.set_xlabel("predicted grade"); ax.set_ylabel("true grade")
            ax.set_title(f"{name} — {set_name}\nQWK {point['qwk']:.3f}", fontsize=9)
            plt.tight_layout()
            plt.savefig(RESULTS / f"cm_{name}_{set_name.replace(' ', '_')}.png", dpi=100)
            plt.close()

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "classical_baseline.csv", index=False)
pd.set_option("display.width", 200)
print(res[["model", "eval_set", "n", "qwk", "qwk_ci", "acc", "macro_f1", "auc_referable", "auc_referable_ci"]]
      .to_string(index=False))


# ------------------------------------------------------------------------
# ## 5. Which descriptor family carries the signal? (ablation on DDR val, LogReg)
# ------------------------------------------------------------------------


# %% cell 11
C_lr = best["LogReg"].named_steps["logisticregression"].C
abl = []
for gname, (a, b) in groups.items():
    m = candidates["LogReg"](C_lr).fit(X[tr][:, a:b], y[tr])
    abl.append({"features": f"only {gname}", "dims": b - a,
                "val_qwk": round(qwk(y[va], m.predict_proba(X[va][:, a:b]).argmax(1)), 4)})
abl.append({"features": "all", "dims": X.shape[1],
            "val_qwk": round(qwk(y[va], best["LogReg"].predict_proba(X[va]).argmax(1)), 4)})
abl = pd.DataFrame(abl)
abl.to_csv(RESULTS / "classical_ablation.csv", index=False)
print(abl.to_string(index=False))
