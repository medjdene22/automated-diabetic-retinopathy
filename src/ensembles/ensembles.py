"""Stage 05 - Family 2 ensembles: bagging/boosting/stacking + fine-tuned blends.

Extracted verbatim (code cells concatenated in order, markdown cells kept as
banners) from notebooks/05-family2-ensembles.ipynb so the pipeline code lives in src/ as planned.
The notebooks remain the executed record (notebooks/); this script is the
canonical runnable source. It was written for Kaggle (2 x T4, inputs attached):
paths such as /kaggle/input/... and /kaggle/working/... inside are unchanged.
See README.md ("Reproducing the results") for inputs/outputs of this stage.
"""


# ------------------------------------------------------------------------
# # 05 — Family 2: ensembles (bagging, boosting, stacking) + combining the fine-tuned models
# 
# **Inputs** (Add Input): output of notebook 01 (manifests) and notebook 03 (embeddings, `linear_probe.csv`);
# optional but recommended: notebook 02 (classical features), and the fine-tuning outputs of notebook 04
# (DINOv2 and RETFound-DINOv2 runs; any other run found under `finetune/*/seed_*/probs.npz` is added automatically).
# CPU is enough (about 30–40 minutes). No internet needed.
# 
# ## Part A — ensembles on frozen features (the course's Family 2)
# Everything is fitted on DDR train only; hyper-parameters and early stopping use DDR val only.
# 
# | method | model | detail |
# |---|---|---|
# | Bagging | random forest, 500 trees | on PCA-128 of each backbone's embedding (PCA fitted on DDR train) and on the 414 classical features; **OOB score** reported next to DDR val and test |
# | Boosting | XGBoost | same inputs; early stopping on DDR val; square-root class weights |
# | Stacking | logistic-regression meta-learner | base models: LR on each backbone, XGBoost, LR on classical features, k-NN (cosine) vote as a stand-in for the CBIR module. The meta-learner sees only **5-fold out-of-fold** predictions on DDR train |
# 
# ## Part B — the fine-tuned models (no new training, minutes on CPU)
# 1. **Backbone ensemble:** average of the 3-seed probabilities of fine-tuned DINOv2 and RETFound-DINOv2
#    (two different pre-trainings, so different errors).
# 2. **Expected-grade decoding:** instead of the arg-max class, take the expected grade `sum(k * p_k)` and cut it at
#    4 thresholds tuned on DDR val to maximize QWK. QWK rewards near-misses, which arg-max ignores.
#    The thresholds are fixed on DDR val and applied unchanged to the external sets.
# 
# ## Part C — blend fitted on DDR val
# A small logistic-regression meta-learner on the log-probabilities of the best fine-tuned run and the frozen LR probes,
# fitted on DDR val (its val score is 5-fold cross-validated, never in-sample). Fine-tuned models have no honest
# out-of-fold predictions on DDR train, so they cannot join the train-level stack of Part A.
# 
# **Evaluation** is the same as in notebooks 03/04: QWK (primary), AUC for referable DR, 95% bootstrap intervals
# (Messidor-2 resampled by patient), paired bootstrap differences, ECE and Brier.
# The *same* bootstrap resamples are used for every model, so differences between models are paired.
# 
# **Outputs:** `results/family2_all_models.csv` (every model and metric), `family2_paired.csv`, `bagging_oob.csv`,
# `stacking_oof_vs_val.csv`, `stacking_ablation.csv`, `val_blend.csv`, `decoding_cuts.csv`, `ladder.png`, `family2_probs.npz`.
# ------------------------------------------------------------------------


# %% cell 1
import os
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, recall_score,
                             roc_auc_score, roc_curve)
try:
    import xgboost as xgb
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
RES = WORK / "results"
RES.mkdir(parents=True, exist_ok=True)
print("xgboost:", xgb.__version__ if HAVE_XGB else "not installed -> sklearn HistGradientBoosting fallback")


def find(pattern):
    """First file under INPUT_ROOT whose path ends with `pattern` (follows symlinked folders)."""
    for root, _, files in sorted(os.walk(INPUT_ROOT, followlinks=True)):
        for f in sorted(files):
            p = Path(root) / f
            if str(p).endswith("/" + pattern):
                return p
    return None


man = find("manifests/all.csv")
assert man, "attach the output of notebook 01"
allm = pd.read_csv(man, keep_default_na=False)
N = len(allm)
y = allm["grade"].astype(int).values
is_ddr = (allm["dataset"] == "ddr").values
TR = is_ddr & (allm["split"] == "train").values
VA = is_ddr & (allm["split"] == "val").values
EVAL_SETS = {
    "DDR test": is_ddr & (allm["split"] == "test").values,
    "DDR test (no dup of train)": is_ddr & (allm["split"] == "test").values & (allm["dup_of_ddr_train"] == 0).values,
    "Messidor-2": (allm["dataset"] == "messidor2").values,
    "APTOS": (allm["dataset"] == "aptos").values,
}
tr_idx = np.where(TR)[0]
print(N, "images | train", TR.sum(), "val", VA.sum(), {k: int(v.sum()) for k, v in EVAL_SETS.items()})

# frozen embeddings (notebook 03)
BACKBONES = [b for b in ("RETFound-DINOv2", "DINOv2", "RETFound-MAE", "DINOv3") if find(f"embeddings/{b}.npz")]
assert BACKBONES, "attach the output of notebook 03 (embeddings/*.npz)"


def load_emb(name):
    z = np.load(find(f"embeddings/{name}.npz"), allow_pickle=True)
    assert (z["uid"] == allm["uid"].values).all(), "embedding order does not match the manifest"
    return np.concatenate([z["cls"], z["mean"]], axis=1).astype(np.float32)


EMB = {b: load_emb(b) for b in BACKBONES}
pc = find("features/classical.npz")
XC = None
if pc:
    zc = np.load(pc, allow_pickle=True)
    assert (zc["uid"] == allm["uid"].values).all()
    XC = zc["X"].astype(np.float32)
print("backbones:", BACKBONES, "| classical features:", None if XC is None else XC.shape)

# regularization strengths chosen in notebook 03 (on DDR val); fallback 0.01
lp_path = find("results/linear_probe.csv")
LP_C = pd.read_csv(lp_path).groupby("backbone")["C"].first().to_dict() if lp_path else {}
LP_C = {b: LP_C.get(b, 0.01) for b in BACKBONES}
print("linear-probe C:", LP_C)


# ------------------------------------------------------------------------
# ## 1. Metrics (fast versions, checked against scikit-learn) and shared bootstrap resamples
# ------------------------------------------------------------------------


# %% cell 3
LABELS = [0, 1, 2, 3, 4]
W = (np.arange(5)[:, None] - np.arange(5)[None]) ** 2 / 16.0


def qwk(yt, yp):
    cm = np.bincount(np.asarray(yt) * 5 + np.asarray(yp), minlength=25).reshape(5, 5).astype(float)
    exp = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    den = (W * exp).sum()
    return 1 - (W * cm).sum() / den if den > 0 else np.nan


def auc(ref, score):
    n1 = int(ref.sum()); n0 = len(ref) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[ref == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# check against scikit-learn once
from sklearn.metrics import cohen_kappa_score
_r = np.random.default_rng(0)
_y, _p = _r.integers(0, 5, 500), _r.integers(0, 5, 500)
_s = _r.random(500)
assert abs(qwk(_y, _p) - cohen_kappa_score(_y, _p, weights="quadratic", labels=LABELS)) < 1e-9
assert abs(auc((_y >= 2).astype(int), _s) - roc_auc_score((_y >= 2).astype(int), _s)) < 1e-9


def ece_score(yt, proba, bins=15):
    conf, pred = proba.max(1), proba.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs((pred[s] == yt[s]).mean() - conf[s].mean())
    return e


def referable_threshold(yt, proba):
    fpr, tpr, thr = roc_curve((yt >= 2).astype(int), proba[:, 2:].sum(1))
    return float(thr[np.argmax(tpr - fpr)])


def full_metrics(yt, proba, pred, thr):
    ref, pref = (yt >= 2).astype(int), proba[:, 2:].sum(1)
    m = {"qwk": qwk(yt, pred), "acc": accuracy_score(yt, pred), "bal_acc": balanced_accuracy_score(yt, pred),
         "macro_f1": f1_score(yt, pred, average="macro", labels=LABELS, zero_division=0),
         "auc_referable": auc(ref, pref),
         "sens_referable": ((pref >= thr) & (ref == 1)).sum() / max(ref.sum(), 1),
         "spec_referable": ((pref < thr) & (ref == 0)).sum() / max((ref == 0).sum(), 1),
         "ece": ece_score(yt, proba), "brier": float(np.mean(np.sum((proba - np.eye(5)[yt]) ** 2, 1)))}
    for c, r in zip(LABELS, recall_score(yt, pred, labels=LABELS, average=None, zero_division=0)):
        m[f"recall_g{c}"] = r
    return m


def bootstrap_units(sel, n=1000, seed=SEED, by_patient=False):
    rng = np.random.default_rng(seed)
    idx = np.where(sel)[0]
    if by_patient:
        pid = allm["patient_id"].values[idx]
        groups = [np.where(pid == g)[0] for g in pd.unique(pid)]
    else:
        groups = [np.array([i]) for i in range(len(idx))]
    return [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]


BOOT = {s: bootstrap_units(m, by_patient=(s == "Messidor-2")) for s, m in EVAL_SETS.items()}


# ------------------------------------------------------------------------
# ## 2. Feature sets: PCA-128 of each embedding (fitted on DDR train only) + the classical features
# ------------------------------------------------------------------------


# %% cell 5
FEATS = {}
for b in BACKBONES:
    sc = StandardScaler().fit(EMB[b][TR])
    pca = PCA(128, random_state=SEED).fit(sc.transform(EMB[b][TR]))
    FEATS[f"PCA128 {b}"] = pca.transform(sc.transform(EMB[b])).astype(np.float32)
    print(f"{b}: PCA-128 keeps {pca.explained_variance_ratio_.sum():.1%} of the variance")
if XC is not None:
    FEATS["Classical"] = XC

MODELS = {}      # name -> {"P": (N,5) probabilities for every image, "family": ..., "pred": optional override}
REPORT_ROWS = []


def qwk_on(P, mask):
    return qwk(y[mask], P[mask].argmax(1))


# ------------------------------------------------------------------------
# ## 3. Bagging: random forest with out-of-bag (OOB) score
# OOB error is a free validation estimate computed on DDR train. Compare it with DDR val and test:
# when they diverge, the training images are not independent of each other.
# DDR contains near-duplicate photos (notebook 01), which can make the OOB score optimistic.
# ------------------------------------------------------------------------


# %% cell 7
oob_rows = []
for fname, F in FEATS.items():
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                class_weight="balanced_subsample", oob_score=True, n_jobs=-1, random_state=SEED)
    rf.fit(F[TR], y[TR])
    oob = np.nan_to_num(rf.oob_decision_function_, nan=0.2)
    P = rf.predict_proba(F)
    name = f"Bagging RF | {fname}"
    MODELS[name] = {"P": P, "family": "Bagging"}
    oob_rows.append({"features": fname, "oob_qwk": round(qwk(y[TR], oob.argmax(1)), 4),
                     "oob_acc": round(accuracy_score(y[TR], oob.argmax(1)), 4),
                     "val_qwk": round(qwk_on(P, VA), 4), "test_qwk": round(qwk_on(P, EVAL_SETS["DDR test"]), 4),
                     "val_acc": round(accuracy_score(y[VA], P[VA].argmax(1)), 4)})
    print(f"{name}: OOB QWK {oob_rows[-1]['oob_qwk']} | val {oob_rows[-1]['val_qwk']} | test {oob_rows[-1]['test_qwk']} ({time.time() - t0:.0f}s)")
oob_df = pd.DataFrame(oob_rows)
oob_df.to_csv(RES / "bagging_oob.csv", index=False)
print(oob_df.to_string(index=False))


# ------------------------------------------------------------------------
# ## 4. Boosting: XGBoost with early stopping on DDR val
# ------------------------------------------------------------------------


# %% cell 9
class Booster:
    """XGBoost if installed, else sklearn HistGradientBoosting (its early stopping then uses an internal 10% split)."""
    def __init__(self, n_estimators=None):
        self.n_fixed = n_estimators

    def fit(self, X, yy, Xva=None, yva=None):
        cnt = np.bincount(yy, minlength=5)
        w = 1.0 / np.sqrt(cnt[yy])
        w = w / w.mean()
        early = self.n_fixed is None
        if HAVE_XGB:
            self.m = xgb.XGBClassifier(
                n_estimators=2000 if early else self.n_fixed, learning_rate=0.05, max_depth=4, subsample=0.8,
                colsample_bytree=0.5, min_child_weight=2, objective="multi:softprob", tree_method="hist",
                eval_metric="mlogloss", early_stopping_rounds=50 if early else None, n_jobs=-1, random_state=SEED)
            self.m.fit(X, yy, sample_weight=w, eval_set=[(Xva, yva)] if early else None, verbose=False)
            self.best_n = (self.m.best_iteration + 1) if early else self.n_fixed
        else:
            self.m = HistGradientBoostingClassifier(
                max_iter=300 if early else self.n_fixed, learning_rate=0.05, max_depth=4,
                early_stopping=early, random_state=SEED)
            self.m.fit(X, yy, sample_weight=w)
            self.best_n = self.m.n_iter_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


BEST_N = {}
for fname, F in FEATS.items():
    t0 = time.time()
    bst = Booster().fit(F[TR], y[TR], F[VA], y[VA])
    P = bst.predict_proba(F)
    BEST_N[fname] = bst.best_n
    MODELS[f"Boosting XGB | {fname}"] = {"P": P, "family": "Boosting"}
    print(f"Boosting | {fname}: {bst.best_n} rounds, val QWK {qwk_on(P, VA):.4f}, "
          f"test QWK {qwk_on(P, EVAL_SETS['DDR test']):.4f} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------
# ## 5. Stacking with out-of-fold predictions
# Base models are trained 5 times, each time predicting the fold they did not see. The meta-learner is trained on those
# out-of-fold (OOF) probabilities only, so it never sees a prediction made on a training image by a model that trained
# on it. For val, test and external images, the base models are refitted on all of DDR train.
# ------------------------------------------------------------------------


# %% cell 11
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
folds = list(skf.split(tr_idx, y[tr_idx]))


def LR(C):
    # max_iter=3000 as in notebook 03 (it was 1000 here, which can stop before convergence on 2048-d inputs)
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=3000, random_state=SEED))


def fit_checked(make, X, yy):
    """Fit and count scikit-learn ConvergenceWarnings (the global filter hides them otherwise)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = make().fit(X, yy)
    return m, sum("converge" in str(i.message).lower() for i in w)


bases = {}                                   # name -> (feature matrix, model factory)
for b in BACKBONES:
    bases[f"LR {b}"] = (EMB[b], LR(LP_C[b]))
lead = "RETFound-DINOv2" if "RETFound-DINOv2" in BACKBONES else BACKBONES[0]
bases[f"XGB PCA128 {lead}"] = (FEATS[f"PCA128 {lead}"], lambda: Booster(BEST_N[f"PCA128 {lead}"]))
if XC is not None:
    bases["LR Classical"] = (XC, LR(1e-3))
bases[f"kNN cosine {lead} (CBIR stand-in)"] = (EMB[lead], lambda: make_pipeline(
    StandardScaler(), KNeighborsClassifier(25, metric="cosine", weights="distance", n_jobs=-1)))

OOF, FULL, diag = {}, {}, []
for name, (Xf, make) in bases.items():
    t0 = time.time()
    oof = np.zeros((len(tr_idx), 5))
    nconv = 0
    for a, b_ in folds:
        m, k = fit_checked(make, Xf[tr_idx[a]], y[tr_idx[a]])
        nconv += k
        oof[b_] = m.predict_proba(Xf[tr_idx[b_]])
    OOF[name] = oof
    m, k = fit_checked(make, Xf[tr_idx], y[tr_idx])
    nconv += k
    FULL[name] = m.predict_proba(Xf)
    diag.append({"base_model": name, "oof_qwk": round(qwk(y[tr_idx], oof.argmax(1)), 4),
                 "val_qwk": round(qwk_on(FULL[name], VA), 4), "convergence_warnings": nconv})
    MODELS[f"Base | {name}"] = {"P": FULL[name], "family": "Base model"}
    print(f"{name}: OOF QWK {diag[-1]['oof_qwk']} | val QWK {diag[-1]['val_qwk']} | "
          f"{nconv} convergence warnings ({time.time() - t0:.0f}s)")
pd.DataFrame(diag).to_csv(RES / "stacking_oof_vs_val.csv", index=False)


def logp(P):
    return np.log(np.clip(P, 1e-4, 1.0))


def fit_meta(names):
    Ztr = np.hstack([logp(OOF[n]) for n in names])
    Zall = np.hstack([logp(FULL[n]) for n in names])
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000,
                                                               random_state=SEED)).fit(Ztr, y[tr_idx])
        P = m.predict_proba(Zall)
        s = qwk_on(P, VA)
        if best is None or s > best[0]:
            best = (s, C, P)
    return best


names_all = list(bases)
variants = {"Stack (all base models)": names_all,
            "Stack (LR on embeddings only)": [n for n in names_all if n.startswith("LR ") and "Classical" not in n],
            "Stack (no classical)": [n for n in names_all if "Classical" not in n],
            "Stack (no kNN)": [n for n in names_all if not n.startswith("kNN")]}
abl = []
for vname, subset in variants.items():
    s, C, P = fit_meta(subset)
    MODELS[vname] = {"P": P, "family": "Stacking"}
    abl.append({"variant": vname, "n_base_models": len(subset), "meta_C": C, "val_qwk": round(s, 4),
                "test_qwk": round(qwk_on(P, EVAL_SETS["DDR test"]), 4)})
abl = pd.DataFrame(abl)
abl.to_csv(RES / "stacking_ablation.csv", index=False)
print(abl.to_string(index=False))


# ------------------------------------------------------------------------
# ## 6. Part B — fine-tuned models from notebook 04
# Probabilities are read from `finetune/<run>/seed_k/probs.npz` (raw, before temperature scaling), matched to the
# manifest by image id and averaged over seeds.
# ------------------------------------------------------------------------


# %% cell 13
runs = {}
for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
    if "probs.npz" in files and Path(root).name.startswith("seed_") and Path(root).parent.parent.name == "finetune":
        runs.setdefault(Path(root).parent.name, {}).setdefault(Path(root).name, Path(root) / "probs.npz")
print("fine-tuning runs found:", {r: sorted(s) for r, s in runs.items()})
uid_pos = pd.Series(np.arange(N), index=allm["uid"].values)
FT_SETS = ["DDR val", "DDR test", "Messidor-2", "APTOS"]


def seed_mean(paths):
    acc, cnt = np.zeros((N, 5)), np.zeros(N)
    for p in paths:
        z = np.load(p, allow_pickle=True)
        for s in FT_SETS:
            pos = uid_pos[z[f"uid__{s}"]].values
            acc[pos] += z[f"raw__{s}"]
            cnt[pos] += 1
    P = np.full((N, 5), np.nan)
    ok = cnt > 0
    P[ok] = acc[ok] / cnt[ok, None]
    return P


order = [r for r in ("DINOv2_ce", "RETFound-DINOv2_ce") if r in runs] + sorted(r for r in runs if r not in ("DINOv2_ce", "RETFound-DINOv2_ce"))
FT = {r: seed_mean(runs[r].values()) for r in order}
for r, P in FT.items():
    MODELS[f"FT {r} ({len(runs[r])} seeds)"] = {"P": P, "family": "Fine-tuned"}
BASE_FT = [f"FT {r} ({len(runs[r])} seeds)" for r in ("DINOv2_ce", "RETFound-DINOv2_ce") if r in runs]
if len(BASE_FT) == 2:
    MODELS["FT DINOv2 + RETFound-DINOv2 (equal weights)"] = {
        "P": np.mean([MODELS[n]["P"] for n in BASE_FT], 0), "family": "Fine-tuned ensemble"}
XB = [f"FT {r} ({len(runs[r])} seeds)" for r in ("DINOv2_ce_img336", "DINOv3_ce_img336") if r in runs]
if len(XB) == 2:                                     # two different pre-trainings at the same input size
    MODELS["FT DINOv2 336 + DINOv3 336 (equal weights)"] = {
        "P": np.mean([MODELS[n]["P"] for n in XB], 0), "family": "Fine-tuned ensemble"}
if len(order) > 2:
    MODELS["FT all runs (equal weights)"] = {"P": np.mean([FT[r] for r in order], 0), "family": "Fine-tuned ensemble"}

# expected-grade decoding with cut-points tuned on DDR val
GRID_STEP = 0.01


def decode(P, cuts):
    return np.digitize(P @ np.arange(5), cuts)


def optimize_cuts(Pv, yv, passes=4):
    cuts = np.array([0.5, 1.5, 2.5, 3.5])
    e = Pv @ np.arange(5)
    best = qwk(yv, np.digitize(e, cuts))
    for _ in range(passes):
        for i in range(4):
            lo = (cuts[i - 1] if i else -0.5) + GRID_STEP
            hi = (cuts[i + 1] if i < 3 else 4.5) - GRID_STEP
            for c in np.arange(lo, hi, GRID_STEP):
                trial = cuts.copy(); trial[i] = c
                s = qwk(yv, np.digitize(e, trial))
                if s > best + 1e-12:
                    best, cuts = s, trial
    return cuts, best


cut_rows = []
for name in list(MODELS):
    fam = MODELS[name]["family"]
    if fam in ("Fine-tuned", "Fine-tuned ensemble", "Stacking", "Boosting") or name.startswith("Base | LR"):
        P = MODELS[name]["P"]
        if np.isnan(P[VA]).any():
            continue
        cuts, v = optimize_cuts(P[VA], y[VA])
        MODELS[name + " [decoded]"] = {"P": P, "pred": decode(np.nan_to_num(P), cuts), "family": fam + " + decoding",
                                       "cuts": cuts}
        cut_rows.append({"model": name, "cuts": np.round(cuts, 2).tolist(), "val_qwk_argmax": round(qwk_on(P, VA), 4),
                         "val_qwk_decoded": round(v, 4)})
pd.DataFrame(cut_rows).to_csv(RES / "decoding_cuts.csv", index=False)
print(pd.DataFrame(cut_rows).to_string(index=False))


# ------------------------------------------------------------------------
# ## 6b. Part C — blend fitted on DDR val (fine-tuned probabilities + frozen probes)
# The fine-tuned models have no honest out-of-fold predictions on DDR train (they trained on it), so they cannot join
# the train-level stack above. DDR val is unseen by their weights, so a **small** meta-learner (log-probabilities of 2-4
# models -> 5 classes) is fitted on DDR val. Its val score is a 5-fold cross-validated one (never in-sample), and the
# test sets are untouched. Caveat: val also chose the early-stopping epoch and the temperature of the fine-tuned models.
# ------------------------------------------------------------------------


# %% cell 15
blend_rows = []


def val_blend(parts, tag, weights=("balanced", None)):
    """parts: list of model names in MODELS. P[VA] = 5-fold CV predictions; every other image = fit on all of val."""
    if any(np.isnan(MODELS[n]["P"][VA]).any() for n in parts):
        return
    vi = np.where(VA)[0]
    Z = np.hstack([logp(MODELS[n]["P"]) for n in parts])
    best = None
    for cw in weights:
        for C in (0.01, 0.03, 0.1, 0.3, 1.0):
            mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=cw, max_iter=3000,
                                                                          random_state=SEED))
            oof = np.zeros((len(vi), 5))
            for a, b_ in StratifiedKFold(5, shuffle=True, random_state=SEED).split(vi, y[vi]):
                oof[b_] = mk().fit(Z[vi[a]], y[vi[a]]).predict_proba(Z[vi[b_]])
            sc = qwk(y[vi], oof.argmax(1))
            if best is None or sc > best[0]:
                best = (sc, C, cw, oof, mk)
    sc, C, cw, oof, mk = best
    ok = ~np.isnan(Z).any(1)
    P = np.full((N, 5), np.nan)
    P[ok] = mk().fit(Z[vi], y[vi]).predict_proba(Z[ok])
    P[vi] = oof
    MODELS[tag] = {"P": P, "family": "Val-fitted blend"}
    blend_rows.append({"blend": tag, "inputs": " + ".join(parts), "C": C, "class_weight": str(cw),
                       "val_qwk_cv": round(sc, 4)})
    print(f"{tag}: CV-on-val QWK {sc:.4f} (C={C}, class_weight={cw})")


ft_names = [f"FT {r} ({len(runs[r])} seeds)" for r in order]
best_ft = max(ft_names, key=lambda n: qwk_on(MODELS[n]["P"], VA)) if ft_names else None
lp_probes = [f"Base | LR {b}" for b in BACKBONES if b in ("DINOv2", "RETFound-DINOv2")]
if best_ft:
    val_blend([best_ft], f"Blend on val: {best_ft} alone (recalibration only)")
    val_blend([best_ft] + lp_probes, f"Blend on val: {best_ft} + frozen LR probes")
if len(ft_names) > 1:
    val_blend(ft_names, "Blend on val: all fine-tuned runs")
if blend_rows:
    pd.DataFrame(blend_rows).to_csv(RES / "val_blend.csv", index=False)
    print(pd.DataFrame(blend_rows).to_string(index=False))


# ------------------------------------------------------------------------
# ## 7. Evaluate every model once: metrics, bootstrap intervals, paired differences
# ------------------------------------------------------------------------


# %% cell 17
rows, BQ = [], {}
for name, d in MODELS.items():
    P = d["P"]
    pred_all = d.get("pred", None)
    thr = referable_threshold(y[VA], P[VA]) if not np.isnan(P[VA]).any() else np.nan
    for s, sel in EVAL_SETS.items():
        if np.isnan(P[sel]).any():
            continue
        yt, Ps = y[sel], P[sel]
        pr = pred_all[sel] if pred_all is not None else Ps.argmax(1)
        m = full_metrics(yt, Ps, pr, thr)
        ref, pref = (yt >= 2).astype(int), Ps[:, 2:].sum(1)
        bq = np.array([qwk(yt[b], pr[b]) for b in BOOT[s]])
        ba = np.array([auc(ref[b], pref[b]) for b in BOOT[s]])
        BQ[(name, s)] = bq
        row = {"model": name, "family": d["family"], "eval_set": s, "n": int(sel.sum())}
        for k, v in m.items():
            row[k] = round(float(v), 4)
        row["qwk_ci"] = f"[{np.nanquantile(bq, .025):.3f}, {np.nanquantile(bq, .975):.3f}]"
        row["auc_referable_ci"] = f"[{np.nanquantile(ba, .025):.3f}, {np.nanquantile(ba, .975):.3f}]"
        row["val_qwk"] = round(float(qwk(y[VA], (pred_all[VA] if pred_all is not None else P[VA].argmax(1)))), 4)
        rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(RES / "family2_all_models.csv", index=False)
np.savez_compressed(RES / "family2_probs.npz", uid=allm["uid"].values,
                    **{n.replace(" ", "_").replace("|", "").replace("+", "plus")[:80]: d["P"].astype(np.float32)
                       for n, d in MODELS.items() if "pred" not in d and not np.isnan(d["P"]).any()})

pd.set_option("display.width", 250, "display.max_colwidth", 60)
piv = res.pivot_table(index=["family", "model"], columns="eval_set", values="qwk")[
    [c for c in ("DDR test", "Messidor-2", "APTOS") if c in res.eval_set.unique()]]
print("QWK by model (point estimates; intervals are in family2_all_models.csv):")
print(piv.round(3).sort_values("DDR test", ascending=False).to_string())


# ------------------------------------------------------------------------
# ### Paired comparisons (difference in QWK on the same bootstrap resamples; interval excluding 0 = significant)
# ------------------------------------------------------------------------


# %% cell 19
lr_names = [n for n in MODELS if n.startswith("Base | LR ") and "Classical" not in n]
best_single = max(lr_names, key=lambda n: qwk_on(MODELS[n]["P"], VA)) if lr_names else None
refs = {"best single frozen model": best_single,
        "FT DINOv2": next((n for n in MODELS if n.startswith("FT DINOv2_ce")), None),
        "FT DINOv2 336": next((n for n in MODELS if n.startswith("FT DINOv2_ce_img336")), None)}
pairs = []
for rlabel, rname in refs.items():
    if rname is None:
        continue
    for name in MODELS:
        if name == rname or (name, "DDR test") not in BQ or (rname, "DDR test") not in BQ:
            continue
        if rlabel == "best single frozen model" and MODELS[name]["family"] not in ("Bagging", "Boosting", "Stacking"):
            continue
        if rlabel.startswith("FT DINOv2") and not (MODELS[name]["family"].startswith("Fine-tuned") or MODELS[name]["family"] in ("Stacking", "Val-fitted blend")):
            continue
        for s in ("DDR test", "Messidor-2", "APTOS"):
            d = BQ[(name, s)] - BQ[(rname, s)]
            lo, hi = np.nanquantile(d, [.025, .975])
            pairs.append({"reference": f"{rlabel}: {rname}", "model": name, "eval_set": s,
                          "d_qwk": round(float(np.nanmean(d)), 4), "ci": f"[{lo:.3f}, {hi:.3f}]",
                          "significant": bool(lo > 0 or hi < 0)})
pairs = pd.DataFrame(pairs)
pairs.to_csv(RES / "family2_paired.csv", index=False)
print(pairs[pairs.eval_set == "DDR test"].to_string(index=False))


# ------------------------------------------------------------------------
# ## 8. The ladder: every step of the project on the same three test sets
# ------------------------------------------------------------------------


# %% cell 21
ladder = [("Classical + LR (nb 02 features)", "Base | LR Classical"),
          ("Frozen DINOv2 + linear probe", "Base | LR DINOv2"),
          ("Frozen RETFound-DINOv2 + linear probe", "Base | LR RETFound-DINOv2"),
          ("Frozen DINOv3 + linear probe", "Base | LR DINOv3"),
          (f"Bagging RF (PCA-128 {lead})", f"Bagging RF | PCA128 {lead}"),
          (f"Boosting XGB (PCA-128 {lead})", f"Boosting XGB | PCA128 {lead}"),
          ("Stacking (all base models)", "Stack (all base models)")]
ladder += [(n.replace("FT ", "Fine-tuned ").replace("_ce", "").replace(" (3 seeds)", ", 3 seeds"), n) for n in BASE_FT]
for r in order:                              # any other fine-tuning run, e.g. DINOv2 at 336 px
    n = f"FT {r} ({len(runs[r])} seeds)"
    if n not in BASE_FT:
        ladder.append((f"Fine-tuned {r.replace('_ce', '').replace('_img', ' ')}{' px' if '_img' in r else ''}, {len(runs[r])} seeds", n))
# argmax only: the decoded variants are left out because their cut-points, tuned on DDR val, hurt the external sets
for n in ("FT DINOv2 + RETFound-DINOv2 (equal weights)", "FT DINOv2 336 + DINOv3 336 (equal weights)"):
    if n in MODELS:
        ladder.append((n.replace("FT ", "Fine-tuned ").replace(" (equal weights)", ", ensemble"), n))
for n in MODELS:
    if n.startswith("Blend on val:") and n.endswith("frozen LR probes"):
        ladder.append(("Blend fitted on DDR val (best fine-tuned + frozen probes)", n))
ladder = [(l, n) for l, n in ladder if (n, "DDR test") in BQ]
COL = {"DDR test": "#257de0", "Messidor-2": "#f47230", "APTOS": "#00b894"}      # categorical slots 1-3
fig, ax = plt.subplots(figsize=(10.5, 0.62 * len(ladder) + 1.4))
h = 0.22
for j, (label, name) in enumerate(ladder):
    for k, s in enumerate(("DDR test", "Messidor-2", "APTOS")):
        v = res[(res.model == name) & (res.eval_set == s)]["qwk"].iloc[0]
        lo, hi = np.nanquantile(BQ[(name, s)], [.025, .975])
        yy = j + (k - 1) * (h + 0.03)
        ax.barh(yy, v, height=h, color=COL[s], label=s if j == 0 else None)
        ax.plot([lo, hi], [yy, yy], color="#191919", linewidth=1)
        ax.text(max(hi, v) + 0.008, yy, f"{v:.2f}", va="center", fontsize=7.5, color="#191919")
ax.set_yticks(range(len(ladder)))
ax.set_yticklabels([l for l, _ in ladder], fontsize=8.5)
ax.invert_yaxis()
ax.set_xlim(0, 1.1)
ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.set_xlabel("QWK (95% bootstrap interval)")
ax.grid(axis="x", color="#e6e6e6")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
plt.tight_layout()
plt.savefig(RES / "ladder.png", dpi=130)
plt.show()
print("done — commit results/*.csv and ladder.png")
