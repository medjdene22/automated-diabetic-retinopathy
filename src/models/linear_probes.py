"""Stage 03 - Family 1 frozen embeddings (extraction) + linear probes.

Extracted verbatim (code cells concatenated in order, markdown cells kept as
banners) from notebooks/03-embeddings-linear-probe.ipynb so the pipeline code lives in src/ as planned.
The notebooks remain the executed record (notebooks/); this script is the
canonical runnable source. It was written for Kaggle (2 x T4, inputs attached):
paths such as /kaggle/input/... and /kaggle/working/... inside are unchanged.
See README.md ("Reproducing the results") for inputs/outputs of this stage.
"""


# ------------------------------------------------------------------------
# # 03 — Family 1: frozen embeddings + linear probes
# 
# **Question:** how good are the representations of each backbone for DR grading, *before* any
# fine-tuning, in-domain (DDR) and under domain shift (Messidor-2, APTOS)?
# 
# **Inputs** (Add Input):
# - output of notebook 01 (cache512/ + manifests/)
# - RETFound-DINOv2 model (`RETFound_dinov2_meh.pth`)
# - optional: RETFound-MAE — any attached `.pth` with "mae" in its name (e.g. `RETFound_mae_meh.pth`)
#   is included automatically
# - optional: output of notebook 02 (`features/classical.npz`) — adds the classical features
#   to the domain-shift analysis
# 
# **Settings:** GPU (T4 or P100) for section 2, internet ON (downloads the DINOv2 and DINOv3 weights). Embeddings found in an attached earlier output of this notebook are reused, so only DINOv3 is extracted when you re-run after adding it.
# If the DINOv3 download is refused (401/403), accept the licence on the Hugging Face page of `timm/vit_large_patch16_dinov3.lvd1689m` and add a Kaggle secret `HF_TOKEN`; the backbone is skipped otherwise.
# Runtime about 45–60 minutes.
# 
# **Backbones** (all ViT-L, 224 px input, ImageNet normalization, as in the RETFound code):
# 
# | name | weights | why it is here |
# |---|---|---|
# | RETFound-DINOv2 | DINOv2 ViT-L/14 + 904K retinal images | main backbone |
# | DINOv2 | DINOv2 ViT-L/14, natural images only | generalist control: same architecture and starting point, no retinal pre-training |
# | RETFound-MAE | MAE ViT-L/16, AlzEye (Moorfields) retinal images (`RETFound_mae_meh`) | same retinal data source as RETFound-DINOv2, different self-supervision (MAE vs DINO) |
# | DINOv3 | DINOv3 ViT-L/16 (RoPE, 4 register tokens), 1.69 billion natural images (`vit_large_patch16_dinov3.lvd1689m`) | newer generalist: same family as DINOv2, larger data, no retinal pre-training; weights under Meta's DINOv3 licence |
# 
# **Pipeline**
# 1. Each cached 512 px image -> 224 px -> frozen backbone -> last-layer tokens (after the final
#    LayerNorm). We save the CLS token and the mean of the patch tokens (1024 + 1024 dims). The
#    RETFound code uses the CLS token by default and the patch mean with `--global_pool`; the DINOv2
#    paper's linear evaluation joins both. Saved once to `embeddings/<backbone>.npz` and reused by
#    the ensemble (Family 2) and CBIR (Family 3) notebooks.
# 2. Linear probe = standardization + multinomial logistic regression with class weights, trained
#    on DDR train; the regularization strength C is chosen on DDR val (QWK). Standardization
#    plays the role of the BatchNorm layer in the MAE / RETFound linear-probe head.
# 3. Evaluation, once: DDR test, Messidor-2, APTOS — QWK, accuracy, balanced accuracy, macro-F1,
#    per-class recall, referable-DR AUC and sensitivity/specificity at a threshold fixed on DDR val,
#    ECE and Brier score. 95% bootstrap CIs (Messidor-2 resampled by patient) and paired bootstrap
#    differences between backbones.
# 4. Pooling ablation (CLS vs patch mean vs both), label efficiency (1%, 10%, 100% of DDR train
#    labels, 3 seeds), a domain probe (can a linear model tell which dataset an image comes
#    from?), and PCA / UMAP maps coloured by grade and by dataset.
# 
# **Output** (/kaggle/working/): `embeddings/*.npz`, `results/*.csv`, `results/*.png`,
# `results/probe_probs.npz`. Commit the CSVs and figures to Git, not the embeddings.
# ------------------------------------------------------------------------


# %% cell 1
import os
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import timm

try:   # optional: a Hugging Face token stored as a Kaggle secret named HF_TOKEN (only needed if the DINOv3 download is refused)
    from kaggle_secrets import UserSecretsClient
    os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass
from timm.layers import resample_abs_pos_embed
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import shutil
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
from sklearn.metrics import (cohen_kappa_score, accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score, roc_curve, confusion_matrix)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
EMB, RESULTS = WORK / "embeddings", WORK / "results"
for d in (EMB, RESULTS):
    d.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")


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
BASE = man.parent.parent
allm = pd.read_csv(man, keep_default_na=False)
allm["abs_path"] = [str(BASE / p) for p in allm["cache_path"]]
assert os.path.exists(allm["abs_path"][0]), "cache512 not found next to manifests/"
y = allm["grade"].astype(int).values
print("notebook 01 output:", BASE, "|", len(allm), "images")

CKPT = {"RETFound-DINOv2": find("RETFound_dinov2_meh.pth"),
        "RETFound-MAE": None}
# any attached MAE checkpoint: prefer RETFound_mae_meh, else RETFound_mae_natureCFP, else any *mae*.pth
for want in ("RETFound_mae_meh.pth", "RETFound_mae_natureCFP.pth"):
    CKPT["RETFound-MAE"] = CKPT["RETFound-MAE"] or find(want)
if CKPT["RETFound-MAE"] is None:
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        hit = [f for f in files if f.endswith(".pth") and "mae" in f.lower()]
        if hit:
            CKPT["RETFound-MAE"] = Path(root) / sorted(hit)[0]
            break
CLASSICAL = find("features/classical.npz")
print("checkpoints:", {k: str(v) if v else "not attached" for k, v in CKPT.items()})
assert CKPT["RETFound-DINOv2"], "attach the RETFound-DINOv2 model (RETFound_dinov2_meh.pth)"
print("classical features (notebook 02):", CLASSICAL or "not attached")

# masks used everywhere
is_ddr = (allm["dataset"] == "ddr").values
TR = is_ddr & (allm["split"] == "train").values
VA = is_ddr & (allm["split"] == "val").values
EVAL_SETS = {
    "DDR test": is_ddr & (allm["split"] == "test").values,
    "DDR test (no dup of train)": is_ddr & (allm["split"] == "test").values & (allm["dup_of_ddr_train"] == 0).values,
    "Messidor-2": (allm["dataset"] == "messidor2").values,
    "APTOS": (allm["dataset"] == "aptos").values,
}


# ------------------------------------------------------------------------
# ## 1. Backbones
# Each loader returns a timm ViT whose `forward_features` gives the normalized last-layer tokens.
# Loading is strict except for pre-training heads (DINO/iBOT heads, MAE decoder), which are dropped.
# ------------------------------------------------------------------------


# %% cell 3
def _clean_state_dict(sd):
    for key in ("teacher", "model", "state_dict"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    out = {}
    for k, v in sd.items():
        k = k.replace("module.", "").replace("backbone.", "")
        k = k.replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2.")
        if k.startswith(("dino_head", "ibot_head", "decoder", "mask_token", "head.", "fc_norm")):
            continue
        out[k] = v
    return out


def _load_into(model, path):
    sd = _clean_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    pe = model.pos_embed
    if sd["pos_embed"].shape != pe.shape:
        grid = model.patch_embed.grid_size
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=grid,
                                                 num_prefix_tokens=model.num_prefix_tokens)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, f"missing keys: {missing[:5]}"
    if unexpected:
        print("  ignored keys:", unexpected[:5])
    return model


def build(name):
    if name == "RETFound-DINOv2":
        m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=False, img_size=224, num_classes=0)
        return _load_into(m, CKPT[name])
    if name == "DINOv2":
        return timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0)
    if name == "RETFound-MAE":
        m = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0)
        return _load_into(m, CKPT[name])
    if name == "DINOv3":       # patch 16: 224 px -> 14 x 14 patches + CLS + 4 register tokens (num_prefix_tokens = 5)
        return timm.create_model("vit_large_patch16_dinov3.lvd1689m", pretrained=True, img_size=224, num_classes=0)
    raise ValueError(name)


BACKBONES = ["RETFound-DINOv2", "DINOv2"] + (["RETFound-MAE"] if CKPT["RETFound-MAE"] else []) + ["DINOv3"]
print("backbones in this run:", BACKBONES)


# ------------------------------------------------------------------------
# ## 2. Extract embeddings (GPU, once per backbone)
# ------------------------------------------------------------------------


# %% cell 5
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class CacheDataset(torch.utils.data.Dataset):
    def __init__(self, paths, size=224):
        self.paths, self.size = list(paths), size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rgb = cv2.cvtColor(cv2.imread(self.paths[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1))


@torch.no_grad()
def extract(model, paths, batch_size=64):
    model.eval().to(DEVICE)
    dl = torch.utils.data.DataLoader(CacheDataset(paths), batch_size=batch_size, shuffle=False,
                                     num_workers=min(4, os.cpu_count()), pin_memory=DEVICE == "cuda")
    cls, mean = [], []
    for i, x in enumerate(dl):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            tok = model.forward_features(x.to(DEVICE, non_blocking=True))
        tok = tok.float()
        cls.append(tok[:, 0].cpu().numpy())
        mean.append(tok[:, model.num_prefix_tokens:].mean(1).cpu().numpy())
        if (i + 1) % 50 == 0:
            print(f"  {(i + 1) * batch_size}/{len(paths)}")
    return np.concatenate(cls), np.concatenate(mean)


for name in list(BACKBONES):
    out = EMB / f"{name}.npz"
    if not out.exists():                         # reuse embeddings from an attached earlier output of this notebook
        old = find(f"embeddings/{name}.npz")
        if old is not None:
            shutil.copy(old, out)
            print(name, "copied from an earlier output:", old)
    if out.exists():
        print(name, "already extracted")
        continue
    t0 = time.time()
    try:
        model = build(name)
    except Exception as e:  # noqa: BLE001  (e.g. no internet for DINOv2)
        print(f"skipping {name}: {e}")
        BACKBONES.remove(name)
        continue
    cls, mean = extract(model, allm["abs_path"])
    np.savez_compressed(out, uid=allm["uid"].values, cls=cls.astype(np.float16), mean=mean.astype(np.float16))
    print(f"{name}: {cls.shape} in {time.time() - t0:.0f}s")
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def load_emb(name, pool="both"):
    z = np.load(EMB / f"{name}.npz", allow_pickle=True)
    assert (z["uid"] == allm["uid"].values).all(), "embedding order does not match the manifest"
    parts = {"cls": [z["cls"]], "mean": [z["mean"]], "both": [z["cls"], z["mean"]]}[pool]
    return np.concatenate(parts, axis=1).astype(np.float32)


# ------------------------------------------------------------------------
# ## 3. Metrics (same definitions as notebook 02, plus calibration and referable sens/spec)
# ------------------------------------------------------------------------


# %% cell 7
LABELS = [0, 1, 2, 3, 4]


def qwk(yt, yp):
    return cohen_kappa_score(yt, yp, weights="quadratic", labels=LABELS)


def ece_score(yt, proba, bins=15):
    conf, pred = proba.max(1), proba.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs((pred[s] == yt[s]).mean() - conf[s].mean())
    return e


def metrics(yt, proba, thr):
    pred = proba.argmax(1)
    ref, pref = (yt >= 2).astype(int), proba[:, 2:].sum(1)
    both = 0 < ref.sum() < len(ref)
    m = {"qwk": qwk(yt, pred), "acc": accuracy_score(yt, pred),
         "bal_acc": balanced_accuracy_score(yt, pred),
         "macro_f1": f1_score(yt, pred, average="macro", labels=LABELS, zero_division=0),
         "auc_referable": roc_auc_score(ref, pref) if both else np.nan,
         "sens_referable": ((pref >= thr) & (ref == 1)).sum() / max(ref.sum(), 1),
         "spec_referable": ((pref < thr) & (ref == 0)).sum() / max((ref == 0).sum(), 1),
         "ece": ece_score(yt, proba),
         "brier": np.mean(np.sum((proba - np.eye(5)[yt]) ** 2, axis=1))}
    for c, r in zip(LABELS, recall_score(yt, pred, labels=LABELS, average=None, zero_division=0)):
        m[f"recall_g{c}"] = r
    return m


def ci_metrics(yt, proba, thr):
    """The subset of metrics that get bootstrap CIs (cheaper than metrics())."""
    pred, ref, pref = proba.argmax(1), (yt >= 2).astype(int), proba[:, 2:].sum(1)
    return {"qwk": qwk(yt, pred),
            "macro_f1": f1_score(yt, pred, average="macro", labels=LABELS, zero_division=0),
            "auc_referable": roc_auc_score(ref, pref) if 0 < ref.sum() < len(ref) else np.nan,
            "sens_referable": ((pref >= thr) & (ref == 1)).sum() / max(ref.sum(), 1),
            "spec_referable": ((pref < thr) & (ref == 0)).sum() / max((ref == 0).sum(), 1)}


def referable_threshold(yt, proba):
    """Youden-optimal threshold on P(grade >= 2), chosen on DDR val only."""
    fpr, tpr, thr = roc_curve((yt >= 2).astype(int), proba[:, 2:].sum(1))
    return float(thr[np.argmax(tpr - fpr)])


def bootstrap_units(sel, n=1000, seed=SEED, by_patient=False):
    """List of index arrays (positions inside `sel`); same resamples are reused for paired tests."""
    rng = np.random.default_rng(seed)
    idx = np.where(sel)[0]
    if by_patient:
        pid = allm["patient_id"].values[idx]
        groups = [np.where(pid == g)[0] for g in pd.unique(pid)]
    else:
        groups = [np.array([i]) for i in range(len(idx))]
    return [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]


CI_KEYS = ["qwk", "macro_f1", "auc_referable", "sens_referable", "spec_referable"]
BOOT = {s: bootstrap_units(sel, by_patient=(s == "Messidor-2")) for s, sel in EVAL_SETS.items()}


# ------------------------------------------------------------------------
# ## 4. Linear probe per backbone (C chosen on DDR val), evaluated once on the test sets
# ------------------------------------------------------------------------


# %% cell 9
C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def probe(C):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=3000, random_state=SEED))


def fit_best(X, train_mask, grid=C_GRID, verbose=True, tag=""):
    best = None
    for C in grid:
        m = probe(C).fit(X[train_mask], y[train_mask])
        s = qwk(y[VA], m.predict_proba(X[VA]).argmax(1))
        if verbose:
            print(f"  {tag} C={C:g}: val QWK {s:.3f}")
        if best is None or s > best[0]:
            best = (s, C, m)
    return best


rows, probs, best_C = [], {}, {}
for name in BACKBONES:
    t0 = time.time()
    X = load_emb(name, "both")
    s, C, model = fit_best(X, TR, tag=name)
    best_C[name] = C
    P = model.predict_proba(X)
    probs[name] = P
    thr = referable_threshold(y[VA], P[VA])
    print(f"-> {name}: C={C:g}, val QWK {s:.3f}, referable threshold {thr:.3f} ({time.time() - t0:.0f}s)")
    for set_name, sel in EVAL_SETS.items():
        point = metrics(y[sel], P[sel], thr)
        boot = pd.DataFrame([ci_metrics(y[sel][b], P[sel][b], thr) for b in BOOT[set_name]])
        row = {"backbone": name, "eval_set": set_name, "n": int(sel.sum()), "C": C, "val_qwk": round(s, 4)}
        for k, v in point.items():
            row[k] = round(float(v), 4)
            if k in CI_KEYS:
                row[f"{k}_ci"] = f"[{boot[k].quantile(.025):.3f}, {boot[k].quantile(.975):.3f}]"
        rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "linear_probe.csv", index=False)
np.savez_compressed(RESULTS / "probe_probs.npz", uid=allm["uid"].values,
                    **{k.replace("-", "_"): v.astype(np.float32) for k, v in probs.items()})
pd.set_option("display.width", 250)
print(res[["backbone", "eval_set", "n", "qwk", "qwk_ci", "bal_acc", "macro_f1",
           "auc_referable", "auc_referable_ci", "sens_referable", "spec_referable", "ece"]].to_string(index=False))
print("\nper-grade recall:")
print(res[["backbone", "eval_set"] + [f"recall_g{c}" for c in LABELS]].to_string(index=False))


# ------------------------------------------------------------------------
# ### Paired comparison: is RETFound-DINOv2 really better than each other backbone?
# Difference in QWK and referable AUC on the *same* bootstrap resamples; if the 95% interval
# excludes 0, the difference is significant.
# ------------------------------------------------------------------------


# %% cell 11
ref_name = "RETFound-DINOv2"
paired = []
for other in [b for b in BACKBONES if b != ref_name]:
    for set_name, sel in EVAL_SETS.items():
        yt, Pa, Pb = y[sel], probs[ref_name][sel], probs[other][sel]
        d = []
        for b in BOOT[set_name]:
            ref = (yt[b] >= 2).astype(int)
            d.append((qwk(yt[b], Pa[b].argmax(1)) - qwk(yt[b], Pb[b].argmax(1)),
                      roc_auc_score(ref, Pa[b][:, 2:].sum(1)) - roc_auc_score(ref, Pb[b][:, 2:].sum(1))))
        d = np.array(d)
        paired.append({"comparison": f"{ref_name} - {other}", "eval_set": set_name,
                       "d_qwk": round(np.nanmean(d[:, 0]), 4),
                       "d_qwk_ci": f"[{np.nanquantile(d[:, 0], .025):.3f}, {np.nanquantile(d[:, 0], .975):.3f}]",
                       "d_auc": round(np.nanmean(d[:, 1]), 4),
                       "d_auc_ci": f"[{np.nanquantile(d[:, 1], .025):.3f}, {np.nanquantile(d[:, 1], .975):.3f}]"})
paired = pd.DataFrame(paired)
paired.to_csv(RESULTS / "linear_probe_paired.csv", index=False)
print(paired.to_string(index=False))


# ------------------------------------------------------------------------
# ### Confusion matrices
# ------------------------------------------------------------------------


# %% cell 13
show_sets = ["DDR test", "Messidor-2", "APTOS"]
fig, axes = plt.subplots(len(BACKBONES), 3, figsize=(11, 3.6 * len(BACKBONES)), squeeze=False)
for r, name in enumerate(BACKBONES):
    for c, set_name in enumerate(show_sets):
        sel = EVAL_SETS[set_name]
        cm = confusion_matrix(y[sel], probs[name][sel].argmax(1), labels=LABELS)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax = axes[r, c]
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "#191919")
        ax.set_xticks(LABELS); ax.set_yticks(LABELS)
        ax.set_xlabel("predicted grade"); ax.set_ylabel("true grade")
        q = res[(res.backbone == name) & (res.eval_set == set_name)]["qwk"].iloc[0]
        ax.set_title(f"{name} — {set_name} (QWK {q:.3f})", fontsize=9)
plt.tight_layout()
plt.savefig(RESULTS / "probe_confusion.png", dpi=110)
plt.show()


# ------------------------------------------------------------------------
# ## 5. Pooling ablation (DDR val QWK): CLS token vs patch mean vs both
# ------------------------------------------------------------------------


# %% cell 15
abl = []
for name in BACKBONES:
    for pool in ("cls", "mean", "both"):
        X = load_emb(name, pool)
        m = probe(best_C[name]).fit(X[TR], y[TR])
        abl.append({"backbone": name, "pooling": pool, "dims": X.shape[1],
                    "val_qwk": round(qwk(y[VA], m.predict_proba(X[VA]).argmax(1)), 4)})
abl = pd.DataFrame(abl)
abl.to_csv(RESULTS / "pooling_ablation.csv", index=False)
print(abl.pivot(index="backbone", columns="pooling", values="val_qwk"))


# ------------------------------------------------------------------------
# ## 6. Label efficiency: 1%, 10%, 100% of DDR train labels (3 seeds for the subsets)
# The standard test of self-supervised features: good representations stay useful with few labels.
# Subsets are stratified by grade with at least one image per grade; C is re-chosen on DDR val.
# ------------------------------------------------------------------------


# %% cell 17
def stratified_subset(frac, seed):
    rng = np.random.default_rng(seed)
    idx = np.where(TR)[0]
    keep = []
    for g in LABELS:
        gi = idx[y[idx] == g]
        keep.extend(rng.choice(gi, max(1, int(round(frac * len(gi)))), replace=False))
    mask = np.zeros(len(y), bool)
    mask[keep] = True
    return mask


eff = []
for name in BACKBONES:
    X = load_emb(name, "both")
    for frac in (0.01, 0.10, 1.0):
        for seed in ((0, 1, 2) if frac < 1 else (0,)):
            if frac < 1:
                mask = stratified_subset(frac, seed)
                _, C, m = fit_best(X, mask, verbose=False)
                P = m.predict_proba(X)
            else:
                mask, C, P = TR, best_C[name], probs[name]
            row = {"backbone": name, "label_frac": frac, "seed": seed, "n_train": int(mask.sum()), "C": C}
            for set_name in ("DDR test", "Messidor-2", "APTOS"):
                sel = EVAL_SETS[set_name]
                row[f"qwk_{set_name}"] = round(qwk(y[sel], P[sel].argmax(1)), 4)
                row[f"auc_{set_name}"] = round(roc_auc_score((y[sel] >= 2).astype(int), P[sel][:, 2:].sum(1)), 4)
            eff.append(row)
    print(name, "done")
eff = pd.DataFrame(eff)
eff.to_csv(RESULTS / "label_efficiency.csv", index=False)
summary = eff.groupby(["backbone", "label_frac"]).agg(
    n_train=("n_train", "first"),
    **{f"{s}_qwk": (f"qwk_{s}", "mean") for s in ("DDR test", "Messidor-2", "APTOS")},
    **{f"{s}_qwk_sd": (f"qwk_{s}", "std") for s in ("DDR test", "Messidor-2", "APTOS")}).round(3)
print(summary.to_string())

# Colours: categorical slots 1-4 of the reference palette (slots 1-3 validated all-pairs; the markers differ too).
BB_COLOR = dict(zip(["RETFound-DINOv2", "DINOv2", "RETFound-MAE", "DINOv3"], ["#257de0", "#f47230", "#00b894", "#f2a600"]))
BB_MARK = dict(zip(["RETFound-DINOv2", "DINOv2", "RETFound-MAE", "DINOv3"], ["o", "s", "^", "D"]))     # marker = second encoding
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, set_name in zip(axes, ("DDR test", "Messidor-2", "APTOS")):
    for name in BACKBONES:
        g = eff[eff.backbone == name].groupby("label_frac")[f"qwk_{set_name}"]
        mu, sd = g.mean(), g.std().fillna(0)
        ax.errorbar(mu.index * 100, mu.values, yerr=sd.values, color=BB_COLOR[name], marker=BB_MARK[name],
                    markersize=8, linewidth=2, capsize=3, label=name)
    ax.set_xscale("log"); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1%", "10%", "100%"])
    ax.set_title(set_name); ax.set_xlabel("DDR train labels used")
    ax.grid(axis="y", color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("QWK (mean ± sd over 3 seeds)")
axes[0].legend(frameon=False)
plt.tight_layout()
plt.savefig(RESULTS / "label_efficiency.png", dpi=110)
plt.show()


# ------------------------------------------------------------------------
# ## 7. Domain probe: do the embeddings encode *which dataset* an image came from?
# A linear classifier predicts the dataset (DDR / Messidor-2 / APTOS) from the embedding,
# 5-fold cross-validated on a balanced sample. Chance = 33%. High accuracy = strong camera/site
# signal in the representation, one likely cause of the external drop.
# ------------------------------------------------------------------------


# %% cell 19
rng = np.random.default_rng(SEED)
dom = allm["dataset"].values
bal_idx = np.concatenate([rng.choice(np.where(dom == d)[0], min(1500, (dom == d).sum()), replace=False)
                          for d in ("ddr", "messidor2", "aptos")])
feats = {name: load_emb(name, "both") for name in BACKBONES}
if CLASSICAL:
    zc = np.load(CLASSICAL, allow_pickle=True)
    if (zc["uid"] == allm["uid"].values).all():
        feats["Classical (nb 02)"] = zc["X"].astype(np.float32)
domain = []
for name, X in feats.items():
    pred = cross_val_predict(probe(1e-2), X[bal_idx], dom[bal_idx],
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    domain.append({"features": name, "dataset_id_bal_acc": round(balanced_accuracy_score(dom[bal_idx], pred), 4)})
domain = pd.DataFrame(domain)
domain.to_csv(RESULTS / "domain_probe.csv", index=False)
print(domain.to_string(index=False))


# ------------------------------------------------------------------------
# ## 8. Maps of the embedding space (PCA and UMAP), coloured by grade and by dataset
# 4,500 images (1,500 per dataset). PCA and UMAP are fitted on these points only, for display.
# ------------------------------------------------------------------------


# %% cell 21
try:
    import umap
    def embed2d(Z):
        return umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=SEED).fit_transform(Z)
    NL = "UMAP"
except ImportError:
    from sklearn.manifold import TSNE
    def embed2d(Z):
        return TSNE(perplexity=30, init="pca", random_state=SEED).fit_transform(Z)
    NL = "t-SNE"

GRADE_COLOR = ["#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # ordinal blue ramp
DS_COLOR = {"ddr": "#257de0", "messidor2": "#f47230", "aptos": "#00b894"}
DS_NAME = {"ddr": "DDR", "messidor2": "Messidor-2", "aptos": "APTOS"}
order = rng.permutation(bal_idx)
for name in BACKBONES:
    Z = StandardScaler().fit_transform(feats[name][order])
    Zp = PCA(50, random_state=SEED).fit_transform(Z)
    maps = {"PCA": Zp[:, :2], NL: embed2d(Zp)}
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for r, (mname, M) in enumerate(maps.items()):
        for g in LABELS:
            s = y[order] == g
            axes[r, 0].scatter(M[s, 0], M[s, 1], s=5, alpha=0.6, color=GRADE_COLOR[g], label=f"grade {g}", linewidths=0)
        for d, col in DS_COLOR.items():
            s = dom[order] == d
            axes[r, 1].scatter(M[s, 0], M[s, 1], s=5, alpha=0.5, color=col, label=DS_NAME[d], linewidths=0)
        axes[r, 0].set_title(f"{name} — {mname}, by grade", fontsize=10)
        axes[r, 1].set_title(f"{name} — {mname}, by dataset", fontsize=10)
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
            ax.legend(markerscale=3, frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / f"map_{name}.png", dpi=100)
    plt.show()

print("done — commit results/*.csv and results/*.png")
