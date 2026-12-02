"""Stage 01 - data pipeline: load DDR/Messidor-2/APTOS, shared crop+resize to a 512px cache,

Extracted verbatim (code cells concatenated in order, markdown cells kept as
banners) from notebooks/01-data-pipeline.ipynb so the pipeline code lives in src/ as planned.
The notebooks remain the executed record (notebooks/); this script is the
canonical runnable source. It was written for Kaggle (2 x T4, inputs attached):
paths such as /kaggle/input/... and /kaggle/working/... inside are unchanged.
See README.md ("Reproducing the results") for inputs/outputs of this stage.
"""


# ------------------------------------------------------------------------
# # 01 — Data pipeline: DDR, Messidor-2, APTOS -> cache, duplicate audit, frozen split, backbone check
# 
# Run on Kaggle with the three datasets and the RETFound model attached as inputs.
# CPU is enough (about 45 minutes). Outputs go to /kaggle/working/:
#   manifests/ddr.csv, messidor2.csv, aptos.csv, all.csv   <- the frozen split; commit to Git
#   cache512/<dataset>/<id>.jpg                            <- preprocessed images
#   reports/class_counts.csv, duplicates.csv, dup_summary.csv, *.png  <- for the report
# 
# Every later notebook reads manifests/all.csv and the cache, never the raw folders.
# cache_path in the manifest is relative to this notebook's output folder.
# ------------------------------------------------------------------------


# %% cell 1
import os, re, glob, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
CACHE = WORK / "cache512"
MANIFESTS = WORK / "manifests"
REPORTS = WORK / "reports"
for d in (CACHE, MANIFESTS, REPORTS):
    d.mkdir(parents=True, exist_ok=True)

CACHE_SIZE = 512          # cached resolution; models resize to 224 later
SEED = 42
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def find_one(pattern, what):
    """Find exactly one path under INPUT_ROOT matching a glob pattern."""
    hits = sorted(INPUT_ROOT.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"{what}: nothing matches {INPUT_ROOT}/{pattern}")
    if len(hits) > 1:
        print(f"[warn] {what}: {len(hits)} matches, using {hits[0]}")
    return hits[0]


def index_images(root):
    """Map lower-case file name -> full path for every image under root."""
    out = {}
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            out[p.name.lower()] = p
    return out


# ------------------------------------------------------------------------
# ## 1. DDR — grading task only, ungradable (grade 5) removed, official split kept
# ------------------------------------------------------------------------


# %% cell 3
ddr_root = find_one("**/DR_grading/train.txt", "DDR train.txt").parent
rows = []
for split in ("train", "valid", "test"):
    txt = ddr_root / f"{split}.txt"
    img_dir = ddr_root / split
    for line in txt.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        name, grade = parts[0], int(parts[1])
        rows.append({
            "dataset": "ddr",
            "image_id": Path(name).stem,
            "path": str(img_dir / name),
            "grade": grade,
            "split": "val" if split == "valid" else split,
            "patient_id": "",          # DDR gives no patient ids; official split is patient-disjoint per authors
        })
ddr_all = pd.DataFrame(rows)
print("DDR rows (incl. ungradable):", len(ddr_all))
print(pd.crosstab(ddr_all["split"], ddr_all["grade"], margins=True))

ddr = ddr_all[ddr_all["grade"] != 5].reset_index(drop=True)
print("\nDDR gradable:", len(ddr), "| removed as ungradable:", len(ddr_all) - len(ddr))


# ------------------------------------------------------------------------
# ## 2. Messidor-2 — Krause adjudicated grades, ungradable removed, patient ids from eye pairs
# ------------------------------------------------------------------------


# %% cell 5
grades_csv = find_one("**/messidor_data.csv", "Messidor-2 grades")
mess_root = grades_csv.parent.parent
img_index = index_images(mess_root)

g = pd.read_csv(grades_csv)
g.columns = [c.strip().lower() for c in g.columns]
print("grade file columns:", list(g.columns))
print("rows:", len(g))

# patient ids from the left;right pairing file (one examination = one patient)
pair_of = {}
pairs_files = sorted(mess_root.rglob("messidor-2.csv"))
if pairs_files:
    for i, line in enumerate(pairs_files[0].read_text().splitlines()):
        toks = [t.strip() for t in re.split(r"[;,\t]", line) if t.strip()]
        toks = [t for t in toks if t.lower().endswith(IMG_EXT)]
        if len(toks) == 2:
            for t in toks:
                pair_of[t.lower()] = f"exam_{i:04d}"
    print("examinations in pairing file:", len(set(pair_of.values())))
else:
    print("[warn] messidor-2.csv not found; patient-level bootstrap will not be possible")

rows, missing = [], []
for _, r in g.iterrows():
    name = str(r["image_id"]).strip()
    p = img_index.get(name.lower())
    if p is None:
        missing.append(name)
        continue
    rows.append({
        "dataset": "messidor2",
        "image_id": Path(name).stem,
        "path": str(p),
        "grade": r["adjudicated_dr_grade"],
        "gradable": r.get("adjudicated_gradable", 1),
        "split": "external",
        "patient_id": pair_of.get(name.lower(), ""),
    })
mess_all = pd.DataFrame(rows)
print("matched to image files:", len(mess_all), "| grade rows with no file:", len(missing), missing[:5])

mess = mess_all[(mess_all["gradable"] == 1) & mess_all["grade"].notna()].copy()
mess["grade"] = mess["grade"].astype(int)
mess = mess.drop(columns="gradable").reset_index(drop=True)
print("Messidor-2 gradable:", len(mess), "| removed:", len(mess_all) - len(mess))
print("images without a patient id:", (mess["patient_id"] == "").sum())
print(mess["grade"].value_counts().sort_index())


# ------------------------------------------------------------------------
# ## 3. APTOS 2019 — all 3,662 labelled images become one external test set
# The mirror's train/valid/test split is ignored: you never train on APTOS.
# ------------------------------------------------------------------------


# %% cell 7
aptos_csv = find_one("**/train_1.csv", "APTOS train_1.csv")
aptos_root = aptos_csv.parent
aptos_index = index_images(aptos_root)

frames = []
for f in ("train_1.csv", "valid.csv", "test.csv"):
    df = pd.read_csv(aptos_root / f)
    df.columns = [c.strip().lower() for c in df.columns]
    df["source_split"] = f.replace(".csv", "")
    frames.append(df)
a = pd.concat(frames, ignore_index=True)
print("APTOS rows:", len(a), "| columns:", list(a.columns))

a["path"] = a["id_code"].map(lambda x: str(aptos_index.get(f"{x}.png".lower(), "")))
print("APTOS rows with no image file:", (a["path"] == "").sum())
aptos = pd.DataFrame({
    "dataset": "aptos",
    "image_id": a["id_code"],
    "path": a["path"],
    "grade": a["diagnosis"].astype(int),
    "split": "external",
    "patient_id": "",
})
aptos = aptos[aptos["path"] != ""].reset_index(drop=True)
print(aptos["grade"].value_counts().sort_index())


# ------------------------------------------------------------------------
# ## 4. One preprocessing function for every dataset
# Read -> RGB -> crop to the fundus -> pad to square -> resize. Cached as JPEG (q=95).
# Later loaders must read the cache with cv2 and convert BGR->RGB, exactly as here.
# ------------------------------------------------------------------------


# %% cell 9
def crop_fundus(rgb, thresh=15):
    """Crop to the fundus disc and pad to a square.
    The background colour is read from the image border, so black, gray and white backgrounds
    all work (some DDR cameras save the fundus on a gray background). The largest connected
    region that differs from the background is the disc; text labels and noise are ignored.
    Everything outside the disc is set to black, so all datasets look the same.
    If no clear disc is found (e.g. a full-frame image), the whole image is kept."""
    h, w = rgb.shape[:2]
    b = max(2, int(0.02 * min(h, w)))
    border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                             rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    scale = 512 / max(h, w)
    small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    mask = (np.abs(small.astype(np.int16) - bg).max(axis=2) > thresh).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x0, y0, x1, y1 = 0, 0, w, h
    if n > 1:
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x, y, bw, bh, area = stats[k]
        if area >= 0.10 * mask.size:
            # disc = convex hull of the largest region (fills dark holes inside the disc)
            cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            disc = np.zeros_like(mask)
            cv2.fillPoly(disc, [cv2.convexHull(np.concatenate(cnts))], 1)
            disc = cv2.erode(disc, np.ones((3, 3), np.uint8))   # drop the anti-aliased rim
            disc = cv2.resize(disc, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            rgb = rgb.copy()
            rgb[~disc] = 0                     # background (any colour) -> black
            x0, y0 = int(x / scale), int(y / scale)
            x1, y1 = min(w, int(np.ceil((x + bw) / scale))), min(h, int(np.ceil((y + bh) / scale)))
    rgb = rgb[y0:y1, x0:x1]
    hh, ww = rgb.shape[:2]
    side = max(hh, ww)
    out = np.zeros((side, side, 3), dtype=rgb.dtype)
    out[(side - hh) // 2:(side - hh) // 2 + hh, (side - ww) // 2:(side - ww) // 2 + ww] = rgb
    return out


def preprocess(path, size=CACHE_SIZE):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"unreadable image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = crop_fundus(rgb)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def _cache_one(args):
    src, dst = args
    if os.path.exists(dst):
        return dst, None
    try:
        rgb = preprocess(src)
        cv2.imwrite(dst, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return dst, None
    except Exception as e:  # noqa: BLE001
        return dst, str(e)


allm = pd.concat([ddr, mess, aptos], ignore_index=True)
allm["uid"] = allm["dataset"] + "/" + allm["image_id"].astype(str)
assert allm["uid"].is_unique, "duplicate ids inside a dataset"
allm["cache_path"] = allm["uid"].map(lambda u: str(CACHE / f"{u}.jpg"))
for ds in allm["dataset"].unique():
    (CACHE / ds).mkdir(parents=True, exist_ok=True)

jobs = list(zip(allm["path"], allm["cache_path"]))
errors = []
with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
    for i, (dst, err) in enumerate(ex.map(_cache_one, jobs, chunksize=32)):
        if err:
            errors.append((dst, err))
        if (i + 1) % 2000 == 0:
            print(f"cached {i + 1}/{len(jobs)}")
print("cache done | errors:", len(errors), errors[:3])
bad = {d for d, _ in errors}
allm = allm[~allm["cache_path"].isin(bad)].reset_index(drop=True)


# Crop check: after cropping, the four corners of every cached image should be black padding.
# Bright corners mean the crop missed the disc (background left in the image).
def _corner_level(p):
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return float(np.median(np.concatenate([img[:24, :24].ravel(), img[:24, -24:].ravel(),
                                           img[-24:, :24].ravel(), img[-24:, -24:].ravel()])))


with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
    corner = np.array(list(ex.map(_corner_level, allm["cache_path"], chunksize=64)))
odd = np.where(corner > 20)[0]
print("cached images whose corners are not black:", len(odd))
print(allm.iloc[odd].groupby("dataset").size())
if len(odd):
    fig, axes = plt.subplots(2, 8, figsize=(20, 5.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, k in zip(axes.flat, np.random.default_rng(SEED).permutation(odd)[:16]):
        ax.imshow(cv2.cvtColor(cv2.imread(allm["cache_path"][k]), cv2.COLOR_BGR2RGB))
        ax.set_title(allm["uid"][k], fontsize=7)
    plt.tight_layout()
    plt.savefig(REPORTS / "crop_check.png", dpi=80)
    plt.show()


# ------------------------------------------------------------------------
# ## 5. Duplicate and leakage audit
# Fingerprint = green channel at 128x128 minus its local mean (vessel and lesion detail only;
# the disc rim is masked out). The 10 strongest patterns shared across the whole collection
# (lighting, camera artifacts, dust) are then projected out, so only detail unique to each
# photo is compared. Normalized correlation between all pairs, horizontal flips included.
# Tested on synthetic fundus images: different photos < 0.20, copies (re-saved, resized,
# brightened, flipped) 0.89-0.98, out-of-focus photos sharing the same dust spots ~0.01.
# 
# A group of more than MAX_GROUP mutually matching images is almost never a real set of copies,
# so such groups are reported as "suspect clusters" (shown below) and not used as duplicates.
# ------------------------------------------------------------------------


# %% cell 11
FP_SIZE, FP_SIGMA, N_SHARED = 128, 3, 10
DUP_THR, FLAG_THR, MAX_GROUP = 0.80, 0.60, 5


def fingerprint(bgr):
    small = cv2.resize(bgr, (FP_SIZE, FP_SIZE), interpolation=cv2.INTER_AREA)
    g = small[:, :, 1].astype(np.float32)
    m = cv2.erode((small.max(axis=2) > 15).astype(np.float32), np.ones((7, 7), np.uint8))
    local_mean = cv2.GaussianBlur(g * m, (0, 0), FP_SIGMA) / (cv2.GaussianBlur(m, (0, 0), FP_SIGMA) + 1e-6)
    hp = (g - local_mean) * m
    if m.sum() > 0:
        hp[m > 0] -= hp[m > 0].mean()
    v = hp.flatten()
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def _fp(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    return fingerprint(bgr), fingerprint(bgr[:, ::-1].copy())


with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
    fps = list(ex.map(_fp, allm["cache_path"], chunksize=64))
V = np.stack([f[0] for f in fps])
VF = np.stack([f[1] for f in fps])
del fps

# project out the patterns shared by the whole collection
rng = np.random.default_rng(SEED)
sample = np.concatenate([V, VF])[rng.permutation(2 * len(V))[:4000]]
_, _, Vt = np.linalg.svd(sample, full_matrices=False)
B = Vt[:N_SHARED]


def unshare(X):
    X = X - (X @ B.T) @ B
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


V, VF = unshare(V), unshare(VF)
print("fingerprints:", V.shape)

pairs = []
n = len(V)
for start in range(0, n, 1000):
    blk = V[start:start + 1000]
    for other, flipped in ((V, False), (VF, True)):
        corr = blk @ other.T
        ii, jj = np.where(corr >= FLAG_THR)
        for i, j in zip(ii + start, jj):
            if i != j and (flipped or i < j):
                pairs.append((min(i, j), max(i, j), float(corr[i - start, j]), flipped))
dup = (pd.DataFrame(pairs, columns=["i", "j", "corr", "flipped"])
       .sort_values("corr", ascending=False).drop_duplicates(["i", "j"]).reset_index(drop=True))
print("pairs by correlation band:")
print(pd.cut(dup["corr"], [FLAG_THR, 0.70, 0.80, 0.90, 0.95, 1.001]).value_counts().sort_index())

# groups of mutually matching images (connected components over pairs >= DUP_THR)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
strong = dup[dup["corr"] >= DUP_THR]
A = coo_matrix((np.ones(len(strong)), (strong["i"], strong["j"])), shape=(n, n))
_, group = connected_components(A, directed=False)
gsize = np.bincount(group)[group].copy()
in_pair = np.zeros(n, bool)
in_pair[np.r_[strong["i"], strong["j"]].astype(int)] = True
gsize[~in_pair] = 1
allm["dup_group_size"] = gsize
suspect = gsize > MAX_GROUP

for side in ("i", "j"):
    for col in ("uid", "dataset", "split", "grade"):
        dup[f"{col}_{side}"] = allm[col].values[dup[side].values]
dup["duplicate"] = (dup["corr"] >= DUP_THR) & ~suspect[dup["i"]] & ~suspect[dup["j"]]
dup["suspect_cluster"] = (dup["corr"] >= DUP_THR) & (suspect[dup["i"]] | suspect[dup["j"]])
dup["grade_conflict"] = dup["grade_i"] != dup["grade_j"]
dup["kind"] = np.where(dup["dataset_i"] == dup["dataset_j"], "within_" + dup["dataset_i"], "cross_dataset")
dup.drop(columns=["i", "j"]).to_csv(REPORTS / "duplicates.csv", index=False)

d = dup[dup["duplicate"]]
summary = d.groupby("kind").agg(pairs=("kind", "size"), grade_conflicts=("grade_conflict", "sum"))
summary.to_csv(REPORTS / "dup_summary.csv")
print(f"\nduplicate pairs (corr >= {DUP_THR}, groups of <= {MAX_GROUP} images):")
print(summary)
print("\nimages in suspect clusters (> MAX_GROUP mutual matches):", int(suspect.sum()))
if suspect.any():
    print(allm[suspect].groupby(["dataset", "split"]).size())
# Sanity check: a published audit of APTOS 2019 reports about 221 duplicate pairs, 52 with
# conflicting grades. within_aptos should land in that range.

# leakage flag: an evaluation image that duplicates a DDR training image
is_train = ((allm["dataset"] == "ddr") & (allm["split"] == "train")).values
leak = set()
for i, j in zip(d["i"], d["j"]):
    if is_train[i] and not is_train[j]:
        leak.add(j)
    elif is_train[j] and not is_train[i]:
        leak.add(i)
allm["dup_of_ddr_train"] = 0
allm.loc[sorted(leak), "dup_of_ddr_train"] = 1
print("\nevaluation images that duplicate a DDR training image:")
print(allm[allm["dup_of_ddr_train"] == 1].groupby(["dataset", "split"]).size())


# ------------------------------------------------------------------------
# ### Visual check — send these two figures back
# dup_pairs_check.png: random pairs per correlation band. Above 0.80 they should be the same photo.
# suspect_clusters.png: images from the largest suspect cluster (if any).
# ------------------------------------------------------------------------


# %% cell 13
bands = [(0.90, 1.01), (0.80, 0.90), (0.70, 0.80), (0.60, 0.70)]
fig, axes = plt.subplots(len(bands) * 2, 6, figsize=(18, 6 * len(bands)))
for ax in axes.flat:
    ax.axis("off")
for b, (lo, hi) in enumerate(bands):
    sub = dup[(dup["corr"] >= lo) & (dup["corr"] < hi) & ~dup["suspect_cluster"]]
    pick = sub.iloc[rng.permutation(len(sub))[:6]]
    for c in range(len(pick)):
        row = pick.iloc[c]
        for r, side in enumerate(("i", "j")):
            img = cv2.imread(str(CACHE / f"{row[f'uid_{side}']}.jpg"))
            axes[2 * b + r, c].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[2 * b + r, c].set_title(f"{row[f'uid_{side}']} g{row[f'grade_{side}']}", fontsize=7)
        axes[2 * b, c].text(0, -60, f"[{lo:.2f}-{min(hi, 1):.2f}] corr {row['corr']:.3f}"
                            f"{' flip' if row['flipped'] else ''}", fontsize=9, color="red")
plt.tight_layout()
plt.savefig(REPORTS / "dup_pairs_check.png", dpi=80)
plt.show()

if suspect.any():
    biggest = pd.Series(group[suspect]).value_counts().index[0]
    members = np.where(group == biggest)[0]
    print("largest suspect cluster:", len(members), "images")
    fig, axes = plt.subplots(2, 8, figsize=(20, 5.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, k in zip(axes.flat, rng.permutation(members)[:16]):
        ax.imshow(cv2.cvtColor(cv2.imread(allm["cache_path"][k]), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{allm['uid'][k]} g{allm['grade'][k]}", fontsize=7)
    plt.tight_layout()
    plt.savefig(REPORTS / "suspect_clusters.png", dpi=80)
    plt.show()


# ------------------------------------------------------------------------
# ## 6. Save manifests (commit these files to Git; they define the frozen split)
# ------------------------------------------------------------------------


# %% cell 15
# cache_path is stored relative to this notebook's output folder ("cache512/ddr/xxx.jpg"),
# so the manifest works wherever the output is attached later.
cols = ["uid", "dataset", "image_id", "split", "grade", "patient_id",
        "dup_of_ddr_train", "dup_group_size", "cache_path", "path"]
allm = allm[cols]
allm["referable"] = (allm["grade"] >= 2).astype(int)
allm["vtdr"] = (allm["grade"] >= 3).astype(int)
out = allm.copy()
out["cache_path"] = out["uid"].map(lambda u: f"cache512/{u}.jpg")
for ds, df in out.groupby("dataset"):
    df.to_csv(MANIFESTS / f"{ds}.csv", index=False)
out.to_csv(MANIFESTS / "all.csv", index=False)

counts = pd.crosstab([allm["dataset"], allm["split"]], allm["grade"], margins=True)
counts.to_csv(REPORTS / "class_counts.csv")
print(counts)


# ------------------------------------------------------------------------
# ## 7. EDA figures for the report
# ------------------------------------------------------------------------


# %% cell 17
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (ds, df) in zip(axes, allm.groupby("dataset")):
    vc = df["grade"].value_counts().sort_index()
    ax.bar(vc.index.astype(str), vc.values)
    ax.set_title(f"{ds} (n={len(df)})")
    ax.set_xlabel("ICDR grade")
    for x, y in zip(vc.index.astype(str), vc.values):
        ax.text(x, y, str(y), ha="center", va="bottom", fontsize=8)
axes[0].set_ylabel("images")
plt.tight_layout()
plt.savefig(REPORTS / "class_distribution.png", dpi=150)

rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(3, 5, figsize=(15, 9))
for r, (ds, df) in enumerate(allm.groupby("dataset")):
    for g_ in range(5):
        ax = axes[r, g_]
        sub = df[df["grade"] == g_]
        ax.axis("off")
        if len(sub):
            p = sub["cache_path"].values[rng.integers(len(sub))]
            ax.imshow(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{ds} · grade {g_}", fontsize=9)
plt.tight_layout()
plt.savefig(REPORTS / "samples_per_grade.png", dpi=120)
print("figures saved to", REPORTS)


# ------------------------------------------------------------------------
# ## 8. Backbone check — does RETFound_dinov2_meh.pth load into a ViT-L/14?
# Prints missing/unexpected keys. "missing: 0" (or only head keys) means the weights loaded.
# If many keys are missing, paste the printed output back to Claude.
# ------------------------------------------------------------------------


# %% cell 19
import torch, timm
from timm.layers import resample_abs_pos_embed

ckpt_path = find_one("**/RETFound_dinov2_meh.pth", "RETFound checkpoint")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print("top-level keys:", list(ckpt.keys())[:10] if isinstance(ckpt, dict) else type(ckpt))
for k in ("teacher", "model", "state_dict"):
    if isinstance(ckpt, dict) and k in ckpt and isinstance(ckpt[k], dict):
        ckpt = ckpt[k]
        print("using sub-dict:", k)
        break

sd = {}
for k, v in ckpt.items():
    k = k.replace("module.", "").replace("backbone.", "")
    k = k.replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2.")
    sd[k] = v

model = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=False, img_size=224, num_classes=0)
if "pos_embed" in sd and sd["pos_embed"].shape != model.pos_embed.shape:
    print("resampling pos_embed", tuple(sd["pos_embed"].shape), "->", tuple(model.pos_embed.shape))
    sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=(16, 16), num_prefix_tokens=1)
res = model.load_state_dict(sd, strict=False)
print("missing:", len(res.missing_keys), res.missing_keys[:10])
print("unexpected:", len(res.unexpected_keys), res.unexpected_keys[:10])

model.eval()
with torch.no_grad():
    feat = model(torch.zeros(1, 3, 224, 224))
print("embedding shape:", tuple(feat.shape))   # expect (1, 1024)
