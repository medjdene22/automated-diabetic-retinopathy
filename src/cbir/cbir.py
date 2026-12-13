"""Stage 06 - Family 3 CBIR: retrieval metrics, metric head, k-NN vote, hashing, demo index.

Extracted verbatim (code cells concatenated in order, markdown cells kept as
banners) from notebooks/06-cbir.ipynb so the pipeline code lives in src/ as planned.
The notebooks remain the executed record (notebooks/); this script is the
canonical runnable source. It was written for Kaggle (2 x T4, inputs attached):
paths such as /kaggle/input/... and /kaggle/working/... inside are unchanged.
See README.md ("Reproducing the results") for inputs/outputs of this stage.
"""


# ------------------------------------------------------------------------
# # 06 — Family 3: content-based image retrieval (CBIR) of similar graded fundus images
# 
# **Task.** Given a query fundus photo, return the *k* most similar DDR training images with their DR grades.
# This is the "specialized module" of the course and the "similar cases" part of the demo.
# 
# **Inputs** (Add Input), GPU recommended (T4 x2 or P100), CPU works but skips the fine-tuned features:
# notebook 01 (manifest), notebook 03 (frozen embeddings), notebook 02 (classical features, optional),
# notebook 04 output of the fine-tuned run `DINOv2_ce_img336` (for its `best_fp16.pt`; optional),
# notebook 05 output (only to print the linear-probe numbers next to the retrieval-as-classification ones; optional).
# 
# **Design.**
# * **Database** = DDR train images (6,260). Queries: DDR val (used for every choice), DDR test without the 11
#   images that duplicate a train image (in-domain), Messidor-2 and APTOS (cross-domain). Test and external images are never
#   in the database. The index that the demo will use (train + val) is saved at the end and evaluated once as a database-size check.
# * **Similarity** = cosine, exact search with FAISS `IndexFlatIP` on L2-normalised vectors (6k vectors: milliseconds,
#   no approximate index needed).
# * **Representations** compared: classical descriptors (notebook 02), frozen RETFound-DINOv2 / DINOv2 / RETFound-MAE
#   embeddings (notebook 03), and the penultimate features of the fine-tuned DINOv2 at 336 px (notebook 04, best seed on DDR val).
# * **Processing** compared on each representation: raw cosine; centred on the database mean; PCA-whitening (128 dims);
#   per-dataset centring (subtracts the mean of each *unlabelled* query dataset: transductive, it tests how much of the domain shift is
#   a global offset); and a **metric head** (MLP to 128 dims trained on DDR train only with an ordinal triplet loss whose margin grows
#   with the grade distance, 3 seeds, best seed on DDR val).
# * **Relevance** is ordinal: P@k and mAP@10 count same grade only; P@10 referable counts same referable status (grade >= 2);
#   nDCG@10 uses graded gains (2 same grade, 1 one grade apart, 0 otherwise); mean grade error of the top 10.
#   AP@10 is normalised by min(10, number of database images with the query's grade).
# * **Extras:** weighted k-NN vote as a classifier (compared with the linear probe), per-grade mAP, ITQ binary hashing
#   (32 to 256 bits), database-size curve, query galleries, and the saved index for the demo.
# 
# Everything is chosen on DDR val; bootstrap 95% intervals use 1,000 resamples (Messidor-2 by patient) shared by all configurations,
# so differences between configurations are paired.
# ------------------------------------------------------------------------


# %% cell 1
import os, sys, json, time, math, subprocess, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
SEED = 42
rng_global = np.random.default_rng(SEED)
torch.manual_seed(SEED)
DEBUG = os.environ.get("CBIR_DEBUG", "0") == "1"          # CPU test with a tiny ViT and tiny epochs
FT_RUN = os.environ.get("FT_RUN", "DINOv2_ce_img336")      # fine-tuned run used for the fine-tuned representation
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
RES, EMB_DIR, IDX_DIR, FIG = WORK / "results", WORK / "embeddings", WORK / "cbir_index", WORK / "reports"
for d in (RES, EMB_DIR, IDX_DIR, FIG):
    d.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_GPU = torch.cuda.device_count()
try:
    import faiss
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"], check=False)
    try:
        import faiss
    except ImportError:
        faiss = None
print("device:", DEV, "| GPUs:", N_GPU, "| faiss:", faiss.__version__ if faiss else "missing -> numpy exact search", "| debug:", DEBUG)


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
N = len(allm)
y = allm["grade"].astype(int).values
is_ddr = (allm["dataset"] == "ddr").values
split = allm["split"].values
dup = (allm["dup_of_ddr_train"] == 1).values
DB = np.where(is_ddr & (split == "train"))[0]                      # the retrieval database
Q = {"DDR val": np.where(is_ddr & (split == "val") & ~dup)[0],     # tuning queries
     "DDR test": np.where(is_ddr & (split == "test") & ~dup)[0],   # in-domain queries (duplicates of train removed)
     "Messidor-2": np.where((allm["dataset"] == "messidor2").values)[0],
     "APTOS": np.where((allm["dataset"] == "aptos").values)[0]}
SETS = list(Q)
EVAL = SETS[1:]
print("database:", len(DB), "| queries:", {k: len(v) for k, v in Q.items()}, "| grades in database:", np.bincount(y[DB], minlength=5))


# ------------------------------------------------------------------------
# ## 1. Representations
# The fine-tuned representation needs a GPU once (about 10 minutes for 17,928 images at 336 px); the vectors are saved in
# `embeddings/FT-<backbone>-<size>.npz` (e.g. `FT-DINOv2-336.npz`), so a later run can attach that output and skip this step.
# ------------------------------------------------------------------------


# %% cell 3
REPS = {}


def load_emb(name):
    p = find(f"embeddings/{name}.npz")
    if not p:
        return None
    z = np.load(p, allow_pickle=True)
    assert (z["uid"] == allm["uid"].values).all(), f"{name}: order differs from the manifest"
    return z


pc = find("features/classical.npz")
if pc:
    zc = np.load(pc, allow_pickle=True)
    assert (zc["uid"] == allm["uid"].values).all()
    Xc = zc["X"].astype(np.float32)
    DB_ = np.where(is_ddr & (split == "train"))[0]
    REPS["Classical descriptors"] = StandardScaler().fit(Xc[DB_]).transform(Xc).astype(np.float32)   # standardised on DDR train
for b in ("RETFound-DINOv2", "DINOv2", "RETFound-MAE", "DINOv3"):
    z = load_emb(b)
    if z is not None:
        REPS[f"Frozen {b}"] = np.concatenate([z["cls"], z["mean"]], axis=1).astype(np.float32)


def run_parts(run):
    """'DINOv3_ce_img336' -> ('DINOv3', 336); 'DINOv2_ce' -> ('DINOv2', 224)."""
    import re
    m = re.match(r"^(.*?)_(?:ce|mse|coral)(?:_img(\d+))?", run)
    return (m.group(1), int(m.group(2) or 224)) if m else (run, 224)


FT_BB, FT_PX = run_parts(FT_RUN)
FT_LABEL = f"Fine-tuned {FT_BB} {FT_PX} px"             # 'Fine-tuned DINOv2 336 px' for the default run
FT_FILE = f"FT-{FT_BB}-{FT_PX}"


def timm_arch(run, info):
    """Architecture of a fine-tuned checkpoint (timm name without pretrained tag) and the kwargs that rebuild it."""
    v3 = str(info.get("timm_arch", "")).endswith("dinov3") or run_parts(run)[0] == "DINOv3"
    if DEBUG or info.get("debug"):
        return ("vit_small_patch16_dinov3" if v3 else "vit_small_patch14_dinov2"), v3
    return ("vit_large_patch16_dinov3" if v3 else "vit_large_patch14_dinov2.lvd142m"), v3


def extract_finetuned():
    """Penultimate features (mean of patch tokens, what the classifier head saw) of the best fine-tuned seed."""
    import timm, cv2
    runs = []
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "best_fp16.pt" in files and Path(root).parent.name == FT_RUN:
            info = json.loads((Path(root) / "done.json").read_text()) if (Path(root) / "done.json").exists() else {}
            runs.append((info.get("best_val_qwk", -1), Path(root)))
    if not runs:
        return None, "no best_fp16.pt found for " + FT_RUN
    runs.sort(key=lambda t: -t[0])
    val_q, rdir = runs[0]                                     # seed chosen on DDR val QWK
    info = json.loads((rdir / "done.json").read_text()) if (rdir / "done.json").exists() else {}
    img = int(info.get("img_size", 224))
    name, v3 = timm_arch(FT_RUN, info)
    kw = {} if v3 else {"fc_norm": False}                  # DINOv3 (Eva class) already keeps the final norm before pooling
    model = timm.create_model(name, pretrained=False, img_size=img, num_classes=0, global_pool="avg", **kw)
    sd = torch.load(rdir / "best_fp16.pt", map_location="cpu")
    sd = {k[len("backbone."):]: v.float() for k, v in sd.items() if k.startswith("backbone.")}
    model.load_state_dict(sd, strict=True)
    model = model.to(DEV).eval()
    use_amp = DEV == "cuda"
    net = nn.DataParallel(model) if N_GPU > 1 else model
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    paths = [str(BASE / p) for p in allm["cache_path"]]

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            rgb = cv2.cvtColor(cv2.imread(paths[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (img, img), interpolation=cv2.INTER_AREA)
            return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()

    dl = torch.utils.data.DataLoader(DS(), batch_size=(64 if img <= 224 else 24) * max(N_GPU, 1), shuffle=False,
                                     num_workers=min(4, os.cpu_count()), pin_memory=DEV == "cuda")
    out, t0 = [], time.time()
    with torch.no_grad():
        for i, xb in enumerate(dl):
            xb = (xb.float() / 255.0 - mean) / std
            with torch.autocast(DEV, dtype=torch.float16, enabled=use_amp):
                f = net(xb.to(DEV))
            out.append(f.float().cpu().numpy())
            if i % 50 == 0:
                print(f"  extracted {min((i + 1) * dl.batch_size, N)}/{N} ({time.time() - t0:.0f}s)")
    feats = np.concatenate(out).astype(np.float32)
    np.savez_compressed(EMB_DIR / f"{FT_FILE}.npz", uid=allm["uid"].values, feat=feats.astype(np.float16),
                        source=str(rdir), val_qwk=val_q, img_size=img)
    del model, net
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return feats, f"seed dir {rdir.name} (DDR val QWK {val_q:.4f}), {img} px"


z = load_emb(FT_FILE)
if z is not None:
    REPS[FT_LABEL] = z["feat"].astype(np.float32)
    print("fine-tuned features loaded from a previous run")
elif DEV == "cuda" or DEBUG:
    feats, msg = extract_finetuned()
    print("fine-tuned features:", msg)
    if feats is not None:
        REPS[FT_LABEL] = feats
else:
    print("no GPU: the fine-tuned representation is skipped (attach a previous output of this notebook to reuse its features)")
print({k: v.shape for k, v in REPS.items()})


# ------------------------------------------------------------------------
# ## 2. Retrieval metrics (per query, so that bootstrap and paired differences are cheap)
# ------------------------------------------------------------------------


# %% cell 5
K_MAX = 50
GAIN = lambda qg, ng: np.where(ng == qg[:, None], 2.0, np.where(np.abs(ng - qg[:, None]) == 1, 1.0, 0.0))
DISC = 1.0 / np.log2(np.arange(10) + 2)


def per_query_metrics(idx, qg, dbg):
    """idx: (nq, >=10) database positions of the top neighbours; qg: query grades; dbg: database grades."""
    ng = dbg[idx[:, :10]]
    rel = (ng == qg[:, None]).astype(np.float64)
    cum = np.cumsum(rel, 1)
    prec = cum / (np.arange(10) + 1)
    n_rel = np.array([(dbg == g).sum() for g in range(5)])[qg]
    ap = (prec * rel).sum(1) / np.minimum(10, np.maximum(n_rel, 1))
    gain = GAIN(qg, ng)
    dcg = (gain * DISC).sum(1)
    cnt = np.bincount(dbg, minlength=5)
    ideal = np.zeros(5)
    for g in range(5):                                       # best possible list for a query of grade g
        gl = [2.0] * cnt[g] + [1.0] * ((cnt[g - 1] if g > 0 else 0) + (cnt[g + 1] if g < 4 else 0))
        ideal[g] = (np.array((gl + [0.0] * 10)[:10]) * DISC).sum()
    return {"P@1": rel[:, 0], "P@5": rel[:, :5].mean(1), "P@10": rel.mean(1), "mAP@10": ap,
            "P@10 referable": ((ng >= 2) == (qg[:, None] >= 2)).mean(1),
            "nDCG@10": dcg / ideal[qg], "grade error@10": np.abs(ng - qg[:, None]).mean(1)}


METRICS = ["P@1", "P@5", "P@10", "mAP@10", "P@10 referable", "nDCG@10", "grade error@10"]


def search(Zq, Zdb, k=K_MAX):
    Zq, Zdb = np.ascontiguousarray(Zq, dtype=np.float32), np.ascontiguousarray(Zdb, dtype=np.float32)
    k = min(k, len(Zdb))
    if faiss is not None:
        index = faiss.IndexFlatIP(Zdb.shape[1])
        index.add(Zdb)
        s, i = index.search(Zq, k)
        return i, s
    idx, sims = [], []
    for a in range(0, len(Zq), 512):
        S = Zq[a:a + 512] @ Zdb.T
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        ts = np.take_along_axis(S, top, 1)
        o = np.argsort(-ts, 1)
        idx.append(np.take_along_axis(top, o, 1)); sims.append(np.take_along_axis(ts, o, 1))
    return np.concatenate(idx), np.concatenate(sims)


# exact-search sanity check against brute force
_a, _b = np.random.default_rng(0).normal(size=(20, 16)), np.random.default_rng(1).normal(size=(300, 16))
_a /= np.linalg.norm(_a, axis=1, keepdims=True); _b /= np.linalg.norm(_b, axis=1, keepdims=True)
assert (search(_a, _b, 10)[0] == np.argsort(-(_a @ _b.T), 1)[:, :10]).all()


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


# bootstrap resamples shared by every configuration (Messidor-2 resampled by patient)
def boot_lists(q_idx, by_patient, B=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(q_idx)
    if by_patient:
        pid = allm["patient_id"].values[q_idx]
        groups = [np.where(pid == g)[0] for g in pd.unique(pid)]
    else:
        groups = [np.array([i]) for i in range(n)]
    return [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]


BOOT = {s: boot_lists(Q[s], s == "Messidor-2") for s in SETS}
BCNT = {s: np.stack([np.bincount(b, minlength=len(Q[s])) for b in BOOT[s]]).astype(np.float32) for s in SETS}
BSIZE = {s: BCNT[s].sum(1) for s in SETS}


def boot_mean(arr, s):
    return (BCNT[s] @ arr.astype(np.float32)) / BSIZE[s]


def ci(arr, s):
    m = boot_mean(arr, s)
    return float(arr.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


# ------------------------------------------------------------------------
# ## 3. Processing variants and the metric head
# ------------------------------------------------------------------------


# %% cell 7
def fit_views(X, proc):
    """Returns Z (N, d) for all images; every statistic is fitted on the database (DDR train) only,
    except 'dataset-centred', which uses the mean of each unlabelled dataset."""
    mu = X[DB].mean(0)
    if proc == "raw":
        return l2(X)
    if proc == "centred":
        return l2(X - mu)
    if proc == "PCA-whitened":
        p = PCA(128, whiten=True, random_state=SEED).fit(X[DB] - mu)
        return l2(p.transform(X - mu).astype(np.float32))
    if proc == "dataset-centred":
        Z = np.empty_like(X)
        for ds in allm["dataset"].unique():
            m = (allm["dataset"] == ds).values
            Z[m] = X[m] - (X[DB].mean(0) if ds == "ddr" else X[m].mean(0))
        return l2(Z)
    raise ValueError(proc)


HEAD_CFG = dict(dim=128, hidden=512, K=16, iters=60, epochs=30 if not DEBUG else 3, lr=1e-3, wd=1e-2, margin=0.15, seeds=3)


class Head(nn.Module):
    def __init__(self, d_in, d_hidden=HEAD_CFG["hidden"], d_out=HEAD_CFG["dim"]):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def ordinal_triplet(z, g, margin):
    """Batch-hard triplets with a margin that grows with the grade distance.
    For each anchor: hardest positive (farthest same grade) vs the nearest sample of every other grade c,
    required gap: d(a, n_c) >= d(a, p) + margin * |grade(a) - c|  (cosine distance)."""
    d = 1.0 - z @ z.T
    same = g[:, None] == g[None, :]
    pos = same & ~torch.eye(len(g), dtype=torch.bool, device=z.device)
    dp = d.masked_fill(~pos, -1.0).max(1).values
    total, count = z.new_zeros(()), z.new_zeros(())
    for c in range(5):
        mc = g == c
        if mc.sum() == 0:
            continue
        dn = d[:, mc].min(1).values
        gap = (g - c).abs().float()
        valid = gap > 0
        total = total + (F.relu(dp - dn + margin * gap) * valid).sum()
        count = count + valid.sum()
    return total / count.clamp(min=1)


def train_head(X, seed, log=False):
    """Trains on DDR train only; early stopping on DDR val nDCG@10 (val queries against the train database)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sc = StandardScaler().fit(X[DB])
    Xs = torch.tensor(sc.transform(X).astype(np.float32), device=DEV)
    head = Head(X.shape[1]).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=HEAD_CFG["lr"], weight_decay=HEAD_CFG["wd"])
    total = HEAD_CFG["epochs"] * HEAD_CFG["iters"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=HEAD_CFG["lr"], total_steps=total, pct_start=0.1)
    by_grade = [DB[y[DB] == c] for c in range(5)]
    best, best_state = (-1, None), None
    vq = Q["DDR val"]

    def val_score():
        head.eval()
        with torch.no_grad():
            Z = head(Xs).cpu().numpy()
        head.train()
        i, _ = search(Z[vq], Z[DB], 10)
        return per_query_metrics(i, y[vq], y[DB])["nDCG@10"].mean()

    for ep in range(HEAD_CFG["epochs"]):
        for _ in range(HEAD_CFG["iters"]):
            b = np.concatenate([rng.choice(ix, HEAD_CFG["K"], replace=len(ix) < HEAD_CFG["K"]) for ix in by_grade])
            z = head(Xs[b])
            loss = ordinal_triplet(z, torch.tensor(y[b], device=DEV), HEAD_CFG["margin"])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (ep + 1) % 3 == 0 or ep == HEAD_CFG["epochs"] - 1:
            v = val_score()
            if v > best[0]:
                best, best_state = (v, ep), {k: t.detach().clone() for k, t in head.state_dict().items()}
            if log:
                print(f"    epoch {ep + 1:2d} loss {loss.item():.3f} val nDCG@10 {v:.4f}")
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        Z = head(Xs).cpu().numpy()
    return Z, dict(val_ndcg=best[0], epoch=best[1] + 1, state=best_state, scaler=sc)


# ------------------------------------------------------------------------
# ## 4. Evaluate every configuration (representation x processing)
# Searches are stored (top 50) so that the k-NN classifier, the galleries and the checks reuse them.
# ------------------------------------------------------------------------


# %% cell 9
PROCS = ["raw", "centred", "PCA-whitened", "dataset-centred", "metric head"]
PQ, SEARCH, ZALL, HEADINFO, seed_rows = {}, {}, {}, {}, []


def evaluate_config(rep, proc, Z):
    ZALL[(rep, proc)] = Z
    PQ[(rep, proc)], SEARCH[(rep, proc)] = {}, {}
    for s in SETS:
        i, sims = search(Z[Q[s]], Z[DB])
        SEARCH[(rep, proc)][s] = (i, sims)
        PQ[(rep, proc)][s] = per_query_metrics(i, y[Q[s]], y[DB])


t0 = time.time()
for rep, X in REPS.items():
    for proc in PROCS:
        if proc != "metric head":
            evaluate_config(rep, proc, fit_views(X, proc))
        else:
            cand = []
            for sd in range(HEAD_CFG["seeds"]):
                Z, info = train_head(X, SEED + sd)
                cand.append((info["val_ndcg"], sd, Z, info))
                for s in SETS:
                    i, _ = search(Z[Q[s]], Z[DB], 10)
                    m = per_query_metrics(i, y[Q[s]], y[DB])
                    seed_rows.append({"representation": rep, "head_seed": sd, "eval_set": s,
                                      **{k: float(v.mean()) for k, v in m.items()}})
            cand.sort(key=lambda t: -t[0])                    # best head seed chosen on DDR val
            _, sd, Z, info = cand[0]
            HEADINFO[rep] = info | {"seed": sd}
            evaluate_config(rep, proc, Z)
    print(f"{rep}: done ({time.time() - t0:.0f}s)")
pd.DataFrame(seed_rows).to_csv(RES / "cbir_head_seeds.csv", index=False)

# random-ranking reference
rr = np.random.default_rng(SEED)
PQ[("Random ranking", "-")] = {s: per_query_metrics(rr.integers(0, len(DB), (len(Q[s]), 10)), y[Q[s]], y[DB]) for s in SETS}

# long table with bootstrap intervals
rows = []
for (rep, proc), d in PQ.items():
    for s in SETS:
        for m in METRICS:
            v, lo, hi = ci(d[s][m], s)
            rows.append({"representation": rep, "processing": proc, "eval_set": s, "metric": m, "value": v, "ci_lo": lo, "ci_hi": hi, "n_queries": len(Q[s])})
long = pd.DataFrame(rows)
long.to_csv(RES / "cbir_main.csv", index=False)
wide = long[long.metric.isin(["nDCG@10", "mAP@10"])].pivot_table(index=["representation", "processing"], columns=["metric", "eval_set"], values="value")
pd.set_option("display.width", 250, "display.max_columns", 40)
print("\nnDCG@10 and mAP@10 (value; intervals are in results/cbir_main.csv):")
print(wide.round(3).to_string())


# ------------------------------------------------------------------------
# ### Choice of the best configuration (DDR val only) and paired comparisons
# ------------------------------------------------------------------------


# %% cell 11
val_tab = long[(long.eval_set == "DDR val") & (long.metric == "nDCG@10") & (long.representation != "Random ranking")]
best_row = val_tab.sort_values("value", ascending=False).iloc[0]
BEST = (best_row.representation, best_row.processing)
print("best configuration on DDR val (nDCG@10 {:.3f}):".format(best_row.value), BEST)

pairs = []


def paired(a, b, group):
    for s in EVAL:
        for m in ("nDCG@10", "mAP@10"):
            d = boot_mean(PQ[a][s][m] - PQ[b][s][m], s)
            lo, hi = np.quantile(d, [.025, .975])
            pairs.append({"group": group, "model": " | ".join(a), "reference": " | ".join(b), "eval_set": s, "metric": m,
                          "d": float((PQ[a][s][m] - PQ[b][s][m]).mean()), "ci": f"[{lo:.3f}, {hi:.3f}]", "significant": bool(lo > 0 or hi < 0)})


for rep in REPS:
    for proc in PROCS[1:]:
        paired((rep, proc), (rep, "raw"), "processing vs raw cosine")
ref_rep = "Frozen RETFound-DINOv2" if "Frozen RETFound-DINOv2" in REPS else list(REPS)[0]
for rep in REPS:
    if rep != ref_rep:
        paired((rep, "raw"), (ref_rep, "raw"), f"representation vs {ref_rep} (raw cosine)")
for rep in REPS:
    paired(BEST, (rep, "raw"), "best configuration vs each raw representation")
pairs = pd.DataFrame(pairs)
pairs.to_csv(RES / "cbir_paired.csv", index=False)
print(pairs[(pairs.group == "processing vs raw cosine") & (pairs.metric == "nDCG@10")].to_string(index=False))


# ------------------------------------------------------------------------
# ## 5. Retrieval as classification: weighted k-NN vote
# `P(grade c) ∝ sum of exp((sim - sim_best) / tau) over the k neighbours of grade c, divided by (database count of c)^alpha`.
# k, tau and alpha are chosen on DDR val (QWK), then applied unchanged. Compare with the linear probe on the same features.
# ------------------------------------------------------------------------


# %% cell 13
def qwk(yt, yp):
    W = (np.arange(5)[:, None] - np.arange(5)[None]) ** 2 / 16.0
    cm = np.bincount(np.asarray(yt) * 5 + np.asarray(yp), minlength=25).reshape(5, 5).astype(float)
    exp = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    return 1 - (W * cm).sum() / (W * exp).sum() if (W * exp).sum() > 0 else np.nan


def auc(ref, score):
    n1 = int(ref.sum()); n0 = len(ref) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[ref == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


DBG = y[DB]
CNT = np.bincount(DBG, minlength=5).astype(float)


def vote(i, sims, k, tau, alpha):
    G = DBG[i[:, :k]]
    w = np.exp((sims[:, :k] - sims[:, :1]) / tau)
    P = np.stack([(w * (G == c)).sum(1) for c in range(5)], 1) / CNT ** alpha
    return P / P.sum(1, keepdims=True)


knn_rows, KNN_BEST = [], {}
for (rep, proc), S in SEARCH.items():
    best = (-9, None)
    for k in (5, 10, 20, 50):
        for tau in (0.02, 0.05, 0.1):
            for alpha in (0.0, 0.5, 1.0):
                P = vote(*S["DDR val"], k, tau, alpha)
                q = qwk(y[Q["DDR val"]], P.argmax(1))
                if q > best[0]:
                    best = (q, (k, tau, alpha))
    k, tau, alpha = best[1]
    KNN_BEST[(rep, proc)] = best[1]
    for s in SETS:
        P = vote(*S[s], k, tau, alpha)
        yt = y[Q[s]]
        pred = P.argmax(1)
        ref, sc_ = (yt >= 2).astype(int), P[:, 2:].sum(1)
        bq = np.array([qwk(yt[b], pred[b]) for b in BOOT[s]])
        ba = np.array([auc(ref[b], sc_[b]) for b in BOOT[s]])
        knn_rows.append({"representation": rep, "processing": proc, "eval_set": s, "k": k, "tau": tau, "alpha": alpha,
                         "qwk": round(qwk(yt, pred), 4), "qwk_ci": f"[{np.nanquantile(bq, .025):.3f}, {np.nanquantile(bq, .975):.3f}]",
                         "auc_referable": round(auc(ref, sc_), 4), "auc_ci": f"[{np.nanquantile(ba, .025):.3f}, {np.nanquantile(ba, .975):.3f}]"})
knn = pd.DataFrame(knn_rows)
ref_lp = {"Classical descriptors": "Base | LR Classical", "Frozen RETFound-DINOv2": "Base | LR RETFound-DINOv2",
          "Frozen DINOv2": "Base | LR DINOv2", "Frozen RETFound-MAE": "Base | LR RETFound-MAE", "Frozen DINOv3": "Base | LR DINOv3"}
p5 = find("results/family2_all_models.csv")
if p5:
    f2 = pd.read_csv(p5)
    ft_ref = next((m for m in f2.model.unique() if m.startswith(f"FT {FT_RUN} (")), None)
    if ft_ref:
        ref_lp[FT_LABEL] = ft_ref                          # e.g. "FT DINOv2_ce_img336 (3 seeds)"
    lp = {(r.model, r.eval_set): r.qwk for r in f2.itertuples()}
    knn["reference_qwk_nb05"] = [lp.get((ref_lp.get(r.representation), "DDR test (no dup of train)" if r.eval_set == "DDR test" else r.eval_set), np.nan) for r in knn.itertuples()]
knn.to_csv(RES / "cbir_knn_classification.csv", index=False)
print(knn[(knn.eval_set != "DDR val") & (knn.processing.isin(["raw", "metric head"]))].to_string(index=False))


# ------------------------------------------------------------------------
# ## 6. Per-grade retrieval quality
# ------------------------------------------------------------------------


# %% cell 15
rows = []
for (rep, proc), d in PQ.items():
    for s in SETS:
        qg = y[Q[s]]
        for g in range(5):
            m = qg == g
            if m.sum():
                rows.append({"representation": rep, "processing": proc, "eval_set": s, "grade": g, "n_queries": int(m.sum()),
                             "mAP@10": float(d[s]["mAP@10"][m].mean()), "nDCG@10": float(d[s]["nDCG@10"][m].mean())})
pg = pd.DataFrame(rows)
pg.to_csv(RES / "cbir_per_grade.csv", index=False)
print(pg[(pg.representation == BEST[0]) & (pg.processing == BEST[1])].pivot_table(index="grade", columns="eval_set", values="mAP@10").round(3))


# ------------------------------------------------------------------------
# ## 7. Database size and the train + val index
# The best configuration is used with random stratified subsets of the DDR train database (3 draws each), then with
# train + val (the index saved for the demo). The projection head, if any, stays the one trained on the full train set.
# ------------------------------------------------------------------------


# %% cell 17
Zb = ZALL[BEST]
rows = []
for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
    for draw in range(3 if frac < 1 else 1):
        r = np.random.default_rng(SEED + draw)
        sub = np.concatenate([r.choice(DB[y[DB] == c], max(5, int(round(frac * (y[DB] == c).sum()))), replace=False) for c in range(5)])
        for s in EVAL:
            i, _ = search(Zb[Q[s]], Zb[sub], 10)
            m = per_query_metrics(i, y[Q[s]], y[sub])
            rows.append({"db_fraction": frac, "db_size": len(sub), "draw": draw, "eval_set": s, **{k: float(m[k].mean()) for k in ("mAP@10", "nDCG@10", "P@10 referable")}})
DB_TV = np.where(is_ddr & np.isin(split, ["train", "val"]))[0]
for s in EVAL:
    i, _ = search(Zb[Q[s]], Zb[DB_TV], 10)
    m = per_query_metrics(i, y[Q[s]], y[DB_TV])
    rows.append({"db_fraction": "train+val", "db_size": len(DB_TV), "draw": 0, "eval_set": s, **{k: float(m[k].mean()) for k in ("mAP@10", "nDCG@10", "P@10 referable")}})
dbs = pd.DataFrame(rows)
dbs.groupby(["db_fraction", "db_size", "eval_set"], sort=False)[["mAP@10", "nDCG@10", "P@10 referable"]].mean().round(4).reset_index().to_csv(RES / "cbir_db_size.csv", index=False)
print(dbs.groupby(["db_fraction", "db_size", "eval_set"], sort=False)[["mAP@10", "nDCG@10"]].mean().round(3).unstack("eval_set").to_string())


# ------------------------------------------------------------------------
# ## 8. Binary hashing (ITQ): compactness against accuracy
# Iterative quantization (Gong and Lazebnik) learned on the database only: centre, PCA to `bits` dimensions, rotation that
# minimises the quantization error, sign. Search is by Hamming distance (inner product of the +-1 codes, random tie-breaking).
# ------------------------------------------------------------------------


# %% cell 19
def itq(Zdb, bits, iters=50, seed=SEED):
    mu = Zdb.mean(0)
    U, S, Vt = np.linalg.svd(Zdb - mu, full_matrices=False)
    Wp = Vt[:bits].T
    V = (Zdb - mu) @ Wp
    R = np.linalg.qr(np.random.default_rng(seed).normal(size=(bits, bits)))[0]
    for _ in range(iters):
        B = np.sign(V @ R); B[B == 0] = 1
        u, _, vt = np.linalg.svd(V.T @ B)
        R = u @ vt
    return mu, Wp, R


def hash_codes(Z, params):
    mu, Wp, R = params
    B = np.sign(((Z - mu) @ Wp) @ R)
    B[B == 0] = 1
    return B.astype(np.float32)


rows, jit = [], np.random.default_rng(SEED)
for bits in (32, 64, 128, 256):
    if bits > Zb.shape[1]:
        continue
    params = itq(Zb[DB], bits)
    Cdb = hash_codes(Zb[DB], params)
    for s in EVAL:
        Cq = hash_codes(Zb[Q[s]], params)
        idx = []
        for a in range(0, len(Cq), 512):
            S = Cq[a:a + 512] @ Cdb.T + jit.random((min(512, len(Cq) - a), len(Cdb))) * 0.5
            top = np.argpartition(-S, 9, axis=1)[:, :10]
            idx.append(np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), 1), 1))
        m = per_query_metrics(np.concatenate(idx), y[Q[s]], y[DB])
        rows.append({"representation": BEST[0], "processing": BEST[1], "bits": bits, "bytes_per_image": bits // 8, "eval_set": s,
                     "mAP@10": float(m["mAP@10"].mean()), "nDCG@10": float(m["nDCG@10"].mean())})
for s in EVAL:
    rows.append({"representation": BEST[0], "processing": BEST[1], "bits": "float32", "bytes_per_image": 4 * Zb.shape[1], "eval_set": s,
                 "mAP@10": float(PQ[BEST][s]["mAP@10"].mean()), "nDCG@10": float(PQ[BEST][s]["nDCG@10"].mean())})
hs = pd.DataFrame(rows)
hs.round(4).to_csv(RES / "cbir_hashing.csv", index=False)
print(hs.pivot_table(index=["bits", "bytes_per_image"], columns="eval_set", values="nDCG@10", sort=False).round(3).to_string())


# ------------------------------------------------------------------------
# ## 9. Figures: summary and galleries
# ------------------------------------------------------------------------


# %% cell 21
COL = {"DDR test": "#257de0", "Messidor-2": "#f47230", "APTOS": "#00b894"}      # categorical slots 1-3
raw_rows = [(rep, "raw") for rep in REPS] + [("Random ranking", "-")]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.55 * len(raw_rows) + 2.2), sharey=True)
for ax, metric in zip(axes, ("nDCG@10", "mAP@10")):
    for j, key in enumerate(raw_rows):
        for k, s in enumerate(EVAL):
            v, lo, hi = ci(PQ[key][s][metric], s)
            yy = j + (k - 1) * 0.25
            ax.barh(yy, v, height=0.22, color=COL[s], label=s if j == 0 else None)
            ax.plot([lo, hi], [yy, yy], color="#191919", linewidth=1)
            ax.text(hi + 0.01, yy, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_title(f"{metric} of raw cosine retrieval", fontsize=10)
    ax.set_xlim(0, 1.0); ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(range(len(raw_rows))); axes[0].set_yticklabels([r for r, _ in raw_rows], fontsize=9); axes[0].invert_yaxis()
axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(1.0, 1.08), ncol=3)
plt.tight_layout(); plt.savefig(FIG / "cbir_summary.png", dpi=130); plt.close()

# per-grade bars for the best configuration
fig, ax = plt.subplots(figsize=(7.5, 3.6))
sub = pg[(pg.representation == BEST[0]) & (pg.processing == BEST[1]) & (pg.eval_set != "DDR val")]
for k, s in enumerate(EVAL):
    d = sub[sub.eval_set == s].sort_values("grade")
    ax.bar(d.grade + (k - 1) * 0.27, d["mAP@10"], width=0.25, color=COL[s], label=s)
ax.set_xlabel("query grade"); ax.set_ylabel("mAP@10"); ax.set_title(f"Per-grade mAP@10: {BEST[0]}, {BEST[1]}", fontsize=10)
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig(FIG / "cbir_per_grade.png", dpi=130); plt.close()


def thumb(i, size=150):
    import cv2
    im = cv2.imread(str(BASE / allm["cache_path"].values[i]))
    if im is None:
        return np.full((size, size, 3), 200, np.uint8)
    return cv2.cvtColor(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def gallery(set_name, q_pos, title, fname):
    i, sims = SEARCH[BEST][set_name]
    fig, axes = plt.subplots(len(q_pos), 6, figsize=(9.6, 1.75 * len(q_pos)))
    axes = np.atleast_2d(axes)
    for r, qp in enumerate(q_pos):
        qi = Q[set_name][qp]
        axes[r, 0].imshow(thumb(qi)); axes[r, 0].set_title(f"query: grade {y[qi]}", fontsize=8, fontweight="bold")
        for c in range(5):
            ni = DB[i[qp, c]]
            diff = abs(int(y[ni]) - int(y[qi]))
            col = "#00b894" if diff == 0 else ("#f4b400" if diff == 1 else "#d93025")
            axes[r, c + 1].imshow(thumb(ni)); axes[r, c + 1].set_title(f"grade {y[ni]} (cos {sims[qp, c]:.2f})", fontsize=7.5, color="#191919")
            for sp in axes[r, c + 1].spines.values():
                sp.set_edgecolor(col); sp.set_linewidth(3)
        for c in range(6):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    fig.suptitle(title + "  (border: green same grade, yellow one grade apart, red further)", fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / fname, dpi=110); plt.close()


gr = np.random.default_rng(SEED)
for s in EVAL:
    qg = y[Q[s]]
    pick = [gr.choice(np.where(qg == g)[0]) for g in range(5) if (qg == g).any()]
    gallery(s, pick, f"{s}: one random query per grade, {BEST[0]} ({BEST[1]})", f"cbir_gallery_{s.replace(' ', '_')}.png")
    worst = np.argsort(-PQ[BEST][s]["grade error@10"])[:5]
    gallery(s, list(worst), f"{s}: the 5 queries with the largest grade error", f"cbir_failures_{s.replace(' ', '_')}.png")
print("figures in", FIG)


# ------------------------------------------------------------------------
# ## 10. Save the index for the demo (train + val, best configuration)
# ------------------------------------------------------------------------


# %% cell 23
rep, proc = BEST
Zdb = ZALL[BEST][DB_TV].astype(np.float32)
np.save(IDX_DIR / "db_vectors.npy", Zdb)
allm.iloc[DB_TV][["uid", "dataset", "image_id", "split", "grade", "cache_path"]].to_csv(IDX_DIR / "db_meta.csv", index=False)
if faiss is not None:
    index = faiss.IndexFlatIP(Zdb.shape[1]); index.add(Zdb)
    faiss.write_index(index, str(IDX_DIR / "db.faiss"))
cfg = {"representation": rep, "processing": proc, "dim": int(Zdb.shape[1]), "database": "DDR train + val",
       "knn_vote": dict(zip(("k", "tau", "alpha"), KNN_BEST[BEST])), "val_ndcg10": float(best_row.value),
       "debug": DEBUG, "faiss": bool(faiss)}
if proc == "metric head":
    h = HEADINFO[rep]
    torch.save({"state": {k: v.cpu() for k, v in h["state"].items()}, "d_in": REPS[rep].shape[1], "cfg": HEAD_CFG,
                "scaler_mean": h["scaler"].mean_, "scaler_scale": h["scaler"].scale_}, IDX_DIR / "head.pt")
    cfg["head"] = {"seed": h["seed"], "epoch": h["epoch"], "val_ndcg10": float(h["val_ndcg"])}
(IDX_DIR / "config.json").write_text(json.dumps(cfg, indent=1))
print(json.dumps(cfg, indent=1))
print("done — commit results/cbir_*.csv and reports/cbir_*.png (not the vectors or the embeddings)")
