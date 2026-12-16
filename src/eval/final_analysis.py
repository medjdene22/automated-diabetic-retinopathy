"""Stage 07 - final comparison, explainability, robustness/cost, demo builder (writes app/dr_demo.py).

Extracted verbatim (code cells concatenated in order, markdown cells kept as
banners) from notebooks/07-final.ipynb so the pipeline code lives in src/ as planned.
The notebooks remain the executed record (notebooks/); this script is the
canonical runnable source. It was written for Kaggle (2 x T4, inputs attached):
paths such as /kaggle/input/... and /kaggle/working/... inside are unchanged.
See README.md ("Reproducing the results") for inputs/outputs of this stage.
"""


# ------------------------------------------------------------------------
# # 07 — Final comparison, explainability, error analysis and demo
# 
# **Inputs** (Add Input): the outputs of notebooks 01 to 06 (manifests and `cache512`, classical features and
# `classical_baseline.csv`, embeddings and `linear_probe.csv`, `finetune/*` with `best_fp16.pt` and `probs.npz`,
# `family2_all_models.csv`, `cbir_*.csv`, `cbir_index/` and `embeddings/FT-DINOv2-336.npz`), and the **DDR dataset**
# (for the 757 lesion masks; without it the pointing game is skipped). GPU recommended (T4 x2): about 20-30 minutes.
# 
# | part | what it does | output |
# |---|---|---|
# | 1 | master comparison table: every model of the project on the same three test sets | `master_table.csv/.md`, `master_ladder.png` |
# | 2 | the final model (fine-tuned DINOv2, 336 px, 3 seeds): metrics with intervals, confusion matrices, calibration, ROC, why the external sets score lower | `final_model_metrics.csv`, `final_*.png`, `external_gap.csv` |
# | 3 | diagnostics of the DDR val-vs-test gap (frozen features only, so nothing trained on DDR is involved) | `split_diagnostics.csv`, `split_nn_similarity.png` |
# | 4 | Grad-CAM, a pointing game against DDR lesion masks, and a deletion curve | `explain_*.csv/.png` |
# | 5 | error analysis: galleries of the most confident mistakes | `errors_*.png` |
# | 6 | efficiency (parameters, latency, index size) and robustness to blur, brightness, JPEG, noise | `efficiency.csv`, `robustness.csv` |
# | 7 | the demo: preprocessing + grading + Grad-CAM + 5 similar DDR cases; Gradio app | `demo/dr_demo.py`, `demo/demo_config.json` |
# | 8 | reproducibility manifest | `final_manifest.json`, `final_summary.md` |
# 
# Nothing is trained here. The temperature and the referable threshold come from DDR val only (notebook 04 / part 2).
# 
# Switches (environment variables): `FT_RUN` (default `DINOv2_ce_img336`), `LAUNCH_DEMO=1` (starts the Gradio app with a
# public link as the last cell; leave it off for a normal run), `INPUT_ROOT`, `WORK_DIR`.
# ------------------------------------------------------------------------


# %% cell 1
import os
import sys
import json
import time
import platform
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score,
                             roc_curve, cohen_kappa_score)
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
RES, FIG, DEMO_DIR = WORK / "results", WORK / "reports", WORK / "demo"
for d in (RES, FIG, DEMO_DIR):
    d.mkdir(parents=True, exist_ok=True)
FT_RUN = os.environ.get("FT_RUN", "DINOv2_ce_img336")
LAUNCH_DEMO = os.environ.get("LAUNCH_DEMO", "0") == "1"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, "| GPUs:", torch.cuda.device_count(), "| final run:", FT_RUN)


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
BASE = man.parent.parent                       # folder that holds manifests/ and cache512/
allm = pd.read_csv(man, keep_default_na=False)
N = len(allm)
y = allm["grade"].astype(int).values
is_ddr = (allm["dataset"] == "ddr").values
TR = is_ddr & (allm["split"] == "train").values
VA = is_ddr & (allm["split"] == "val").values
TE = is_ddr & (allm["split"] == "test").values
SETS = {"DDR val": VA, "DDR test": TE, "Messidor-2": (allm["dataset"] == "messidor2").values,
        "APTOS": (allm["dataset"] == "aptos").values}
TEST3 = ["DDR test", "Messidor-2", "APTOS"]
uid_pos = pd.Series(np.arange(N), index=allm["uid"].values)
print(N, "images |", {k: int(v.sum()) for k, v in SETS.items()}, "| train", int(TR.sum()))

# the demo module is written to disk from this notebook, so the .ipynb is self-contained
DEMO_SRC = r'''"""DR grading demo: one fundus photo -> grade probabilities, referable flag, Grad-CAM map, 5 most similar DDR cases.

Research prototype for a course project. NOT a medical device; do not use for diagnosis.

Everything is configured by a small JSON file written by notebook 07 (checkpoint folders, temperature, referable
threshold, retrieval index). Run:  python dr_demo.py --config demo_config.json [--share]
"""
import os
import io
import json
import time
import argparse
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
GRADES = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Proliferative"]


# ----------------------------------------------------------------------------- preprocessing (same as notebook 01)
def crop_box(rgb, thresh=15):
    """Fundus disc crop. Returns (rgb with the background set to black, (x0, y0, x1, y1) of the crop box)."""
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
            cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            disc = np.zeros_like(mask)
            cv2.fillPoly(disc, [cv2.convexHull(np.concatenate(cnts))], 1)
            disc = cv2.erode(disc, np.ones((3, 3), np.uint8))
            disc = cv2.resize(disc, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            rgb = rgb.copy()
            rgb[~disc] = 0
            x0, y0 = int(x / scale), int(y / scale)
            x1, y1 = min(w, int(np.ceil((x + bw) / scale))), min(h, int(np.ceil((y + bh) / scale)))
    return rgb, (x0, y0, x1, y1)


def pad_square(a, box):
    """Crop `a` (H, W[, C]) with the box and centre-pad to a square, exactly like crop_fundus."""
    x0, y0, x1, y1 = box
    a = a[y0:y1, x0:x1]
    hh, ww = a.shape[:2]
    side = max(hh, ww)
    out = np.zeros((side, side) + a.shape[2:], dtype=a.dtype)
    out[(side - hh) // 2:(side - hh) // 2 + hh, (side - ww) // 2:(side - ww) // 2 + ww] = a
    return out


def crop_fundus(rgb, thresh=15):
    rgb, box = crop_box(rgb, thresh)
    return pad_square(rgb, box)


def to_cache(rgb, size=512, jpeg_quality=95):
    """What notebook 01 stored: crop, resize to 512 (area), JPEG round trip (q=95). Input and output are RGB uint8."""
    out = cv2.resize(crop_fundus(rgb), (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def to_tensor(rgb512, img):
    """(512, 512, 3) uint8 RGB -> normalised (1, 3, img, img) float tensor."""
    x = cv2.resize(rgb512, (img, img), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(x).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return (x - MEAN) / STD


# ----------------------------------------------------------------------------- models
class Head(nn.Module):
    """Metric head of notebook 06 (same layer names so that head.pt loads)."""
    def __init__(self, d_in, d_hidden=512, d_out=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


class Classifier(nn.Module):
    """ViT backbone (mean of patch tokens) + linear head: the network trained in notebook 04."""
    def __init__(self, seed_dir, device, debug=False):
        super().__init__()
        import timm
        seed_dir = Path(seed_dir)
        info = json.loads((seed_dir / "done.json").read_text()) if (seed_dir / "done.json").exists() else {}
        self.img = int(info.get("img_size", info.get("hp", {}).get("img_size", 224)))
        self.T = float(info.get("temperature", 1.0))
        name = "vit_small_patch14_dinov2" if (debug or info.get("debug")) else "vit_large_patch14_dinov2.lvd142m"
        self.backbone = timm.create_model(name, pretrained=False, img_size=self.img, num_classes=0,
                                          global_pool="avg", fc_norm=False)
        sd = torch.load(seed_dir / "best_fp16.pt", map_location="cpu")
        self.backbone.load_state_dict({k[9:]: v.float() for k, v in sd.items() if k.startswith("backbone.")}, strict=True)
        self.head = nn.Linear(self.backbone.num_features, 5)
        self.head.load_state_dict({k[5:]: v.float() for k, v in sd.items() if k.startswith("head.")}, strict=True)
        self.to(device).eval()
        self.device = device
        self.seed_dir = str(seed_dir)

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.backbone(x))


def amp(device):
    return torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda"))


@torch.no_grad()
def predict_logits(model, x, tta=True):
    """Logits with horizontal-flip averaging (as in notebook 04) and the penultimate features of the un-flipped view."""
    with amp(model.device):
        f = model.features(x.to(model.device)).float()
        lo = model.head(f).float()
        if tta:
            lo = (lo + model(torch.flip(x.to(model.device), dims=[3])).float()) / 2
    return lo.cpu(), f.cpu()


def grad_cam(model, x, cls=None):
    """Grad-CAM on the last transformer block: channel weights = mean gradient over patch tokens,
    map = ReLU(sum_c weight_c * token_c) on the patch grid. Returns (cam grid (g, g) in [0, 1], class used)."""
    store = {}
    h = model.backbone.blocks[-1].register_forward_hook(lambda m, i, o: store.__setitem__("t", o))
    try:
        with torch.enable_grad():
            with amp(model.device):
                logits = model(x.to(model.device)).float()
            c = int(logits.argmax(1)) if cls is None else int(cls)
            g = torch.autograd.grad(logits[0, c], store["t"])[0].float()
    finally:
        h.remove()
    npre = model.backbone.num_prefix_tokens
    tok = store["t"].detach().float()[0, npre:]
    wgt = g[0, npre:].mean(0)
    cam = F.relu((tok * wgt).sum(-1))
    side = int(round(cam.numel() ** 0.5))
    cam = cam.reshape(side, side).cpu().numpy()
    return (cam / cam.max() if cam.max() > 0 else cam), c


def upsample_cam(cam, size=512, disc=None):
    """Bicubic upsample of the patch-grid map to the image size; optionally zero outside the fundus disc."""
    up = cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    up = np.clip(up, 0, None)
    if disc is not None:
        up = up * disc
    return up / up.max() if up.max() > 0 else up


def overlay(rgb512, cam512, alpha=0.5):
    heat = cv2.applyColorMap((255 * cam512).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    w = (alpha * np.clip(cam512 * 1.5, 0, 1))[..., None]
    return (rgb512 * (1 - w) + heat * w).astype(np.uint8)


def fundus_disc(rgb512):
    return (rgb512.max(axis=2) > 8).astype(np.float32)


# ----------------------------------------------------------------------------- the demo object
class Demo:
    def __init__(self, cfg_path, device=None, all_seeds=None):
        self.cfg = cfg = json.loads(Path(cfg_path).read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        seeds = cfg["seed_dirs"]                         # best-validation seed first
        if all_seeds is None:
            all_seeds = self.device == "cuda"
        self.models = [Classifier(d, self.device, cfg.get("debug", False)) for d in (seeds if all_seeds else seeds[:1])]
        self.img = self.models[0].img
        self.ref_thr = float(cfg["ref_thr"])
        self.idx = Path(cfg["index_dir"])
        self.db_root = Path(cfg["db_root"])
        self.knn = cfg["knn_vote"]
        self.db = self.meta = self.head = None
        self.load_index()

    def load_index(self):
        """(Re)load the retrieval index folder: db_vectors.npy, db_meta.csv and, if cfg['use_head'], head.pt."""
        idx = self.idx
        if not (idx / "db_vectors.npy").exists():
            return
        import pandas as pd
        self.db = np.load(idx / "db_vectors.npy").astype(np.float32)
        self.meta = pd.read_csv(idx / "db_meta.csv")
        self.head = None
        if (idx / "head.pt").exists() and self.cfg.get("use_head", False):
            ck = torch.load(idx / "head.pt", map_location="cpu", weights_only=False)
            self.head = Head(ck["d_in"], ck["cfg"]["hidden"], ck["cfg"]["dim"])
            self.head.load_state_dict(ck["state"])
            self.head.eval()
            self.mu, self.sd = ck["scaler_mean"].astype(np.float32), ck["scaler_scale"].astype(np.float32)

    # -- retrieval
    def embed(self, feat):
        """Penultimate features (1, D) of the best seed -> unit-length retrieval vector (same path as notebook 06)."""
        f = np.asarray(feat, dtype=np.float32)
        if self.head is not None:
            with torch.no_grad():
                z = self.head(torch.from_numpy((f - self.mu) / self.sd)).numpy()
        else:
            z = f
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)

    def retrieve(self, feat, k=5):
        z = self.embed(feat)
        sims = (self.db @ z[0])
        top = np.argsort(-sims)[:max(k, self.knn["k"])]
        g = self.meta["grade"].values[top[:self.knn["k"]]]
        w = np.exp((sims[top[:self.knn["k"]]] - sims[top[0]]) / self.knn["tau"])
        vote = np.array([(w * (g == c)).sum() for c in range(5)])
        return top[:k], sims[top[:k]], vote / vote.sum()

    def thumb(self, row, size=224):
        p = self.db_root / row["cache_path"]
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            return np.zeros((size, size, 3), np.uint8)
        return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)

    # -- prediction
    def predict_cached(self, rgb512, cam=True, neighbours=5):
        """rgb512: an image already preprocessed to 512 x 512 (what notebook 01 stores)."""
        t0 = time.time()
        x = to_tensor(rgb512, self.img)
        probs, feat0 = [], None
        for i, m in enumerate(self.models):
            lo, f = predict_logits(m, x)
            probs.append(F.softmax(lo / m.T, dim=1)[0].numpy())
            if i == 0:
                feat0 = f.numpy()
        p = np.mean(probs, 0)
        out = {"probs": p, "grade": int(p.argmax()), "ref_prob": float(p[2:].sum()),
               "referable": bool(p[2:].sum() >= self.ref_thr), "feat": feat0}
        if cam:
            c, cls = grad_cam(self.models[0], x)
            out["cam"] = c
            out["cam_overlay"] = overlay(rgb512, upsample_cam(c, 512, fundus_disc(rgb512)))
        if neighbours and self.db is not None:
            ids, sims, vote = self.retrieve(feat0, neighbours)
            out["neighbours"] = [(self.meta.iloc[i].to_dict(), float(s)) for i, s in zip(ids, sims)]
            out["knn_probs"] = vote
        out["seconds"] = time.time() - t0
        return out

    def predict(self, rgb):
        """rgb: any fundus photograph, RGB uint8."""
        return self.predict_cached(to_cache(rgb))


# ----------------------------------------------------------------------------- Gradio app
def build_ui(demo):
    import gradio as gr

    def run(img):
        if img is None:
            return None, "", None, None, ""
        r = demo.predict(np.asarray(img.convert("RGB") if hasattr(img, "convert") else img))
        label = {GRADES[i]: float(r["probs"][i]) for i in range(5)}
        flag = (f"REFERABLE (grade 2 or higher): probability {r['ref_prob']:.2f}, threshold {demo.ref_thr:.2f}"
                if r["referable"] else
                f"Non-referable (grade 0-1): referable probability {r['ref_prob']:.2f}, threshold {demo.ref_thr:.2f}")
        gallery = [(demo.thumb(row), f"grade {row['grade']} | {row['split']} | similarity {s:.2f}")
                   for row, s in r["neighbours"]]
        vote = ", ".join(f"{GRADES[c][0]}: {r['knn_probs'][c]:.2f}" for c in range(5))
        return label, flag, r["cam_overlay"], gallery, f"Votes of the nearest DDR cases (grade: weight): {vote} - {r['seconds']:.1f} s"

    with gr.Blocks(title="Diabetic retinopathy grading") as ui:
        gr.Markdown("# Diabetic retinopathy grading (research prototype)\n"
                    "Upload a colour fundus photograph. Trained on DDR only. **Not a medical device.**")
        with gr.Row():
            inp = gr.Image(type="pil", label="Fundus photograph")
            with gr.Column():
                lab = gr.Label(num_top_classes=5, label="Grade probabilities (calibrated)")
                flag = gr.Textbox(label="Referral decision", interactive=False)
        with gr.Row():
            cam = gr.Image(label="Grad-CAM (where the model looked)")
            gal = gr.Gallery(label="Most similar DDR cases (database: DDR train + val)", columns=5, height=260)
        note = gr.Textbox(label="Retrieval vote / timing", interactive=False)
        gr.Button("Grade").click(run, inp, [lab, flag, cam, gal, note])
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="demo_config.json")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build_ui(Demo(a.config)).launch(share=a.share)
'''
(DEMO_DIR / "dr_demo.py").write_text(DEMO_SRC)
sys.path.insert(0, str(DEMO_DIR))
import dr_demo as D


# ------------------------------------------------------------------------
# ## 0. Metrics and bootstrap (same definitions and resamples as notebooks 03 to 06)
# ------------------------------------------------------------------------


# %% cell 3
LABELS = [0, 1, 2, 3, 4]
W = (np.arange(5)[:, None] - np.arange(5)[None]) ** 2 / 16.0


def qwk(yt, yp, sw=None):
    cm = np.zeros((5, 5))
    np.add.at(cm, (np.asarray(yt), np.asarray(yp)), 1.0 if sw is None else sw)
    exp = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    den = (W * exp).sum()
    return 1 - (W * cm).sum() / den if den > 0 else np.nan


def auc(ref, score):
    n1 = int(ref.sum()); n0 = len(ref) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[ref == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


_r = np.random.default_rng(0)
_y, _p, _s = _r.integers(0, 5, 500), _r.integers(0, 5, 500), _r.random(500)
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


def youden(yt, proba):
    fpr, tpr, thr = roc_curve((yt >= 2).astype(int), proba[:, 2:].sum(1))
    return float(thr[np.argmax(tpr - fpr)])


def bootstrap_units(sel, n=1000, seed=SEED, by_patient=False):
    rng = np.random.default_rng(seed)
    idx = np.where(sel)[0]
    if by_patient:
        pid = allm["patient_id"].values[idx]
        groups = [np.where(pid == g)[0] for g in pd.unique(pid)]
    else:
        groups = [np.array([i]) for i in range(len(idx))]
    return [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]


BOOT = {s: bootstrap_units(m, by_patient=(s == "Messidor-2")) for s, m in SETS.items()}


def ci_str(a, d=3):
    lo, hi = np.nanquantile(a, [.025, .975])
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def read_csv(pattern):
    p = find(pattern)
    return pd.read_csv(p, keep_default_na=False) if p else None


# ------------------------------------------------------------------------
# ## 1. Master comparison table
# Every number comes from the CSV written by the notebook that produced it (nothing is recomputed), so the table cannot
# disagree with the earlier notebooks. QWK and AUROC (referable DR) on the three test sets; intervals are in the CSV.
# CBIR column: mAP@10 on DDR test with DDR train as the database; `raw` cosine unless a processing is named.
# The autoencoder and own-SSL rows of the first plan were not run; the project compares classical features, three frozen
# backbones, ensembles and fine-tuning.
# ------------------------------------------------------------------------


# %% cell 5
cb, lp, f2, cbir = (read_csv("results/classical_baseline.csv"), read_csv("results/linear_probe.csv"),
                    read_csv("results/family2_all_models.csv"), read_csv("results/cbir_main.csv"))
cfg6_path = find("cbir_index/config.json")
cfg6 = json.loads(cfg6_path.read_text()) if cfg6_path else {}
print("notebook 06 selected configuration:", cfg6.get("representation"), "|", cfg6.get("processing"))


def cbir_map(rep, proc="raw"):
    if cbir is None or rep is None:
        return np.nan
    r = cbir[(cbir.representation == rep) & (cbir.processing == proc) & (cbir.eval_set == "DDR test") & (cbir.metric == "mAP@10")]
    return float(r.value.iloc[0]) if len(r) else np.nan


def pull(df, sel, label, family, cbir_rep=None):
    row = {"Model": label, "Family": family}
    for s in TEST3:
        r = df[sel & (df.eval_set == s)]
        short = {"DDR test": "DDR", "Messidor-2": "M2", "APTOS": "APTOS"}[s]
        row[f"QWK {short}"] = float(r["qwk"].iloc[0]) if len(r) else np.nan
        row[f"QWK CI {short}"] = r["qwk_ci"].iloc[0] if len(r) and "qwk_ci" in r else ""
        row[f"AUROC {short}"] = float(r["auc_referable"].iloc[0]) if len(r) and "auc_referable" in r else np.nan
    proc = cfg6.get("processing", "raw") if cbir_rep == cfg6.get("representation") else "raw"
    row["CBIR mAP@10 DDR"] = cbir_map(cbir_rep, proc)
    row["CBIR processing"] = proc if cbir_rep and not np.isnan(row["CBIR mAP@10 DDR"]) else ""
    return row


rows = []
if cb is not None:
    for m in cb.model.unique():
        rows.append(pull(cb, cb.model == m, f"Classical features + {m}", "Classical baseline",
                         "Classical descriptors" if m == cb.model.unique()[0] else None))
if lp is not None and "qwk" in lp:
    for b, lab in (("DINOv2", "Frozen DINOv2 + linear probe"), ("RETFound-MAE", "Frozen RETFound-MAE + linear probe"),
                   ("RETFound-DINOv2", "Frozen RETFound-DINOv2 + linear probe")):
        rows.append(pull(lp, lp.backbone == b, lab, "Family 1: frozen representation", f"Frozen {b}"))
if f2 is not None:
    def f2row(name, label, family, rep=None):
        if (f2.model == name).any():
            rows.append(pull(f2, f2.model == name, label, family, rep))
    lead = "RETFound-DINOv2"
    f2row(f"Bagging RF | PCA128 {lead}", "Bagging: random forest (PCA-128 RETFound-DINOv2)", "Family 2: ensembles")
    f2row(f"Boosting XGB | PCA128 {lead}", "Boosting: XGBoost (PCA-128 RETFound-DINOv2)", "Family 2: ensembles")
    f2row("Stack (all base models)", "Stacking (6 base models, out-of-fold)", "Family 2: ensembles")
    for r in sorted(set(f2.model[f2.model.str.startswith("FT ") & ~f2.model.str.contains(r"\[decoded\]|equal weights")])):
        nm = r.replace("FT ", "Fine-tuned ").replace("_ce_img336", " 336 px").replace("_ce", " 224 px")
        f2row(r, nm, "Family 1: fine-tuned", "Fine-tuned DINOv2 336 px" if "img336" in r and "RETFound" not in r else None)
    f2row("FT DINOv2 + RETFound-DINOv2 (equal weights)", "Fine-tuned DINOv2 + RETFound-DINOv2 (224 px, averaged)", "Family 2: ensembles")
    for r in sorted(set(f2.model[f2.model.str.startswith("Blend on val")])):
        f2row(r, r.replace("Blend on val: ", "Blend fitted on DDR val: "), "Family 2: ensembles")
# CBIR as a classifier (k-NN vote), Family 3
kn = read_csv("results/cbir_knn_classification.csv")
if kn is not None and cfg6:
    sel = kn[(kn.representation == cfg6.get("representation")) & (kn.processing == cfg6.get("processing"))]
    if len(sel):
        rows.append(pull(sel, sel.eval_set.notna(), f"CBIR k-NN vote ({cfg6['representation']}, {cfg6['processing']})",
                         "Family 3: retrieval", cfg6["representation"]))
master = pd.DataFrame(rows)
master.to_csv(RES / "master_table.csv", index=False)
show = master[["Model", "Family", "QWK DDR", "QWK M2", "QWK APTOS", "AUROC DDR", "AUROC M2", "AUROC APTOS", "CBIR mAP@10 DDR"]]
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print(show.round(3).to_string(index=False))
(RES / "master_table.md").write_text(show.round(3).to_markdown(index=False) if hasattr(show, "to_markdown") else show.round(3).to_string(index=False))

COL = {"DDR": "#257de0", "M2": "#f47230", "APTOS": "#00b894"}
fig, ax = plt.subplots(figsize=(10.5, 0.55 * len(master) + 1.4))
h = 0.22
for j, r in master.reset_index(drop=True).iterrows():
    for k, s in enumerate(("DDR", "M2", "APTOS")):
        v = r[f"QWK {s}"]
        if np.isnan(v):
            continue
        yy = j + (k - 1) * (h + 0.03)
        ax.barh(yy, v, height=h, color=COL[s], label={"DDR": "DDR test", "M2": "Messidor-2", "APTOS": "APTOS"}[s] if j == 0 else None)
        ax.text(max(v, 0) + 0.008, yy, f"{v:.2f}", va="center", fontsize=7.5, color="#191919")
ax.set_yticks(range(len(master)))
ax.set_yticklabels(master["Model"], fontsize=8)
ax.invert_yaxis()
lowest = float(np.nanmin(master[["QWK DDR", "QWK M2", "QWK APTOS"]].values)) if len(master) else 0.0
ax.set_xlim(min(0.0, lowest - 0.05), 1.05); ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.set_xlabel("QWK (intervals in master_table.csv)")
ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
plt.tight_layout(); plt.savefig(FIG / "master_ladder.png", dpi=130); plt.close()


# ------------------------------------------------------------------------
# ## 2. The final model: fine-tuned DINOv2 at 336 px, mean of the temperature-scaled probabilities of the 3 seeds
# Temperature and the referable threshold (Youden index) are fitted on DDR val only. Metrics as in notebook 04, plus
# off-by-one agreement, per-grade recall, ECE/Brier before and after temperature scaling, and ROC curves.
# ------------------------------------------------------------------------


# %% cell 7
seed_dirs = {}
for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
    p = Path(root)
    if "probs.npz" in files and p.name.startswith("seed_") and p.parent.name == FT_RUN:
        seed_dirs.setdefault(p.name, p)
assert seed_dirs, f"no finetune/{FT_RUN}/seed_*/probs.npz found (attach the notebook 04 output)"
seed_dirs = dict(sorted(seed_dirs.items()))
print("seeds:", list(seed_dirs))
FT_SETS = ["DDR val", "DDR test", "Messidor-2", "APTOS"]


def seed_mean(kind):
    acc, cnt = np.zeros((N, 5)), np.zeros(N)
    for p in seed_dirs.values():
        z = np.load(p / "probs.npz", allow_pickle=True)
        for s in FT_SETS:
            pos = uid_pos[z[f"uid__{s}"]].values
            acc[pos] += z[f"{kind}__{s}"]; cnt[pos] += 1
    P = np.full((N, 5), np.nan)
    P[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0, None]
    return P


P_TS, P_RAW = seed_mean("temp_scaled"), seed_mean("raw")
COV = ~np.isnan(P_TS).any(1)
if any((m & ~COV).any() for m in SETS.values()):          # only happens in debug runs of notebook 04
    print("WARNING: probabilities missing for some images; restricting the sets to the covered ones")
    for k in SETS:
        SETS[k] = SETS[k] & COV
    VA, TE = SETS["DDR val"], SETS["DDR test"]
    BOOT = {s: bootstrap_units(m, by_patient=(s == "Messidor-2")) for s, m in SETS.items()}
PRED = np.where(~COV, -1, np.nan_to_num(P_TS).argmax(1))
THR = youden(y[VA], P_TS[VA])
print(f"referable threshold (DDR val, Youden): {THR:.3f}")
nb05 = read_csv("results/family2_all_models.csv")
if nb05 is not None:
    ref = nb05[(nb05.model == f"FT {FT_RUN} ({len(seed_dirs)} seeds)") & (nb05.eval_set == "DDR test")]
    if len(ref):
        print(f"check vs notebook 05 (raw-probability mean): QWK {float(ref.qwk.iloc[0]):.4f} | here (temperature-scaled mean) "
              f"{qwk(y[TE], PRED[TE]):.4f}")


def final_metrics(P, name_sets=SETS):
    out = []
    for s, sel in name_sets.items():
        yt, Ps = y[sel], P[sel]
        pr = Ps.argmax(1)
        ref_, pref = (yt >= 2).astype(int), Ps[:, 2:].sum(1)
        bq = np.array([qwk(yt[b], pr[b]) for b in BOOT[s]])
        ba = np.array([auc(ref_[b], pref[b]) for b in BOOT[s]])
        row = {"eval_set": s, "n": int(sel.sum()), "qwk": qwk(yt, pr), "qwk_ci": ci_str(bq),
               "acc": accuracy_score(yt, pr), "within_1_grade": float((np.abs(pr - yt) <= 1).mean()),
               "bal_acc": balanced_accuracy_score(yt, pr),
               "macro_f1": f1_score(yt, pr, average="macro", labels=LABELS, zero_division=0),
               "auc_referable": auc(ref_, pref), "auc_ci": ci_str(ba),
               "sens_referable": float(((pref >= THR) & (ref_ == 1)).sum() / max(ref_.sum(), 1)),
               "spec_referable": float(((pref < THR) & (ref_ == 0)).sum() / max((ref_ == 0).sum(), 1)),
               "ece_raw": ece_score(yt, P_RAW[sel]), "ece_temp": ece_score(yt, Ps),
               "brier_raw": float(np.mean(np.sum((P_RAW[sel] - np.eye(5)[yt]) ** 2, 1))),
               "brier_temp": float(np.mean(np.sum((Ps - np.eye(5)[yt]) ** 2, 1)))}
        for c, r in zip(LABELS, recall_score(yt, pr, labels=LABELS, average=None, zero_division=0)):
            row[f"recall_g{c}"] = r
        out.append(row)
    return pd.DataFrame(out)


fm = final_metrics(P_TS)
fm.round(4).to_csv(RES / "final_model_metrics.csv", index=False)
print(fm.round(3).T.to_string(header=False))

# confusion matrices (row-normalised, counts printed)
fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
for ax, (s, sel) in zip(axs, SETS.items()):
    cm = np.zeros((5, 5), int); np.add.at(cm, (y[sel], PRED[sel]), 1)
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] / max(cm[i].sum(), 1) > 0.55 else "#191919")
    ax.set_title(f"{s} (QWK {qwk(y[sel], PRED[sel]):.3f})", fontsize=9)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_xticks(range(5)); ax.set_yticks(range(5))
plt.tight_layout(); plt.savefig(FIG / "final_confusion.png", dpi=130); plt.close()

# reliability diagrams, raw vs temperature-scaled
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, s in zip(axs, TEST3):
    sel = SETS[s]
    for P, lab, c in ((P_RAW, "raw", "#f47230"), (P_TS, "temperature-scaled", "#257de0")):
        conf, ok = P[sel].max(1), (P[sel].argmax(1) == y[sel])
        edges = np.linspace(0, 1, 11); xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 5:
                xs.append(conf[m].mean()); ys.append(ok[m].mean())
        ax.plot(xs, ys, "o-", color=c, ms=4, lw=1.5, label=f"{lab} (ECE {ece_score(y[sel], P[sel]):.3f})")
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    ax.set_title(s, fontsize=10); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "final_reliability.png", dpi=130); plt.close()

# ROC for referable DR (marker = the DDR-val threshold)
fig, ax = plt.subplots(figsize=(4.8, 4.4))
for s, c in zip(TEST3, COL.values()):
    sel = SETS[s]; ref_, pref = (y[sel] >= 2).astype(int), P_TS[sel][:, 2:].sum(1)
    fpr, tpr, _ = roc_curve(ref_, pref)
    ax.plot(fpr, tpr, color=c, lw=1.6, label=f"{s} (AUROC {auc(ref_, pref):.3f})")
    ax.plot((pref[ref_ == 0] >= THR).mean(), (pref[ref_ == 1] >= THR).mean(), "o", color=c, ms=6, mec="white")
ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity"); ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "final_roc.png", dpi=130); plt.close()

# why do the external sets score lower? re-weight DDR test to the grade mix of each set
gap = []
pd_test = np.bincount(y[TE], minlength=5) / TE.sum()
for s in ("DDR val", "Messidor-2", "APTOS"):
    p_s = np.bincount(y[SETS[s]], minlength=5) / SETS[s].sum()
    w = (p_s / np.maximum(pd_test, 1e-9))[y[TE]]
    gap.append({"target_set": s, "grade_mix": np.round(p_s, 3).tolist(), "qwk_on_target": qwk(y[SETS[s]], PRED[SETS[s]]),
                "qwk_ddr_test_reweighted_to_target_mix": qwk(y[TE], PRED[TE], w),
                "qwk_ddr_test": qwk(y[TE], PRED[TE])})
gap = pd.DataFrame(gap)
gap["drop_total"] = gap.qwk_ddr_test - gap.qwk_on_target
gap["drop_from_grade_mix"] = gap.qwk_ddr_test - gap.qwk_ddr_test_reweighted_to_target_mix
gap.round(4).to_csv(RES / "external_gap.csv", index=False)
print("\nHow much of the drop is only a different grade mix (the rest is a different image domain / label rules):")
print(gap.round(3).to_string(index=False))


# ------------------------------------------------------------------------
# ## 3. Why is DDR val easier than DDR test?
# In notebooks 04 and 05 almost every model scores clearly higher on DDR val than on DDR test (also simple classical
# models), although both are stratified. If val images have more near-neighbours in DDR train (same patients, same
# camera sessions), val is optimistic and the test sets are the honest numbers. Only **frozen** embeddings are used here
# (nothing trained on DDR), so the comparison cannot be distorted by the fine-tuned models having seen train.
# ------------------------------------------------------------------------


# %% cell 9
diag_rows = []
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, bb in zip(axs, [b for b in ("DINOv2", "RETFound-DINOv2") if find(f"embeddings/{b}.npz")]):
    z = np.load(find(f"embeddings/{bb}.npz"), allow_pickle=True)
    assert (z["uid"] == allm["uid"].values).all()
    E = np.concatenate([z["cls"], z["mean"]], axis=1).astype(np.float32)
    E = E - E[TR].mean(0)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    Etr, ytr = E[TR], y[TR]

    def nn_stats(Q, loo=False):
        S = Q @ Etr.T
        if loo:
            np.fill_diagonal(S, -np.inf)
        j = S.argmax(1)
        return S[np.arange(len(Q)), j], ytr[j]

    for s, Q, yq, loo in (("DDR train (leave-one-out)", Etr, ytr, True), ("DDR val", E[VA], y[VA], False),
                          ("DDR test", E[TE], y[TE], False), ("Messidor-2", E[SETS["Messidor-2"]], y[SETS["Messidor-2"]], False),
                          ("APTOS", E[SETS["APTOS"]], y[SETS["APTOS"]], False)):
        sim, g = nn_stats(Q, loo)
        diag_rows.append({"embedding": bb, "set": s, "n": len(Q), "nn_cos_median": float(np.median(sim)),
                          "nn_cos_q10": float(np.quantile(sim, .1)), "nn_cos_q90": float(np.quantile(sim, .9)),
                          "share_nn_cos_gt_0.95": float((sim > 0.95).mean()), "1nn_same_grade": float((g == yq).mean()),
                          "1nn_qwk": qwk(yq, g)})
        if s in ("DDR train (leave-one-out)", "DDR val", "DDR test"):
            ax.hist(sim, bins=60, histtype="step", density=True, lw=1.6, label=s,
                    color={"DDR val": "#f47230", "DDR test": "#257de0"}.get(s, "#6b6b6b"))
    ax.set_title(f"{bb}: cosine similarity to the nearest DDR-train image", fontsize=9)
    ax.set_xlabel("cosine similarity"); ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    # domain classifier: can a linear model tell train from val (or test)? 0.5 = no
    Zp = PCA(64, random_state=SEED).fit_transform(StandardScaler().fit_transform(E))
    rng = np.random.default_rng(SEED)
    for a_name, A, B_ in (("train vs val", TR, VA), ("train vs test", TR, TE), ("val vs test", VA, TE)):
        n = min(A.sum(), B_.sum(), 2500)
        ia = rng.choice(np.where(A)[0], n, replace=False); ib = rng.choice(np.where(B_)[0], n, replace=False)
        X_, t_ = Zp[np.r_[ia, ib]], np.r_[np.zeros(n), np.ones(n)]
        sc = cross_val_predict(LogisticRegression(C=0.1, max_iter=2000), X_, t_,
                               cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="decision_function")
        diag_rows.append({"embedding": bb, "set": f"domain classifier AUC: {a_name}", "n": 2 * n, "nn_cos_median": roc_auc_score(t_, sc)})
plt.tight_layout(); plt.savefig(FIG / "split_nn_similarity.png", dpi=130); plt.close()
sd_ = pd.DataFrame(diag_rows)
sd_.round(4).to_csv(RES / "split_diagnostics.csv", index=False)
print(sd_.round(3).to_string(index=False))
print("\nRead: if DDR val has higher nearest-neighbour similarity / 1-NN agreement than DDR test, or the train-vs-val domain AUC is\n"
      "closer to 0.5 than train-vs-test, val is closer to train than test is. Report the test numbers, not val, as the headline.")


# ------------------------------------------------------------------------
# ## 4. Explainability: Grad-CAM, pointing game on DDR lesion masks, deletion curve
# **Grad-CAM on the ViT** (best-validation seed): the last transformer block's patch tokens are weighted by the mean
# gradient of the target logit; the map is the ReLU of the weighted sum on the 24 x 24 patch grid, upsampled to 512 px
# and set to zero outside the fundus. Target = the predicted grade (grade 1 if the prediction is 0, to ask where the
# model would look for early lesions).
# 
# **Pointing game:** DDR provides pixel masks of microaneurysms (MA), haemorrhages (HE), hard exudates (EX) and soft
# exudates (SE) for 757 images. The masks are carried through exactly the same crop as the images (`crop_box` ->
# square pad -> 512 px, nearest neighbour), and only DDR val/test images are used. A *hit* = the maximum of the map
# falls on a lesion pixel (also with a 16 px tolerance). Baselines: a random point inside the fundus disc and the image
# centre. *Lift* = share of the map's mass on lesions divided by the share of the disc that is lesion (1 = no better
# than uniform). **Deletion curve:** removing the most-highlighted patches should lower the predicted-class probability
# faster than removing random patches.
# ------------------------------------------------------------------------


# %% cell 11
ft_info = {}
for n_, p in seed_dirs.items():
    d_ = json.loads((p / "done.json").read_text()) if (p / "done.json").exists() else {}
    ft_info[n_] = (d_.get("best_val_qwk", -1), p, d_)
order = sorted(ft_info, key=lambda k: -ft_info[k][0])                 # best DDR-val seed first
BEST_SEED_DIR = ft_info[order[0]][1]
print("seeds by DDR val QWK:", [(k, round(ft_info[k][0], 4)) for k in order])

demo_cfg = {"seed_dirs": [str(ft_info[k][1]) for k in order], "ref_thr": THR, "img_size": ft_info[order[0]][2].get("img_size", 224),
            "debug": bool(ft_info[order[0]][2].get("debug", False)), "db_root": str(BASE), "index_dir": str(DEMO_DIR / "index"),
            "knn_vote": cfg6.get("knn_vote", {"k": 20, "tau": 0.02, "alpha": 0.0}), "use_head": False, "run": FT_RUN}
(DEMO_DIR / "index").mkdir(exist_ok=True)
(DEMO_DIR / "demo_config.json").write_text(json.dumps(demo_cfg, indent=1))
demo = D.Demo(DEMO_DIR / "demo_config.json", device=DEV, all_seeds=False)   # best seed only for the analysis below
M0, IMG = demo.models[0], demo.img


def read_cache(i):
    im = cv2.cvtColor(cv2.imread(str(BASE / allm["cache_path"].iloc[i]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return im if im.shape[0] == 512 else cv2.resize(im, (512, 512), interpolation=cv2.INTER_LINEAR)   # 512 in real runs


def fake_photo(cache):
    """A raw-looking upload: the 512 px image on a larger black camera frame."""
    ph = np.zeros((int(cache.shape[0] * 1.3), int(cache.shape[1] * 1.6), 3), np.uint8)
    ph[40:40 + cache.shape[0], 60:60 + cache.shape[1]] = cache
    return ph


# --- lesion masks
LES = ("MA", "HE", "EX", "SE")
mask_files, orig_files = {}, {}
for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
    pr = Path(root)
    if "segmentation" not in str(pr).lower():
        continue
    for f in files:
        stem, ext = os.path.splitext(f)
        if pr.name.upper() in LES and ext.lower() in (".tif", ".tiff", ".png", ".jpg"):
            mask_files.setdefault(stem, {})[pr.name.upper()] = pr / f
        elif ext.lower() in (".jpg", ".jpeg", ".png") and pr.name.lower() in ("image", "images"):
            orig_files[stem] = pr / f
ddr_ids = allm["image_id"].astype(str).values
cand = [i for i in np.where(VA | TE)[0] if ddr_ids[i] in mask_files]
print(f"lesion masks found for {len(mask_files)} images; {len(cand)} of them are DDR val/test images in the manifest")


def load_masks(i):
    """Union and per-type lesion masks of image i in the 512 x 512 cache geometry, or None."""
    stem = ddr_ids[i]
    op = orig_files.get(stem) or (Path(allm["path"].iloc[i]) if Path(str(allm["path"].iloc[i])).exists() else None)
    if op is None:
        return None
    bgr = cv2.imread(str(op), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    _, box = D.crop_box(rgb)
    out = {}
    for t, p in mask_files[stem].items():
        m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        m = (m > 0) if m.ndim == 2 else (m > 0).any(2)
        m = m.astype(np.uint8)
        if m.shape != rgb.shape[:2]:
            m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        out[t] = cv2.resize(D.pad_square(m, box), (512, 512), interpolation=cv2.INTER_NEAREST).astype(bool)
    return out or None


KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))          # 16 px tolerance
pg_rows, EX_CACHE = [], {}
t0 = time.time()
for n_done, i in enumerate(cand):
    ms = load_masks(i)
    if ms is None:
        continue
    union = np.any(list(ms.values()), axis=0)
    if union.sum() == 0:
        continue
    rgb = read_cache(i)
    x = D.to_tensor(rgb, IMG)
    with torch.no_grad():
        lo, _ = D.predict_logits(M0, x)
    pred = int(lo.argmax(1))
    cam, tgt = D.grad_cam(M0, x, cls=max(pred, 1))
    disc = D.fundus_disc(rgb)
    cam512 = D.upsample_cam(cam, 512, disc)
    py, px = np.unravel_index(cam512.argmax(), cam512.shape)
    union_d = cv2.dilate(union.astype(np.uint8), KER).astype(bool)
    n_disc = max(disc.sum(), 1)
    row = {"uid": allm["uid"].iloc[i], "split": allm["split"].iloc[i], "grade": int(y[i]), "pred": pred,
           "lesion_frac_of_disc": float(union.sum() / n_disc), "lesion_frac_tol": float((union_d & (disc > 0)).sum() / n_disc),
           "hit": bool(union[py, px]), "hit_tol16": bool(union_d[py, px]),
           "centre_hit": bool(union[256, 256]), "centre_hit_tol16": bool(union_d[256, 256]),
           "lift": float((cam512[union].sum() / max(cam512.sum(), 1e-9)) / (union.sum() / n_disc))}
    for t in LES:
        row[f"has_{t}"] = t in ms and bool(ms[t].any())
        row[f"hit_{t}"] = bool(ms[t][py, px]) if row[f"has_{t}"] else np.nan
    pg_rows.append(row)
    if len(EX_CACHE) < 40:
        EX_CACHE[i] = (rgb, cam512, ms, pred)
    if n_done % 100 == 0:
        print(f"  pointing game {n_done + 1}/{len(cand)} ({time.time() - t0:.0f}s)")
pg = pd.DataFrame(pg_rows)
pg.to_csv(RES / "explain_pointing.csv", index=False)

if len(pg):
    def boot_mean(v, B=1000):
        v = np.asarray(v, float); v = v[~np.isnan(v)]
        rng = np.random.default_rng(SEED)
        bm = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
        return f"{v.mean():.3f} {ci_str(bm)}"

    summ = [{"measure": "pointing-game hit (exact)", "model": boot_mean(pg.hit), "random point in disc": f"{pg.lesion_frac_of_disc.mean():.3f}",
             "image centre": f"{pg.centre_hit.mean():.3f}"},
            {"measure": "hit with 16 px tolerance", "model": boot_mean(pg.hit_tol16), "random point in disc": f"{pg.lesion_frac_tol.mean():.3f}",
             "image centre": f"{pg.centre_hit_tol16.mean():.3f}"},
            {"measure": "lift of the map's mass on lesions (1 = uniform)", "model": boot_mean(pg.lift), "random point in disc": "1.000", "image centre": ""}]
    for t in LES:
        k = pg[f"has_{t}"].sum()
        if k:
            summ.append({"measure": f"hit on {t} lesions (images that have {t}, n={int(k)})", "model": boot_mean(pg[f"hit_{t}"]),
                         "random point in disc": "", "image centre": ""})
    for lo_, hi_, nm in ((1, 1, "grade 1"), (2, 2, "grade 2"), (3, 4, "grades 3-4")):
        s_ = pg[(pg.grade >= lo_) & (pg.grade <= hi_)]
        if len(s_) > 5:
            summ.append({"measure": f"hit, true {nm} (n={len(s_)})", "model": boot_mean(s_.hit_tol16) + " (tol 16)", "random point in disc": f"{s_.lesion_frac_tol.mean():.3f}", "image centre": ""})
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "explain_summary.csv", index=False)
    print(f"\nPointing game on {len(pg)} DDR val/test images with lesion masks:")
    print(summ.to_string(index=False))
    # examples: 2 per grade 1-4 (correctly graded), CAM overlay with lesion outlines
    picks = []
    for g in (1, 2, 3, 4):
        ids = [i for i, v in EX_CACHE.items() if y[i] == g and v[3] == g]
        picks += ids[:2]
    if picks:
        fig, axs = plt.subplots(2, len(picks), figsize=(2.3 * len(picks), 4.8), squeeze=False)
        for c_, i in enumerate(picks):
            rgb, cam512, ms, pred = EX_CACHE[i]
            ov = D.overlay(rgb, cam512)
            for t, col in zip(LES, ((255, 255, 0), (255, 0, 255), (0, 255, 255), (255, 255, 255))):
                if t in ms:
                    cnts, _ = cv2.findContours(ms[t].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(ov, cnts, -1, col, 1)
            axs[0, c_].imshow(rgb); axs[1, c_].imshow(ov)
            axs[0, c_].set_title(f"true {y[i]} / pred {pred}", fontsize=8)
            for r_ in (0, 1):
                axs[r_, c_].axis("off")
        axs[1, 0].text(0, 540, "outlines: MA yellow, HE magenta, EX cyan, SE white", fontsize=7, transform=axs[1, 0].transData)
        plt.tight_layout(); plt.savefig(FIG / "explain_examples.png", dpi=130); plt.close()
else:
    print("No lesion masks matched (attach the DDR dataset incl. lesion_segmentation): pointing game skipped; the deletion curve below still runs.")

# --- deletion curve on 200 DDR test images
FR = [0, .05, .1, .2, .3, .5]
rng = np.random.default_rng(SEED)
sel_i = rng.choice(np.where(TE)[0], min(200, int(TE.sum())), replace=False)
curves = {"Grad-CAM": [], "random patches": []}
g_ = IMG // 14
for i in sel_i:
    x = D.to_tensor(read_cache(i), IMG)
    with torch.no_grad():
        lo, _ = D.predict_logits(M0, x)
    c0 = int(lo.argmax(1))
    cam, _ = D.grad_cam(M0, x, cls=c0)
    for mode in curves:
        order_ = np.argsort(-cam.ravel()) if mode == "Grad-CAM" else rng.permutation(g_ * g_)
        xs = []
        for f in FR:
            xx = x.clone()
            k = int(round(f * g_ * g_))
            for pi in order_[:k]:
                r_, c_ = divmod(int(pi), g_)
                xx[:, :, r_ * 14:(r_ + 1) * 14, c_ * 14:(c_ + 1) * 14] = 0
            xs.append(xx)
        with torch.no_grad():
            lo2, _ = D.predict_logits(M0, torch.cat(xs))
        curves[mode].append(F.softmax(lo2 / M0.T, 1)[:, c0].numpy())
del_df = pd.DataFrame({m: np.mean(v, 0) for m, v in curves.items()}, index=[f"{f:.0%}" for f in FR])
del_df.round(4).to_csv(RES / "explain_deletion.csv")
auc_del = {m: float(np.sum((np.mean(v, 0)[1:] + np.mean(v, 0)[:-1]) / 2 * np.diff(FR))) for m, v in curves.items()}
print("\nmean probability of the originally predicted grade after deleting the top x% patches (200 DDR test images):")
print(del_df.round(3).to_string())
print("area under the deletion curve (lower = the map points at evidence the model uses):", {k: round(v, 4) for k, v in auc_del.items()})
fig, ax = plt.subplots(figsize=(5, 3.6))
for m, c in (("Grad-CAM", "#257de0"), ("random patches", "#6b6b6b")):
    ax.plot(FR, np.mean(curves[m], 0), "o-", color=c, ms=4, label=m)
ax.set_xlabel("fraction of patches deleted"); ax.set_ylabel("probability of the predicted grade")
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "explain_deletion.png", dpi=130); plt.close()


# ------------------------------------------------------------------------
# ## 5. Error analysis
# Galleries of the **most confident mistakes** of the final model for each error pattern (10 each, DDR test and
# Messidor-2), with `true -> predicted (confidence)`. Look at them for the report: image quality, lesion size, label
# noise (grade 0 vs 1, 1 vs 2 are the known disagreement zones in DR grading).
# ------------------------------------------------------------------------


# %% cell 13
patterns = {
    "DDR test": {"under-graded by 2 or more grades": lambda t, p: (t - p) >= 2,
                 "over-graded by 2 or more grades": lambda t, p: (p - t) >= 2,
                 "grade 1 missed (predicted 0)": lambda t, p: (t == 1) & (p == 0),
                 "grade 0 called 1": lambda t, p: (t == 0) & (p == 1),
                 "referable missed (true >= 2, predicted <= 1)": lambda t, p: (t >= 2) & (p <= 1)},
    "Messidor-2": {"referable missed (true >= 2, predicted <= 1)": lambda t, p: (t >= 2) & (p <= 1),
                   "false referable (true <= 1, predicted >= 2)": lambda t, p: (t <= 1) & (p >= 2),
                   "under-graded by 2 or more grades": lambda t, p: (t - p) >= 2}}
err_rows = []
for s, pats in patterns.items():
    sel = np.where(SETS[s])[0]
    for pname, fn in pats.items():
        bad = sel[fn(y[sel], PRED[sel])]
        conf = P_TS[bad].max(1) if len(bad) else np.array([])
        top = bad[np.argsort(-conf)][:10]
        err_rows.append({"set": s, "pattern": pname, "n_errors": len(bad), "share_of_set": len(bad) / len(sel)})
        if len(top) == 0:
            continue
        fig, axs = plt.subplots(2, 5, figsize=(11, 4.9))
        for a_ in axs.ravel():
            a_.axis("off")
        for a_, i in zip(axs.ravel(), top):
            a_.imshow(read_cache(i))
            a_.set_title(f"{y[i]} -> {PRED[i]} ({P_TS[i].max():.2f})", fontsize=8)
        fig.suptitle(f"{s}: {pname} (n={len(bad)}); the 10 most confident", fontsize=9)
        plt.tight_layout()
        plt.savefig(FIG / f"errors_{s.replace(' ', '_')}_{pname.split(' (')[0].replace(' ', '_').replace('>=', 'ge').replace('<=', 'le')}.png", dpi=110)
        plt.close()
err = pd.DataFrame(err_rows)
err.round(4).to_csv(RES / "error_patterns.csv", index=False)
print(err.round(4).to_string(index=False))


# ------------------------------------------------------------------------
# ## 6. Efficiency and robustness
# ------------------------------------------------------------------------


# %% cell 15
def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def timeit(fn, n=10, warm=3):
    for _ in range(warm):
        fn()
    sync(); t = time.time()
    for _ in range(n):
        fn()
    sync()
    return (time.time() - t) / n * 1000


xb1 = D.to_tensor(read_cache(int(np.where(TE)[0][0])), IMG)
xb16 = xb1.repeat(16, 1, 1, 1)
n_par = sum(p.numel() for p in M0.parameters()) / 1e6
eff = [{"item": "classifier parameters (M)", "value": round(n_par, 1)},
       {"item": "checkpoint size, fp16 (MB)", "value": round(os.path.getsize(BEST_SEED_DIR / "best_fp16.pt") / 1e6, 1)},
       {"item": f"forward, batch 1, {IMG} px, with flip averaging (ms, {DEV})", "value": round(timeit(lambda: D.predict_logits(M0, xb1)), 1)},
       {"item": f"forward, batch 16, per image (ms, {DEV})", "value": round(timeit(lambda: D.predict_logits(M0, xb16), 5) / 16, 1)},
       {"item": f"Grad-CAM (forward + backward, ms, {DEV})", "value": round(timeit(lambda: D.grad_cam(M0, xb1), 5), 1)}]
print(pd.DataFrame(eff).to_string(index=False))

# robustness: perturb the 512 px images of 400 DDR test images, grade again (best seed, temperature-scaled)
def jpeg(a, q):
    ok, b = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(b, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


PERT = {"clean": lambda a: a,
        "blur sigma 2": lambda a: cv2.GaussianBlur(a, (0, 0), 2),
        "blur sigma 4": lambda a: cv2.GaussianBlur(a, (0, 0), 4),
        "darker (x0.6)": lambda a: np.clip(a * 0.6, 0, 255).astype(np.uint8),
        "brighter (x1.4)": lambda a: np.clip(a * 1.4, 0, 255).astype(np.uint8),
        "JPEG quality 20": lambda a: jpeg(a, 20),
        "gaussian noise sd 10": lambda a: np.clip(a + np.random.default_rng(0).normal(0, 10, a.shape) * (a.max(2, keepdims=True) > 8), 0, 255).astype(np.uint8)}
rob_i = np.random.default_rng(SEED).choice(np.where(TE)[0], min(400, int(TE.sum())), replace=False)
rob, clean_pred = [], None
for name, fn in PERT.items():
    preds = []
    for k in range(0, len(rob_i), 16):
        xs = torch.cat([D.to_tensor(fn(read_cache(i)), IMG) for i in rob_i[k:k + 16]])
        lo, _ = D.predict_logits(M0, xs)
        preds.append(lo.argmax(1).numpy())
    pr = np.concatenate(preds)
    if clean_pred is None:
        clean_pred = pr
    bq = [qwk(y[rob_i][b], pr[b]) for b in (np.random.default_rng(SEED + 1).integers(0, len(pr), (500, len(pr))))]
    rob.append({"perturbation": name, "qwk": qwk(y[rob_i], pr), "qwk_ci": ci_str(bq), "same_grade_as_clean": float((pr == clean_pred).mean()),
                "mean_abs_grade_shift": float(np.abs(pr - clean_pred).mean())})
rob = pd.DataFrame(rob)
rob.round(4).to_csv(RES / "robustness.csv", index=False)
print(rob.round(3).to_string(index=False))


# ------------------------------------------------------------------------
# ## 7. The demo
# `demo/dr_demo.py` is the whole application: **photo -> `crop_fundus` -> 512 px JPEG round trip -> grade probabilities
# (mean of the temperature-scaled seeds, flip-averaged) -> referable flag at the DDR-val threshold -> Grad-CAM overlay
# -> the 5 most similar DDR cases (DDR train + val) with their grades and a similarity-weighted vote**. The
# retrieval index is the one saved by notebook 06 (fine-tuned features -> standardise -> metric head -> L2). If that
# index does not match this checkpoint (checked below on 16 database images) a plain cosine index on the fine-tuned
# features is rebuilt here. The demo reads a small JSON config, so it can run outside this notebook.
# ------------------------------------------------------------------------


# %% cell 17
DB_TV = np.where(is_ddr & np.isin(allm["split"].values, ["train", "val"]))[0]
idx_dir = DEMO_DIR / "index"
nb06_idx = cfg6_path.parent if cfg6_path else None
use_head = False
if nb06_idx and str(cfg6.get("representation", "")).startswith("Fine-tuned") and cfg6.get("processing") in ("metric head", "raw") \
        and (nb06_idx / "db_vectors.npy").exists():
    import shutil
    for f in ("db_vectors.npy", "db_meta.csv", "head.pt"):
        if (nb06_idx / f).exists():
            shutil.copy(nb06_idx / f, idx_dir / f)
    demo_cfg["use_head"] = use_head = (cfg6["processing"] == "metric head")
    demo_cfg["knn_vote"] = cfg6["knn_vote"]
    (DEMO_DIR / "demo_config.json").write_text(json.dumps(demo_cfg, indent=1))
    demo = D.Demo(DEMO_DIR / "demo_config.json", device=DEV, all_seeds=False)


def check_index(demo, n=16):
    """Cosine between stored vectors and vectors recomputed from the current checkpoint (should be ~1)."""
    if demo.db is None or len(demo.db) != len(demo.meta):
        return -1.0
    rs = np.random.default_rng(SEED).choice(len(demo.meta), n, replace=False)
    cs = []
    for r in rs:
        u = demo.meta["uid"].iloc[r]
        x = D.to_tensor(read_cache(int(uid_pos[u])), IMG)
        _, f = D.predict_logits(demo.models[0], x)
        z = demo.embed(f.numpy())[0]
        cs.append(float(z @ demo.db[r]) if z.shape == demo.db[r].shape else -1.0)
    return float(np.min(cs))


mc = check_index(demo)
print(f"index check against the nb06 index: minimum cosine {mc:.4f}")
if mc < 0.98:
    print("-> rebuilding the retrieval index from this checkpoint (cosine on fine-tuned features, no metric head)")
    feats = []
    for k in range(0, len(DB_TV), 32):
        xs = torch.cat([D.to_tensor(read_cache(int(i)), IMG) for i in DB_TV[k:k + 32]])
        feats.append(D.predict_logits(demo.models[0], xs, tta=False)[1].numpy())
        if (k // 32) % 40 == 0:
            print(f"  features {min(k + 32, len(DB_TV))}/{len(DB_TV)}")
    Zdb = np.concatenate(feats).astype(np.float32)
    Zdb /= np.linalg.norm(Zdb, axis=1, keepdims=True) + 1e-12
    np.save(idx_dir / "db_vectors.npy", Zdb)
    allm.iloc[DB_TV][["uid", "dataset", "image_id", "split", "grade", "cache_path"]].to_csv(idx_dir / "db_meta.csv", index=False)
    if (idx_dir / "head.pt").exists():
        (idx_dir / "head.pt").unlink()
    demo_cfg["use_head"] = False
    demo_cfg["knn_vote"] = {"k": 20, "tau": 0.02, "alpha": 0.0}
    (DEMO_DIR / "demo_config.json").write_text(json.dumps(demo_cfg, indent=1))
    demo = D.Demo(DEMO_DIR / "demo_config.json", device=DEV, all_seeds=False)
    mc = check_index(demo)
    print(f"index check after the rebuild: minimum cosine {mc:.4f}")
assert mc > 0.98, "retrieval index does not match the checkpoint"

# full demo (all seeds on GPU), end-to-end test with a raw-looking photo: the cached image on a larger black canvas
demo = D.Demo(DEMO_DIR / "demo_config.json", device=DEV)
print(f"demo ready: {len(demo.models)} seed(s), {len(demo.db)} database cases, retrieval head: {demo.head is not None}")
test_ids = [int(np.where(TE & (y == g))[0][0]) for g in range(5) if (TE & (y == g)).any()]
fig, axs = plt.subplots(len(test_ids), 7, figsize=(15, 2.3 * len(test_ids)), squeeze=False)
for r_, i in enumerate(test_ids):
    photo = fake_photo(read_cache(i))
    r = demo.predict(photo)
    axs[r_, 0].imshow(photo); axs[r_, 0].set_title(f"upload (true grade {y[i]})", fontsize=8)
    axs[r_, 1].imshow(r["cam_overlay"])
    axs[r_, 1].set_title(f"pred {r['grade']} | referable {r['referable']} ({r['ref_prob']:.2f}) | {r['seconds']:.1f}s", fontsize=7)
    for c_, (m_, s_) in enumerate(r["neighbours"]):
        axs[r_, 2 + c_].imshow(demo.thumb(m_)); axs[r_, 2 + c_].set_title(f"grade {m_['grade']} | sim {s_:.2f}", fontsize=8)
    for a_ in axs[r_]:
        a_.axis("off")
    print(f"true {y[i]} -> predicted {r['grade']}, probabilities {np.round(r['probs'], 2).tolist()}, "
          f"neighbour grades {[m_['grade'] for m_, _ in r['neighbours']]}, vote {np.round(r['knn_probs'], 2).tolist()}")
plt.tight_layout(); plt.savefig(FIG / "demo_examples.png", dpi=120); plt.close()
# the demo on a raw-looking photo must agree with the cached-image pipeline used for all the numbers above
agree = []
for i in test_ids:
    cache = read_cache(i)
    agree.append(np.abs(demo.predict(fake_photo(cache))["probs"] - demo.predict_cached(cache, cam=False)["probs"]).max())
print("max probability difference, uploaded photo vs cached image:", np.round(agree, 3).tolist())


# ------------------------------------------------------------------------
# ### Launch the app
# Set `LAUNCH_DEMO=1` to start the Gradio interface (public link for 72 h on Kaggle with internet on). The same app runs
# anywhere with `python demo/dr_demo.py --config demo/demo_config.json --share` once the checkpoints and the index folder are available.
# ------------------------------------------------------------------------


# %% cell 19
try:
    import gradio as gr
    ui = D.build_ui(demo)
    print("gradio", gr.__version__, "- interface built")
except ImportError:
    ui = None
    if LAUNCH_DEMO:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"], check=False)
        import gradio as gr
        ui = D.build_ui(demo)
    else:
        print("gradio is not installed (only needed to launch the app; pip install gradio)")
if LAUNCH_DEMO and ui is not None:
    ui.launch(share=True, debug=False)


# ------------------------------------------------------------------------
# ## 8. Reproducibility manifest and summary
# ------------------------------------------------------------------------


# %% cell 21
import importlib.metadata as md
vers = {}
for p in ("numpy", "pandas", "scikit-learn", "torch", "timm", "scipy", "xgboost", "faiss-cpu", "gradio"):
    try:
        vers[p] = md.version(p)
    except Exception:
        pass
vers["opencv"] = cv2.__version__
try:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(WORK)).stdout.strip()
except Exception:
    commit = ""
files = {str(p.relative_to(WORK)): os.path.getsize(p) for p in sorted(list(RES.glob("*")) + list(FIG.glob("*")) + list(DEMO_DIR.glob("*.*")))}
manifest = {"final_run": FT_RUN, "seeds": list(seed_dirs), "seed_val_qwk": {k: ft_info[k][0] for k in ft_info},
            "temperature_per_seed": {k: ft_info[k][2].get("temperature") for k in ft_info}, "referable_threshold": THR,
            "python": platform.python_version(), "versions": vers, "device": DEV, "git_commit": commit,
            "n_images": {k: int(v.sum()) for k, v in SETS.items()}, "files": files}
(RES / "final_manifest.json").write_text(json.dumps(manifest, indent=1))

r = lambda s: fm[fm.eval_set == s].iloc[0]
lines = [f"# Final summary ({FT_RUN}, {len(seed_dirs)} seeds, temperature-scaled mean)", "",
         "| set | n | QWK [95% CI] | AUROC referable | sensitivity | specificity | ECE | within 1 grade |", "|---|---|---|---|---|---|---|---|"]
for s in SETS:
    q = r(s)
    lines.append(f"| {s} | {q.n} | {q.qwk:.3f} {q.qwk_ci} | {q.auc_referable:.3f} {q.auc_ci} | {q.sens_referable:.3f} | "
                 f"{q.spec_referable:.3f} | {q.ece_temp:.3f} | {q.within_1_grade:.3f} |")
if len(pg):
    lines += ["", f"Pointing game ({len(pg)} DDR val/test images with lesion masks): hit {pg.hit.mean():.3f} exact, {pg.hit_tol16.mean():.3f} with "
              f"16 px tolerance (random point {pg.lesion_frac_tol.mean():.3f}, centre {pg.centre_hit_tol16.mean():.3f}); lift {pg.lift.mean():.2f}."]
lines += ["", f"Deletion-curve AUC: Grad-CAM {auc_del['Grad-CAM']:.3f} vs random {auc_del['random patches']:.3f} (lower is better)."]
(RES / "final_summary.md").write_text("\n".join(lines))
print("\n".join(lines))
print("\ndone — commit results/*.csv, reports/*.png, demo/dr_demo.py and demo/demo_config.json (not checkpoints, vectors or images)")
