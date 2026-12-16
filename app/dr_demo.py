"""DR grading demo: one fundus photo -> grade probabilities, referable flag, Grad-CAM map, 5 most similar DDR cases.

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
