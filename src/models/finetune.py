"""Stage 04 - Family 1 full fine-tuning of a ViT-L backbone.

Extracted verbatim (code cells concatenated in order, markdown cells kept as
banners) from notebooks/04-finetune.ipynb so the pipeline code lives in src/ as planned.
The notebooks remain the executed record (notebooks/); this script is the
canonical runnable source. It was written for Kaggle (2 x T4, inputs attached):
paths such as /kaggle/input/... and /kaggle/working/... inside are unchanged.
See README.md ("Reproducing the results") for inputs/outputs of this stage.
"""


# ------------------------------------------------------------------------
# # 04 — Family 1: full fine-tuning of a ViT-L backbone (PyTorch)
# 
# Run it once per backbone (`BACKBONE = "DINOv2"`, `"RETFound-DINOv2"` or `"DINOv3"`).
# Each run trains up to N_SEEDS seeds and stops by itself before the time limit.
# 
# **Inputs** (Add Input): output of notebook 01; the RETFound-DINOv2 model (for that run);
# optionally a previous version of *this* notebook's output (completed seeds are reused, not re-run).
# **Settings:** GPU T4 x2 (or P100), internet ON (DINOv2 / DINOv3 weights are downloaded; if the DINOv3 download is refused, accept its licence on Hugging Face and add a Kaggle secret `HF_TOKEN`).
# 
# **Recipe** — the RETFound authors' fine-tuning recipe (`main_finetune.py`), shortened to fit Kaggle:
# 
# | setting | RETFound default | here | why |
# |---|---|---|---|
# | optimizer | AdamW | AdamW | same |
# | learning rate | 5e-3 x batch/256 | 5e-3 x 32/256 = 6.25e-4 | same rule |
# | layer-wise LR decay | 0.65 | 0.65 | early blocks change little: keeps the pre-trained features |
# | weight decay / drop path | 0.05 / 0.2 | 0.05 / 0.2 | same |
# | schedule | 10 warm-up + cosine, 50 epochs | 3 warm-up + cosine, 20 epochs | 12 h budget for 3 seeds |
# | pooling | mean of patch tokens | mean of patch tokens (after the final norm) | same idea; keeps the pre-trained norm |
# | loss | cross-entropy | cross-entropy (CORAL ordinal loss as an option) | plan: ordinal vs CE experiment |
# | imbalance | none | square-root class-balanced sampling | plan: rare grades (severe NPDR: 118 train images) |
# | augmentation | RandAugment + random erasing | crop 80-100%, flips, rotation, mild colour jitter | plan: fundus-specific, no lesion cut-out |
# | input | 224 px, ImageNet normalization | same | same as notebook 03 |
# 
# **Protocol:** train on DDR train only; pick the best epoch by DDR val QWK; fit temperature scaling and
# the referable-DR threshold on DDR val only; then evaluate once on DDR test, Messidor-2, APTOS
# (horizontal-flip test-time averaging). Seeds: mean ± sd. Probabilities are saved for the
# comparison and ensemble notebooks.
# 
# **Switches** (environment variables or edit the line in the settings cell; the defaults reproduce the
# finished baseline runs exactly, so existing outputs stay valid):
# 
# | switch | values | what it does |
# |---|---|---|
# | `BACKBONE` | `DINOv2`, `RETFound-DINOv2`, `DINOv3` | which pre-trained ViT-L (DINOv3 = ViT-L/16 with RoPE and 4 register tokens, timm `vit_large_patch16_dinov3.lvd1689m`; its weights are under Meta's DINOv3 licence) |
# | `LOSS` | `ce`, `coral`, `mse` | cross-entropy / CORAL ordinal / regression (probabilities from a Gaussian around the predicted grade, spread fitted on DDR val) |
# | `IMG_SIZE` | 224 (default), 336, 448 (multiple of 14 for the DINOv2 models, of 16 for DINOv3) | input resolution; batch per GPU shrinks and gradient accumulation keeps the effective batch at 32; 448 also turns on gradient checkpointing |
# | `EMA` | 0 / 1 | keep an exponential moving average of the weights and select/evaluate with it |
# | `AUG` | `base`, `strong` | `strong` adds blur, auto-contrast, per-channel gain and random CLAHE to reduce camera dependence |
# | `N_SEEDS`, `EPOCHS` | integers | e.g. 1 seed for a quick ablation |
# 
# **Time gate:** the run stops before `TIME_LIMIT_H`. Before each new seed it checks whether a whole
# seed (measured on the previous one) still fits; inside a seed it checks before every epoch and
# stops early, keeping the best epoch so far, if the next epoch plus final evaluation would not fit.
# ------------------------------------------------------------------------


# %% cell 1
import os
import json
import time
import math
import copy
import random
import shutil
import warnings
from pathlib import Path

T_START = time.time()
BACKBONE = os.environ.get("BACKBONE", "DINOv3")          # "DINOv2", "RETFound-DINOv2" or "DINOv3"
LOSS = os.environ.get("LOSS", "ce")                      # "ce", "coral" (ordinal) or "mse" (regression)
IMG_SIZE = int(os.environ.get("IMG_SIZE", 336))          # multiple of 14 (DINOv2 models) or 16 (DINOv3)
EMA = os.environ.get("EMA", "0") == "1"
EMA_DECAY = 0.998
AUG = os.environ.get("AUG", "base")                      # "base" or "strong"
N_SEEDS = int(os.environ.get("N_SEEDS", 1))
EPOCHS = int(os.environ.get("EPOCHS", 25))
TIME_LIMIT_H = float(os.environ.get("TIME_LIMIT_H", 11.5))   # Kaggle sessions end at 12 h
DEBUG = os.environ.get("FT_DEBUG") == "1"                # tiny model, few steps: checks the code only

assert BACKBONE in ("DINOv2", "RETFound-DINOv2", "DINOv3"), BACKBONE
assert IMG_SIZE % (16 if BACKBONE == "DINOv3" else 14) == 0 and LOSS in ("ce", "coral", "mse") and AUG in ("base", "strong")
BPG = {224: 16, 336: 8, 448: 4}.get(IMG_SIZE, max(2, int(16 * (224 / IMG_SIZE) ** 2)))   # per-GPU batch (T4, 16 GB)
HP = dict(epochs=EPOCHS, warmup_epochs=3, batch_per_gpu=BPG, eff_batch=32, blr=5e-3, layer_decay=0.65,
          weight_decay=0.05, drop_path=0.2, min_lr=1e-6, img_size=IMG_SIZE, patience=6, tta_hflip=True,
          grad_checkpointing=IMG_SIZE >= 448, ema=EMA, ema_decay=EMA_DECAY, aug=AUG)
if DEBUG:
    HP.update(epochs=2, warmup_epochs=1, batch_per_gpu=4, eff_batch=8, grad_checkpointing=IMG_SIZE >= 448)

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

try:   # optional: a Hugging Face token stored as a Kaggle secret named HF_TOKEN (only needed if the DINOv3 download is refused)
    from kaggle_secrets import UserSecretsClient
    os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass
from timm.layers import resample_abs_pos_embed
from torchvision.transforms import v2 as T
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
from sklearn.metrics import (cohen_kappa_score, accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score, roc_curve)

INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
RUN = f"{BACKBONE}_{LOSS}" + (f"_img{IMG_SIZE}" if IMG_SIZE != 224 else "") + ("_ema" if EMA else "") \
      + ("_augstrong" if AUG == "strong" else "")      # defaults keep the old folder name
OUT = WORK / "finetune" / RUN
OUT.mkdir(parents=True, exist_ok=True)
N_GPU = torch.cuda.device_count()
DEVICE = "cuda" if N_GPU else "cpu"
print(f"run {RUN} | backbone {BACKBONE} | loss {LOSS} | img {IMG_SIZE} | ema {EMA} | aug {AUG} | GPUs: {N_GPU} "
      f"{[torch.cuda.get_device_name(i) for i in range(N_GPU)]} | time limit {TIME_LIMIT_H} h | debug {DEBUG}")


def find(pattern):
    for root, _, files in sorted(os.walk(INPUT_ROOT, followlinks=True)):
        for f in sorted(files):
            p = Path(root) / f
            if str(p).endswith("/" + pattern):
                return p
    return None


def elapsed_h():
    return (time.time() - T_START) / 3600


# ------------------------------------------------------------------------
# ## 1. Data
# ------------------------------------------------------------------------


# %% cell 3
man = find("manifests/all.csv")
assert man, "attach the output of notebook 01"
BASE = man.parent.parent
allm = pd.read_csv(man, keep_default_na=False)
allm["abs_path"] = [str(BASE / p) for p in allm["cache_path"]]
y_all = allm["grade"].astype(int).values
is_ddr = (allm["dataset"] == "ddr").values
SETS = {
    "DDR val": is_ddr & (allm["split"] == "val").values,
    "DDR test": is_ddr & (allm["split"] == "test").values,
    "Messidor-2": (allm["dataset"] == "messidor2").values,
    "APTOS": (allm["dataset"] == "aptos").values,
}
TRAIN = is_ddr & (allm["split"] == "train").values
if DEBUG:   # small subsets so the whole notebook runs on CPU in minutes
    rng = np.random.default_rng(0)
    def _sub(m, k):
        idx = np.where(m)[0]
        out = np.zeros_like(m)
        out[rng.choice(idx, min(k, len(idx)), replace=False)] = True
        return out
    TRAIN = _sub(TRAIN, 32)
    SETS = {k: _sub(v, 24) for k, v in SETS.items()}
print("train images:", TRAIN.sum(), "|", {k: int(v.sum()) for k, v in SETS.items()})

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
class ChannelGain:
    """Random per-channel gain: imitates different camera colour balances (strong augmentation)."""
    def __init__(self, lo=0.85, hi=1.15):
        self.lo, self.hi = lo, hi

    def __call__(self, x):
        g = torch.empty(3, 1, 1).uniform_(self.lo, self.hi)
        return (x * g).clamp(0, 1)


if AUG == "strong":
    aug_color = [T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
                 T.RandomAutocontrast(p=0.3),
                 T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3)]
    post_gain = [ChannelGain()]
else:
    aug_color = [T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02)]
    post_gain = []
train_tf = T.Compose([
    T.RandomResizedCrop(HP["img_size"], scale=(0.8, 1.0), ratio=(0.95, 1.05), antialias=True),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(180), *aug_color,
    T.ToDtype(torch.float32, scale=True), *post_gain, T.Normalize(MEAN, STD)])
TRAIN_LOAD = int(round(HP["img_size"] * 256 / 224))     # cached image is resized to this, then randomly cropped
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def random_clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = _CLAHE.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
eval_tf = T.Compose([T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


class FundusDS(torch.utils.data.Dataset):
    def __init__(self, idx, train):
        self.paths = allm["abs_path"].values[idx]
        self.y = y_all[idx]
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rgb = cv2.cvtColor(cv2.imread(self.paths[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        size = TRAIN_LOAD if self.train else HP["img_size"]   # train: random crop from a slightly larger image
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        if self.train and AUG == "strong" and random.random() < 0.3:
            rgb = random_clahe(rgb)
        x = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        return (train_tf if self.train else eval_tf)(x), int(self.y[i])


def train_loader(seed):
    idx = np.where(TRAIN)[0]
    counts = np.bincount(y_all[idx], minlength=5)
    w = 1.0 / np.sqrt(counts[y_all[idx]])            # square-root balancing: rare grades x2-7, not x26
    g = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(idx),
                                                     replacement=True, generator=g)
    return torch.utils.data.DataLoader(FundusDS(idx, True), batch_size=HP["batch_per_gpu"] * max(N_GPU, 1),
                                       sampler=sampler, num_workers=min(4, os.cpu_count()),
                                       pin_memory=N_GPU > 0, drop_last=True,
                                       persistent_workers=min(4, os.cpu_count()) > 0)


def eval_loader(mask):
    return torch.utils.data.DataLoader(FundusDS(np.where(mask)[0], False), batch_size=64 if IMG_SIZE <= 224 else 24, shuffle=False,
                                       num_workers=min(4, os.cpu_count()), pin_memory=N_GPU > 0)


# ------------------------------------------------------------------------
# ## 2. Model: backbone + head (linear for CE, CORAL for ordinal)
# ------------------------------------------------------------------------


# %% cell 5
CKPT = find("RETFound_dinov2_meh.pth")
TIMM_NAME = {"DINOv2": "vit_large_patch14_dinov2.lvd142m", "RETFound-DINOv2": "vit_large_patch14_dinov2.lvd142m",
             "DINOv3": "vit_large_patch16_dinov3.lvd1689m"}      # DINOv3 weights are downloaded from the Hugging Face hub (internet ON)


class CoralHead(nn.Module):
    """CORAL: one shared weight vector, 4 ordered biases -> P(grade > k), k = 0..3 (rank-consistent)."""
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 1, bias=False)
        self.bias = nn.Parameter(torch.arange(4, 0, -1).float() * 0.5 - 1.0)

    def forward(self, z):
        return self.fc(z) + self.bias


class Net(nn.Module):
    def __init__(self, backbone, n_out):
        super().__init__()
        self.backbone = backbone
        d = backbone.num_features
        self.head = CoralHead(d) if LOSS == "coral" else nn.Linear(d, n_out)
        if LOSS in ("ce", "mse"):
            nn.init.trunc_normal_(self.head.weight, std=2e-5)   # as in RETFound / MAE fine-tuning
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.backbone(x))


def build_backbone():
    kw = dict(num_classes=0, global_pool="avg", drop_path_rate=HP["drop_path"])
    if BACKBONE != "DINOv3":
        kw["fc_norm"] = False                  # ViT class: keep the pre-trained final norm before the head (DINOv3's Eva class already does)
    if DEBUG:
        name = "vit_small_patch16_dinov3" if BACKBONE == "DINOv3" else "vit_small_patch14_dinov2"
        m = timm.create_model(name, pretrained=False, img_size=HP["img_size"], **kw)
        m.set_grad_checkpointing(HP["grad_checkpointing"])
        return m
    if BACKBONE in ("DINOv2", "DINOv3"):
        m = timm.create_model(TIMM_NAME[BACKBONE], pretrained=True, img_size=HP["img_size"], **kw)
        m.set_grad_checkpointing(HP["grad_checkpointing"])
        return m
    assert CKPT, "attach the RETFound-DINOv2 model"
    m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=False, img_size=HP["img_size"], **kw)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = sd.get("teacher", sd.get("model", sd))
    sd = {k.replace("module.", "").replace("backbone.", "").replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2."): v
          for k, v in sd.items() if not k.startswith(("dino_head", "ibot_head", "mask_token"))}
    sd = {k: v for k, v in sd.items() if not k.startswith("mask_token")}
    if sd["pos_embed"].shape != m.pos_embed.shape:
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=m.patch_embed.grid_size,
                                                 num_prefix_tokens=m.num_prefix_tokens)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing, missing[:5]
    m.set_grad_checkpointing(HP["grad_checkpointing"])
    return m


def param_groups(model):
    """Layer-wise LR decay (as in RETFound/BEiT): scale = decay^(depth - layer_id); no WD on norms/biases/tokens."""
    depth = len(model.backbone.blocks)
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("head"):
            lid = depth + 1
        elif n.startswith("backbone.blocks."):
            lid = int(n.split(".")[2]) + 1
        elif n.startswith(("backbone.norm", "backbone.fc_norm")):
            lid = depth + 1
        else:                                   # patch_embed, cls_token, pos_embed, reg tokens
            lid = 0
        no_wd = p.ndim == 1 or n.endswith(("cls_token", "pos_embed", "reg_token")) or "gamma" in n
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "lr_scale": HP["layer_decay"] ** (depth + 1 - lid),
                           "weight_decay": 0.0 if no_wd else HP["weight_decay"]}
        groups[key]["params"].append(p)
    return list(groups.values())


# ------------------------------------------------------------------------
# ## 3. Loss, probabilities, metrics
# ------------------------------------------------------------------------


# %% cell 7
LABELS = [0, 1, 2, 3, 4]


SIGMA0 = 0.5     # regression: Gaussian spread (in grades) that gives pseudo-probabilities; scaled by the fitted T


def reg_logits(out, T=1.0):
    """Regression head -> logits over the 5 grades: -(r - k)^2 / (2 (SIGMA0 T)^2)."""
    r = out.reshape(-1, 1).float()
    k = torch.arange(5, device=r.device, dtype=r.dtype)[None]
    return -(r - k) ** 2 / (2 * (SIGMA0 * T) ** 2)


def loss_fn(out, yb):
    if LOSS == "mse":
        return F.mse_loss(out.reshape(-1).float(), yb.float())
    if LOSS == "coral":
        levels = (yb[:, None] > torch.arange(4, device=yb.device)[None]).float()   # [y>0, y>1, y>2, y>3]
        return F.binary_cross_entropy_with_logits(out, levels)
    return F.cross_entropy(out, yb)


def to_proba(out, T=1.0):
    """Class probabilities (N, 5) from logits (CE), cumulative logits (CORAL) or a regression output (MSE).
    T is the temperature fitted on DDR val (T=1: raw)."""
    if LOSS == "mse":
        return reg_logits(out, T).softmax(1)
    out = out / T
    if LOSS == "coral":
        p_gt = torch.sigmoid(out)                                   # P(y > k)
        cum = torch.cat([torch.ones_like(p_gt[:, :1]), p_gt, torch.zeros_like(p_gt[:, :1])], 1)
        return (cum[:, :-1] - cum[:, 1:]).clamp_min(0)              # rank-consistent: non-negative
    return out.softmax(1)


def predict_grade(proba):
    if LOSS == "coral":   # CORAL rule: count of P(y > k) > 0.5
        p_gt = 1 - np.cumsum(proba, 1)[:, :4]
        return (p_gt > 0.5).sum(1)
    return proba.argmax(1)


def qwk(yt, yp):
    return cohen_kappa_score(yt, yp, weights="quadratic", labels=LABELS)


def ece_score(yt, proba, bins=15):
    conf, pred = proba.max(1), proba.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs((pred[s] == yt[s]).mean() - conf[s].mean())
    return e


def metrics(yt, proba, thr):
    pred = predict_grade(proba)
    ref, pref = (yt >= 2).astype(int), proba[:, 2:].sum(1)
    m = {"qwk": qwk(yt, pred), "acc": accuracy_score(yt, pred), "bal_acc": balanced_accuracy_score(yt, pred),
         "macro_f1": f1_score(yt, pred, average="macro", labels=LABELS, zero_division=0),
         "auc_referable": roc_auc_score(ref, pref) if 0 < ref.sum() < len(ref) else np.nan,
         "sens_referable": ((pref >= thr) & (ref == 1)).sum() / max(ref.sum(), 1),
         "spec_referable": ((pref < thr) & (ref == 0)).sum() / max((ref == 0).sum(), 1),
         "ece": ece_score(yt, proba), "brier": float(np.mean(np.sum((proba - np.eye(5)[yt]) ** 2, 1)))}
    for c, r in zip(LABELS, recall_score(yt, pred, labels=LABELS, average=None, zero_division=0)):
        m[f"recall_g{c}"] = r
    return m


def referable_threshold(yt, proba):
    fpr, tpr, thr = roc_curve((yt >= 2).astype(int), proba[:, 2:].sum(1))
    return float(thr[np.argmax(tpr - fpr)])


@torch.no_grad()
def infer(model, mask, tta=False):
    """Raw outputs (logits) for the images in `mask`; optional horizontal-flip averaging of logits."""
    model.eval()
    outs = []
    for xb, _ in eval_loader(mask):
        xb = xb.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=N_GPU > 0):
            o = model(xb).float()
            if tta:
                o = (o + model(torch.flip(xb, dims=[3])).float()) / 2
        outs.append(o.cpu())
    return torch.cat(outs)


def fit_temperature(logits, yt):
    """Temperature scaling on DDR val (Guo et al. 2017): one scalar T minimizing NLL
    (for regression, T scales the Gaussian spread)."""
    log_t = torch.zeros(1, requires_grad=True)
    yt_t = torch.tensor(yt)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        z = logits / log_t.exp()
        if LOSS == "mse":
            loss = F.cross_entropy(reg_logits(logits, log_t.exp()), yt_t)
        elif LOSS == "coral":
            levels = (yt_t[:, None] > torch.arange(4)[None]).float()
            loss = F.binary_cross_entropy_with_logits(z, levels)
        else:
            loss = F.cross_entropy(z, yt_t)
        loss.backward()
        return loss
    opt.step(closure)
    return log_t.exp().item()


# ------------------------------------------------------------------------
# ## 4. One seed: train, select best epoch on DDR val, evaluate once
# Inside a seed the time gate runs before every epoch.
# ------------------------------------------------------------------------


# %% cell 9
FINAL_EVAL_RESERVE_H = 0.05 if DEBUG else 0.35   # time kept for test-set inference + saving


def lr_at(step, steps_per_epoch, base_lr):
    e = step / steps_per_epoch
    if e < HP["warmup_epochs"]:
        return base_lr * e / HP["warmup_epochs"]
    t = (e - HP["warmup_epochs"]) / max(HP["epochs"] - HP["warmup_epochs"], 1e-8)
    return HP["min_lr"] + (base_lr - HP["min_lr"]) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def run_seed(seed):
    sd_dir = OUT / f"seed_{seed}"
    sd_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    t_seed = time.time()

    model = Net(build_backbone(), {"coral": 4, "mse": 1}.get(LOSS, 5)).to(DEVICE)
    groups = param_groups(model)
    opt = torch.optim.AdamW(groups, lr=1.0, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=N_GPU > 0)
    net = nn.DataParallel(model) if N_GPU > 1 else model
    ema_model = copy.deepcopy(model).eval() if EMA else None    # EMA weights live next to the model
    if ema_model is not None:
        for q in ema_model.parameters():
            q.requires_grad_(False)
    eval_model = ema_model if EMA else model                     # the model that is selected and evaluated
    dl = train_loader(seed)
    accum = max(1, HP["eff_batch"] // (HP["batch_per_gpu"] * max(N_GPU, 1)))
    base_lr = HP["blr"] * HP["eff_batch"] / 256
    steps_per_epoch = len(dl) // accum
    max_steps = 3 if DEBUG else None
    print(f"seed {seed}: lr {base_lr:.2e}, {steps_per_epoch} optimizer steps/epoch, grad accumulation {accum}")

    history, best = [], {"qwk": -9, "epoch": -1, "state": None}
    epoch_h = None
    stopped = "completed"
    for epoch in range(HP["epochs"]):
        # time gate inside the seed
        if epoch_h is not None and elapsed_h() + 1.15 * epoch_h + FINAL_EVAL_RESERVE_H > TIME_LIMIT_H:
            stopped = f"time gate before epoch {epoch}"
            print("  ->", stopped)
            break
        t0 = time.time()
        net.train()
        tot, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for it, (xb, yb) in enumerate(dl):
            if max_steps and it >= max_steps * accum:
                break
            step = epoch * steps_per_epoch + it // accum
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=N_GPU > 0):
                out = net(xb)
            loss = loss_fn(out.float(), yb) / accum
            scaler.scale(loss).backward()
            if (it + 1) % accum == 0:
                lr = lr_at(step, steps_per_epoch, base_lr)
                for g in opt.param_groups:
                    g["lr"] = lr * g["lr_scale"]
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if EMA:
                    d = min(HP["ema_decay"], (1 + step) / (10 + step))     # short warm-up of the decay
                    with torch.no_grad():
                        for pe, pm in zip(ema_model.state_dict().values(), model.state_dict().values()):
                            if pe.dtype.is_floating_point:
                                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                            else:
                                pe.copy_(pm)
            tot += loss.item() * accum * len(yb)
            n += len(yb)
        val_logits = infer(eval_model, SETS["DDR val"])
        val_q = qwk(y_all[SETS["DDR val"]], predict_grade(to_proba(val_logits).numpy()))
        epoch_h = (time.time() - t0) / 3600
        history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_qwk": val_q,
                        "lr": lr_at((epoch + 1) * steps_per_epoch - 1, steps_per_epoch, base_lr),
                        "minutes": epoch_h * 60})
        flag = ""
        if val_q > best["qwk"]:
            best = {"qwk": val_q, "epoch": epoch,
                    "state": {k: v.detach().to("cpu", torch.float16 if v.is_floating_point() else v.dtype).clone()
                              for k, v in eval_model.state_dict().items()}}
            flag = " *"
        print(f"  epoch {epoch:2d} loss {tot / max(n, 1):.4f} val QWK {val_q:.4f} ({epoch_h * 60:.1f} min){flag}")
        if epoch - best["epoch"] >= HP["patience"]:
            stopped = f"early stop at epoch {epoch}"
            print("  ->", stopped)
            break
    pd.DataFrame(history).to_csv(sd_dir / "history.csv", index=False)

    # best epoch -> evaluation
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in best["state"].items()})
    torch.save(best["state"], sd_dir / "best_fp16.pt")
    del opt, net
    logits = {s: infer(model, m, tta=HP["tta_hflip"]) for s, m in SETS.items()}
    temp = fit_temperature(logits["DDR val"], y_all[SETS["DDR val"]])
    rows, saved = [], {}
    for calib, Tm in (("raw", 1.0), ("temp_scaled", temp)):
        probs = {s: to_proba(l, Tm).numpy() for s, l in logits.items()}
        thr = referable_threshold(y_all[SETS["DDR val"]], probs["DDR val"])
        for s, P in probs.items():
            r = {"seed": seed, "calibration": calib, "eval_set": s, "n": len(P), "threshold": thr}
            r.update({k: float(v) for k, v in metrics(y_all[SETS[s]], P, thr).items()})
            rows.append(r)
            saved[f"{calib}__{s}"] = P.astype(np.float32)
    saved.update({f"logits__{s}": l.numpy().astype(np.float32) for s, l in logits.items()})
    saved.update({f"uid__{s}": allm["uid"].values[m] for s, m in SETS.items()})
    np.savez_compressed(sd_dir / "probs.npz", **saved)
    pd.DataFrame(rows).to_csv(sd_dir / "metrics.csv", index=False)
    info = {"seed": seed, "best_epoch": best["epoch"], "best_val_qwk": best["qwk"], "temperature": temp,
            "stopped": stopped, "hours": (time.time() - t_seed) / 3600, "backbone": BACKBONE, "loss": LOSS,
            "checkpoint": str(CKPT) if BACKBONE == "RETFound-DINOv2" else "timm " + TIMM_NAME[BACKBONE],
            "timm_arch": TIMM_NAME[BACKBONE].split(".")[0],
            "run": RUN, "img_size": IMG_SIZE, "ema": EMA, "aug": AUG, "hp": HP, "torch": torch.__version__, "timm": timm.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(N_GPU)], "debug": DEBUG}
    (sd_dir / "done.json").write_text(json.dumps(info, indent=1))
    print(f"seed {seed} done in {info['hours']:.2f} h | best epoch {best['epoch']} | val QWK {best['qwk']:.4f} | T={temp:.2f}")
    del model, ema_model
    if N_GPU:
        torch.cuda.empty_cache()
    return info


# ------------------------------------------------------------------------
# ## 5. Run the seeds under the time gate
# Seeds already finished in an attached previous output of this notebook are copied, not re-run.
# ------------------------------------------------------------------------


# %% cell 11
for s in range(N_SEEDS):
    prev = find(f"finetune/{RUN}/seed_{s}/done.json")
    if prev and not (OUT / f"seed_{s}" / "done.json").exists():
        shutil.copytree(prev.parent, OUT / f"seed_{s}", dirs_exist_ok=True)
        print(f"seed {s}: reused from {prev.parent}")

seed_hours = [json.loads((OUT / f"seed_{s}" / "done.json").read_text())["hours"]
              for s in range(N_SEEDS) if (OUT / f"seed_{s}" / "done.json").exists()]
for s in range(N_SEEDS):
    if (OUT / f"seed_{s}" / "done.json").exists():
        continue
    if seed_hours:
        need = 1.1 * max(seed_hours)
        if elapsed_h() + need > TIME_LIMIT_H:
            print(f"time gate: {elapsed_h():.2f} h used, a seed takes ~{need:.2f} h, limit {TIME_LIMIT_H} h "
                  f"-> stop before seed {s}. Attach this output to the next run to continue.")
            break
    info = run_seed(s)
    seed_hours.append(info["hours"])
print(f"total time {elapsed_h():.2f} h")


# ------------------------------------------------------------------------
# ## 6. Summary across seeds (mean ± sd) and the seed ensemble (average of seed probabilities)
# ------------------------------------------------------------------------


# %% cell 13
done = sorted(p.parent for p in OUT.glob("seed_*/done.json"))
met = pd.concat([pd.read_csv(d / "metrics.csv") for d in done], ignore_index=True)
met.to_csv(OUT / "metrics_all_seeds.csv", index=False)
keys = ["qwk", "acc", "bal_acc", "macro_f1", "auc_referable", "sens_referable", "spec_referable", "ece", "brier"]
summ = met.groupby(["calibration", "eval_set"])[keys].agg(["mean", "std"]).round(4)
summ.to_csv(OUT / "summary_mean_sd.csv")
pd.set_option("display.width", 250)
print(f"{BACKBONE} ({LOSS}), {len(done)} seed(s)")
show = met[met.calibration == "raw"].groupby("eval_set")[["qwk", "auc_referable", "macro_f1", "sens_referable", "spec_referable"]]
print(show.mean().round(4).join(show.std().round(4), rsuffix="_sd").to_string())
print("\nECE raw vs temperature-scaled (mean over seeds):")
print(met.pivot_table(index="eval_set", columns="calibration", values="ece").round(4).to_string())

if len(done) > 1:   # seed ensemble: average raw probabilities, threshold re-fixed on DDR val
    ens = {}
    for s in SETS:
        ens[s] = np.mean([np.load(d / "probs.npz", allow_pickle=True)[f"raw__{s}"] for d in done], 0)
    thr = referable_threshold(y_all[SETS["DDR val"]], ens["DDR val"])
    er = pd.DataFrame([{"eval_set": s, **{k: round(float(v), 4) for k, v in metrics(y_all[SETS[s]], P, thr).items()}}
                       for s, P in ens.items()])
    er.to_csv(OUT / "seed_ensemble_metrics.csv", index=False)
    print("\nseed ensemble:")
    print(er[["eval_set", "qwk", "auc_referable", "macro_f1", "sens_referable", "spec_referable", "ece"]].to_string(index=False))

# training curves
BB_COLOR = ["#257de0", "#f47230", "#00b894"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for i, d in enumerate(done):
    h = pd.read_csv(d / "history.csv")
    axes[0].plot(h["epoch"], h["train_loss"], color=BB_COLOR[i % 3], marker="o", markersize=4, linewidth=2, label=d.name)
    axes[1].plot(h["epoch"], h["val_qwk"], color=BB_COLOR[i % 3], marker="o", markersize=4, linewidth=2, label=d.name)
axes[0].set_title(f"{BACKBONE} — training loss"); axes[1].set_title(f"{BACKBONE} — DDR val QWK")
for ax in axes:
    ax.set_xlabel("epoch"); ax.grid(axis="y", color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
axes[1].legend(frameon=False)
plt.tight_layout()
plt.savefig(OUT / "training_curves.png", dpi=110)
plt.show()
print("outputs in", OUT)
