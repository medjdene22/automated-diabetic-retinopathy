"""Stage 08 - launch the Gradio demo (app/dr_demo.py).

Extracted verbatim (code cells concatenated in order, markdown cells kept as
banners) from notebook/08-launch-demo.ipynb so the pipeline code lives in src/ as planned.
The notebooks remain the executed record (notebooks/); this script is the
canonical runnable source. It was written for Kaggle (2 x T4, inputs attached):
paths such as /kaggle/input/... and /kaggle/working/... inside are unchanged.
See README.md ("Reproducing the results") for inputs/outputs of this stage.
"""


# ------------------------------------------------------------------------
# # 08 — Launch the demo (Gradio)
# 
# Short notebook that only starts the app built by notebook 07. **Inputs** (Add Input): the **notebook 07 output**
# (`demo/dr_demo.py`, `demo/demo_config.json`, `demo/index/`), the **notebook 04 output** (`finetune/<run>/seed_*/best_fp16.pt`
# and `done.json`) and the **notebook 01 output** (`manifests/all.csv` and `cache512/`, used for the thumbnails of similar cases).
# Settings: GPU on, **internet on** (for the public link). The last cell keeps running while the app is up; stop it to end the demo.
# ------------------------------------------------------------------------


# %% cell 1
import os
import sys
import json
import subprocess
from pathlib import Path

INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
FT_RUN = os.environ.get("FT_RUN", "DINOv2_ce_img336")
SHARE = os.environ.get("SHARE", "1") == "1"


def find(pattern):
    for root, _, files in sorted(os.walk(INPUT_ROOT, followlinks=True)):
        for f in sorted(files):
            p = Path(root) / f
            if str(p).endswith("/" + pattern):
                return p
    return None


demo_py, cfg_p, idx_p, man = (find("demo/dr_demo.py"), find("demo/demo_config.json"),
                              find("demo/index/db_vectors.npy"), find("manifests/all.csv"))
assert demo_py and cfg_p and idx_p, "attach the output of notebook 07"
assert man, "attach the output of notebook 01"
seeds = []
for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
    p = Path(root)
    if "best_fp16.pt" in files and p.parent.name == FT_RUN:
        info = json.loads((p / "done.json").read_text()) if (p / "done.json").exists() else {}
        seeds.append((info.get("best_val_qwk", -1), str(p)))
assert seeds, f"attach the notebook 04 output with finetune/{FT_RUN}/seed_*/best_fp16.pt"
seeds.sort(reverse=True)                                  # best DDR-val seed first
cfg = json.loads(cfg_p.read_text())
cfg.update(seed_dirs=[s for _, s in seeds], db_root=str(man.parent.parent), index_dir=str(idx_p.parent))
(WORK / "demo_config.json").write_text(json.dumps(cfg, indent=1))
print("seeds:", [(round(q, 4), Path(s).name) for q, s in seeds], "| index:", idx_p.parent, "| images:", man.parent.parent)


# %% cell 2
try:
    import gradio as gr
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"], check=False)
    import gradio as gr
import numpy as np
import cv2
sys.path.insert(0, str(demo_py.parent))
import dr_demo as D

demo = D.Demo(WORK / "demo_config.json")
print(f"demo ready: {len(demo.models)} model(s), {len(demo.db)} database cases, device {demo.device}")
# self-test on one database image before the app starts
row = demo.meta.iloc[0]
rgb = cv2.cvtColor(cv2.imread(str(demo.db_root / row["cache_path"])), cv2.COLOR_BGR2RGB)
r = demo.predict_cached(rgb)
print(f"self-test: database image of grade {row['grade']} -> predicted {r['grade']}, "
      f"top neighbour grade {r['neighbours'][0][0]['grade']} (similarity {r['neighbours'][0][1]:.3f})")


# %% cell 3
ui = D.build_ui(demo)
ui.launch(share=SHARE, debug=False)
