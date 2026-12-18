"""Build the Dune-inspired alternate defense deck: deck/DR_defense_dune.pptx.
Inspired by the films' desert visual language; no Dune artwork, logos or fonts are used."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
EXT = ROOT / "assets" / "external"
DIA = ROOT / "assets" / "diagrams"

# Dune-inspired original palette: Arrakis night, spice ochre, sand, teal
NAVY = RGBColor(0x17, 0x1B, 0x1A)       # near-black desert night
TEAL = RGBColor(0x4B, 0x65, 0x5D)       # muted sietch green
ORANGE = RGBColor(0xC5, 0x78, 0x32)     # spice / ochre
WHITE = RGBColor(0xF5, 0xE9, 0xD0)      # warm parchment
LIGHT = RGBColor(0xE8, 0xD7, 0xB5)      # pale sand
DARK = RGBColor(0x27, 0x24, 0x20)       # dark umber
GREY = RGBColor(0x8C, 0x7B, 0x64)       # weathered stone

prs = Presentation()
prs.core_properties.title = "DR Defense — Arrakis Edition"
prs.core_properties.subject = "Dune-inspired desert visual theme; original project content and graphics"
prs.core_properties.author = "Pattern Recognition Project Team"
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5
SLIDE_NO = [0]


def _set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _box(slide, x, y, w, h, fill_color=None, line_color=None, radius=None):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        try:
            shp.adjustments[0] = 0.08
        except Exception:
            pass
    if fill_color is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(1.2)
    shp.shadow.inherit = False
    return shp


def _text(slide, x, y, w, h, text, size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT,
          italic=False, space_after=6, line_spacing=1.05):
    tx = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tx.text_frame
    tf.word_wrap = True
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ln
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.italic = italic
        p.font.color.rgb = color
        p.font.name = "Calibri"
        p.alignment = align
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
    return tx


def _bullets(slide, x, y, w, h, items, size=17, color=DARK, bullet_color=TEAL, spacing=10):
    tx = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tx.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        p.line_spacing = 1.08
        r0 = p.add_run()
        r0.text = "▸  "
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = bullet_color
        r0.font.name = "Calibri"
        if isinstance(item, tuple):
            r1 = p.add_run(); r1.text = item[0]
            r1.font.size = Pt(size); r1.font.bold = True; r1.font.color.rgb = color; r1.font.name = "Calibri"
            r2 = p.add_run(); r2.text = item[1]
            r2.font.size = Pt(size); r2.font.color.rgb = color; r2.font.name = "Calibri"
        else:
            r = p.add_run(); r.text = item
            r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = "Calibri"
    return tx


def _fit_image(slide, path, x, y, w, h, border=True):
    path = str(path)
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    nw, nh = iw * scale, ih * scale
    nx, ny = x + (w - nw) / 2, y + (h - nh) / 2
    if border:
        _box(slide, nx - 0.04, ny - 0.04, nw + 0.08, nh + 0.08, fill_color=WHITE, line_color=GREY)
    slide.shapes.add_picture(path, Inches(nx), Inches(ny), Inches(nw), Inches(nh))
    return (nx, ny, nw, nh)


def _caption(slide, x, y, w, text, size=11):
    _text(slide, x, y, w, 0.5, text, size=size, color=GREY, italic=True, align=PP_ALIGN.CENTER)


def _footer(slide):
    SLIDE_NO[0] += 1
    _text(slide, 0.45, 7.08, 7.5, 0.3, "Automated Diabetic Retinopathy Grading  ·  Pattern Recognition Project",
          size=10.5, color=GREY)
    _text(slide, 12.4, 7.08, 0.5, 0.3, str(SLIDE_NO[0]), size=10.5, color=GREY, align=PP_ALIGN.RIGHT)


def _notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def content_slide(title, bullets=None, image=None, caption=None, notes="", img_w=5.6, title_size=30, bullet_size=17):
    s = prs.slides.add_slide(BLANK)
    _set_bg(s, WHITE)
    _box(s, 0, 0, W, 0.95, fill_color=NAVY)
    _text(s, 0.45, 0.18, 12.4, 0.65, title, size=title_size, bold=True, color=WHITE)
    _box(s, 0, 0.95, W, 0.07, fill_color=TEAL)
    if image:
        _fit_image(s, image, W - img_w - 0.35, 1.3, img_w, 5.35)
        if caption:
            _caption(s, W - img_w - 0.35, 6.68, img_w, caption)
        if bullets:
            _bullets(s, 0.45, 1.35, W - img_w - 0.95, 5.4, bullets, size=bullet_size)
    elif bullets:
        _bullets(s, 0.55, 1.35, W - 1.0, 5.5, bullets, size=bullet_size)
    _footer(s)
    _notes(s, notes)
    return s


def table_slide(title, headers, rows, notes="", widths=None, highlight_last=False, font=15, y=1.35, h=5.2):
    s = prs.slides.add_slide(BLANK)
    _set_bg(s, WHITE)
    _box(s, 0, 0, W, 0.95, fill_color=NAVY)
    _text(s, 0.45, 0.18, 12.4, 0.65, title, size=30, bold=True, color=WHITE)
    _box(s, 0, 0.95, W, 0.07, fill_color=TEAL)
    nrow, ncol = len(rows) + 1, len(headers)
    gt = s.shapes.add_table(nrow, ncol, Inches(0.55), Inches(y), Inches(W - 1.1), Inches(h)).table
    if widths:
        for i, frac in enumerate(widths):
            gt.columns[i].width = Inches((W - 1.1) * frac)
    for j, head in enumerate(headers):
        cell = gt.cell(0, j)
        cell.text = ""
        p = cell.text_frame.paragraphs[0]
        run = p.add_run(); run.text = head
        run.font.size = Pt(font); run.font.bold = True; run.font.color.rgb = WHITE; run.font.name = "Calibri"
        cell.fill.solid(); cell.fill.fore_color.rgb = TEAL
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, row in enumerate(rows):
        is_last = highlight_last and i == len(rows) - 1
        for j, val in enumerate(row):
            cell = gt.cell(i + 1, j)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            run = p.add_run(); run.text = str(val)
            run.font.size = Pt(font); run.font.bold = bool(is_last or j == 0)
            run.font.color.rgb = NAVY if is_last else DARK
            run.font.name = "Calibri"
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if (is_last or i % 2 == 0) else WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    _footer(s)
    _notes(s, notes)
    return s


def section_slide(title, subtitle, notes=""):
    s = prs.slides.add_slide(BLANK)
    _set_bg(s, NAVY)
    _box(s, 0, 3.55, W, 0.09, fill_color=ORANGE)
    _text(s, 0.8, 2.1, 11.7, 1.3, title, size=44, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    _text(s, 0.8, 3.85, 11.7, 0.8, subtitle, size=22, color=LIGHT, align=PP_ALIGN.CENTER)
    SLIDE_NO[0] += 1
    _text(s, 12.4, 7.08, 0.5, 0.3, str(SLIDE_NO[0]), size=10.5, color=GREY, align=PP_ALIGN.RIGHT)
    _notes(s, notes)
    return s


# ================= 1 Title =================
s = prs.slides.add_slide(BLANK)
_set_bg(s, NAVY)
_box(s, 0, 0, 7.1, H, fill_color=NAVY)
_fit_image(s, EXT / "blausen_diabetic_retinopathy.png", 7.35, 0.7, 5.6, 5.4, border=False)
_caption(s, 7.35, 6.25, 5.6, "Illustration: Blausen Medical, CC BY 3.0", size=11)
_text(s, 0.6, 0.55, 6.2, 0.4, "UMBB  ·  FACULTY OF SCIENCES  ·  MASTER 2 I2A", size=13, bold=True, color=TEAL)
_text(s, 0.6, 1.5, 6.3, 2.4, "Generalizable Diabetic\nRetinopathy Grading\nand Similar-Case Retrieval", size=32, bold=True, color=WHITE, line_spacing=1.04)
_box(s, 0.6, 4.05, 1.6, 0.09, fill_color=ORANGE)
_text(s, 0.6, 4.35, 6.2, 1.2, "Trained on DDR (China) — tested zero-shot on\nMessidor-2 (France) and APTOS (India)", size=19, color=LIGHT)
_text(s, 0.6, 5.75, 6.2, 0.9, "Pattern Recognition Project  ·  Defense\nGroup: Imad  ·  Hicham  ·  Mohammed  ·  December 2026", size=15, color=LIGHT)
_text(s, 0.6, 6.75, 6.2, 0.35, "ARRAKIS EDITION · DUNE-INSPIRED VISUAL THEME", size=10, bold=True, color=ORANGE)
SLIDE_NO[0] += 1
_notes(s, "Title. One sentence: automated 5-grade DR grading + similar-case retrieval, trained only on DDR, tested zero-shot on two external countries. Preview the three numbers: QWK 0.902 DDR test, 0.766 Messidor-2, 0.867 APTOS.")

# ================= 2 Roadmap =================
content_slide("Roadmap", [
    ("1  Medical context & task.", " Why DR screening, what a fundus photo shows, the 5 ICDR grades."),
    ("2  Datasets & frozen protocol.", " DDR / Messidor-2 / APTOS, shared preprocessing, manifests."),
    ("3  Data problems found & fixed.", " Leakage, duplicates, ungradable images, missing grades, contamination."),
    ("4  Classical baseline.", " 414 hand-crafted descriptors."),
    ("5  Family 1 — Representations.", " Frozen foundation models, probes, fine-tuning, resolution."),
    ("6  Family 2 — Ensembles.", " Bagging/OOB, boosting, stacking — and when they do NOT transfer."),
    ("7  Family 3 — CBIR.", " Metric head, ordinal retrieval metrics, galleries."),
    ("8  Final model, explainability, demo.", " Results, Grad-CAM audit, robustness, live demo."),
], notes="Roadmap. Emphasize order: data audit BEFORE models; external sets untouched until the end. The defense questions we anticipate: leakage? why RETFound lost? why the external drop? — each has a dedicated slide.",
 bullet_size=16)

section_slide("1 · Medical context and task", "Why diabetic retinopathy screening needs automation",
              notes="Section 1. Keep medical part short (1-2 min): stakes, image, grades.")

# ================= 3 Medical context =================
content_slide("Why this problem matters", [
    ("Leading cause of preventable blindness.", " Diabetes damages retinal vessels progressively and silently."),
    ("Screening volume >> specialists.", " Every diabetic patient needs periodic fundus grading."),
    ("One photo carries the whole story:", " microaneurysms → haemorrhages → exudates → new vessels."),
    ("Actionable output:", " grade ≥ 2 (referable DR) triggers referral/treatment."),
    ("Evidence matters clinically:", " 'here are 5 confirmed similar cases' is auditable — hence CBIR."),
], image=EXT / "fundus_proliferative_DR.jpg",
 caption="Proliferative DR fundus (public domain, National Eye Institute): abnormal new vessels at the disc.",
 notes="Medical motivation. Right image: proliferative stage with neovascularization. Contrast later with the normal annotated fundus. Screening decisions are binary (refer or not) even though grades are ordinal — that dual output drives our metrics.")

# ================= 4 Anatomy =================
content_slide("What the model sees: the fundus", [
    ("Optic disc (bright, nasal):", " where vessels enter; new vessels grow here in proliferative DR."),
    ("Macula/fovea (centre, dark):", " sharp vision; swelling here (oedema) threatens sight."),
    ("Vessel arcades:", " calibre/tortuosity changes are graded signs."),
    ("Lesions to spot:", " red dots = microaneurysms/haemorrhages; bright deposits = hard exudates."),
    ("The catch:", " the earliest lesion (microaneurysm) is a few pixels in a ~3000px image."),
], image=DIA / "annotated_normal_fundus.png",
 caption="Annotated normal fundus (photo: M. Häggström, CC0).",
 notes="Anatomy in 60 seconds. Point at disc (right), macula (centre), vessels. Stress tiny early lesions — motivates 336px input and Grad-CAM audit later.")

# ================= 5 Grades table =================
table_slide("Task: 5 ICDR grades + referable decision",
    ["Grade", "Name", "Key signs in the photo", "Referable?"],
    [["0", "No DR", "Clean fundus", "No"],
     ["1", "Mild NPDR", "Microaneurysms only", "No"],
     ["2", "Moderate NPDR", "Haemorrhages, exudates, venous changes", "YES"],
     ["3", "Severe NPDR", "Extensive haemorrhages, IRMA, venous beading", "YES"],
     ["4", "Proliferative DR", "New vessels (disc/elsewhere), fibrous tissue", "YES"]],
    notes="ICDR scale. Ordinal: adjacent grades differ by few lesions — QWK primary metric (2-grade error costs 4x). Referable = grade>=2 is the screening endpoint (AUROC/sens/spec reported alongside QWK).",
    widths=[0.09, 0.22, 0.5, 0.19], font=16, h=4.3)

section_slide("2 · Datasets and frozen protocol", "DDR trains · Messidor-2 & APTOS never touched until the end",
              notes="Section 2: datasets and protocol. Key message: ONE frozen split, external sets are pure tests.")

# ================= 6 Datasets =================
table_slide("Datasets and roles",
    ["Dataset", "Role", "n used", "Origin", "Access"],
    [["DDR (OIA-DDR)", "Train / val / test", "12,522 of 13,673", "China, 147 hospitals", "Public GitHub"],
     ["Messidor-2", "External test 1", "1,744 gradable", "France, 3 centres", "Consortium licence + Krause grades"],
     ["APTOS 2019", "External test 2", "3,662 labelled", "India, Aravind Eye Hospital", "Kaggle"]],
    notes="DDR official split kept. Messidor-2 official release has NO grades — we use Krause adjudicated grades, patient ids from eye pairing (874 exams). APTOS mirror split ignored: all labelled images = one external test.",
    widths=[0.2, 0.2, 0.2, 0.2, 0.2], font=15, h=3.4)

# ================= 7 Samples per grade =================
content_slide("Seeing the grades (DDR samples)", [
    ("Grade 0 vs 1:", " often indistinguishable at a glance — microaneurysms only."),
    ("Grade 2+:", " haemorrhages and exudates become visible."),
    ("Grade 4:", " neovascularization — dramatic, but only 35 images in Messidor-2."),
], image=FIG / "samples_per_grade.png",
 caption="One sample per grade per dataset column (project figure).",
 notes="Samples per grade from the datasets. Make the point: mild disease is the hard boundary; proliferative is visually obvious but rare externally (wide CIs).")

# ================= 8 Imbalance =================
content_slide("Challenge 1 — severe class imbalance", [
    ("DDR grade 0: 6,266 vs grade 3: 236", " — a 26× gap."),
    ("Accuracy is meaningless:", " we report QWK, balanced accuracy, per-class recall."),
    ("Countermeasures:", " class-balanced sampling (√-balanced: 2–7×, not 26×), class-weighted losses."),
    ("Never oversample val/test.", " External grade mixes are reported as-is."),
    ("Second endpoint:", " binary referable DR (grade ≥2) — enough positives in every set."),
], image=FIG / "class_distribution.png",
 caption="Log-scale grade counts per dataset.",
 notes="Imbalance slide. Numbers: DDR 6266/630/4477/236/913. Messidor-2 grade4 only 35 images — per-class metrics there have wide CIs, say so before the jury does.")

# ================= 9 Preprocessing =================
content_slide("Challenge 2 — cameras, backgrounds, image size", [
    ("147 hospitals, many cameras:", " exposure, field of view and background colour vary."),
    ("One shared preprocessing for ALL datasets:", " RGB → disc crop → pad square → 512px cache."),
    ("Background-aware crop:", " background colour read from the image border (handles grey/white backgrounds)."),
    ("Pad, never squash:", " lesions keep their shape across datasets."),
    ("Same recipe everywhere:", " skipping the training-time contrast step externally cost 0.13 QWK in published work."),
], image=FIG / "crop_check.png",
 caption="Crop check: corners must be black padding after disc crop (1 of 17,928 violates).",
 notes="Preprocessing slide. Emphasize ONE function for train and external sets — a top transfer killer is preprocessing mismatch (BGR vs RGB, different contrast). Crop check figure proves the fix: 1/17928 bad corners.")

section_slide("3 · Data problems found — and fixed", "Leakage, duplicates, missing grades, contamination",
              notes="Section 3: the audit. Jury will probe leakage — this section is the answer. Frame every item as problem -> evidence -> fix.")

# ================= 10 Data problems 1 =================
content_slide("Data problems 1–3: labels and ungradable images", [
    ("① Ungradable images:", " 1,151 DDR images are class 5 — removed from grading, count reported (split becomes 6,260/2,503/3,759)."),
    ("② Messidor-2 ships no grades:", " used the Krause adjudicated grades; 4 ungradable dropped; bootstrap resamples patients (874 exams), not images."),
    ("③ Ambiguous ordinal labels:", " adjacent grades differ by a few lesions; specialists disagree (Krause)."),
    ("Fixes:", " QWK primary (2-grade error = 4× penalty), per-grade recall always shown, ordinal-aware losses tested."),
    ("Grade 1 is the weak class for every model", " (final recall 0.44 DDR, 0.03 APTOS) — a data property, not hidden."),
], notes="Problems 1-3. Ungradable removal, Krause grades for Messidor-2 (not undocumented mirrors), patient-level bootstrap. Label ambiguity motivates QWK + ordinal retrieval metrics.")

# ================= 11 Leakage duplicates =================
content_slide("Data problem 4 ★ — duplicates & leakage", [
    ("Audit method:", " high-pass green-channel fingerprint, top-10 shared dust/lighting patterns projected out."),
    ("Found:", " 179 duplicate pairs in DDR (4 conflicting grades), 148 in APTOS (43 conflicting), 4 in Messidor-2."),
    ("★ Leakage found:", " 26 val/test images near-duplicate a TRAIN image → test also reported without them (3,748 imgs; ΔQWK ≤0.001)."),
    ("Near-duplicates inside train (2.2%):", " OOF/OOB scores are optimistic → headline = held-out test."),
    ("CBIR queries exclude", " the 11 test images that duplicate train (no trivial self-retrieval)."),
], image=FIG / "dup_pairs_check.png",
 caption="Most-similar pairs from the audit: true near-duplicates vs hard negatives.",
 notes="STAR leakage slide. Explain why naive fingerprinting fails (shared dust/lighting) and the projection fix. Conflicting-grade duplicates in APTOS external set kept as-is: zero-shot honesty, quantified not hidden.")

# ================= 12 Contamination =================
table_slide("Data problem 5 ★ — backbone contamination",
    ["Backbone", "Pre-trained on", "Saw our test sets?", "Verdict"],
    [["RETFound-DINOv2", "904K Moorfields fundus", "No", "Main specialist"],
     ["RETFound-MAE", "MEH-MIDAS + EyePACS", "No", "Specialist comparison"],
     ["DINOv2 / DINOv3", "Natural images", "No", "Generalist control"],
     ["RETFound-Green", "AIROGS + ALL of DDR", "YES — DDR", "EXCLUDED"],
     ["FLAIR", "incl. DDR + APTOS", "YES — DDR & APTOS", "EXCLUDED"]],
    notes="Leakage via pre-training: a model tested on images it memorized during SSL inflates results even without labels. RETFound-Green and FLAIR excluded on principle — this table is our contamination defence. EyePACS shares no images with our sets (caveat stated).",
    widths=[0.22, 0.3, 0.2, 0.28], font=15, h=4.2)

# ================= 13 Protocol =================
content_slide("The frozen protocol (applies to every model)", [
    ("Split frozen in CSV manifests", " committed to Git before training — never re-split."),
    ("ALL selection on DDR val only:", " epoch, C, temperature, referable threshold (0.342)."),
    ("External sets scored ONCE, zero-shot:", " no retraining, no threshold change — ever."),
    ("Stats fitted on train only:", " scalers/PCA; stacking meta-learner on out-of-fold predictions."),
    ("Statistics:", " 1,000× paired bootstrap CIs; Messidor-2 resampled by patient; 3 seeds for fine-tuning."),
], image=DIA / "pipeline_diagram.png",
 caption="One frozen split feeds every family; externals scored once.",
 notes="Protocol slide + pipeline diagram. If asked 'did you tune on test?' — answer: thresholds/temperature/epochs/C all val; externals evaluated once with frozen settings; recalibrated variants never mixed into headline numbers.")

# ================= 14 Classical =================
content_slide("Baseline first: classical descriptors (414)", [
    ("Colour (38):", " HSV histograms + RGB stats  ·  Texture (40): LBP + GLCM."),
    ("Shape (324):", " HOG on CLAHE green channel  ·  Lesion proxies (12): top-hat/black-hat spots."),
    ("Classifiers:", " LogReg & SVM-RBF, class-weighted, C tuned on val."),
    ("Result bar:", " QWK 0.572 DDR — real signal, but transfer collapses (0.31 Messidor-2)."),
    ("Why it fails:", " global statistics cannot localize few-pixel lesions."),
], image=FIG / "cm_LogReg_DDR_test.png",
 caption="LogReg confusion matrix, DDR test.",
 notes="Classical baseline per brief. 414 descriptors breakdown. Ablation by descriptor family in results. This is the honest floor: 0.572/0.308/0.492. SVM slightly worse DDR (0.495) better APTOS (0.561).")

section_slide("4–5 · Representations: from descriptors to foundation models",
              "Family 1 — frozen probes, fine-tuning, and the resolution lesson",
              notes="Sections 4-5 transition: Family 1 learned representations.")

# ================= 15 Frozen probes =================
table_slide("Family 1a — frozen embeddings + linear probes (QWK)",
    ["Backbone (frozen, 224px)", "DDR test", "Messidor-2", "APTOS"],
    [["RETFound-MAE (MAE SSL)", "0.686", "0.333", "0.596"],
     ["RETFound-DINOv2 (DINO SSL)", "0.737", "0.546", "0.551"],
     ["DINOv2 (generalist)", "0.741", "0.597", "0.803"],
     ["DINOv3 (generalist)", "0.743", "0.569", "0.810"]],
    notes="Frozen probes: CLS+patch-mean pooling won for all. DINO-style SSL >> MAE on same retinal data (+0.051 DDR, +0.213 M2). Generalist >= specialist frozen; RETFound-DINOv2 collapses on APTOS (0.551 vs 0.803). Frozen features still far below fine-tuning — representation comparison, not final model.",
    widths=[0.4, 0.2, 0.2, 0.2], font=16, h=3.8)

# ================= 16 Label efficiency / domain probe =================
content_slide("Frozen features: label-efficient but domain-entangled", [
    ("Label efficiency (DDR probe QWK):", " 1% labels (62 imgs) ≈ 0.45–0.55 · 10% (627) ≈ 0.62–0.68 · 100% ≈ 0.69–0.74."),
    ("Dataset-identity probe:", " embeddings predict WHICH dataset an image came from with 0.973–0.992 balanced accuracy."),
    ("Implication:", " features encode camera/country as strongly as disease — the geometry of domain shift."),
    ("PCA/UMAP maps:", " grade structure exists, dataset structure dominates (right)."),
], image=FIG / "map_DINOv2.png",
 caption="DINOv2 embedding maps by grade (top) and dataset (bottom).",
 notes="Label efficiency = standard SSL evaluation. Domain probe quantifies shift inside the embeddings themselves. Sets up why val>test and why external drop is real, not a split artefact.")

# ================= 17 Fine-tuning recipe =================
content_slide("Family 1b — full fine-tuning recipe", [
    ("Model:", " ViT-L backbone + linear head on mean patch tokens (303M params)."),
    ("Optimizer:", " AdamW, LR 6.25e-4 (eff. batch 32), layer decay 0.65, wd 0.05, drop-path 0.2."),
    ("Schedule:", " 3 warm-up epochs → cosine, 20 epochs max, early stop on DDR val QWK."),
    ("Imbalance:", " √ class-balanced sampling (rare grades 2–7× more often)."),
    ("Augmentation:", " crop 80–100%, flips, rotation ≤180°, mild colour jitter; fp16, 2×T4, flip-TTA."),
    ("Protocol:", " train DDR only · 3 seeds averaged · best epoch/temperature/threshold on val."),
], notes="Fine-tuning recipe — identical for every backbone so comparisons are fair. Deviations from RETFound recipe (20 vs 50 epochs, balanced sampler) justified by 12h budget and imbalance. CORAL ordinal loss available; CE retained (see next slides).")

# ================= 18 FT results =================
table_slide("Family 1b — fine-tuned models (QWK, 3-seed means)",
    ["Run", "DDR test", "Messidor-2", "APTOS"],
    [["RETFound-DINOv2 @224px", "0.841", "0.616", "0.789"],
     ["DINOv2 @224px", "0.861", "0.698", "0.860"],
     ["DINOv3 @336px (1 seed)", "0.896", "0.700", "0.859"],
     ["DINOv2 @336px — FINAL", "0.902", "0.766", "0.867"]],
    highlight_last=True,
    notes="Headline fine-tuning table. DINOv2 beats RETFound-DINOv2 by +0.020 [0.008,0.032] paired bootstrap on DDR test, and on both externals. Retina-specific pretraining did NOT win after fine-tuning — a finding, reported plainly. DINOv3 1-seed: no significant gain (-0.006 [-0.015,0.003] vs DINOv2@336).",
    widths=[0.4, 0.2, 0.2, 0.2], font=16, h=3.8)

# ================= 19 Resolution =================
content_slide("The resolution lesson: 224px → 336px", [
    ("Default @224px (3 seeds):", " DDR 0.859 · Messidor-2 0.698 · APTOS 0.856."),
    ("@336px (3 seeds):", " DDR 0.898 (+0.038) · Messidor-2 0.757 (+0.059) · APTOS 0.864 (flat)."),
    ("vs seed noise:", " SD 0.010 (DDR) / 0.025 (M2) at 224px → gains are 4×/2× noise."),
    ("Why:", " microaneurysms survive at 336px; at 224px they are averaged away by patching."),
    ("Also tested:", " MSE loss & EMA+strong-aug @224 — inside seed noise, MSE worsens calibration. Rejected."),
], notes="Resolution ablation is our biggest single gain. Per-seed 336px ensemble reaches 0.902. APTOS referable AUROC slightly lower (0.964->0.952) — reported, QWK unchanged. 448px left as future work (est. 4-5h/seed).")

section_slide("6 · Ensembles", "Family 2 — bagging, boosting, stacking (and their limits)",
              notes="Section 6: Family 2 ensembles on frozen features + fine-tuned combinations.")

# ================= 20 Ensembles design =================
content_slide("Family 2 design: three ensemble archetypes", [
    ("Bagging:", " random forest on PCA-128 embeddings; OOB error = free internal validation."),
    ("Boosting:", " XGBoost, early stopping on DDR val (best iteration), single final eval."),
    ("Stacking:", " 5-fold out-of-fold predictions on DDR train → LogReg meta-learner (no leakage)."),
    ("Base models:", " linear probes (all backbones) + XGBoost + classical set + CBIR kNN vote."),
    ("Fine-tuned combos:", " probability averaging; expected-grade decoding; val-fitted blends (Part C)."),
], notes="Ensemble design. Stress OOF for stacking (meta-learner never sees in-fold predictions) and OOB for bagging. PCA-128 fitted on train only.")

# ================= 21 Ensembles results =================
table_slide("Family 2 results (QWK) — helps in-domain, not externally",
    ["Method", "DDR test", "Messidor-2", "APTOS"],
    [["Bagging RF (PCA-128 RETFound)", "0.549", "0.454", "0.782"],
     ["Boosting XGBoost (PCA-128 RETFound)", "0.656", "0.540", "0.803"],
     ["Stacking 3 probes (OOF)", "0.788", "0.592", "0.752"],
     ["Stacking 6 models (OOF)", "0.776", "0.586", "0.769"]],
    notes="Stacking beats best single probe in-domain (+0.034..0.047, CI excludes 0) but zero transfer gain externally; all frozen ensembles << fine-tuning. RF OOB 0.691 vs val 0.742 vs test 0.549 — OOB/val optimistic, consistent with train near-duplicates. Forest is weakest ensemble.",
    widths=[0.46, 0.18, 0.18, 0.18], font=15, h=3.8)

# ================= 22 Ensemble transfer failure =================
content_slide("Why fitted decision rules do not transfer", [
    ("Expected-grade decoding (cut-points on val):", " DDR test 0.902→0.917 BUT Messidor-2 0.766→0.740, APTOS 0.867→0.852. Rejected."),
    ("Blend fitted on DDR val:", " 0.967 CV on val → 0.898 DDR test / 0.679 Messidor-2. Rejected."),
    ("Backbone averaging (DINOv2+RETFound):", " +0.002 [−0.007, 0.011] — no gain."),
    ("Lesson:", " anything fitted to DDR val decision geometry fails under domain shift; only representation adaptation transfers."),
    ("Consequence:", " final model = plain 3-seed probability mean. Simple wins."),
], notes="Anticipate jury question 'why not ensemble everything?' — we tried, paired bootstrap + external sets reject them. Expected-grade decoding and val blends are the cautionary tales: great on val, harmful abroad.")

section_slide("7 · Content-based retrieval", "Family 3 — 'show me confirmed similar cases'",
              notes="Section 7: CBIR specialised module.")

# ================= 23 CBIR design =================
content_slide("CBIR design", [
    ("Database:", " DDR train 6,260 vectors (eval) · train+val 8,763 (demo index). L2-normalized."),
    ("Search:", " exact cosine (FAISS IndexFlatIP) — milliseconds at this scale; magnitude carries little semantics."),
    ("Queries:", " DDR val (selection) · DDR test −11 train-duplicates · Messidor-2 · APTOS."),
    ("Metric head:", " MLP→128d, batch-hard triplet, margin grows with grade distance (ordinal!)."),
    ("Variants:", " raw / centred / PCA-whitened / per-dataset-centred / +metric head; ITQ hashing 32–256 bits."),
], notes="CBIR design. Ordinal margin in triplet loss is the key adaptation: grade distance defines relevance. Database excludes test images (leakage). Per-dataset centring is transductive — flagged as such.")

# ================= 24 CBIR metrics =================
content_slide("CBIR metrics: relevance is graded", [
    ("Same grade:", " P@k, mAP@10 (strict)."),
    ("Same referable status:", " P@10 — clinically meaningful."),
    ("nDCG@10:", " gains 2/1/0 = same grade / one apart / further — near-misses rewarded."),
    ("Mean grade error of top-10", " — explainable at a glance."),
    ("Retrieval-as-classifier:", " weighted kNN vote (k=20) vs linear probe / fine-tuned classifier."),
], image=FIG / "cbir_summary.png",
 caption="CBIR summary (mAP@10 / nDCG@10 by configuration).",
 notes="Ordinal retrieval metrics rationale. Random ranking reference mAP 0.23 on DDR. All comparisons paired bootstrap, selection on val only.")

# ================= 25 CBIR results =================
table_slide("CBIR results (mAP@10) — fine-tuning transforms retrieval",
    ["Configuration", "DDR test", "Messidor-2", "APTOS"],
    [["Random ranking", "0.230", "0.231", "0.218"],
     ["Frozen DINOv2 raw", "0.508", "0.381", "0.412"],
     ["Frozen DINOv2 + metric head", "0.624", "0.492", "0.576"],
     ["Frozen RETFound-DINOv2 + head", "0.637", "0.488", "0.580"],
     ["Fine-tuned DINOv2@336 raw", "0.805", "0.623", "0.714"],
     ["Fine-tuned + metric head (selected)", "0.812", "0.635", "0.715"]],
    highlight_last=True,
    notes="Metric head: +0.05..0.13 nDCG on frozen (significant), ~0 on fine-tuned (already ordinal). Per-dataset centring inconsistent (+APTOS -M2): shift is not a global offset. kNN vote classifier: QWK 0.891/0.772/0.865 vs 0.902/0.766/0.867 for 3-seed classifier (single-seed features).",
    widths=[0.46, 0.18, 0.18, 0.18], font=14, h=4.6)

# ================= 26 CBIR gallery =================
content_slide("CBIR in action: query galleries", [
    ("Query + top-5 neighbours with true grades", " — the clinician inspects evidence, not a black box."),
    ("Failures shown too:", " wrong-grade neighbours cluster on grade 1 and on external grade-4 cases."),
    ("Per-grade mAP (DDR):", " 0.96 / 0.21 / 0.70 / 0.48 / 0.85 — grade 1 hardest, as in classification."),
], image=FIG / "cbir_gallery_DDR_test.png",
 caption="DDR-test queries with top-5 retrieved train neighbours.",
 notes="Gallery slide — walk through one correct and one failure query. Point: retrieval failures mirror classification errors (grade 1 ambiguity, external grade 4).")

# ================= 27 CBIR practicality =================
content_slide("CBIR practicality: size and compression", [
    ("Database size:", " 314 images (5%) costs only −0.009 nDCG (0.886→0.877) on DDR test."),
    ("+val images:", " no change (0.888) — database saturates early."),
    ("ITQ hashing 128 bits:", " 16 bytes/image (32× smaller) loses 0.007–0.009 nDCG; 32 bits loses ~0.02."),
    ("Caveat:", " fine-tuned features saw all train labels — the size curve is NOT a label-efficiency claim."),
], image=FIG / "cbir_per_grade.png",
 caption="Per-grade mAP@10 of the selected configuration.",
 notes="Practicality: small DB + hashing = deployable archive. Honest caveat about label efficiency interpretation. Per-grade bars show grade1 weak everywhere, grade4 collapses externally.")

section_slide("8 · Final model, explainability and demo", "What we ship, how it fails, and the live demo",
              notes="Section 8: final synthesis + demo section.")

# ================= 28 Final results =================
table_slide("Final model: DINOv2 @336px, 3 seeds (temperature-scaled mean)",
    ["Set", "n", "QWK [95% CI]", "AUROC ref.", "Sens.", "Spec."],
    [["DDR val", "2,503", "0.930 [0.918, 0.940]", "0.996", "0.978", "0.967"],
     ["DDR test", "3,759", "0.902 [0.890, 0.913]", "0.980", "0.875", "0.971"],
     ["Messidor-2", "1,744", "0.766 [0.730, 0.802]", "0.956", "0.869", "0.897"],
     ["APTOS", "3,662", "0.867 [0.857, 0.876]", "0.955", "0.999", "0.810"]],
    notes="Final headline table. Referable threshold 0.342 from val (Youden). Within-1-grade: 94.8% DDR test, 94.2% M2, 94.5% APTOS. APTOS sens 0.999 at spec 0.810 — threshold behaviour shifts under domain shift; AUROC is the transferable ranking metric.",
    widths=[0.2, 0.12, 0.28, 0.16, 0.12, 0.12], font=15, h=3.6)

# ================= 29 Ladder =================
content_slide("The ladder: where the gains actually came from", [
    ("Classical → frozen probe:", " 0.572 → 0.741 on DDR test."),
    ("Frozen → stacking:", " +0.04 in-domain only."),
    ("Frozen → fine-tuning @224:", " 0.741 → 0.861 — the big step."),
    ("224 → 336px:", " 0.861 → 0.902 — resolution beats ensembling."),
    ("External sets follow the same order", " — representation adaptation is what transfers."),
], image=FIG / "master_ladder.png",
 caption="Master QWK ladder across all stages and test sets.",
 notes="Ladder slide: each step's contribution. Ensembles and decoding tricks are rounding errors next to representation + resolution. This is the one-slide story of the project.")

# ================= 30 Confusion / per-grade =================
content_slide("Errors concentrate on neighbouring grades", [
    ("Per-grade recall (DDR test):", " 0.99 / 0.44 / 0.73 / 0.68 / 0.89."),
    ("Messidor-2:", " grade-4 recall collapses 0.89 → 0.29; APTOS grade-1 recall 0.03."),
    ("Under-graded ≥2 grades:", " 4.15% DDR test · over-graded ≥2: 1.01%."),
    ("Missed referable:", " 6.84% DDR · 4.42% Messidor-2 (false referable 5.96%)."),
    ("Pattern:", " ordinal ambiguity (grade 1) + domain-shifted severe disease."),
], image=FIG / "final_confusion.png",
 caption="Final-model confusion matrices (row-normalized, DDR test).",
 notes="Error anatomy. Grade1 weak everywhere; grade4 recall is the external weak point. Missed-referable galleries show sparse-lesion grade2s. No per-class metric hidden behind accuracy.")

# ================= 31 External drop =================
content_slide("Dissecting the external drop (honestly)", [
    ("Messidor-2: −0.136 QWK vs DDR test;", " only −0.020 explained by grade-mix difference."),
    ("APTOS: −0.035.", " The rest is genuine domain shift."),
    ("Embeddings encode dataset identity", " (probe ≈0.98) — camera/country are inside the features."),
    ("Per-dataset centring inconsistent:", " +0.027 APTOS / −0.031 Messidor-2 nDCG — shift is not a global offset."),
    ("Calibration does not transfer:", " ECE APTOS 0.12 even after val temperature scaling."),
], image=FIG / "final_reliability.png",
 caption="Reliability diagrams: raw vs temperature-scaled, per set.",
 notes="External drop decomposition. Val easier than test for EVERY model (domain AUC 0.68-0.71 vs 0.76; 1NN QWK 0.70 vs 0.54) — systematic, not a modelling quirk. Recalibrating on test would be leakage; we report miscalibration instead.")

# ================= 32 Explainability =================
content_slide("Explainability audit: do maps hit real lesions?", [
    ("Pointing game (328 lesion-mask images):", " max inside lesion 11.6% (random 1.0%); within 16px 38.1% (random 13.6%)."),
    ("By grade:", " grade1 3.6% ≈ chance · grade2 40.7% · grades3–4 66.0%."),
    ("Deletion curve:", " removing top-20% patches: prob 0.89→0.50 (random →0.81). Maps track the model's evidence."),
    ("Verdict:", " supporting evidence — coarse, blind to earliest lesions. Not a lesion detector."),
], image=FIG / "explain_examples.png",
 caption="Grad-CAM overlays with lesion-mask outlines (2 per grade 1–4).",
 notes="Grad-CAM vs DDR lesion masks (pointing game + deletion). Honest verdict: localization signal real for moderate/severe, near-chance for mild. Maps follow model evidence (deletion) but are coarse.")

# ================= 33 Robustness cost =================
content_slide("Robustness and cost", [
    ("Photometric robustness:", " darker/brighter ≈ clean (0.894/0.890 vs 0.889 QWK)."),
    ("Fragile to:", " strong blur (0.768), noise (0.773), JPEG-20 (0.721) — few-pixel signal destroyed."),
    ("Cost:", " 303.6M params · 607MB fp16 · 59ms/image GPU (flip-TTA) · Grad-CAM +35ms."),
    ("Bottleneck is not compute:", " it is generalization to new cameras/countries."),
], image=FIG / "explain_deletion.png",
 caption="Deletion curve: Grad-CAM-guided vs random patch removal (AUC 0.252 vs 0.392; lower = better).",
 notes="Robustness (400 DDR test images) + cost. Throughput fine for screening; blur/JPEG fragility is the deployment caveat (image quality gate recommended).")

# ================= 34 Demo =================
content_slide("Live demo (Gradio)", [
    ("Upload photo →", " predicted grade + class probabilities + referable flag (threshold 0.342)."),
    ("Attention map", " (Grad-CAM) overlaid on the same preprocessing as training."),
    ("Top-5 similar graded DDR cases", " from the train+val CBIR index (metric head, kNN k=20)."),
    ("Validation:", " index↔checkpoint cosine = 1.0000; synthetic camera-frame upload Δprob ≤0.055."),
], image=FIG / "demo_examples.png",
 caption="Demo examples: prediction, attention map and retrieved neighbours.",
 notes="DEMO: switch to live app. Walk: upload -> grade/probs -> referable flag -> Grad-CAM -> top-5 neighbours with grades. Note tested on synthetic black-frame photos; real camera photos untested (limitation slide).")

# ================= 35 Limitations =================
content_slide("Limitations (stated plainly)", [
    ("Domain shift mitigated, not solved:", " −0.136 QWK on Messidor-2; no val-fitted rule transfers reliably."),
    ("Grade 1 intrinsically ambiguous", " in single images; recall 0.44/0.44/0.03."),
    ("Scope:", " Family 1 = pre-trained encoders probed + fine-tuned. From-scratch autoencoder & own SSL run = future work #1."),
    ("Skipped runs:", " RETFound@336, 448px, MSE@336 (unlikely to change ranking; budget). DINOv3 = 1 seed."),
    ("Demo:", " synthetic uploads only; Grad-CAM coarse for early lesions."),
], notes="Limitations slide — jury respects explicit limits. Future work order: (1) own SSL/autoencoder on DDR train, (2) RETFound@336 + 448px, (3) domain adaptation. Nothing here hidden in report either (Section 12).")

# ================= 36 Conclusions =================
content_slide("Conclusions", [
    ("Pipeline delivered end-to-end:", " raw fundus → leak-audited frozen split → 3 families → external evaluation → demo."),
    ("Best model:", " fine-tuned DINOv2@336px (3 seeds): QWK 0.902 / 0.766 / 0.867; CBIR mAP@10 0.812."),
    ("Two findings beyond the numbers:", " (1) generalist ≥ retina-specialist here; (2) val-fitted decision rules do not transfer — representations do."),
    ("Reproducibility:", " frozen manifests, configs per run, paired-bootstrap CIs, public GitHub repo."),
], notes="Conclusions. Land the two findings. Offer repo link. Then backup slides if questioned.")

# ================= 37 Credits =================
content_slide("Credits, data and code", [
    ("Datasets:", " DDR (OIA-DDR) · Messidor-2 + Krause grades · APTOS 2019 — academic use per licences (data/README)."),
    ("Images in this deck:", " Blausen Medical eye illustration (CC BY 3.0) · normal fundus photo M. Häggström (CC0) · proliferative fundus NEI (public domain) · all other figures from our pipeline."),
    ("Code & manifests:", " github.com/medjdene22/automated-diabetic-retinopathy (public)."),
    ("Key references:", " Zhou et al. Nature 2023 (RETFound) · Krause et al. (Messidor-2 adjudication) · Oquab et al. (DINOv2) · report bibliography."),
], notes="Credits slide (licence compliance). Full image credits in report + assets/external/CREDITS.md. Thank the jury, invite questions.")

# ================= 38 Thanks =================
s = prs.slides.add_slide(BLANK)
_set_bg(s, NAVY)
_fit_image(s, EXT / "fundus_normal_right_eye.jpg", 8.6, 1.1, 4.2, 5.2, border=False)
_text(s, 0.7, 2.4, 7.4, 1.6, "Thank you", size=54, bold=True, color=WHITE)
_box(s, 0.7, 3.9, 1.6, 0.09, fill_color=ORANGE)
_text(s, 0.7, 4.25, 7.3, 1.4, "Questions & discussion\nLive demo available", size=24, color=LIGHT)
SLIDE_NO[0] += 1
_notes(s, "Thanks. Backup numbers ready: full ablation tables (MSE/EMA/DINOv3), per-grade CBIR, hashing curves, robustness table — all in report/results repo.")

out = ROOT / "deck" / "DR_defense_dune.pptx"
prs.save(str(out))
print(f"saved {out} slides={len(prs.slides)}")
