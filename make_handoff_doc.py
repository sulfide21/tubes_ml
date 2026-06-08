"""
make_handoff_doc.py  --  generate HANDOFF.docx (progress report for a teammate).
================================================================================
Run:  python make_handoff_doc.py   ->  writes HANDOFF.docx in the repo root.
Re-run any time the numbers change; it rebuilds the whole document.
"""

from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = "HANDOFF.docx"
OUTPUTS = Path("outputs")

doc = Document()

# ---- title ----
title = doc.add_heading("MVTec Anomaly Detection — Adaptive Scoring Router", level=0)
sub = doc.add_paragraph("Progress & Handoff Document")
sub.runs[0].italic = True
meta = doc.add_paragraph("Project: tubes_ml (Semester-4 ML)   ·   Group 8   ·   Status as of 2026-06-08")
meta.runs[0].font.size = Pt(9)
meta.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def h(text, level=1):
    doc.add_heading(text, level=level)


def p(text):
    doc.add_paragraph(text)


def bullet(text):
    doc.add_paragraph(text, style="List Bullet")


def code(text):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.font.name = "Consolas"
    run.font.size = Pt(9)


def table(headers, rows, bold_last=False):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    for i, head in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = head
        cell.paragraphs[0].runs[0].bold = True
    for r_i, row in enumerate(rows):
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            if bold_last and r_i == len(rows) - 1:
                for para in cells[i].paragraphs:
                    for run in para.runs:
                        run.bold = True
    doc.add_paragraph()


# ---- 1. TL;DR ----
h("1. TL;DR (read this first)")
p("This project does unsupervised anomaly detection on the MVTec-AD dataset with a "
  "convolutional autoencoder (pretrained ResNet18 encoder + custom decoder). One model "
  "is trained per category on NORMAL images only; the reconstruction error is the anomaly "
  "score (a defect reconstructs badly -> high error).")
p("The current research thread is an ADAPTIVE SCORING ROUTER: instead of scoring every "
  "category the same way, we pick the best scoring recipe per category WITHOUT looking at "
  "the test set, by fabricating fake defects on the validation images and choosing whatever "
  "recipe separates them best.")
p("Headline result (single run): the router reaches mean ROC-AUC 0.756, beating both the "
  "original baseline (0.697) and a trivial global heuristic (0.751). The margin over the "
  "global heuristic is thin (+0.005) and must be confirmed across multiple seeds before it "
  "can be claimed — that is the immediate next task.")


# ---- 2. Academic framing ----
h("2. Academic framing (journal + creative twist)")
p("The assignment is to follow a journal and add an original contribution.")
bullet("Anchor journal (what we follow): Bergmann et al. 2019, 'Improving Unsupervised Defect "
       "Segmentation by Applying Structural Similarity (SSIM) to Autoencoders' (VISAPP). It argues "
       "SSIM is a better anomaly metric than per-pixel MSE.")
bullet("Foil (what we argue against): UniAD (NeurIPS 2022), 'A Unified Model for Multi-class "
       "Anomaly Detection' — one model for all categories. We take the opposite stance: 15 "
       "specialist models, each with its own scoring recipe.")
bullet("Our contribution: the adaptive per-category scoring router. We also show the journal's "
       "'SSIM beats MSE' claim does NOT generalize — SSIM helps some textures (carpet, leather) "
       "but hurts others (grid, tile, wood).")
p("Reference repos UniAD and DRAEM are cloned read-only under reference/ for grounding the "
  "related-work section. They are NOT part of the runnable pipeline.")


# ---- 3. Environment & run ----
h("3. Environment & how to run")
p("Python 3.11 venv at the repo root, torch (CUDA 12.4), RTX 4060 GPU. Always call the venv "
  "Python explicitly:")
code("./venv/Scripts/python.exe explore.py            # stage 0-1: inspect the data\n"
     "./venv/Scripts/python.exe split.py              # stage 2: split + leakage check\n"
     "./venv/Scripts/python.exe train.py              # stage 5: train all 15 (or: train.py bottle)\n"
     "./venv/Scripts/python.exe evaluate.py           # stage 6: score all (mse/mean)\n"
     "./venv/Scripts/python.exe evaluate.py --reduce max     # global worst-pixel scoring\n"
     "./venv/Scripts/python.exe compare_metrics.py    # compare every recipe (no retrain)\n"
     "./venv/Scripts/python.exe build_router.py       # pick per-category recipe -> router.json\n"
     "./venv/Scripts/python.exe evaluate.py --router  # score using router.json")
p("Trained weights live in checkpoints/ (one .pth per category). Plots and figures go to "
  "outputs/. Scoring is post-hoc, so comparing recipes / building the router needs NO retraining.")


# ---- 4. File map ----
h("4. File map (the pipeline)")
table(
    ["File", "Stage / role"],
    [
        ["config.py", "All settings: paths, IMAGE_SIZE (+ per-category IMAGE_SIZE_OVERRIDES), seed, split rule"],
        ["explore.py", "Stage 0-1: counts images, defect types, native sizes; saves a montage"],
        ["split.py", "Stage 2: deterministic train/val split + leakage check"],
        ["dataset.py", "Stage 3: image files -> tensors (MVTecTrain / MVTecTest), pixels in 0..1"],
        ["model.py", "Stage 4: ConvAutoencoder = ResNet18 encoder + ConvTranspose decoder"],
        ["train.py", "Stage 5: train one model per category, save best-val checkpoint"],
        ["scoring.py", "NEW: pluggable anomaly score (metric mse/ssim x reduce mean/max)"],
        ["evaluate.py", "Stage 6: score test set; flags --metric/--reduce/--router"],
        ["synthetic.py", "NEW: fabricate fake defects (scratch lines + colour blobs)"],
        ["build_router.py", "NEW: pick each category's recipe on fake val defects -> router.json"],
        ["compare_metrics.py", "NEW: re-score trained models with every recipe (the core experiment)"],
        ["reference/", "Read-only clones of UniAD + DRAEM (NOT part of the pipeline)"],
    ],
)


# ---- 5. How the router works ----
h("5. How the adaptive router works")
p("Problem: to choose the best scoring recipe per category we need defective images WITH labels, "
  "but the only labelled defects are in the test set, and using them to choose would be data "
  "leakage. Solution: manufacture our own labelled defects on the validation set.")
bullet("1. Take the validation images (all normal, so label 0).")
bullet("2. Fabricate defects on copies (synthetic.py): a Perlin/scratch mask, then paste foreign "
       "content. 70% sharp scratch lines (hard-pasted -> extreme-error pixels, which 'max' detects), "
       "30% soft colour blobs (area defects, which 'mean' detects). These copies are label 1.")
bullet("3. Score that labelled set with all four recipes (mse/ssim x mean/max) and keep the one "
       "with the best AUC for that category. Saved to router.json.")
bullet("4. evaluate.py --router scores each category's REAL test defects with its chosen recipe. "
       "Because the choice came from fakes (never the test set), the final number is honest.")
p("Critical dependency (the main lesson): the fakes must match the real defects in the property "
  "the metric reads. 'max' reads sharp localized spikes; early versions used big smooth blobs, so "
  "the router never picked 'max' and lost to the global heuristic. Adding sharp scratch defects is "
  "what made it work.")


# ---- 6. Results ----
h("6. Results")
p("Mean ROC-AUC over the trained categories, all on the same test set:")
table(
    ["Approach", "Mean AUC", "Note"],
    [
        ["mse / mean (original baseline)", "0.697", "what the project started with"],
        ["router v1 (big blob fakes)", "0.724", "beats baseline, loses to global max"],
        ["router v2 (small blob fakes)", "0.730", "size alone was not enough"],
        ["mse / max (trivial global rule)", "0.751", "the bar to beat"],
        ["router v3 (scratch + blob fakes)", "0.756", "beats both — current best"],
        ["oracle (test-picked — CHEATING)", "0.815", "unreachable ceiling, for reference only"],
    ],
    bold_last=False,
)
p("Per-category recipe chosen by router v3 and its real-test AUC:")
table(
    ["Category", "Recipe", "AUC"],
    [
        ["bottle", "mse/mean", "0.940"], ["cable", "mse/max", "0.553"],
        ["capsule", "mse/mean", "0.624"], ["carpet", "mse/max", "0.513"],
        ["grid", "mse/max", "0.933"], ["hazelnut", "mse/mean", "0.911"],
        ["leather", "ssim/max", "0.879"], ["metal_nut", "mse/mean", "0.612"],
        ["pill", "mse/mean", "0.797"], ["screw", "mse/mean", "0.780"],
        ["tile", "mse/max", "0.790"], ["toothbrush", "ssim/mean", "0.750"],
        ["transistor", "mse/mean", "0.754"], ["wood", "mse/max", "0.964"],
        ["zipper", "mse/mean", "0.542"], ["MEAN", "", "0.756"],
    ],
    bold_last=True,
)

for img, caption in [("bottle_synthetic.png", "Example fabricated defects (normal | synthetic) used to choose recipes."),
                     ("auc_summary.png", "Per-category ROC-AUC under the current scoring.")]:
    path = OUTPUTS / img
    if path.exists():
        doc.add_picture(str(path), width=Inches(5.5))
        cap = doc.paragraphs[-1]
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = doc.add_paragraph(caption)
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.runs[0].italic = True
        c.runs[0].font.size = Pt(9)


# ---- 7. Findings & limitations ----
h("7. Key findings")
bullet("No single scoring recipe is best for all categories — the justification for the router.")
bullet("The journal's 'SSIM > MSE' claim does not generalize: SSIM helps carpet & leather but "
       "hurts grid, tile, wood.")
bullet("A single global change (mean -> max) already lifts the baseline a lot: 0.697 -> 0.751.")
bullet("Matching synthetic defect TYPE (not just size) to real defects is what made the router work.")

h("8. Limitations (be honest in the report)")
bullet("Margin over global max is only +0.005 (within run-to-run noise) — needs multi-seed confirmation.")
bullet("The router still mis-picks: cable chose mse/max (0.553) but its true best was mse/mean (0.770).")
bullet("Synthetic defects are crude approximations; they do not perfectly mirror real cracks/scratches.")
bullet("The whole method is a pixel-reconstruction baseline; feature-based methods (PatchCore ~0.99) "
       "are far stronger — cite as context, not as a target.")


# ---- 9. Next steps ----
h("9. Next steps (where to continue)")
bullet("PRIORITY: multi-seed confirmation. Rebuild the router across ~5 synthetic-defect seeds and "
       "check it beats 0.751 consistently. Mirror practice_fashion/multi_seed_confirm.py. Only then "
       "can the win be claimed.")
bullet("Optional: improve synthetic defects further (more defect-type variety) to reduce mis-picks "
       "like cable.")
bullet("Optional: per-category image size — config.IMAGE_SIZE_OVERRIDES is already plumbed in "
       "(must be a multiple of 32; changing a category requires retraining it).")
bullet("For the report: run PatchCore via the 'anomalib' library once as a SOTA reference point.")


# ---- 10. References ----
h("10. References")
bullet("Bergmann et al. (2019). SSIM Autoencoder. VISAPP. arxiv.org/abs/1807.02011")
bullet("You et al. (2022). UniAD. NeurIPS. arxiv.org/abs/2206.03687")
bullet("Zavrtanik et al. (2021). DRAEM. ICCV. arxiv.org/abs/2108.07610")
bullet("Bergmann et al. (2021). MVTec-AD dataset. IJCV. See also READING_GUIDE.md and LEARNING_SUMMARY.md.")

doc.save(OUT)
print(f"Wrote {OUT}")
