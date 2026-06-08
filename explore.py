"""
explore.py  --  Stage 0 + 1: GET + EXPLORE the data (all 15 categories).
========================================================================
Before modelling we look at the data. For MVTec we want to know, per category:
  - how many NORMAL training images (train/good)
  - how many test images, split into good vs defective
  - what defect types exist
  - the image size (drives the model input)

We also save a montage: one normal + one defective example per category, so
we can SEE the variety (some categories are objects, some are textures).

Run:  python explore.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from config import ROOT, OUTPUT_DIR, get_categories

categories = get_categories(ROOT)
print(f"Found {len(categories)} categories:\n  {', '.join(categories)}\n")

print(f"{'category':14} {'train_good':>10} {'test_good':>10} "
      f"{'test_defect':>12} {'defect_types'}")
print("-" * 78)

totals = {"train_good": 0, "test_good": 0, "test_defect": 0}
first_image_size = None

for cat in categories:
    cat_dir = Path(ROOT) / cat
    train_good = list((cat_dir / "train" / "good").glob("*.png"))

    test_dir = cat_dir / "test"
    defect_types = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    test_good = list((test_dir / "good").glob("*.png"))
    test_defect = sum(
        len(list((test_dir / d).glob("*.png")))
        for d in defect_types if d != "good"
    )
    defects_only = [d for d in defect_types if d != "good"]

    totals["train_good"] += len(train_good)
    totals["test_good"] += len(test_good)
    totals["test_defect"] += test_defect

    if first_image_size is None and train_good:
        first_image_size = Image.open(train_good[0]).size

    print(f"{cat:14} {len(train_good):>10} {len(test_good):>10} "
          f"{test_defect:>12}   {', '.join(defects_only)}")

print("-" * 78)
print(f"{'TOTAL':14} {totals['train_good']:>10} {totals['test_good']:>10} "
      f"{totals['test_defect']:>12}")
print(f"\nExample image size: {first_image_size} (width x height)")
print("Note: train/ has ONLY good images -> we'll hold out some for validation.")

# --- Montage: one normal + one defect per category ---
Path(OUTPUT_DIR).mkdir(exist_ok=True)
fig, axes = plt.subplots(len(categories), 2, figsize=(4, 2 * len(categories)))
for row, cat in enumerate(categories):
    cat_dir = Path(ROOT) / cat
    good = sorted((cat_dir / "train" / "good").glob("*.png"))[0]
    # first defect image we can find
    defect_dirs = [p for p in sorted((cat_dir / "test").iterdir())
                   if p.is_dir() and p.name != "good"]
    defect = sorted(defect_dirs[0].glob("*.png"))[0]

    axes[row, 0].imshow(Image.open(good))
    axes[row, 0].set_title(f"{cat}: good", fontsize=8)
    axes[row, 1].imshow(Image.open(defect))
    axes[row, 1].set_title(f"{cat}: {defect_dirs[0].name}", fontsize=8)
    axes[row, 0].axis("off")
    axes[row, 1].axis("off")

plt.tight_layout()
out = Path(OUTPUT_DIR) / "category_samples.png"
plt.savefig(out, dpi=110)
print(f"\nSaved {out}  (good vs defect example per category)")
