"""
split.py  --  Stage 2: SPLIT the data (train / validation / test).
==================================================================
MVTec already separates train/ and test/ folders, so most of the split is
GIVEN. The only choice we make: hold out a slice of the normal training
images (train/good) as a VALIDATION set, so we can watch for overfitting
during training without ever touching the test set.

  TRAIN      = train/good  minus the validation holdout   (normal only)
  VALIDATION = the held-out slice of train/good           (normal only)
  TEST       = test/*  ->  good = 0, any defect = 1

The holdout is computed deterministically from (count, SEED) by
config.get_train_val_indices, so it's identical every run and dataset.py
agrees with it -- no need to save index files.

This script just reports the split per category and CHECKS for leakage
(train and validation must never share an image).

Run:  python split.py
"""

from pathlib import Path

from config import ROOT, SEED, VAL_FRAC, get_categories, get_train_val_indices

categories = get_categories(ROOT)
print(f"Split per category (val_frac={VAL_FRAC}, seed={SEED}):\n")
print(f"{'category':14} {'train':>6} {'val':>5} {'test_good':>10} "
      f"{'test_defect':>12} {'leak?':>6}")
print("-" * 62)

any_leak = False
for cat in categories:
    cat_dir = Path(ROOT) / cat
    n_good = len(list((cat_dir / "train" / "good").glob("*.png")))
    train_idx, val_idx = get_train_val_indices(n_good)

    test_dir = cat_dir / "test"
    n_test_good = len(list((test_dir / "good").glob("*.png")))
    n_test_defect = sum(
        len(list(d.glob("*.png")))
        for d in test_dir.iterdir() if d.is_dir() and d.name != "good"
    )

    # leakage check: the two index sets must be disjoint
    overlap = set(train_idx.tolist()) & set(val_idx.tolist())
    any_leak = any_leak or bool(overlap)

    print(f"{cat:14} {len(train_idx):>6} {len(val_idx):>5} {n_test_good:>10} "
          f"{n_test_defect:>12} {len(overlap):>6}")

print("-" * 62)
print(f"\nLeakage anywhere? {'YES (bug!)' if any_leak else 'No (all 0) - good'}")
print("Validation is held out from train/good, so the model never trains on it.")
