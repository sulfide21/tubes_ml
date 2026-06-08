"""
config.py  --  one place for every setting.
============================================
Keeping paths, hyperparameters, and small shared helpers here (instead of
scattered across files) is the "config" habit of a real project: change a
number once, every stage picks it up, and your runs stay reproducible.
"""

from pathlib import Path

import numpy as np

# --- Paths ---
ROOT = "mvtec_anomaly_detection"        # where the 15 category folders live
CHECKPOINT_DIR = "checkpoints"          # trained weights go here (one per category)
OUTPUT_DIR = "outputs"                  # plots / figures go here

# --- Image / model ---
IMAGE_SIZE = 224                        # default; ResNet18 expects 224x224 cuz it divides by 32 and multiplies it as well

# Per-category image-size overrides. MUST be multiples of 32 (the encoder divides
# by 32, the decoder multiplies by 32, so they only round-trip on multiples of 32).
# Changing a category here means you must RE-TRAIN that category. Anything not
# listed falls back to IMAGE_SIZE above.
IMAGE_SIZE_OVERRIDES = {
    # "screw": 320,      # example: bigger input -> tiny scratches stay visible
    # "capsule": 320,
}


def image_size_for(category):
    """The image size this category trains and evaluates at."""
    return IMAGE_SIZE_OVERRIDES.get(category, IMAGE_SIZE)

# --- Training ---
EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
NUM_WORKERS = 0                         # 0 avoids Windows multiprocessing pickling issues

# --- Split / reproducibility ---
VAL_FRAC = 0.15                         # fraction of train/good held out for validation
SEED = 42                              # fixes randomness -> identical splits every run


def get_categories(root=ROOT):
    """
    Discover the category folders automatically (anything with a 'train' subdir).
    Returns a sorted list like ['bottle', 'cable', ..., 'zipper'].
    """
    root = Path(root)
    cats = [p.name for p in sorted(root.iterdir())
            if p.is_dir() and (p / "train").is_dir()]
    return cats


def get_train_val_indices(n, val_frac=VAL_FRAC, seed=SEED):
    """
    Deterministically split n items into (train_idx, val_idx).

    Same seed -> same split every time, so dataset.py and split.py agree and
    runs are reproducible. The validation items are a random held-out slice
    of the normal training images.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = int(round(n * val_frac))
    val_idx = np.sort(idx[:n_val])
    train_idx = np.sort(idx[n_val:])
    return train_idx, val_idx
