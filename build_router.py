"""
build_router.py  --  choose each category's scoring recipe WITHOUT touching test.
=================================================================================
For every category:
  1. Take its validation images (all normal).
  2. Fabricate defects on copies of them (synthetic.make_defect) -> a labelled
     set: normal=0, fake-defect=1. This never uses the test set.
  3. Score that set with all four recipes and keep the one with the best AUC.

The chosen recipes are saved to router.json. evaluate.py --router then scores
each category with its own recipe. Because the choice came from synthetic val
defects (not test), the final test number is honest -- no leakage.

Limitation to remember: synthetic blobs are not real defects, so a recipe that
wins here only *probably* wins on real defects. evaluate.py --router measures how
well that transfers.

Usage:  python build_router.py
"""

import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from config import ROOT, CHECKPOINT_DIR, OUTPUT_DIR, SEED, get_categories
from dataset import MVTecTrain
from model import ConvAutoencoder
from scoring import anomaly_score
from synthetic import make_defect

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RECIPES = [("mse", "mean"), ("ssim", "mean"), ("mse", "max"), ("ssim", "max")]
ROUTER_PATH = "router.json"


def load_val_images(category):
    ds = MVTecTrain(category, "val")
    return torch.stack([ds[i] for i in range(len(ds))])      # (N, C, H, W)


def build_labelled_set(val_imgs, rng):
    """Originals (label 0) + one synthetic defect per image (label 1)."""
    normals = val_imgs
    defects = torch.empty_like(val_imgs)
    n = len(val_imgs)
    for i in range(n):
        source = val_imgs[(i + 1) % n]                       # a different val image
        defects[i], _ = make_defect(val_imgs[i], source, rng)
    images = torch.cat([normals, defects], dim=0)
    labels = np.concatenate([np.zeros(n), np.ones(n)]).astype(int)
    return images, labels


@torch.no_grad()
def recipe_aucs(model, images, labels):
    images = images.to(device)
    recon = model(images)
    out = {}
    for metric, reduce in RECIPES:
        s = anomaly_score(recon, images, metric=metric, reduce=reduce).cpu().numpy()
        out[(metric, reduce)] = roc_auc_score(labels, s)
    return out


def save_montage(category, val_imgs, rng):
    """A few normal | synthetic-defect pairs, so the fakes are visible."""
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    k = min(4, len(val_imgs))
    fig, ax = plt.subplots(k, 2, figsize=(5, 2.3 * k))
    for r in range(k):
        defect, _ = make_defect(val_imgs[r], val_imgs[(r + 1) % len(val_imgs)], rng)
        ax[r, 0].imshow(val_imgs[r].permute(1, 2, 0)); ax[r, 0].set_title("normal val", fontsize=8)
        ax[r, 1].imshow(defect.permute(1, 2, 0)); ax[r, 1].set_title("synthetic defect", fontsize=8)
        ax[r, 0].axis("off"); ax[r, 1].axis("off")
    plt.tight_layout()
    out = Path(OUTPUT_DIR) / f"{category}_synthetic.png"
    plt.savefig(out, dpi=110); plt.close()
    return out


def main():
    print(f"Device: {device}\n")
    header = f"{'category':12}" + "".join(f"{m}/{r}".rjust(12) for m, r in RECIPES) + "   picked"
    print(header)
    print("-" * len(header))

    router = {}
    for cat in get_categories(ROOT):
        ckpt = Path(CHECKPOINT_DIR) / f"{cat}.pth"
        if not ckpt.exists():
            continue
        model = ConvAutoencoder(pretrained_encoder=False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()

        rng = np.random.default_rng(SEED)                    # reproducible fakes
        val_imgs = load_val_images(cat)
        images, labels = build_labelled_set(val_imgs, rng)
        aucs = recipe_aucs(model, images, labels)

        best = max(aucs, key=aucs.get)
        router[cat] = list(best)
        row = f"{cat:12}" + "".join(f"{aucs[r]:>12.3f}" for r in RECIPES)
        print(row + f"   {best[0]}/{best[1]}")

    # one montage so the synthetic defects are visible
    montage_cat = next(iter(router), None)
    if montage_cat:
        out = save_montage(montage_cat, load_val_images(montage_cat), np.random.default_rng(SEED))
        print(f"\nSaved example synthetic defects: {out}")

    with open(ROUTER_PATH, "w") as f:
        json.dump(router, f, indent=2)
    print(f"Saved chosen recipes -> {ROUTER_PATH}")


if __name__ == "__main__":
    main()
