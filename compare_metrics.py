"""
compare_metrics.py  --  the core experiment: does the journal's claim hold for ALL 15?
=======================================================================================
The SSIM-AE journal (Bergmann 2019) argues SSIM beats MSE -- but it tested mostly
TEXTURES. We re-score every already-trained category with four scoring recipes and
compare ROC-AUC. NO retraining: scoring is a post-hoc choice on a fixed model.

If one recipe won everywhere, "adaptive scoring" would be pointless. The point of
this table is to SHOW it doesn't -- which is what justifies a per-category router.

Recipes:
  mse  / mean   -- the current baseline (what evaluate.py does today)
  ssim / mean   -- the journal's proposal
  mse  / max    -- worst-pixel (tiny-defect catcher)
  ssim / max    -- both ideas combined

Usage:  python compare_metrics.py
"""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from config import ROOT, CHECKPOINT_DIR, BATCH_SIZE, NUM_WORKERS, get_categories
from dataset import MVTecTest
from model import ConvAutoencoder
from scoring import anomaly_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RECIPES = [("mse", "mean"), ("ssim", "mean"), ("mse", "max"), ("ssim", "max")]


@torch.no_grad()
def score_all_recipes(model, loader):
    """Return {(metric, reduce): scores_array} and the labels array, in one pass."""
    sums = {r: [] for r in RECIPES}
    labels = []
    for images, batch_labels, _ in loader:
        images = images.to(device)
        recon = model(images)
        for metric, reduce in RECIPES:
            s = anomaly_score(recon, images, metric=metric, reduce=reduce)
            sums[(metric, reduce)].extend(s.cpu().numpy())
        labels.extend(batch_labels.numpy())
    return {r: np.array(v) for r, v in sums.items()}, np.array(labels)


def main():
    print(f"Device: {device}\n")
    header = f"{'category':12}" + "".join(f"{m}/{r:>4}" .rjust(12) for m, r in RECIPES) + "   best"
    print(header)
    print("-" * len(header))

    wins = {r: 0 for r in RECIPES}
    table = {}
    for cat in get_categories(ROOT):
        ckpt = Path(CHECKPOINT_DIR) / f"{cat}.pth"
        if not ckpt.exists():
            continue
        model = ConvAutoencoder(pretrained_encoder=False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()

        loader = DataLoader(MVTecTest(cat), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=NUM_WORKERS)
        scores, labels = score_all_recipes(model, loader)

        aucs = {r: roc_auc_score(labels, scores[r]) for r in RECIPES}
        table[cat] = aucs
        best = max(aucs, key=aucs.get)
        wins[best] += 1

        row = f"{cat:12}" + "".join(f"{aucs[r]:>12.3f}" for r in RECIPES)
        print(row + f"   {best[0]}/{best[1]}")

    print("-" * len(header))
    means = {r: np.mean([table[c][r] for c in table]) for r in RECIPES}
    print(f"{'MEAN':12}" + "".join(f"{means[r]:>12.3f}" for r in RECIPES))
    print(f"\nBest recipe per category (wins): "
          + ", ".join(f"{m}/{r}={wins[(m, r)]}" for m, r in RECIPES))
    print("\nTakeaway: if 'best' differs across rows, no single metric is optimal")
    print("-> this is the evidence for an adaptive per-category router.")


if __name__ == "__main__":
    main()
