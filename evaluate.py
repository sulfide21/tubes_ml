"""
evaluate.py  --  Stage 6: EVALUATE (per category + summary across all 15).
==========================================================================
Loads each category's best checkpoint and scores its test set:
    anomaly score = per-image reconstruction error (MSE)
    good -> low score, defect -> high score.
Reports ROC-AUC + accuracy per category, then a summary table + bar chart.

Scoring is pluggable (see scoring.py): choose the per-pixel metric (mse/ssim)
and how the error map collapses to one score (mean / worst-pixel max).

Usage:
  python evaluate.py                          # all categories + summary (mse/mean)
  python evaluate.py --reduce max             # all categories, worst-pixel scoring
  python evaluate.py bottle                   # one category, with plots
  python evaluate.py carpet --metric ssim     # one category, SSIM scoring
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from config import ROOT, CHECKPOINT_DIR, OUTPUT_DIR, BATCH_SIZE, NUM_WORKERS, get_categories
from dataset import MVTecTest
from model import ConvAutoencoder
from scoring import anomaly_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def compute_scores(model, loader, metric, reduce):
    scores, labels, types = [], [], []
    for images, batch_labels, batch_types in loader:
        images = images.to(device)
        err = anomaly_score(model(images), images, metric=metric, reduce=reduce)
        scores.extend(err.cpu().numpy())
        labels.extend(batch_labels.numpy())
        types.extend(batch_types)
    return np.array(scores), np.array(labels), types


def evaluate_category(category, metric="mse", reduce="mean", make_plots=False):
    ckpt = Path(CHECKPOINT_DIR) / f"{category}.pth"
    if not ckpt.exists():
        return None   # not trained yet

    model = ConvAutoencoder(pretrained_encoder=False).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    test_ds = MVTecTest(category)
    loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    scores, labels, types = compute_scores(model, loader, metric, reduce)

    auc = roc_auc_score(labels, scores)
    fpr, tpr, thr = roc_curve(labels, scores)
    threshold = thr[np.argmax(tpr - fpr)]
    accuracy = ((scores > threshold).astype(int) == labels).mean()

    if make_plots:
        _plots(category, scores, labels, threshold, auc, model, test_ds)

    return {"auc": auc, "accuracy": accuracy,
            "n_good": int((labels == 0).sum()), "n_defect": int((labels == 1).sum())}


def _plots(category, scores, labels, threshold, auc, model, test_ds):
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    # histogram
    plt.figure(figsize=(8, 5))
    plt.hist(scores[labels == 0], bins=20, alpha=0.6, label="good", color="tab:green")
    plt.hist(scores[labels == 1], bins=20, alpha=0.6, label="defect", color="tab:red")
    plt.axvline(threshold, color="k", ls="--", label=f"threshold={threshold:.4f}")
    plt.xlabel("anomaly score (MSE)"); plt.ylabel("images")
    plt.title(f"{category}: score distribution (AUC={auc:.3f})")
    plt.legend(); plt.tight_layout()
    plt.savefig(Path(OUTPUT_DIR) / f"{category}_histogram.png", dpi=110); plt.close()

    # reconstructions: a few good + a few defect, original | recon | error heatmap
    good_idx = [i for i, l in enumerate(test_ds.labels) if l == 0][:3]
    defect_idx = [i for i, l in enumerate(test_ds.labels) if l == 1][:3]
    idxs = good_idx + defect_idx
    fig, ax = plt.subplots(len(idxs), 3, figsize=(9, 3 * len(idxs)))
    for r, idx in enumerate(idxs):
        img, label, dtype = test_ds[idx]
        with torch.no_grad():
            recon = model(img.unsqueeze(0).to(device))
        err = ((recon - img.to(device)) ** 2).mean(0).squeeze().cpu().numpy() \
            if recon.dim() == 3 else \
            ((recon.squeeze(0) - img.to(device)) ** 2).mean(0).cpu().numpy()
        ax[r, 0].imshow(img.permute(1, 2, 0)); ax[r, 0].set_title(f"orig ({dtype})")
        ax[r, 1].imshow(recon.squeeze(0).permute(1, 2, 0).cpu()); ax[r, 1].set_title("recon")
        ax[r, 2].imshow(err, cmap="hot"); ax[r, 2].set_title("error")
        for c in range(3):
            ax[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(Path(OUTPUT_DIR) / f"{category}_reconstructions.png", dpi=110); plt.close()


def main():
    p = argparse.ArgumentParser(description="Evaluate trained MVTec autoencoders.")
    p.add_argument("category", nargs="?", help="one category (adds plots); omit for all + summary")
    p.add_argument("--metric", default="mse", choices=["mse", "ssim"],
                   help="per-pixel error metric (default mse)")
    p.add_argument("--reduce", default="mean", choices=["mean", "max"],
                   help="collapse error map to one score: mean or worst-pixel max (default mean)")
    p.add_argument("--router", action="store_true",
                   help="use per-category recipes from router.json (built by build_router.py)")
    args = p.parse_args()

    router = {}
    if args.router:
        with open("router.json") as f:
            router = {c: tuple(r) for c, r in json.load(f).items()}

    def recipe_for(cat):
        return router.get(cat, (args.metric, args.reduce))

    if args.category:
        cat = args.category
        metric, reduce = recipe_for(cat)
        m = evaluate_category(cat, metric, reduce, make_plots=True)
        if m is None:
            print(f"No checkpoint for '{cat}' yet (is it trained?)")
            return
        print(f"{cat} [{metric}/{reduce}]: AUC {m['auc']:.4f}  accuracy {m['accuracy']:.3f}  "
              f"(good {m['n_good']}, defect {m['n_defect']})")
        print(f"Saved {cat}_histogram.png and {cat}_reconstructions.png in {OUTPUT_DIR}/")
        return

    # all categories -> summary table + bar chart
    results = {}
    print(f"Scoring: {'router (per-category)' if args.router else args.metric + '/' + args.reduce}\n")
    print(f"{'category':14} {'recipe':>11} {'AUC':>7} {'accuracy':>9}")
    print("-" * 44)
    for cat in get_categories(ROOT):
        metric, reduce = recipe_for(cat)
        m = evaluate_category(cat, metric, reduce)
        if m is None:
            print(f"{cat:14} {'(not trained yet)':>17}")
            continue
        results[cat] = m
        print(f"{cat:14} {metric + '/' + reduce:>11} {m['auc']:>7.4f} {m['accuracy']:>9.3f}")

    if results:
        aucs = [m["auc"] for m in results.values()]
        print("-" * 44)
        print(f"{'MEAN':14} {'':>11} {np.mean(aucs):>7.4f}")

        # bar chart sorted by AUC
        order = sorted(results, key=lambda c: results[c]["auc"])
        plt.figure(figsize=(9, 5))
        plt.barh(order, [results[c]["auc"] for c in order], color="tab:blue")
        plt.axvline(np.mean(aucs), color="k", ls="--", label=f"mean={np.mean(aucs):.3f}")
        plt.xlabel("ROC-AUC"); plt.xlim(0.5, 1.0)
        plt.title("MVTec anomaly detection: AUC per category")
        plt.legend(); plt.tight_layout()
        Path(OUTPUT_DIR).mkdir(exist_ok=True)
        plt.savefig(Path(OUTPUT_DIR) / "auc_summary.png", dpi=120); plt.close()
        print(f"\nSaved {OUTPUT_DIR}/auc_summary.png")


if __name__ == "__main__":
    main()
