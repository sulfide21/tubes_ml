"""
train.py  --  Stage 5: TRAIN (per category, with validation).
==============================================================
Trains one autoencoder per category on its NORMAL images, while watching the
held-out validation loss each epoch. We save the model only when validation
improves ("best so far"), and draw a train-vs-val loss curve.

Usage:
  python train.py            # train ALL 15 categories
  python train.py bottle     # train just one category
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (ROOT, CHECKPOINT_DIR, OUTPUT_DIR, EPOCHS, BATCH_SIZE,
                    LEARNING_RATE, NUM_WORKERS, SEED, get_categories)
from dataset import MVTecTrain
from model import ConvAutoencoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, criterion, optimizer=None):
    """One pass. optimizer given -> train; None -> evaluate. Returns avg loss."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total = 0.0
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images in loader:
            images = images.to(device)
            loss = criterion(model(images), images)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * images.size(0)
    return total / len(loader.dataset)


def train_category(category):
    torch.manual_seed(SEED)
    train_loader = DataLoader(MVTecTrain(category, "train"), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(MVTecTrain(category, "val"), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = ConvAutoencoder(pretrained_encoder=True).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    Path(CHECKPOINT_DIR).mkdir(exist_ok=True)
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    ckpt = Path(CHECKPOINT_DIR) / f"{category}.pth"

    best_val = float("inf")
    train_hist, val_hist = [], []
    for epoch in tqdm(range(1, EPOCHS + 1), desc=f"{category:12}", leave=False):
        tr = run_epoch(model, train_loader, criterion, optimizer)
        va = run_epoch(model, val_loader, criterion)
        train_hist.append(tr)
        val_hist.append(va)
        if va < best_val:
            best_val = va
            torch.save(model.state_dict(), ckpt)

    # loss curve
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, EPOCHS + 1), train_hist, label="train")
    plt.plot(range(1, EPOCHS + 1), val_hist, label="validation")
    plt.xlabel("epoch"); plt.ylabel("MSE loss")
    plt.title(f"{category}: train vs val loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(Path(OUTPUT_DIR) / f"{category}_loss.png", dpi=110)
    plt.close()

    print(f"{category:14} best val {best_val:.5f}  -> saved {ckpt}")
    return best_val


def main():
    cats = [sys.argv[1]] if len(sys.argv) > 1 else get_categories(ROOT)
    print(f"Device: {device} | training {len(cats)} categor"
          f"{'y' if len(cats) == 1 else 'ies'}\n")
    for cat in cats:
        train_category(cat)
    print("\nAll done.")


if __name__ == "__main__":
    main()
