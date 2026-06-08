"""
dataset.py  --  Stage 3: FEED the data.
========================================
Turns image files into model-ready tensors, for ANY category (the category
is just an argument). Three datasets:

  MVTecTrain(cat, "train")  -> normal training images (minus validation)
  MVTecTrain(cat, "val")    -> the held-out validation images
  MVTecTest(cat)            -> all test images, labelled good=0 / defect=1

Design choice (same as the FashionMNIST build): keep pixels in 0..1 (no
ImageNet normalization), so input and the decoder's Sigmoid output live in
the same range and MSE(output, input) is clean.

Run `python dataset.py` for a quick self-test on one category.
"""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import ROOT, get_train_val_indices, image_size_for


def build_transform(image_size):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),    # 900x900 -> image_size
        transforms.ToTensor(),                           # -> (3, S, S), pixels 0..1
    ])


class MVTecTrain(Dataset):
    """Normal images from train/good, either the 'train' or 'val' portion."""

    def __init__(self, category, which="train", root=ROOT):
        if which not in ("train", "val"):
            raise ValueError(f"which must be 'train' or 'val', got {which!r}")
        good_dir = Path(root) / category / "train" / "good"
        all_paths = sorted(good_dir.glob("*.png"))
        if not all_paths:
            raise FileNotFoundError(f"No images in {good_dir}")

        # Deterministic holdout (same seed as split.py -> identical split).
        train_idx, val_idx = get_train_val_indices(len(all_paths))
        chosen = train_idx if which == "train" else val_idx
        self.paths = [all_paths[i] for i in chosen]
        self.transform = build_transform(image_size_for(category))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img)


class MVTecTest(Dataset):
    """All test images: good (label 0) + every defect type (label 1)."""

    def __init__(self, category, root=ROOT):
        test_dir = Path(root) / category / "test"
        self.transform = build_transform(image_size_for(category))
        self.paths, self.labels, self.defect_types = [], [], []

        for sub in sorted(test_dir.iterdir()):
            if not sub.is_dir():
                continue
            label = 0 if sub.name == "good" else 1
            for p in sorted(sub.glob("*.png")):
                self.paths.append(p)
                self.labels.append(label)
                self.defect_types.append(sub.name)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i], self.defect_types[i]


if __name__ == "__main__":
    cat = "bottle"
    train_ds = MVTecTrain(cat, "train")
    val_ds = MVTecTrain(cat, "val")
    test_ds = MVTecTest(cat)
    print(f"Category '{cat}':")
    print(f"  train: {len(train_ds)}   val: {len(val_ds)}   test: {len(test_ds)}")
    n_good = sum(1 for l in test_ds.labels if l == 0)
    print(f"  test good: {n_good}   test defect: {len(test_ds) - n_good}")
    x = train_ds[0]
    print(f"  image tensor: {tuple(x.shape)}  range {x.min():.2f}..{x.max():.2f}")
