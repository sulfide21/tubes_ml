# Notes: Autoencoder for Anomaly Detection
> Group 8 — MVTec-AD Dataset

---

## 1. What is an Autoencoder?

A model that learns to **compress → reconstruct** images.

```
Input Image → [ENCODER] → Latent Space → [DECODER] → Output Image
```

- Trained only on **normal images**
- At inference: a defective image → poor reconstruction → **anomaly detected**
- Anomaly score = difference (error) between input and output (typically MSE)

---

## 2. Architecture: Convolutional Autoencoder (CAE)

An autoencoder that uses **Conv layers** (well-suited for image data).

| Part | Function |
|---|---|
| Encoder | Compresses image → important features (latent vector) |
| Latent Space | The "core" representation of the image (e.g., 512 dimensions) |
| Decoder | Reconstructs back → image at original size |

---

## 3. Model: ResNet18 + Custom Decoder

### Encoder → ResNet18
- CNN pretrained on ImageNet (already good at extracting features)
- More efficient than training from scratch
- Output: 512-dimensional latent vector

### Decoder → Custom (built from scratch)
- Uses `ConvTranspose2d` = the inverse of Conv, to upsample the image
- Step by step: 7×7 → 14 → 28 → 56 → 112 → 224 (back to original size)
- Last layer uses `Sigmoid` so pixel values are in the range 0–1

```python
# Overview of decoder structure
nn.ConvTranspose2d(512, 256, ...)  # upsample
nn.ConvTranspose2d(256, 128, ...)
nn.ConvTranspose2d(128, 64, ...)
nn.ConvTranspose2d(64, 32, ...)
nn.ConvTranspose2d(32, 3, ...)    # RGB output
nn.Sigmoid()
```

---

## 4. Dataset: MVTec-AD

- Source: Hugging Face → `mvtec/mvtec_ad`
- 15 categories: bottle, cable, carpet, leather, etc.
- Size: ~5 GB
- License: research only (not for commercial use)

```python
from datasets import load_dataset
ds = load_dataset("mvtec/mvtec_ad", "bottle")
```

---

## 5. Brief Pipeline

```
[Training] → feed normal images → compute MSE loss → minimize

[Testing]  → feed a new image
           → good reconstruction? → NORMAL ✅
           → poor reconstruction? → DEFECTIVE / ANOMALY 🚨
```

---

## 6. Key Terms

| Term | Meaning |
|---|---|
| Encoder | The part that compresses the image |
| Decoder | The part that reconstructs the image |
| Latent Space | Feature representation in the middle of the model |
| MSE | Mean Squared Error — measures how different input and output are |
| ConvTranspose2d | Layer used to upsample (enlarge) the image |
| Pretrained | A model already trained beforehand (not from scratch) |
| Anomaly Score | The error value — higher means more likely an anomaly |
