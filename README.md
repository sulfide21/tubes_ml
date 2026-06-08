# MVTec Anomaly Detection — Adaptive Scoring Router

Unsupervised anomaly detection on the **MVTec-AD** dataset with a convolutional
autoencoder (pretrained ResNet18 encoder + custom decoder). One model is trained
per category on **normal images only**; the reconstruction error is the anomaly
score (a defect reconstructs badly → high error).

The research contribution is an **adaptive per-category scoring router**: instead
of scoring every category the same way, it picks the best scoring recipe per
category *without looking at the test set*, by fabricating fake defects on the
validation images. See **`HANDOFF.docx`** for the full progress write-up, and
`LEARNING_SUMMARY.md` / `READING_GUIDE.md` for background.

> Current result (single run): mean ROC-AUC **0.756** (baseline 0.697, trivial
> global max-pool 0.751). The margin over global max is thin — **multi-seed
> confirmation is the next task.**

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

`torch` installs as a **CPU build** by default — fine for a laptop with no GPU.
The code auto-detects CPU vs GPU, so everything runs unchanged (just slower on CPU).

## Get the dataset (required, not in this repo)

The MVTec-AD images (~5 GB) are too large for GitHub. Download from
<https://www.mvtec.com/company/research/datasets/mvtec-ad> and extract so the
15 category folders sit directly under `mvtec_anomaly_detection/`:

```
mvtec_anomaly_detection/
  bottle/   cable/   capsule/   ...   zipper/
```

## Trained models are included

The 15 trained checkpoints are in `checkpoints/` (one `.pth` per category), so you
can evaluate **without retraining** (important if you have no GPU). To retrain
anyway: `python train.py` (all) or `python train.py bottle` (one).

## Run

```bash
python evaluate.py                 # score all categories (mse/mean baseline)
python evaluate.py --reduce max    # global worst-pixel scoring (0.751)
python compare_metrics.py          # compare every scoring recipe (no retrain)
python build_router.py             # pick per-category recipe -> router.json
python evaluate.py --router        # score using the router (0.756)
```

## File map

| File | Role |
|---|---|
| `config.py` | settings (paths, image size + per-category overrides, seed, split) |
| `explore.py` / `split.py` | inspect data / split + leakage check |
| `dataset.py` | image files → tensors |
| `model.py` | ResNet18 encoder + ConvTranspose decoder |
| `train.py` | train one model per category |
| `scoring.py` | pluggable anomaly score (mse/ssim × mean/max) |
| `evaluate.py` | score test set (`--metric/--reduce/--router`) |
| `synthetic.py` | fabricate fake defects (scratch lines + colour blobs) |
| `build_router.py` | choose per-category recipe on fake val defects → `router.json` |
| `compare_metrics.py` | re-score trained models with every recipe |
| `make_handoff_doc.py` | regenerate `HANDOFF.docx` |

## Next step

Multi-seed confirmation of the router (rebuild across several synthetic-defect
seeds, check it beats 0.751 consistently). See `HANDOFF.docx` §9.
