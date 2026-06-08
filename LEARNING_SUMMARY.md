# Autoencoder Anomaly Detection — Learning Summary

A consolidated reference of everything built and learned. Two projects:
1. **Bottle defect detection** (MVTec-AD) — the real assignment
2. **Fashion sneaker detector** (FashionMNIST) — a from-scratch practice run + data-quality experiments

---

## 1. The One Big Idea

> **Train a model to be an expert at reconstructing "normal". Anything it reconstructs badly is an anomaly.**

```
Input → [ENCODER] → small latent → [DECODER] → Reconstruction
                                                     |
                          anomaly score = how different is the reconstruction from the input?
                          (mean squared error, MSE)
```

- Train **only on normal images** — the model never sees defects.
- A normal image → reconstructs well → **low error** → "normal".
- A defective/odd image → reconstructs badly → **high error** → "anomaly".

🎨 **Analogy:** an art student who only ever practiced copying real paintings. Hand them a fake and their copy comes out clumsy — that clumsiness (high error) is how you catch the fake.

This same idea appeared **three times**:

| Where | "Expert in…" | High error means |
|---|---|---|
| Bottle defects | normal bottles | defective bottle |
| Sneaker detector | sneakers | not a sneaker |
| Data cleanup | sneakers (mostly) | likely contamination |

---

## 2. The ML Pipeline (the reusable skeleton)

Almost every ML project follows these stages. Master this and you can tackle most modeling tasks.

```
0. Get data           → download / collect
1. Explore & clean    → look at it, fix messes      ← usually 70% of real work
2. Split data         → train / validation / test
3. Dataset (feed)     → turn data into model-ready batches
4. Model (build)      → define the network
5. Train (learn)      → + check on validation each epoch
6. Evaluate (test)    → final unbiased score
7. (Deploy)           → use on new data
```

**Key concepts learned at each stage:**

- **Split (Stage 2):** three groups, no overlap (avoid *data leakage* — the cardinal sin). Train = study, Validation = practice quiz, Test = real exam. Fix the split with a random **seed** for reproducibility.
- **Validation (Stage 5):** train loss always drops (the model optimizes it), so it can't reveal overfitting. Validation loss is on unseen data → if it rises while train falls, you're **memorizing**. Save the model only when validation improves ("best so far").
- **Evaluate (Stage 6):** the test set is touched **once**, for an honest number. Tuning on it is cheating.

---

## 3. Project A — Bottle Defect Detection (MVTec-AD)

**Model:** Pretrained **ResNet18** encoder (→ 512×7×7 latent) + custom `ConvTranspose2d` decoder (7→14→28→56→112→224), `Sigmoid` output.

**Data:** `bottle` category — 209 normal train images; test = 20 good + 63 defective (3 defect types) + pixel-level `ground_truth` masks (unused, for future pixel-level scoring).

**Result:** **ROC-AUC = 0.946** on first try. Defects scored ~2.3× higher than good. Error heatmaps lit up exactly on the defects.

**Files:** [dataset.py](dataset.py), [model.py](model.py), [train.py](train.py), [evaluate.py](evaluate.py)

**Known weakness:** error is averaged over the whole image, so a *tiny* defect barely moves the average → some misses. (Vanilla-autoencoder limitation.)

---

## 4. Project B — Fashion Sneaker Detector (FashionMNIST)

Built the **entire pipeline from scratch** on new data: train only on sneakers (label 7), detect every other clothing type as an anomaly.

**Model:** small from-scratch autoencoder for 28×28 grayscale.
- Encoder: `Conv(1→16→32, stride 2)` → flatten → **Linear to 32 numbers (the bottleneck)**
- Decoder: Linear → `ConvTranspose(32→16→1, stride 2)` → `Sigmoid`
- 784 pixels squeezed through **32 numbers** → forces it to learn the *essence* of a sneaker.

**Result:** **ROC-AUC = 0.982.** Sneakers mean score 0.007 vs others 0.105 (~15× higher). Reconstructions of non-sneakers came out as blurry sneaker-shaped ghosts — the model can only "speak sneaker".

**Files:** [explore.py](practice_fashion/explore.py), [split.py](practice_fashion/split.py), [dataset.py](practice_fashion/dataset.py), [model.py](practice_fashion/model.py), [train.py](practice_fashion/train.py), [evaluate.py](practice_fashion/evaluate.py)

---

## 5. Data-Quality Experiments (the deep dive)

### 5a. The contamination problem
The whole method assumes **training data is 100% normal**. We tested breaking that: secretly mixed **1000 sandals** into **5000 sneakers** (16.7% dirty).

🎯 **The "make-the-mess-yourself" validation trick:** because *we* injected the sandals, we have an **answer key** — we know exactly which images are bad. So we can *grade* any cleanup method. (With real dirty data you can't — nobody labeled the bad items.)

**Effect:** AUC dropped (0.981 → 0.973). Modest, because sandals are only ~1/9 of the test anomalies (a *dilution effect* — the measurement hid most of the damage).

### 5b. Cleaning it up — the method
"**Score the training images, remove the highest-error ones**" (likely contaminants), because the model is mostly a sneaker-expert so sandals reconstruct worse.

We then explored ways to improve the cleanup's **recall** (of 1000 sandals, how many we catch when removing the worst 1000):

| Method | Idea | Recall |
|---|---|---|
| Single-shot | score once, remove worst | 56.8% |
| Iterative | remove a few → retrain (purer expert) → repeat | 60.2% |
| k-fold scoring | score each image with a model that never trained on it | 56.8% |
| SSIM metric | score by *structure* not pixels | 53.3% 🔴 |
| Tighter bottleneck (8) | sharper specialist | 56.5% |
| **k-fold + SSIM + bn8 (full stack)** | all three combined | **63.0%** 🟢 |

### 5c. The big lessons from this
1. **Match the cure to the disease.** k-fold fixes *leakage*; ensemble fixes *noise*; SSIM fixes *pixel-vs-structure*; tighter bottleneck fixes *too-powerful model*. Using the wrong one wastes effort.
2. **A "better on paper" tool can be worse.** SSIM *alone* hurt — because sandals and sneakers overlap precisely in *structure*, so a structure-ruler threw away the brightness cues MSE was using.
3. **Test, don't assume — synergy is real.** k-fold alone = nothing, SSIM alone = worse, bn8 alone = nothing… yet **all three stacked = the best result.** None worked alone; together they compounded.
4. **Irreducible error (Bayes error).** Every method plateaued ~53–63%. ~37% of sandals genuinely *look like* sneakers — no scoring trick separates truly overlapping classes. Knowing **when to stop tuning** is a real skill.

### 5d. Confirming it's real (multi-seed)
A single run has randomness; a 3-point gap might be luck. So we re-ran the top methods across **5 seeds**:

| method | mean recall | std |
|---|---|---|
| baseline | 53.7% | ±0.6 |
| ssim_bn8 | 59.5% | ±1.6 |
| **full_stack** | **63.0%** | ±1.0 |

**full_stack beat baseline in 5/5 seeds, mean gap +9.3 points** — gap ≫ noise, so the improvement is **real and reproducible**. Bonus: k-fold also *reduced variance* (more stable).

> ⚠️ Plot twist: our original single-run *baseline* (56.8%) was a lucky-high run vs. the true 53.7% — it had been *hiding* part of the gain. This is exactly why you multi-seed: one run can mislead in either direction.

**Experiment files:** [experiment_contamination.py](practice_fashion/experiment_contamination.py), [cleanup_iterative.py](practice_fashion/cleanup_iterative.py), [cleanup_kfold.py](practice_fashion/cleanup_kfold.py), [compare_cures.py](practice_fashion/compare_cures.py), [cleanup_kfold_ssim.py](practice_fashion/cleanup_kfold_ssim.py), [multi_seed_confirm.py](practice_fashion/multi_seed_confirm.py)

---

## 6. Concepts Cheat-Sheet

| Term | Plain meaning |
|---|---|
| **Autoencoder** | network that compresses then rebuilds its input |
| **Latent / bottleneck** | the small middle representation; forces learning the essence |
| **Encoder / Decoder** | compress half / rebuild half |
| **MSE** | average squared pixel difference; our error & anomaly score |
| **ROC-AUC** | separation quality, 1.0 = perfect, 0.5 = random |
| **Threshold** | score cutoff for normal vs anomaly (Youden's J = balanced pick) |
| **Precision / Recall** | of what we flagged, how many were right / of all bad items, how many we caught |
| **Data leakage** | same data in train and test (or scoring what you trained on) → fake-high scores |
| **Overfitting** | memorizing train data; val loss rises while train falls |
| **Seed** | fixes randomness → reproducible results |
| **Ablation study** | turn one thing on/off at a time to see what actually helps |
| **Irreducible error** | the mistake floor no model can beat (classes genuinely overlap) |
| **SSIM** | similarity metric based on structure (shape) not raw pixels |
| **k-fold scoring** | score each item with a model that never trained on it (removes leakage) |

---

## 7. How to Run

**Environment:** Python 3.11 venv with `torch` (CUDA 12.4), `torchvision`, `numpy`, `pillow`, `matplotlib`, `scikit-learn`, `tqdm`. GPU: RTX 4060.

```powershell
# Bottle project (from repo root)
./venv/Scripts/python.exe train.py        # then
./venv/Scripts/python.exe evaluate.py

# Fashion practice (from practice_fashion/, using ../venv)
../venv/Scripts/python.exe explore.py     # stage 0+1
../venv/Scripts/python.exe split.py       # stage 2
../venv/Scripts/python.exe train.py       # stage 5
../venv/Scripts/python.exe evaluate.py    # stage 6
# experiments: experiment_contamination.py, compare_cures.py, multi_seed_confirm.py, ...
```

---

## 8. If You Want to Go Further

- **Bottle pixel-level scoring:** compare error heatmaps to the `ground_truth` masks → pixel-level AUROC (what MVTec papers report).
- **Better anomaly score:** max-pool the error map instead of mean (catches tiny defects).
- **Scale up:** loop the bottle pipeline over all 15 MVTec categories → a summary AUC table.
- **Beat the overlap ceiling:** would need *different information* (color, higher resolution, or actual labels = a supervised classifier) — not just a better scoring trick.
