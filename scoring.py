"""
scoring.py  --  pluggable anomaly-scoring metrics.
==================================================
The anomaly score is computed AFTER training, from the model's reconstruction
vs the input. So we can try different metrics on the SAME trained model without
retraining anything -- this is what lets us reproduce the journal's MSE-vs-SSIM
claim cheaply, then build the adaptive per-category router.

Two independent choices:

  metric  -- HOW we measure per-pixel disagreement
             "mse"  : squared pixel difference   (the journal calls this a *bad*
                      metric: over-reacts to tiny edge shifts, misses same-brightness defects)
             "ssim" : 1 - structural similarity  (compares luminance+contrast+structure
                      of local windows -- the journal's proposal)

  reduce  -- HOW we collapse the per-pixel error map into ONE score per image
             "mean" : average error over the image (dilutes tiny defects)
             "max"  : worst pixel (rescues tiny defects -- our weakness fix)

SSIM math is reused from practice_fashion/cleanup_kfold_ssim.py, adapted to RGB
(per-channel via grouped convolution).
"""

import torch
import torch.nn.functional as F

# SSIM stability constants (standard values for 0..1 images)
_C1, _C2 = 0.01 ** 2, 0.03 ** 2

# cache the Gaussian window per (channels, device) so we build it once
_WINDOW_CACHE = {}


def _gaussian_window(size=11, sigma=1.5):
    coords = torch.arange(size).float() - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    return g.t() @ g                       # (size, size)


def _get_window(channels, device):
    key = (channels, device)
    if key not in _WINDOW_CACHE:
        w = _gaussian_window().to(device)
        # one identical window per channel -> grouped conv applies it per channel
        _WINDOW_CACHE[key] = w.expand(channels, 1, *w.shape).contiguous()
    return _WINDOW_CACHE[key]


def _ssim_map(x, y):
    """Per-pixel SSIM map (higher = more similar). x, y: (B, C, H, W) in 0..1."""
    c = x.shape[1]
    window = _get_window(c, x.device)
    pad = window.shape[-1] // 2

    mu_x = F.conv2d(x, window, padding=pad, groups=c)
    mu_y = F.conv2d(y, window, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, window, padding=pad, groups=c) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=pad, groups=c) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=c) - mu_xy

    return ((2 * mu_xy + _C1) * (2 * sigma_xy + _C2)) / \
           ((mu_x2 + mu_y2 + _C1) * (sigma_x2 + sigma_y2 + _C2))


def anomaly_score(recon, x, metric="mse", reduce="mean"):
    """
    One anomaly score per image. Higher = more anomalous.

    recon, x : (B, C, H, W) tensors in 0..1
    returns  : (B,) tensor of scores
    """
    if metric == "mse":
        err = (recon - x) ** 2                 # (B,C,H,W)
    elif metric == "ssim":
        err = 1.0 - _ssim_map(recon, x)        # (B,C,H,W), defect -> high
    else:
        raise ValueError(f"unknown metric {metric!r} (use 'mse' or 'ssim')")

    err = err.mean(dim=1)                       # (B,H,W) average over colour channels

    if reduce == "mean":
        return err.mean(dim=[1, 2])
    if reduce == "max":
        return err.flatten(1).max(dim=1).values
    raise ValueError(f"unknown reduce {reduce!r} (use 'mean' or 'max')")
