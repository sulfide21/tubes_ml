"""
synthetic.py  --  fabricate defects on NORMAL images (DRAEM-style).
===================================================================
The problem: to choose each category's scoring recipe WITHOUT touching the test
set, we need validation images that carry defect labels. But val images are all
normal. So we manufacture our own defects and thus our own labels.

Method (mirrors reference/DRAEM/):
  1. Perlin noise -> threshold -> a blobby binary MASK (the defect's shape).
  2. Blend a "foreign" patch into that mask region. DRAEM uses an external
     texture dataset; we stay self-contained and use another val image with a
     random colour shift, so the pasted region looks out of place.

The Perlin functions are adapted from reference/DRAEM/perlin.py (kept here so
the pipeline doesn't depend on the read-only reference folder).
"""

import numpy as np
import torch
from PIL import Image, ImageDraw


def _rand_perlin_2d(shape, res, rng):
    """Perlin noise of the given shape. res must divide shape on both axes."""
    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]].transpose(1, 2, 0) % 1

    angles = 2 * np.pi * rng.random((res[0] + 1, res[1] + 1))
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)

    def tile(s1, s2):
        return np.repeat(np.repeat(gradients[s1[0]:s1[1], s2[0]:s2[1]], d[0], 0), d[1], 1)

    def dot(grad, shift):
        stacked = np.stack((grid[:shape[0], :shape[1], 0] + shift[0],
                            grid[:shape[0], :shape[1], 1] + shift[1]), axis=-1)
        return (stacked * grad[:shape[0], :shape[1]]).sum(axis=-1)

    n00 = dot(tile([0, -1], [0, -1]), [0, 0])
    n10 = dot(tile([1, None], [0, -1]), [-1, 0])
    n01 = dot(tile([0, -1], [1, None]), [0, -1])
    n11 = dot(tile([1, None], [1, None]), [-1, -1])

    fade = lambda t: 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3
    t = fade(grid[:shape[0], :shape[1]])
    lerp = lambda a, b, w: a + w * (b - a)
    return np.sqrt(2) * lerp(lerp(n00, n10, t[..., 0]), lerp(n01, n11, t[..., 0]), t[..., 1])


def _perlin_mask(size, rng):
    """
    A localized 0/1 defect mask of RANDOM extent (mostly tiny, some medium).

    Varying defect SIZE is the whole point of the fix: the first version made
    big blobs, so the average error already caught them and the router never had
    a reason to pick 'max'. Real defects are often tiny -- exactly where worst-
    pixel (max) beats mean. So we confine the blob to a random window whose side
    is skewed small (square of a uniform -> bunched near the low end), giving the
    router plenty of tiny defects to learn 'max' from.
    """
    sx = 2 ** int(rng.integers(1, 4))          # 2,4,8 -> one smooth blob
    sy = 2 ** int(rng.integers(1, 4))
    blob = _rand_perlin_2d((size, size), (sx, sy), rng) > 0.5

    side = int((0.05 + 0.40 * rng.random() ** 2) * size)   # ~5%..45%, biased small
    side = max(side, 4)
    top = int(rng.integers(0, size - side + 1))
    left = int(rng.integers(0, size - side + 1))
    window = np.zeros((size, size), dtype=bool)
    window[top:top + side, left:left + side] = True

    mask = (blob & window).astype(np.float32)
    if mask.sum() == 0:                         # blob missed the window -> fill window
        mask[top:top + side, left:left + side] = 1.0
    return mask


def _scratch_mask(size, rng):
    """A thin line or two -- a scratch. Sharp edges -> a few extreme-error pixels."""
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(1, 3))):                      # 1-2 scratches
        x0, y0 = int(rng.integers(0, size)), int(rng.integers(0, size))
        length = rng.uniform(0.1, 0.4) * size
        angle = rng.uniform(0, 2 * np.pi)
        x1 = int(np.clip(x0 + length * np.cos(angle), 0, size - 1))
        y1 = int(np.clip(y0 + length * np.sin(angle), 0, size - 1))
        draw.line([(x0, y0), (x1, y1)], fill=1, width=int(rng.integers(1, 4)))
    return np.array(img, dtype=np.float32)


def make_defect(image, source, rng):
    """
    Fabricate a defect on `image`. Two kinds, picked at random:

      scratch (70%) : thin high-contrast line, HARD-pasted (no blend) -> sharp
                      error spikes, which is what 'max' scoring detects.
      blob    (30%) : a colour-shifted foreign patch -> a softer area defect,
                      which 'mean' scoring detects.

    Mixing both lets the router learn, per category, which scoring fits.

    image, source : torch tensors (C, H, W) in 0..1  (source = a different val image)
    returns       : (defected_image, mask) both on image's device
    """
    size = image.shape[-1]

    if rng.random() < 0.7:                                        # SCRATCH (sharp)
        mask = torch.from_numpy(_scratch_mask(size, rng)).to(image)
        level = 0.0 if rng.random() < 0.5 else 1.0               # pure black or white
        foreign = torch.full_like(image, level)
        defected = image * (1 - mask) + foreign * mask           # hard paste, sharp edges
    else:                                                         # BLOB (area)
        mask = torch.from_numpy(_perlin_mask(size, rng)).to(image)
        mul = torch.tensor(rng.uniform(0.5, 1.5, size=3), dtype=image.dtype, device=image.device)
        add = torch.tensor(rng.uniform(-0.2, 0.2, size=3), dtype=image.dtype, device=image.device)
        foreign = (source * mul[:, None, None] + add[:, None, None]).clamp(0, 1)
        beta = float(rng.random()) * 0.5
        defected = image * (1 - mask) + (1 - beta) * foreign * mask + beta * image * mask

    return defected, mask
