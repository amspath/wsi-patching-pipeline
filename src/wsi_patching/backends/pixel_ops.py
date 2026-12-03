"""Per-pixel passes used by more than one stage, fused into one kernel on the GPU.

Written elementwise, a per-pixel pass allocates and re-reads a whole ``(B, H, W)``
temporary per step -- the grayscale conversion alone moves an order of magnitude more
memory than the patches it reads. The CuPy paths below read the patches once and write
only the result, which is faster on its own and leaves far less GPU work to contend
with when a model shares the device. A pass with a single caller lives with that
caller; these are the ones two stages share.

Kernels are compiled on first use, so a CPU-only install never touches CuPy.
"""

from functools import lru_cache
from typing import Tuple

from wsi_patching.backends.cupy_numpy import is_cupy

# ITU-R BT.709-ish luminance weights (close to skimage defaults).
GRAY_WEIGHTS: Tuple[float, float, float] = (0.2125, 0.7154, 0.0721)


@lru_cache(maxsize=2)
def _gray_kernel(precision: str):
    import cupy as cp

    s = "f" if precision == "float32" else ""
    w0, w1, w2 = GRAY_WEIGHTS
    return cp.ElementwiseKernel(
        "uint8 r, uint8 g, uint8 b",
        f"{precision} out",
        f"out = ({w0}{s} * r + {w1}{s} * g + {w2}{s} * b) / 255.0{s};",
        f"wsi_rgb_to_gray_{precision}",
    )


def rgb_to_gray(imgs, xp, precision: str = "float32"):
    """Convert (B,H,W,C) patches to grayscale (B,H,W) in [0,1], dtype `precision`.

    Supports C=1 (already gray), C=3 (RGB) and C=4 (RGBA, alpha ignored). uint8 input
    is scaled by 1/255; any other dtype is clipped to [0,255] first.
    """
    if imgs.ndim != 4:
        raise ValueError(f"Expected 4D (B,H,W,C); got {imgs.shape}")
    channels = imgs.shape[-1]
    if channels not in (1, 3, 4):
        raise ValueError(f"Expected channels 1,3,4; got {channels}")

    if channels > 1 and imgs.dtype == xp.uint8 and is_cupy(imgs):
        return _gray_kernel(precision)(imgs[..., 0], imgs[..., 1], imgs[..., 2])

    prec = xp.float32 if precision == "float32" else xp.float64
    if imgs.dtype == xp.uint8:
        f = imgs.astype(prec, copy=False) / prec(255.0)
    else:
        f = xp.clip(imgs.astype(prec, copy=False), prec(0.0), prec(255.0)) / prec(255.0)

    if channels == 1:
        return f[..., 0]
    return (f[..., :3] * xp.asarray(GRAY_WEIGHTS, dtype=prec)).sum(axis=-1, dtype=prec)


def patch_minmax(gray):
    """Per-patch min and max of a (B,H,W) array, as two (B,) arrays."""
    flat = gray.reshape(gray.shape[0], -1)
    return flat.min(axis=1), flat.max(axis=1)
