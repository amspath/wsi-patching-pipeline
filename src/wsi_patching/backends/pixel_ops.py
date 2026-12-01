"""Per-pixel passes shared by the filters, fused into one kernel on the GPU.

Written elementwise, each of these passes allocates and re-reads a whole
``(B, H, W)`` temporary per step -- the grayscale conversion alone moves an order of
magnitude more memory than the patches it reads. The CuPy paths below read the
patches once and write only the result, which is faster on its own and leaves far
less GPU work to contend with when a model shares the device.

Kernels are compiled on first use, so a CPU-only install never touches CuPy.
"""

from functools import lru_cache
from typing import Tuple

import numpy as np

from wsi_patching.backends.cupy_numpy import is_cupy

# ITU-R BT.709-ish luminance weights (close to skimage defaults).
GRAY_WEIGHTS: Tuple[float, float, float] = (0.2125, 0.7154, 0.0721)

# Per-patch histograms live in shared memory; past that the generic path takes over.
_MAX_SHARED_BINS = 8192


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


@lru_cache(maxsize=2)
def _bin_counts_kernel(precision: str):
    import cupy as cp

    scalar = "float" if precision == "float32" else "double"

    # One block per patch, counts accumulated in shared memory. The elementwise form
    # needs a key array as large as the patches themselves, which dwarfs the counts.
    return cp.RawKernel(
        f"""
        extern "C" __global__ void wsi_bin_counts(
            const {scalar}* gray, const {scalar}* g_min, const {scalar}* span,
            const long long n_pixels, const int n_bins, int* counts
        ) {{
            extern __shared__ int local[];
            for (int i = threadIdx.x; i < n_bins; i += blockDim.x) local[i] = 0;
            __syncthreads();

            const {scalar}* patch = gray + (long long)blockIdx.x * n_pixels;
            const {scalar} lo = g_min[blockIdx.x], width = span[blockIdx.x];
            for (long long i = threadIdx.x; i < n_pixels; i += blockDim.x) {{
                {scalar} t = (patch[i] - lo) / width;
                t = t < 0 ? 0 : (t > 1 ? 1 : t);
                int b = (int)floor((double)(t * n_bins - ({scalar})1e-7));
                b = b < 0 ? 0 : (b > n_bins - 1 ? n_bins - 1 : b);
                atomicAdd(&local[b], 1);
            }}
            __syncthreads();

            for (int i = threadIdx.x; i < n_bins; i += blockDim.x)
                atomicAdd(&counts[blockIdx.x * n_bins + i], local[i]);
        }}
        """,
        "wsi_bin_counts",
    )


@lru_cache(maxsize=1)
def _pen_kernel():
    import cupy as cp

    return cp.ElementwiseKernel(
        "uint8 r, uint8 g, uint8 b, raw uint32 lut, raw uint32 full, int32 n_modes, float32 dark_sum",
        "bool pen",
        """
        bool keep = true;
        for (int m = 0; m < n_modes; ++m) {
            int o = m * 768;
            keep &= (lut[o + r] | lut[o + 256 + g] | lut[o + 512 + b]) == full[m];
        }
        pen = !(keep || (float)(r + g + b) < dark_sum);
        """,
        "wsi_pen_mask",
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


def bin_counts(gray, g_min, span, n_bins: int, xp):
    """Per-patch histogram of `gray` rescaled by `(x - g_min) / span` onto `n_bins`.

    `gray` is (B,H,W) float; `g_min` and `span` are (B,) of its dtype. Values outside
    [0,1] after rescaling fall in the first or last bin. Returns (B, n_bins) counts.
    """
    b = gray.shape[0]
    n_pixels = gray.size // b if b else 0

    if is_cupy(gray) and n_bins <= _MAX_SHARED_BINS:
        import cupy as cp

        # The kernel indexes raw pointers, so it needs contiguity and gray's own dtype.
        gray = cp.ascontiguousarray(gray)
        g_min = cp.ascontiguousarray(g_min, dtype=gray.dtype)
        span = cp.ascontiguousarray(span, dtype=gray.dtype)
        counts = cp.zeros((b, n_bins), dtype=cp.int32)
        if b:
            _bin_counts_kernel(str(gray.dtype))(
                (b,), (256,), (gray, g_min, span, np.int64(n_pixels), np.int32(n_bins), counts), shared_mem=n_bins * 4
            )
        return counts

    normed = xp.clip((gray - g_min[:, None, None]) / span[:, None, None], 0.0, 1.0)
    idx = xp.clip(xp.floor(normed * n_bins - 1e-7).astype(xp.int32), 0, n_bins - 1)
    offsets = (n_bins * xp.arange(b, dtype=xp.int64))[:, None]
    keys = (idx.reshape(b, n_pixels).astype(xp.int64, copy=False) + offsets).ravel()
    return xp.bincount(keys, minlength=b * n_bins).reshape(b, n_bins)


def pen_pixel_count(patches, lut, full_masks, dark_sum: float, xp):
    """Per-patch count of pen pixels in (B,H,W,C) uint8 `patches`.

    A pixel is pen unless it passes every mode -- its three channel bitsets OR to that
    mode's `full_masks` entry -- or is dark enough that `R+G+B < dark_sum`. `lut` is
    (n_modes, 3, 256) uint32 bitset LUTs, `full_masks` is (n_modes,) uint32.
    """
    r, g, b = patches[..., 0], patches[..., 1], patches[..., 2]

    if is_cupy(patches):
        import cupy as cp

        lut = cp.ascontiguousarray(lut)  # the kernel walks it as one flat table
        pen = _pen_kernel()(r, g, b, lut, full_masks, np.int32(lut.shape[0]), np.float32(dark_sum))
    else:
        keep = xp.ones(r.shape, dtype=bool)
        for mode, full in zip(lut, full_masks):
            keep &= (mode[0][r] | mode[1][g] | mode[2][b]) == full
        dark = (r.astype(xp.uint16) + g.astype(xp.uint16) + b.astype(xp.uint16)).astype(xp.float32)
        pen = xp.logical_not(keep | (dark < xp.float32(dark_sum)))

    return pen.reshape(pen.shape[0], -1).sum(axis=1)
