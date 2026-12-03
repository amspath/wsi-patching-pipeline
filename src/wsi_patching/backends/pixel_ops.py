"""Per-pixel passes shared by the stages, fused into one kernel on the GPU.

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

# sRGB <-> CIE XYZ under a D65 white point, matching skimage's matrices.
RGB_TO_XYZ = ((0.412453, 0.357580, 0.180423), (0.212671, 0.715160, 0.072169), (0.019334, 0.119193, 0.950227))
XYZ_TO_RGB = (
    (3.2404813432005266, -1.5371515162713185, -0.4985363261688878),
    (-0.9692549499965682, 1.8759900014898907, 0.0415559265582928),
    (0.0556466391351772, -0.2040413383665112, 1.0573110696453443),
)
D65_WHITE = (0.95047, 1.0, 1.08883)


def _c_floats(values) -> str:
    return ", ".join(f"{v}f" for v in values)


@lru_cache(maxsize=2)
def _srgb_to_linear_lut(gpu: bool):
    """sRGB -> linear for every uint8 level. The forward transfer function is a `pow`
    over three channels of every pixel; off a 256-entry table it is a lookup."""
    v = np.arange(256, dtype=np.float64) / 255.0
    lut = np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92).astype(np.float32)
    if not gpu:
        return lut
    import cupy as cp

    return cp.asarray(lut)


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


def patch_mean_std(x, xp):
    """Per-patch mean and sample standard deviation of (B,H,W,C), as two (B,C) arrays.

    Accumulated in double, because a stage that divides by a patch's standard
    deviation needs a flat patch to come out at exactly zero rather than at float32
    noise. On the host the reduction also runs along the contiguous axes: reducing
    over the interleaved channel axis is several times slower there.
    """
    if is_cupy(x):
        mean = x.mean(axis=(1, 2), dtype=xp.float64)
        return mean.astype(x.dtype), x.std(axis=(1, 2), ddof=1, dtype=xp.float64).astype(x.dtype)

    n = x.shape[1] * x.shape[2]
    total = x.sum(axis=1, dtype=xp.float64).sum(axis=1)
    mean = total / n
    var = xp.clip((xp.einsum("bhwc,bhwc->bc", x, x, dtype=xp.float64) - total * mean) / (n - 1), 0.0, None)
    return mean.astype(x.dtype), xp.sqrt(var).astype(x.dtype)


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


@lru_cache(maxsize=1)
def _rgb_to_lab_kernel():
    import cupy as cp

    flat = _c_floats(v for row in RGB_TO_XYZ for v in row)
    return cp.ElementwiseKernel(
        "raw uint8 rgb, raw float32 lut",
        "raw float32 lab",
        f"""
        const float m[9] = {{{flat}}};
        const float white[3] = {{{_c_floats(D65_WHITE)}}};

        float lin[3];
        for (int c = 0; c < 3; ++c) lin[c] = lut[rgb[i * 3 + c]];
        float f[3];
        for (int c = 0; c < 3; ++c) {{
            float v = (m[c * 3] * lin[0] + m[c * 3 + 1] * lin[1] + m[c * 3 + 2] * lin[2]) / white[c];
            f[c] = v > 0.008856f ? powf(v, 1.0f / 3.0f) : 7.787f * v + 4.0f / 29.0f;
        }}
        lab[i * 3] = 116.0f * f[1] - 16.0f;
        lab[i * 3 + 1] = 500.0f * (f[0] - f[1]);
        lab[i * 3 + 2] = 200.0f * (f[1] - f[2]);
        """,
        "wsi_rgb_to_lab",
    )


@lru_cache(maxsize=1)
def _lab_affine_to_rgb_kernel():
    import cupy as cp

    flat = _c_floats(v for row in XYZ_TO_RGB for v in row)
    return cp.ElementwiseKernel(
        "raw float32 lab, raw float32 center, raw float32 scale, raw float32 shift, int64 n_pixels",
        "raw uint8 rgb",
        f"""
        const float m[9] = {{{flat}}};
        const float white[3] = {{{_c_floats(D65_WHITE)}}};
        const long long p = (i / n_pixels) * 3;

        const float lum = (lab[i * 3] - center[p]) * scale[p] + shift[p];
        const float fy = (lum + 16.0f) / 116.0f;
        float f[3] = {{
            ((lab[i * 3 + 1] - center[p + 1]) * scale[p + 1] + shift[p + 1]) / 500.0f + fy,
            fy,
            fy - ((lab[i * 3 + 2] - center[p + 2]) * scale[p + 2] + shift[p + 2]) / 200.0f,
        }};
        f[2] = f[2] < 0.0f ? 0.0f : f[2];

        float xyz[3];
        for (int c = 0; c < 3; ++c) {{
            float v = f[c] > 0.2068966f ? f[c] * f[c] * f[c] : (f[c] - 4.0f / 29.0f) / 7.787f;
            xyz[c] = v * white[c];
        }}
        for (int c = 0; c < 3; ++c) {{
            float v = m[c * 3] * xyz[0] + m[c * 3 + 1] * xyz[1] + m[c * 3 + 2] * xyz[2];
            v = v > 0.0031308f ? 1.055f * powf(v, 1.0f / 2.4f) - 0.055f : 12.92f * v;
            v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            rgb[i * 3 + c] = (unsigned char)rintf(v * 255.0f);
        }}
        """,
        "wsi_lab_affine_to_rgb",
    )


@lru_cache(maxsize=1)
def _macenko_kernel():
    import cupy as cp

    return cp.ElementwiseKernel(
        "raw uint8 rgb, raw float32 pinv_h, raw float32 h_mat, raw float32 denom, float32 i0",
        "raw uint8 out",
        """
        float od[3];
        for (int c = 0; c < 3; ++c) {
            float v = (float)rgb[i * 3 + c];
            od[c] = -logf(fminf(fmaxf(v, 1.0f), i0) / i0);
        }
        float conc[2];
        for (int k = 0; k < 2; ++k) {
            float v = (pinv_h[k * 3] * od[0] + pinv_h[k * 3 + 1] * od[1] + pinv_h[k * 3 + 2] * od[2]) / denom[k];
            conc[k] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        for (int c = 0; c < 3; ++c) {
            float v = expf(-(h_mat[c * 2] * conc[0] + h_mat[c * 2 + 1] * conc[1])) * i0;
            out[i * 3 + c] = (unsigned char)(v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v));
        }
        """,
        "wsi_macenko_apply",
    )


def rgb_to_lab(patches, xp):
    """Convert (B,H,W,3) uint8 patches to CIE Lab float32, same layout.

    L is in [0,100] and a/b in about [-128,127].
    """
    if is_cupy(patches):
        import cupy as cp

        lab = cp.empty(patches.shape, dtype=cp.float32)
        _rgb_to_lab_kernel()(cp.ascontiguousarray(patches), _srgb_to_linear_lut(True), lab, size=lab.size // 3)
        return lab

    lin = _srgb_to_linear_lut(False)[patches]
    xyz = (lin @ xp.asarray(RGB_TO_XYZ, dtype=xp.float32).T) / xp.asarray(D65_WHITE, dtype=xp.float32)
    f = xp.where(xyz > 0.008856, xp.clip(xyz, 0.008856, None) ** (1.0 / 3.0), 7.787 * xyz + 4.0 / 29.0)
    return xp.stack(
        [116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1
    ).astype(xp.float32)


def lab_affine_to_rgb(lab, center, scale, shift, xp):
    """Recentre and rescale each patch's Lab channels, then convert back to (B,H,W,3) uint8.

    `center`, `scale` and `shift` are (B,3): channel `c` of patch `b` becomes
    `(lab[b,...,c] - center[b,c]) * scale[b,c] + shift[b,c]`. Subtracting the centre
    before scaling is what keeps the result exact for a near-uniform patch, whose
    scale runs away. Out-of-gamut results are clipped.
    """
    if is_cupy(lab):
        import cupy as cp

        rgb = cp.empty(lab.shape, dtype=cp.uint8)
        _lab_affine_to_rgb_kernel()(
            cp.ascontiguousarray(lab),
            cp.ascontiguousarray(center, dtype=cp.float32),
            cp.ascontiguousarray(scale, dtype=cp.float32),
            cp.ascontiguousarray(shift, dtype=cp.float32),
            np.int64(lab.size // (3 * lab.shape[0])),
            rgb,
            size=lab.size // 3,
        )
        return rgb

    lab = (lab - center[:, None, None, :]) * scale[:, None, None, :] + shift[:, None, None, :]
    fy = (lab[..., 0] + 16.0) / 116.0
    f = xp.stack([lab[..., 1] / 500.0 + fy, fy, xp.clip(fy - lab[..., 2] / 200.0, 0.0, None)], axis=-1)
    xyz = xp.where(f > 0.2068966, f * f * f, (f - 4.0 / 29.0) / 7.787) * xp.asarray(D65_WHITE, dtype=xp.float32)
    lin = xyz @ xp.asarray(XYZ_TO_RGB, dtype=xp.float32).T
    srgb = xp.where(lin > 0.0031308, 1.055 * xp.clip(lin, 0.0031308, None) ** (1 / 2.4) - 0.055, 12.92 * lin)
    return xp.round(xp.clip(srgb, 0.0, 1.0) * 255.0).astype(xp.uint8)


def macenko_apply(patches, h_mat, pinv_h, max_sat, i0: float, xp):
    """Project (B,H,W,3) uint8 patches onto the fitted stain matrix and back to uint8.

    `h_mat` is the (3,2) stain matrix, `pinv_h` its (2,3) pseudo-inverse and `max_sat`
    the (2,) per-stain saturation the concentrations are normalized by.
    """
    denom = xp.clip(max_sat.reshape(-1), 1e-6, None).astype(xp.float32)

    if is_cupy(patches):
        import cupy as cp

        out = cp.empty(patches.shape, dtype=cp.uint8)
        _macenko_kernel()(
            cp.ascontiguousarray(patches),
            cp.ascontiguousarray(pinv_h, dtype=cp.float32),
            cp.ascontiguousarray(h_mat, dtype=cp.float32),
            cp.ascontiguousarray(denom),
            np.float32(i0),
            out,
            size=out.size // 3,
        )
        return out

    od = -xp.log(xp.clip(patches.astype(xp.float32), 1.0, float(i0)) / float(i0))
    conc = xp.clip((od @ pinv_h.T) / denom, 0.0, 1.0)
    return xp.clip(xp.exp(-(conc @ h_mat.T)) * float(i0), 0.0, 255.0).astype(xp.uint8)
