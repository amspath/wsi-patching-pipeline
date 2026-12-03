from functools import lru_cache
from typing import Iterable

import numpy as np

from wsi_patching.backends.cupy_numpy import ensure_array_matches_use_gpu, fetch_host, get_xp_backend, is_cupy
from wsi_patching.backends.pixel_ops import patch_minmax, rgb_to_gray
from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.utils.audit import Knob


class OtsuFilter(Stage):
    """
    Pure-xp (NumPy/CuPy) batched Otsu thresholding tissue filter.

    Assumptions:
      - `patches` are uint8, or float32 scaled in [0, 255].
      - If ctx['use_gpu'] is True, `patches` is a CuPy array; otherwise NumPy.
      - All computation stays on the active xp backend; we convert to NumPy only
        at pipeline boundaries (`add_col`, `filter`) via `ensure_numpy`.

    Method (per batch):
      1) Convert RGB/RGBA to grayscale in [0,1]
      2) Compute one Otsu threshold per patch (batched histograms).
      3) Build tissue mask by comparing gray to the threshold:
         - if `tissue_is_darker=True`:  tissue := gray < thr   (common for H&E)
         - if `tissue_is_darker=False`: tissue := gray >= thr
      4) Optionally drop patches with insufficient tissue coverage.
    """

    # `tissue_fraction` does not depend on `min_tissue_fraction`, so the audit report
    # can re-decide keep/drop for any threshold without re-running. `num_bins` and
    # `tissue_is_darker` change the metric itself, so they get no slider.
    AUDIT_KNOBS = (Knob("min_tissue_fraction", "tissue_fraction", ">=", permissive=0.0),)

    def __init__(
        self,
        *,
        tissue_is_darker: bool = True,
        num_bins: int = 256,
        float_precision: str = "float32",
        min_tissue_fraction: float = 0.0,
    ):
        """
        Parameters
        ----------
        tissue_is_darker : bool, default True
            Defines the tissue polarity relative to the Otsu threshold.
            - True  -> classify pixels darker than the threshold as tissue (gray < thr).
            - False -> classify pixels brighter/equal as tissue (gray >= thr).

        num_bins : int, default 256
            Number of histogram bins for Otsu. Must be >= 2. For 8-bit images,
            256 is typical. Larger values may add noise; smaller values coarsen thresholds.

        float_precision : {"float32","float64"}, default "float32"
            Working precision for grayscale + histogram math. "float32" is usually
            sufficient for uint8 inputs and is faster. "float64" will match skimage’s
            historical behavior more closely.

        min_tissue_fraction : float in [0,1], default 0.0
            Minimum required fraction of tissue pixels per patch. Patches below this
            fraction are dropped. Set to 0.0 to keep all patches.
        """
        if num_bins < 2:
            raise ValueError("num_bins must be >= 2")
        if float_precision not in ("float32", "float64"):
            raise ValueError("float_precision must be 'float32' or 'float64'")
        if not (0.0 <= min_tissue_fraction <= 1.0):
            raise ValueError("min_tissue_fraction must be in [0, 1]")

        self.tissue_is_darker = bool(tissue_is_darker)
        self.num_bins = int(num_bins)
        self.float_precision = float_precision
        self.min_tissue_fraction = float(min_tissue_fraction)

    def validate(self):
        """No-op: backend is resolved per call from ctx['use_gpu']."""
        self.ctx.require_key("use_gpu")

    def __call__(self, it: Iterable[CollatedPatchBatch]) -> Iterable[CollatedPatchBatch]:
        """
        For each batch, compute Otsu mask, attach coverage stats, optionally filter, then yield.
        """
        use_gpu = bool(self.ctx["use_gpu"])
        xp = get_xp_backend(use_gpu)

        for collated_patch_batch in it:
            in_sz = len(collated_patch_batch.patches)
            if in_sz == 0:
                continue

            patches = ensure_array_matches_use_gpu(collated_patch_batch.patches, use_gpu)

            # 1) RGB/RGBA -> grayscale in [0,1]
            gray = self._rgb_to_gray_xp(patches, xp)

            # 2) Per-patch Otsu thresholds (in [0,1])
            thresholds = self._batched_otsu_thresholds_xp(gray, self.num_bins, xp)

            # 3) Tissue mask based on desired polarity
            if self.tissue_is_darker:
                tissue_mask = gray < thresholds[:, None, None]
            else:
                tissue_mask = gray >= thresholds[:, None, None]

            # 4) Coverage stats per patch
            B, H, W = tissue_mask.shape
            total_pixels = H * W
            tissue_pixel_count = tissue_mask.reshape(B, total_pixels).sum(axis=1)
            tissue_fraction = tissue_pixel_count.astype(xp.float32) / float(total_pixels)

            # A keep-everything mask stays on the host: there is nothing to decide.
            keep_batch_mask = (
                tissue_fraction >= self.min_tissue_fraction
                if self.min_tissue_fraction > 0.0
                else np.ones(B, dtype=bool)
            )

            # One device-to-host wait for the whole stage, not one per column.
            thresholds, tissue_fraction, tissue_pixel_count, keep_batch_mask = fetch_host(
                thresholds, tissue_fraction, tissue_pixel_count, keep_batch_mask
            )
            collated_patch_batch.add_meta_column("otsu_threshold", thresholds)
            collated_patch_batch.add_meta_column("tissue_fraction", tissue_fraction)
            collated_patch_batch.add_meta_column("tissue_pixel_count", tissue_pixel_count)
            collated_patch_batch.filter_on_mask(keep_batch_mask)

            self.log.info(
                "batch_in=%d -> batch_out=%d (tissue_is_darker=%s, num_bins=%d, "
                "float_precision=%s, min_tissue_fraction=%s)",
                in_sz,
                len(collated_patch_batch.patches),
                self.tissue_is_darker,
                self.num_bins,
                self.float_precision,
                self.min_tissue_fraction,
            )

            if len(collated_patch_batch.patches) == 0:
                continue

            yield collated_patch_batch

    # ---- helpers (xp-native) ----
    def _rgb_to_gray_xp(self, imgs, xp):
        """Convert (B,H,W,C) to grayscale (B,H,W) in [0,1], honoring `float_precision`."""
        return rgb_to_gray(imgs, xp, self.float_precision)

    def _batched_otsu_thresholds_xp(self, gray, num_bins: int, xp):
        """
        Batched Otsu thresholds on grayscale images in [0,1].

        Parameters
        ----------
        gray : (B,H,W) float32/float64
        num_bins : int

        Returns
        -------
        thresholds : (B,) same dtype as `gray`, each in [0,1] (gray domain)
        """
        # Per-image normalization to [0,1] (robust to constants)
        g_min, g_max = patch_minmax(gray)
        is_constant = g_max <= g_min
        span = xp.maximum(g_max - g_min, gray.dtype.type(1e-12))

        hist = bin_counts(gray, g_min, span, num_bins, xp).astype(gray.dtype, copy=False)

        # Bin centers in normalized space
        centers = (xp.arange(num_bins, dtype=gray.dtype) + 0.5) / float(num_bins)

        # Cumulative class weights/sums
        w1 = xp.cumsum(hist, axis=1)  # (B, num_bins)
        total_w = w1[:, -1:]  # (B, 1)
        sum1 = xp.cumsum(hist * centers[None, :], axis=1)
        total_sum = sum1[:, -1:]

        w2 = total_w - w1
        sum2 = total_sum - sum1

        # Safe means (0 where class empty)
        zero = gray.dtype.type(0)
        m1 = xp.where(w1 > 0, sum1 / xp.maximum(w1, 1), zero)
        m2 = xp.where(w2 > 0, sum2 / xp.maximum(w2, 1), zero)

        # Between-class variance for thresholds between bins
        var_between = w1[:, :-1] * w2[:, 1:] * (m1[:, :-1] - m2[:, 1:]) ** 2

        # Best threshold in normalized space, then map back to original gray domain
        best_idx = xp.argmax(var_between, axis=1)
        thr_norm = ((best_idx.astype(gray.dtype) + 0.5) / float(num_bins)).astype(gray.dtype)
        thresholds = g_min + thr_norm * span

        # For constant images, use the (degenerate) gray value
        return xp.where(is_constant, g_min, thresholds)


# Per-patch histograms live in shared memory; past that the generic path takes over.
_MAX_SHARED_BINS = 8192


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
