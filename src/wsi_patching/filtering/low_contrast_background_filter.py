from typing import Iterable

import numpy as np

from wsi_patching.backends.cupy_numpy import ensure_array_matches_use_gpu, fetch_host, get_xp_backend
from wsi_patching.backends.pixel_ops import patch_minmax, rgb_to_gray
from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.utils.audit import Knob


class LowContrastBackgroundFilter(Stage):
    """
    Drop patches whose grayscale dynamic range (max - min) is below a threshold.

    Assumptions:
      - `patches` are uint8, or float32 scaled in [0, 255].
      - If ctx['use_gpu'] is True, `patches` is a CuPy array; otherwise NumPy.
      - All computation stays on the active xp backend; we convert to NumPy only
        at pipeline boundaries (`add_col`, `filter`) via `ensure_numpy`.

    Method (per batch):
      1) Convert RGB/RGBA to grayscale in [0,1] (float32/float64).
      2) Compute per-patch dynamic range: max(gray) - min(gray).
      3) Keep patch iff range >= `range_threshold`.
    """

    # `gray_range` does not depend on `range_threshold` -- see `Knob`.
    AUDIT_KNOBS = (Knob("range_threshold", "gray_range", ">=", permissive=0.0),)

    def __init__(
        self,
        *,
        range_threshold: float = 0.2,  # threshold in grayscale [0,1] units
        float_precision: str = "float32",  # working precision for grayscale conversion
    ):
        """
        Parameters
        ----------
        range_threshold : float in [0,1], default 0.2 (20%)
            Minimum required grayscale dynamic range (max - min) to keep a patch.

        float_precision : {"float32","float64"}, default "float32"
            Precision for grayscale math. "float32" is typically sufficient/faster.
        """
        if not (0.0 <= range_threshold <= 1.0):
            raise ValueError("range_threshold must be in [0, 1]")
        if float_precision not in ("float32", "float64"):
            raise ValueError("float_precision must be 'float32' or 'float64'")

        self.range_threshold = float(range_threshold)
        self.float_precision = float_precision

    def validate(self):
        """No-op: backend is resolved per call from ctx['use_gpu']."""
        self.ctx.require_key("use_gpu")

    def __call__(self, it: Iterable[CollatedPatchBatch]) -> Iterable[CollatedPatchBatch]:
        """
        For each batch:
          - Ensure dtype/backend
          - Convert to grayscale in [0,1]
          - Compute per-patch range and filter
          - Attach stats and yield
        """
        use_gpu = bool(self.ctx["use_gpu"])
        xp = get_xp_backend(use_gpu)

        thr = (np.float32 if self.float_precision == "float32" else np.float64)(self.range_threshold)

        for collated_patch_batch in it:
            if len(collated_patch_batch.patches) == 0:
                continue

            patches = ensure_array_matches_use_gpu(collated_patch_batch.patches, use_gpu)

            # 1) RGB/RGBA -> grayscale in [0,1]
            gray = self._rgb_to_gray_xp(patches, xp)

            # 2) Per-patch min/max and dynamic range
            B = gray.shape[0]
            g_min, g_max = patch_minmax(gray)
            g_range = (g_max - g_min).astype(gray.dtype)  # (B,)

            # 3) Keep iff range >= threshold
            keep_batch_mask = g_range >= thr

            # One device-to-host wait for the whole stage, not one per column.
            g_min, g_max, g_range, keep_batch_mask = fetch_host(g_min, g_max, g_range, keep_batch_mask)
            collated_patch_batch.add_meta_column("gray_min", g_min)
            collated_patch_batch.add_meta_column("gray_max", g_max)
            collated_patch_batch.add_meta_column("gray_range", g_range)
            collated_patch_batch.add_meta_column("range_threshold", np.full((B,), thr))
            collated_patch_batch.filter_on_mask(keep_batch_mask)

            self.log.info(
                "wsi=%s batch_out=%d (range_threshold=%s)",
                collated_patch_batch.wsi_id,
                len(collated_patch_batch.patches),
                self.range_threshold,
            )

            if len(collated_patch_batch.patches) == 0:
                continue

            yield collated_patch_batch

    # ---- helpers (xp-native) ----
    def _rgb_to_gray_xp(self, imgs, xp):
        """Convert (B,H,W,C) to grayscale (B,H,W) in [0,1], honoring `float_precision`."""
        return rgb_to_gray(imgs, xp, self.float_precision)
