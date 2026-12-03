from functools import lru_cache
from typing import Iterable, Sequence, Tuple

import numpy as np

from wsi_patching.backends.cupy_numpy import fetch_host, get_xp_backend, is_cupy, validate_xp_backend
from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.utils.audit import Knob


class PenArtifactFilter(Stage):
    """
    Pure-xp (NumPy/CuPy) pen artifact filter using bitset LUTs.

    Assumptions:
      - Input `patches` are uint8, or float32 scaled in [0, 255].
      - If ctx['use_gpu'] is True, `patches` is a CuPy array; otherwise NumPy.
      - All intermediate/results stay on the active xp backend; host conversion is done
        only where the pipeline explicitly expects NumPy (via ensure_numpy).

    Method:
      - For each color "mode" (red/green/blue), build 3 LUTs (R/G/B). Each LUT (Lookup Table) cell
        contains a bitmask where each bit represents one (r,g,b) threshold tuple.
      - For a pixel, we OR the three channel lookups; if all bits are set (== full_mask),
        the pixel *passes* that mode. A pixel is kept only if it passes all 3 modes,
        or if it is very dark: (R+G+B) < 3*diff_thresh. `pixel_ops.pen_pixel_count` runs
        that test and counts the pen pixels per patch.
      - A patch is dropped when its fraction of *pen* pixels (i.e., pixels not kept) exceeds
        `max_pen_fraction`.
    """

    # `pen_fraction` does not depend on `max_pen_fraction`, so the audit report can
    # re-decide keep/drop for any threshold without re-running. `diff_thresh` feeds
    # the metric itself, so it gets no slider.
    AUDIT_KNOBS = (Knob("max_pen_fraction", "pen_fraction", "<=", permissive=1.0),)

    # Hard-coded threshold parameter sets (ported from original histolab logic)
    _BLUE_PARAMS: Sequence[Tuple[int, int, int]] = [
        (60, 120, 190),
        (120, 170, 200),
        (175, 210, 230),
        (145, 180, 210),
        (37, 95, 160),
        (30, 65, 130),
        (130, 155, 180),
        (40, 35, 85),
        (30, 20, 65),
        (90, 90, 140),
        (60, 60, 120),
        (110, 110, 175),
    ]
    _GREEN_PARAMS: Sequence[Tuple[int, int, int]] = [
        (150, 160, 140),
        (70, 110, 110),
        (45, 115, 100),
        (30, 75, 60),
        (195, 220, 210),
        (225, 230, 225),
        (170, 210, 200),
        (20, 30, 20),
        (50, 60, 40),
        (30, 50, 35),
        (65, 70, 60),
        (100, 110, 105),
        (165, 180, 180),
        (140, 140, 150),
        (185, 195, 195),
    ]
    _RED_PARAMS: Sequence[Tuple[int, int, int]] = [
        (150, 80, 90),
        (110, 20, 30),
        (185, 65, 105),
        (195, 85, 125),
        (220, 115, 145),
        (125, 40, 70),
        (100, 50, 65),
        (85, 25, 45),
    ]

    def __init__(self, diff_thresh: float = 5.0, max_pen_fraction: float = 0.01):
        # Darkness guard and batch-level drop threshold
        self.diff_thresh = float(diff_thresh)
        self.max_pen_fraction = float(max_pen_fraction)

        # (n_modes, 3, 256) bitset LUTs and the per-mode all-bits-set masks
        self._lut = None
        self._full_masks = None

    def validate(self):
        """Resolve backend (NumPy/CuPy) and build LUTs once on that backend."""
        self.ctx.require_key("use_gpu")
        use_gpu = bool(self.ctx["use_gpu"])
        if use_gpu:
            # Fail fast if GPU path requested but CuPy unavailable
            validate_xp_backend(True)

        self._build_all_luts_xp(get_xp_backend(self.ctx["use_gpu"]))

    def __call__(self, it: Iterable[CollatedPatchBatch]) -> Iterable[CollatedPatchBatch]:
        """
        For each batch:
          - Skip batches with no patches (e.g. an earlier filter dropped them all).
          - Ensure dtype uint8 (accept float32 in [0,255] and cast).
          - Compute per-pixel keep mask from LUTs + darkness guard.
          - Derive per-patch pen_fraction; drop patches exceeding `max_pen_fraction`.
          - Attach stats and yield the filtered batch.
        """
        use_gpu = bool(self.ctx["use_gpu"])
        xp = get_xp_backend(use_gpu)
        dark_sum = 3.0 * self.diff_thresh

        for collated_patch_batch in it:
            in_sz = len(collated_patch_batch.patches)
            if in_sz == 0:
                continue

            # Normalize dtype: prefer uint8 for LUT indexing
            if collated_patch_batch.patches.dtype != xp.uint8:
                collated_patch_batch.patches = collated_patch_batch.patches.astype(xp.uint8, copy=False)

            patches = collated_patch_batch.patches
            pen_count = pen_pixel_count(patches, self._lut, self._full_masks, dark_sum, xp)
            pen_fraction = pen_count.astype(xp.float32) / float(patches.shape[1] * patches.shape[2])
            keep_batch_mask = pen_fraction <= self.max_pen_fraction

            # One device-to-host wait for the whole stage, not one per column.
            pen_fraction, pen_count, keep_batch_mask = fetch_host(pen_fraction, pen_count, keep_batch_mask)
            collated_patch_batch.add_meta_column("pen_fraction", pen_fraction)
            collated_patch_batch.add_meta_column("pen_pixel_count", pen_count)
            collated_patch_batch.filter_on_mask(keep_batch_mask)

            self.log.info(
                "batch_in=%d batch_out=%d (max_pen_fraction=%s)",
                in_sz,
                len(collated_patch_batch.patches),
                self.max_pen_fraction,
            )

            if len(collated_patch_batch.patches) == 0:
                continue

            yield collated_patch_batch

    # -------- helpers (xp-native) --------
    def _build_all_luts_xp(self, xp):
        """Stack every mode's LUT triplet into one (n_modes, 3, 256) table on this backend."""
        modes = [
            self._build_mode_luts_xp(self._RED_PARAMS, "red", xp),
            self._build_mode_luts_xp(self._GREEN_PARAMS, "green", xp),
            self._build_mode_luts_xp(self._BLUE_PARAMS, "blue", xp),
        ]
        self._lut = xp.stack([xp.stack(luts) for luts, _ in modes])
        self._full_masks = xp.asarray([full for _, full in modes], dtype=xp.uint32)

    @staticmethod
    def _build_mode_luts_xp(params: Sequence[Tuple[int, int, int]], mode: str, xp):
        """
        Build per-channel LUTs for a mode as bitsets:
          - Each LUT is length-256 (one entry per 8-bit channel value).
          - Each bit in the uint32 entry corresponds to one (r,g,b) threshold tuple.
          - For a pixel/channel value, set a bit if the tuple's condition is met.
        """
        P = len(params)
        if P > 32:
            raise ValueError(f"Bitset LUT supports up to 32 params per mode (got {P}).")

        full_mask = xp.uint32((1 << P) - 1)  # mask with all P bits set
        lutR = xp.zeros(256, dtype=xp.uint32)
        lutG = xp.zeros(256, dtype=xp.uint32)
        lutB = xp.zeros(256, dtype=xp.uint32)

        for i, (r, g, b) in enumerate(params):
            bit = xp.uint32(1 << i)

            # Set bits for *ranges* that satisfy the tuple condition on each channel.
            # See histolab logic: "red", "green", and "blue" modes differ by which side
            # of the threshold is considered passing for each channel.
            if mode == "red":
                if r > 0:
                    lutR[:r] |= bit  # R < r  => pass this tuple
                if g < 255:
                    lutG[g + 1 :] |= bit  # G > g  => pass
                if b < 255:
                    lutB[b + 1 :] |= bit  # B > b  => pass
            elif mode == "green":
                if r < 255:
                    lutR[r + 1 :] |= bit  # R > r
                if g > 0:
                    lutG[:g] |= bit  # G < g
                if b > 0:
                    lutB[:b] |= bit  # B < b
            elif mode == "blue":
                if r < 255:
                    lutR[r + 1 :] |= bit  # R > r
                if g < 255:
                    lutG[g + 1 :] |= bit  # G > g
                if b > 0:
                    lutB[:b] |= bit  # B < b
            else:
                raise ValueError(mode)

        return (lutR, lutG, lutB), full_mask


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
