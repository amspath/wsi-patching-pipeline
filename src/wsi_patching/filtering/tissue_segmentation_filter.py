import threading
import warnings
from dataclasses import replace
from functools import lru_cache
from importlib.resources import as_file, files
from importlib.util import find_spec
from typing import Iterable, Optional, Tuple

import numpy as np
from PIL import Image

if find_spec("torch") is None or find_spec("segmentation_models_pytorch") is None:
    raise ImportError(
        "TissueSegmentationFilter requires torch and segmentation-models-pytorch. "
        "Install them with: pip install wsi-patching[gpu]"
    )

import torch

from wsi_patching.backends.fastslide import read_thumbnail
from wsi_patching.backends.torch_device import get_torch_device
from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import CollatedPatchBatch, TilePlan
from wsi_patching.utils.audit import Knob, get_current_audit

DEFAULT_MODEL = "assets/models/tissue_seg_v5.pt"


_load_lock = threading.Lock()


def load_model(model_file_path: str, device: str):
    """Build the U-Net++ described by the checkpoint's config. Returns (model, config); shared across slides."""
    with _load_lock:
        return _load_model(model_file_path, device)


@lru_cache(maxsize=4)
def _load_model(model_file_path: str, device: str):
    import segmentation_models_pytorch as smp

    with as_file(files("wsi_patching").joinpath(model_file_path)) as path:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = smp.UnetPlusPlus(
        encoder_name=cfg["encoder_name"], encoder_weights=None, in_channels=cfg["in_channels"], classes=cfg["classes"]
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(device).eval(), cfg


class TissueSegmentationFilter(Stage):
    """
    Drop patches that a slide-level tissue segmentation marks as background.

    Once per slide, a thumbnail of the whole slide is squeezed to the model's input
    (256 x 256, as in training) and segmented by a U-Net++ / MobileNetV2 trained on
    kidney WSI thumbnails from eight centres (https://github.com/FerdinandToorn/Tissue-Segmentation).
    Each patch then gets the exact fraction of its area covered by the mask, so the
    stage never touches patch pixels.
    """

    # `segmenter_tissue_fraction` does not depend on `min_tissue_fraction` -- see `Knob`.
    AUDIT_KNOBS = (Knob("min_tissue_fraction", "segmenter_tissue_fraction", ">=", permissive=0.0),)

    def __init__(
        self,
        *,
        min_tissue_fraction: float = 0.5,
        thumbnail_min_side: int = 1024,
        model_file_path: str = DEFAULT_MODEL,
        fallback: bool = False,
        min_coverage: float = 0.5,
    ):
        """
        Parameters
        ----------
        min_tissue_fraction : float in [0,1], default 0.5
            Minimum fraction of a patch the mask must cover to keep it.

        thumbnail_min_side : int, default 1024
            The thumbnail is read from the coarsest pyramid level whose longest side
            is at least this many pixels, then resized to the model input.

        model_file_path : str
            Checkpoint path inside the `wsi_patching` package.

        fallback : bool, default False
            When the mask covers less than `min_coverage` of the stained area, warn and
            also keep the stained area and everything darker than the glass. Catches
            pale IHC tissue and slides with no glass in view, which the segmenter misses.

        min_coverage : float, default 0.5
            See `fallback`.
        """
        if not (0.0 <= min_tissue_fraction <= 1.0):
            raise ValueError("min_tissue_fraction must be in [0, 1]")
        self.min_tissue_fraction = float(min_tissue_fraction)
        self.thumbnail_min_side = int(thumbnail_min_side)
        self.model_file_path = model_file_path
        self.fallback = fallback
        self.min_coverage = min_coverage
        self._slide_path: Optional[str] = None
        self._mask_sat: Optional[np.ndarray] = None

    def for_slide(self, slide_path: str) -> "TissueSegmentationFilter":
        stage = TissueSegmentationFilter(
            min_tissue_fraction=self.min_tissue_fraction,
            thumbnail_min_side=self.thumbnail_min_side,
            model_file_path=self.model_file_path,
            fallback=self.fallback,
            min_coverage=self.min_coverage,
        )
        stage._slide_path = slide_path
        return stage

    def validate(self):
        self.ctx.require_key("use_gpu")
        self.ctx.require_key("tile_size")
        get_torch_device(self.ctx["use_gpu"])

    def __call__(self, it: Iterable[CollatedPatchBatch]) -> Iterable[CollatedPatchBatch]:
        for batch in it:
            if len(batch) == 0:
                continue
            if self._mask_sat is None:
                assert self._slide_path is not None, "TissueSegmentationFilter runs per slide; use it in a Pipeline"
                thumbnail = read_thumbnail(self._slide_path, self.thumbnail_min_side)
                self._mask_sat = summed_area_table(_record_mask(self.segment(thumbnail)))

            fraction = box_fractions(self._mask_sat, batch.coords, int(self.ctx["tile_size"]), batch.wsi_dims)
            batch.add_meta_column("segmenter_tissue_fraction", np.round(fraction, 3))
            batch.filter_on_mask(fraction >= self.min_tissue_fraction)

            self.log.info(f"Yielding: wsi={batch.wsi_id} kept={len(batch)}")
            if len(batch):
                yield batch

    def segment(self, thumbnail: np.ndarray) -> np.ndarray:
        """(H,W,3) uint8 thumbnail -> (S,S) bool tissue mask covering the whole slide."""
        device = str(get_torch_device(self.ctx["use_gpu"]))
        return tissue_mask(thumbnail, self.model_file_path, device, self.fallback, self.min_coverage)


class PlanTissueFilter(Stage):
    """
    `TissueSegmentationFilter` on the tile plan: same mask and threshold, but it drops
    tiles before they are read, so background is never decoded.

    Place it between `TilePlanner` and `ReadWindowChunker`. Adds the same
    `segmenter_tissue_fraction` column and audit knob as `TissueSegmentationFilter`.
    """

    AUDIT_KNOBS = TissueSegmentationFilter.AUDIT_KNOBS

    def __init__(
        self,
        *,
        min_tissue_fraction: float = 0.5,
        thumbnail_min_side: int = 1024,
        model_file_path: str = DEFAULT_MODEL,
        min_coverage: float = 0.5,
        fallback: bool = False,
    ):
        """Parameters are those of `TissueSegmentationFilter`."""
        if not (0.0 <= min_tissue_fraction <= 1.0):
            raise ValueError("min_tissue_fraction must be in [0, 1]")
        self.min_tissue_fraction = min_tissue_fraction
        self.thumbnail_min_side = thumbnail_min_side
        self.model_file_path = model_file_path
        self.min_coverage = min_coverage
        self.fallback = fallback
        self._mask_sat: Optional[np.ndarray] = None

    def for_slide(self, slide_path: str) -> "PlanTissueFilter":
        return PlanTissueFilter(
            min_tissue_fraction=self.min_tissue_fraction,
            thumbnail_min_side=self.thumbnail_min_side,
            model_file_path=self.model_file_path,
            min_coverage=self.min_coverage,
            fallback=self.fallback,
        )

    def validate(self):
        self.ctx.require_key("use_gpu")
        self.ctx.require_key("tile_size")
        get_torch_device(self.ctx["use_gpu"])

    def __call__(self, it: Iterable[TilePlan]) -> Iterable[TilePlan]:
        tile = int(self.ctx["tile_size"])
        for plan in it:
            if self._mask_sat is None:
                thumbnail = read_thumbnail(plan.wsi_path, self.thumbnail_min_side)
                device = str(get_torch_device(self.ctx["use_gpu"]))
                mask = tissue_mask(thumbnail, self.model_file_path, device, self.fallback, self.min_coverage)
                self._mask_sat = summed_area_table(_record_mask(mask))
            tiles = np.asarray(plan.tiles).reshape(-1, 2)
            fraction = np.round(box_fractions(self._mask_sat, tiles, tile, plan.dims), 3)
            plan = replace(plan, tile_meta={**plan.tile_meta, "segmenter_tissue_fraction": fraction})
            plan = plan.filter_on_mask(fraction >= self.min_tissue_fraction)
            self.log.info(f"Yielding: wsi={plan.wsi_id} roi={plan.roi_index} kept={len(plan.tiles)}/{len(fraction)}")
            if plan.tiles:
                yield plan


def _record_mask(mask: np.ndarray) -> np.ndarray:
    if (rec := get_current_audit()) is not None and rec.enabled:
        rec.tissue_mask = mask
    return mask


def tissue_mask(
    thumbnail: np.ndarray, model_file_path: str, device: str, fallback: bool = False, min_coverage: float = 0.5
) -> np.ndarray:
    """(H,W,3) uint8 thumbnail -> (S,S) bool tissue mask covering the whole slide.

    With `fallback`, a mask covering less than `min_coverage` of the stained area is
    widened to the stained and dark-under-glass areas, with a warning.
    """
    model, cfg = load_model(model_file_path, device)
    size = (cfg["input_size"],) * 2
    img = np.asarray(Image.fromarray(thumbnail[..., :3]).resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    x = (img / 255.0 - np.float32(cfg["normalize_mean"])) / np.float32(cfg["normalize_std"])
    with torch.inference_mode():
        logits = model(torch.from_numpy(x.transpose(2, 0, 1)[None]).to(device))
    seg = (logits[0, 0] > 0).cpu().numpy()
    if not fallback:
        return seg
    stained = colour_mask(thumbnail, seg.shape[::-1])
    if seg.sum() >= min_coverage * stained.sum():
        return seg
    warnings.warn(
        f"tissue segmenter covers {seg.mean():.1%} of the slide, but {stained.mean():.1%} is stained; "
        "adding stained and dark areas",
        stacklevel=2,
    )
    return seg | stained | dark_mask(thumbnail, seg.shape[::-1])


def colour_mask(thumbnail: np.ndarray, size: Tuple[int, int], min_saturation: float = 0.05) -> np.ndarray:
    """(H, W) bool at `size` = (W, H): pixels with HSV saturation above `min_saturation`, so anything stained."""
    x = np.asarray(Image.fromarray(thumbnail[..., :3]).resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    hi = x.max(-1)
    return (hi - x.min(-1)) > min_saturation * np.maximum(hi, 1)


def dark_mask(thumbnail: np.ndarray, size: Tuple[int, int], margin: int = 4) -> np.ndarray:
    """(H, W) bool at `size` = (W, H): pixels `margin` grey levels darker than the glass, its commonest bright level."""
    g = np.asarray(Image.fromarray(thumbnail[..., :3]).resize(size, Image.Resampling.BILINEAR).convert("L"))
    return g < 128 + np.argmax(np.bincount(g.ravel(), minlength=256)[128:255]) - margin


def summed_area_table(mask: np.ndarray) -> np.ndarray:
    sat = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1))
    sat[1:, 1:] = mask.cumsum(0).cumsum(1)
    return sat


def box_fractions(sat: np.ndarray, coords: np.ndarray, tile: int, dims) -> np.ndarray:
    """Fraction of each (x, y, tile, tile) box covered by the mask behind `sat`, the mask spanning `dims` = (W, H).

    The integral of a piecewise-constant mask is bilinear inside each cell, so sampling
    the summed-area table bilinearly gives exact areas for boxes at any sub-pixel offset.
    """
    h, w = sat.shape[0] - 1, sat.shape[1] - 1
    sx, sy = w / dims[0], h / dims[1]
    x0, y0 = coords[:, 0] * sx, coords[:, 1] * sy
    x1, y1 = x0 + tile * sx, y0 + tile * sy

    def at(x, y):
        x, y = np.clip(x, 0, w), np.clip(y, 0, h)
        i, j = np.minimum(x.astype(np.int64), w - 1), np.minimum(y.astype(np.int64), h - 1)
        fx, fy = x - i, y - j
        top = sat[j, i] * (1 - fx) + sat[j, i + 1] * fx
        bottom = sat[j + 1, i] * (1 - fx) + sat[j + 1, i + 1] * fx
        return top * (1 - fy) + bottom * fy

    area = at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0)
    return np.clip(area / ((x1 - x0) * (y1 - y0)), 0.0, 1.0)
