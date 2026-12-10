import logging
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import CollatedPatchBatch, TilePlan
from wsi_patching.utils.audit import PipelineAuditAggregator, get_current_audit
from wsi_patching.utils.wsi_thumbnail_visualization import save_preview

PathLike = Union[str, Path]


class SlidePreview(Stage):
    """
    Write a PNG per slide showing what was patched: kept tiles in green, the tiles each
    stage dropped in that stage's color, and the tissue segmenter's mask outlined in cyan.

    Place it after the last filter: it only sees the drops of the stages before it. It
    passes everything through unchanged, and writes the PNG once the slide's last item
    has passed, before the slide's `EndOfStream` reaches the writer.

    Works on tile plans too, so a `dry_run()` of a pipeline that ends at
    `PlanTissueFilter` previews a cohort from thumbnails alone.

    Parameters
    ----------
    path : str or callable, default "previews/{slide_id}.png"
        Where to write. A string is formatted with `slide_id`, so
        "out/{slide_id}/preview.png" gives a folder per slide. A callable gets the
        slide's path and returns the PNG path, e.g. to mirror the source folders.
    thumb_long_side : int, default 2000
        Long side of the thumbnail in pixels.
    """

    NEEDS_AUDIT = True

    def __init__(
        self, path: Union[str, Callable[[str], PathLike]] = "previews/{slide_id}.png", *, thumb_long_side: int = 2000
    ):
        self.path = path
        self.thumb_long_side = int(thumb_long_side)
        self._slide_path: Optional[str] = None

    def for_slide(self, slide_path: str) -> "SlidePreview":
        stage = SlidePreview(self.path, thumb_long_side=self.thumb_long_side)
        stage._slide_path = slide_path
        return stage

    def validate(self) -> None:
        self.ctx.require_key("tile_size")

    def __call__(
        self, it: Iterable[Union[CollatedPatchBatch, TilePlan]]
    ) -> Iterable[Union[CollatedPatchBatch, TilePlan]]:
        rec = get_current_audit()
        for item in it:
            if rec is not None:
                rec.record_meta(*_survivor_meta(item))
            yield item
        if rec is None or self._slide_path is None:
            return
        agg = PipelineAuditAggregator()
        agg.set_knobs(self.ctx.get("audit_knobs", []), tuning=True)
        agg.ingest_msg(rec.snapshot())
        entry = agg.get_audit()["by_slide"].get(rec.slide_id)
        if entry is None:
            return
        out = self.path(self._slide_path) if callable(self.path) else self.path.format(slide_id=rec.slide_id)
        try:
            save_preview(entry, int(self.ctx["tile_size"]), out, thumb_long_side=self.thumb_long_side)
        except Exception:
            logging.exception("Failed to write preview for slide '%s'.", rec.slide_id)


def _survivor_meta(item: Union[CollatedPatchBatch, TilePlan]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """A tuning dry run judges survivors by their metrics, so they must be recorded before drawing."""
    if isinstance(item, TilePlan):
        cols = {k: np.asarray(v).tolist() for k, v in item.tile_meta.items()}
        return np.asarray(item.tiles).reshape(-1, 2), [dict(zip(cols, row)) for row in zip(*cols.values())]
    return item.coords, item.metadata.get_all_row_wise() if item.metadata is not None else [{}] * len(item)
