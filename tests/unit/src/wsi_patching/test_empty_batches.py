"""Every built-in stage must accept a batch with zero patches.

An earlier filter can drop every patch in a batch (e.g. ``OtsuFilter`` on a
background-only slide). Stages downstream of it must not crash on that, and
should not pass the empty batch on.
"""

from typing import Any, Callable, Dict, cast
from unittest.mock import patch

import numpy as np
import pytest

from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.filtering import LowContrastBackgroundFilter, OtsuFilter, PenArtifactFilter, RemoveEdgeTiles
from wsi_patching.transforms.macenko_normalizer import MacenkoNormalizer
from wsi_patching.transforms.reinhard_normalizer import ReinhardNormalizer
from wsi_patching.utils.meta_typing import PipelineContext

CTX: Dict[str, Any] = {"use_gpu": False, "tile_size": 16}

STAGES: Dict[str, Callable[[], Any]] = {
    "OtsuFilter": lambda: OtsuFilter(min_tissue_fraction=0.05),
    "PenArtifactFilter": lambda: PenArtifactFilter(),
    "LowContrastBackgroundFilter": lambda: LowContrastBackgroundFilter(),
    "RemoveEdgeTiles": lambda: RemoveEdgeTiles(depth=0),
    "ReinhardNormalizer": lambda: ReinhardNormalizer(),
    "MacenkoNormalizer": lambda: MacenkoNormalizer(),
}


def _batch(n: int, value: int = 255, size: int = 16) -> CollatedPatchBatch:
    return CollatedPatchBatch(
        wsi_id="wsi",
        patches=np.full((n, size, size, 3), value, dtype=np.uint8),
        coords=np.zeros((n, 2), dtype=np.int64),
        use_gpu=False,
        wsi_dims=(1024, 1024),
    )


def _ready(stage):
    stage.attach_context(PipelineContext(dict(CTX)))
    stage.validate()
    return stage


@pytest.mark.parametrize("name", list(STAGES))
def test_stage_skips_empty_batch(name):
    stage = _ready(STAGES[name]())
    assert list(stage(iter([_batch(0)]))) == []


@pytest.mark.parametrize("name", list(STAGES))
def test_stage_after_filter_that_drops_everything(name):
    """The scenario from the bug report: OtsuFilter empties a blank batch first."""
    upstream = _ready(OtsuFilter(min_tissue_fraction=0.05))
    stage = _ready(STAGES[name]())
    assert list(stage(upstream(iter([_batch(4)])))) == []


def test_macenko_does_not_fit_on_empty_batch():
    stage = _ready(MacenkoNormalizer())
    list(stage(iter([_batch(0)])))
    assert stage._fitted is False


@pytest.mark.parametrize("name", ["PenArtifactFilter", "OtsuFilter"])
def test_empty_batch_does_not_stop_later_batches(name):
    stage = _ready(STAGES[name]())
    content = _batch(1, value=200)
    content.patches[:, :8] = 40
    out = list(stage(iter([_batch(0), content])))
    assert len(out) == 1 and len(out[0].patches) == 1


def test_cellvit_skips_empty_batch():
    torch = pytest.importorskip("torch")
    from wsi_patching.filtering.cellvit_tissue_classifier_filter import CellVitTissueClassifierFilter

    with patch(
        "wsi_patching.filtering.cellvit_tissue_classifier_filter.get_torch_device",
        new=lambda use_gpu: torch.device("cpu"),
    ):
        stage = CellVitTissueClassifierFilter("dummy_path.pt")
        stage.attach_context(PipelineContext(dict(CTX)))
        stage.validate()
        cast(Any, stage)._lazy_load = lambda: None
        assert list(stage(iter([_batch(0)]))) == []
