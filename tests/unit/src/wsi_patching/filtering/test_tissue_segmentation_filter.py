from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.filtering.tissue_segmentation_filter import TissueSegmentationFilter, box_fractions, summed_area_table
from wsi_patching.utils.meta_typing import PipelineContext


def _ready(stage, tile_size=100):
    stage = stage.for_slide("slide.svs")
    stage.attach_context(PipelineContext({"use_gpu": False, "tile_size": tile_size}))
    stage.validate()
    return stage


def _batch(coords, dims=(400, 400)):
    coords = np.asarray(coords, dtype=np.int64)
    patches = np.zeros((len(coords), 4, 4, 3), dtype=np.uint8)
    return CollatedPatchBatch(wsi_id="slide", coords=coords, patches=patches, use_gpu=False, wsi_dims=dims)


def test_box_fractions_are_exact_at_subpixel_offsets():
    rng = np.random.default_rng(0)
    mask = rng.random((8, 8)) > 0.5
    fine = np.kron(mask, np.ones((50, 50), dtype=bool))  # 400 x 400, one mask pixel = 50 px
    coords = rng.integers(0, 330, size=(64, 2))
    expected = [fine[y : y + 70, x : x + 70].mean() for x, y in coords]
    np.testing.assert_allclose(box_fractions(summed_area_table(mask), coords, 70, (400, 400)), expected, atol=1e-9)


def test_box_fractions_treat_outside_the_slide_as_background():
    sat = summed_area_table(np.ones((4, 4), dtype=bool))
    np.testing.assert_allclose(box_fractions(sat, np.array([[300, 300]]), 200, (400, 400)), [0.25])


def test_rejects_out_of_range_threshold():
    with pytest.raises(ValueError):
        TissueSegmentationFilter(min_tissue_fraction=1.5)


def test_validate_requires_keys():
    stage = TissueSegmentationFilter()
    stage.attach_context(PipelineContext({}))
    with pytest.raises(KeyError):
        stage.validate()


def test_for_slide_copies_settings_into_a_fresh_stage():
    base = TissueSegmentationFilter(min_tissue_fraction=0.3, thumbnail_min_side=512)
    stage = base.for_slide("a.svs")
    assert stage is not base and stage._slide_path == "a.svs"
    assert (stage.min_tissue_fraction, stage.thumbnail_min_side) == (0.3, 512)


def test_filters_on_mask_coverage_and_segments_once_per_slide():
    mask = np.zeros((4, 4), dtype=bool)
    mask[:, :2] = True  # left half of the slide is tissue
    stage = _ready(TissueSegmentationFilter(min_tissue_fraction=0.5))
    with (
        patch("wsi_patching.filtering.tissue_segmentation_filter.read_thumbnail") as read,
        patch.object(TissueSegmentationFilter, "segment", return_value=mask) as segment,
    ):
        batches = [_batch([[0, 0], [100, 0], [150, 0], [200, 0], [300, 300]]), _batch([[0, 300]])]
        out = list(stage(iter(batches)))

    assert read.call_count == segment.call_count == 1
    assert [b.coords.tolist() for b in out] == [[[0, 0], [100, 0], [150, 0]], [[0, 300]]]
    np.testing.assert_allclose(out[0].metadata.get("segmenter_tissue_fraction"), [1.0, 1.0, 0.5])


def test_bundled_model_finds_tissue_on_glass():
    rng = np.random.default_rng(0)
    thumb = np.full((600, 900, 3), 235, dtype=np.uint8)
    speckle = rng.random((300, 400, 1)) > 0.5  # textured pink/purple blob on bright glass
    thumb[150:450, 250:650] = np.where(speckle, (200, 120, 190), (120, 60, 150))
    stage = _ready(TissueSegmentationFilter())

    mask = stage.segment(thumb)
    assert mask.shape == (256, 256) and mask.dtype == bool
    assert mask[64:192, 71:185].mean() > 0.95 and not mask[:60].any()
    assert not stage.segment(np.full_like(thumb, 235)).any()
