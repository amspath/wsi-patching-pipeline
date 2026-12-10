import warnings
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from wsi_patching.core.types.types import CollatedPatchBatch, TilePlan
from wsi_patching.filtering.tissue_segmentation_filter import (
    DEFAULT_MODEL,
    PlanTissueFilter,
    TissueSegmentationFilter,
    box_fractions,
    summed_area_table,
    tissue_mask,
)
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


def _he_thumbnail():
    rng = np.random.default_rng(0)
    thumb = np.full((600, 900, 3), 235, dtype=np.uint8)
    speckle = rng.random((300, 400, 1)) > 0.5
    thumb[150:450, 250:650] = np.where(speckle, (200, 120, 190), (120, 60, 150))
    return thumb


def _plan(tiles, roi_index=0, dims=(400, 400)):
    return TilePlan("slide", "slide.svs", dims, 0, roi_index, (0, 0, *dims), [tuple(t) for t in tiles])


def test_fallback_leaves_a_clean_he_mask_alone():
    thumb = _he_thumbnail()
    stage = _ready(TissueSegmentationFilter())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fallback = tissue_mask(thumb, DEFAULT_MODEL, "cpu", fallback=True)
    np.testing.assert_array_equal(fallback, stage.segment(thumb))
    np.testing.assert_array_equal(fallback, tissue_mask(thumb, DEFAULT_MODEL, "cpu"))


def test_fallback_adds_stained_and_dark_areas_when_the_segmenter_misses():
    thumb = np.full((256, 256, 3), 235, dtype=np.uint8)
    thumb[:64, :64] = (150, 110, 80)  # stained
    thumb[200:, 200:] = 200  # grey, darker than the glass
    missed = lambda x: torch.full((1, 1, 256, 256), -1.0)  # noqa: E731
    cfg = {"input_size": 256, "normalize_mean": [0.0] * 3, "normalize_std": [1.0] * 3}
    with patch("wsi_patching.filtering.tissue_segmentation_filter.load_model", return_value=(missed, cfg)):
        assert not tissue_mask(thumb, DEFAULT_MODEL, "cpu").any()
        with pytest.warns(UserWarning, match="adding stained and dark areas"):
            mask = tissue_mask(thumb, DEFAULT_MODEL, "cpu", fallback=True)
    assert mask[4:60, 4:60].all() and mask[204:, 204:].all() and not mask[100:150, 100:150].any()


def test_plan_filter_validate_requires_tile_size():
    stage = PlanTissueFilter()
    stage.attach_context(PipelineContext({"use_gpu": False}))
    with pytest.raises(KeyError):
        stage.validate()


def test_plan_filter_for_slide_starts_fresh():
    base = PlanTissueFilter(min_tissue_fraction=0.3, fallback=True)
    base._mask_sat = np.zeros((2, 2))
    stage = base.for_slide("a.svs")
    assert stage is not base and stage._mask_sat is None
    assert {k: v for k, v in vars(stage).items() if k[0] != "_"} == {k: v for k, v in vars(base).items() if k[0] != "_"}


def test_plan_filter_drops_tiles_and_empty_plans_and_segments_once_per_slide():
    mask = np.zeros((4, 4), dtype=bool)
    mask[:, :2] = True
    stage = _ready(PlanTissueFilter(min_tissue_fraction=0.5))
    with (
        patch("wsi_patching.filtering.tissue_segmentation_filter.read_thumbnail") as read,
        patch("wsi_patching.filtering.tissue_segmentation_filter.tissue_mask", return_value=mask) as segment,
    ):
        plans = [_plan([(0, 0), (100, 0), (150, 0), (200, 0), (300, 300)]), _plan([(300, 0)], 1), _plan([(0, 300)], 2)]
        out = list(stage(iter(plans)))

    assert read.call_count == segment.call_count == 1
    assert [(p.roi_index, p.tiles) for p in out] == [(0, [(0, 0), (100, 0), (150, 0)]), (2, [(0, 300)])]
    np.testing.assert_allclose(out[0].tile_meta["segmenter_tissue_fraction"], [1.0, 1.0, 0.5])
