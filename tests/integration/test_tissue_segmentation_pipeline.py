from __future__ import annotations

import numpy as np
import pytest
import tifffile
from PIL import Image

pytest.importorskip("segmentation_models_pytorch")

from wsi_patching.core import PatchExtractor, ReadWindowChunker, RegionReadAndBatch, SlidePreview, TilePlanner, WSIGrid
from wsi_patching.filtering import PlanTissueFilter, TissueSegmentationFilter
from wsi_patching.utils import visualize_audit
from wsi_patching.writers import NumpyStreamWriter


def _write_slide(tmp_path_factory, name, tissue):
    """1024 x 1024 glass, with a textured tissue blob over [256, 768)^2 if `tissue`, plus a 2x downsampled level."""
    rng = np.random.default_rng(0)
    img = np.full((1024, 1024, 3), 235, dtype=np.uint8)
    speckle = rng.random((512, 512, 1)) > 0.5
    if tissue:
        img[256:768, 256:768] = np.where(speckle, (200, 120, 190), (120, 60, 150))
    path = tmp_path_factory.mktemp(name) / f"{name}.tif"
    with tifffile.TiffWriter(str(path)) as tif:
        for lv in range(2):
            tif.write(
                img[:: 2**lv, :: 2**lv], tile=(256, 256), photometric="rgb", subfiletype=lv, compression="deflate"
            )
    return str(path)


@pytest.fixture(scope="module")
def tissue_slide(tmp_path_factory):
    return _write_slide(tmp_path_factory, "tissue", tissue=True)


@pytest.fixture(scope="module")
def glass_slide(tmp_path_factory):
    return _write_slide(tmp_path_factory, "glass", tissue=False)


def _plan_filtered(slide):
    return (
        WSIGrid(slides=[slide], resolution=0, unit="level", use_gpu=False)
        .then(TilePlanner(tile_size=96, stride=80))
        .then(PlanTissueFilter(thumbnail_min_side=512))
        .then(ReadWindowChunker())
        .then(RegionReadAndBatch())
    )


def _patches(out):
    return {tuple(c): p for _, patches, cs, _ in out for p, c in zip(patches, cs)}


def test_keeps_only_patches_on_the_tissue(tissue_slide):
    p = (
        WSIGrid(slides=[tissue_slide], resolution=0, unit="level", use_gpu=False)
        .then(PatchExtractor(tile_size=128, stride=128))
        .then(TissueSegmentationFilter(thumbnail_min_side=512))
        .to(NumpyStreamWriter(layout="NHWC"))
    )
    out = list(p.stream())
    coords = {tuple(c) for _, _, cs, _ in out for c in cs}
    assert coords == {(x, y) for x in range(256, 768, 128) for y in range(256, 768, 128)}
    assert all(row["segmenter_tissue_fraction"] >= 0.5 for _, _, _, rows in out for row in rows)


def test_plan_filter_keeps_what_the_batch_filter_keeps(tissue_slide):
    batch = (
        WSIGrid(slides=[tissue_slide], resolution=0, unit="level", use_gpu=False)
        .then(PatchExtractor(tile_size=96, stride=80))
        .then(TissueSegmentationFilter(thumbnail_min_side=512))
        .to(NumpyStreamWriter(layout="NHWC"))
    )
    expected = _patches(batch.stream())
    got = _patches(_plan_filtered(tissue_slide).to(NumpyStreamWriter(layout="NHWC")).stream())
    assert expected and got.keys() == expected.keys()
    assert all(np.array_equal(got[c], expected[c]) for c in expected)


def test_plan_filter_ends_a_slide_with_no_tissue_cleanly(glass_slide):
    assert list(_plan_filtered(glass_slide).to(NumpyStreamWriter(layout="NHWC")).stream()) == []


def _audit(slide, tune):
    (entry,) = _plan_filtered(slide).dry_run(tune=tune).get_audit()["by_slide"].values()
    return entry


def _coords(arr):
    return {tuple(c) for c in arr.tolist()}


def test_audit_shows_what_the_plan_filter_dropped(tissue_slide):
    entry = _audit(tissue_slide, tune=False)
    funnel = {row["stage"]: row for row in entry["funnel"]}
    kept = _patches(_plan_filtered(tissue_slide).to(NumpyStreamWriter(layout="NHWC")).stream()).keys()
    assert funnel["PlanTissueFilter"]["in"] == funnel["TilePlanner"]["out"] > len(kept)
    assert funnel["PlanTissueFilter"]["out"] == len(kept) == len(entry["kept"])
    assert all("segmenter_tissue_fraction" in entry["patch_meta"][c] for c in _coords(entry["dropped"][0]["coords"]))


def test_tuning_the_plan_filter_matches_an_honest_run(tissue_slide):
    honest, tuned = _audit(tissue_slide, tune=False), _audit(tissue_slide, tune=True)
    assert tuned["funnel"] == honest["funnel"]
    assert _coords(tuned["kept"]) == _coords(honest["kept"])
    (knob,) = tuned["knobs"]
    assert (knob["stage"], knob["column"]) == ("PlanTissueFilter", "segmenter_tissue_fraction")
    loose = _plan_filtered(tissue_slide).dry_run().get_audit({knob["stage_idx"]: 0.0})["by_slide"]
    assert len(next(iter(loose.values()))["kept"]) == len(tuned["candidates"])


def test_audit_report_has_a_plan_filter_slider(tissue_slide):
    p = _plan_filtered(tissue_slide).dry_run()
    html = visualize_audit(p, tissue_slide)._repr_html_()
    assert "PlanTissueFilter" in html and "segmenter_tissue_fraction" in html


def test_audit_counts_a_slide_the_plan_filter_empties(glass_slide):
    funnel = {row["stage"]: row for row in _audit(glass_slide, tune=False)["funnel"]}
    assert funnel["PlanTissueFilter"]["dropped"] == funnel["TilePlanner"]["out"] > 0


def test_preview_outlines_the_tissue_mask(tissue_slide, tmp_path):
    p = (
        WSIGrid(slides=[tissue_slide], resolution=0, unit="level", use_gpu=False)
        .then(TilePlanner(tile_size=96, stride=80))
        .then(PlanTissueFilter(thumbnail_min_side=512))
        .then(SlidePreview(str(tmp_path / "{slide_id}.png")))
        .dry_run(num_workers=1)
    )

    assert p.get_audit()["by_slide"]["tissue"]["tissue_mask"].any()
    img = np.asarray(Image.open(tmp_path / "tissue.png").convert("RGB"))
    assert (img == (0, 229, 255)).all(axis=-1).any()
