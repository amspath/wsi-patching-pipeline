"""A slide whose patches are all filtered out must stream 0 patches without error."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from wsi_patching import (
    LowContrastBackgroundFilter,
    NumpyStreamWriter,
    OtsuFilter,
    PatchExtractor,
    PenArtifactFilter,
    RemoveEdgeTiles,
    WSIGrid,
)
from wsi_patching.transforms.macenko_normalizer import MacenkoNormalizer
from wsi_patching.transforms.reinhard_normalizer import ReinhardNormalizer


@pytest.fixture(scope="module")
def blank_slide(tmp_path_factory):
    path = tmp_path_factory.mktemp("blank") / "blank.tif"
    img = np.full((1024, 1024, 3), 255, np.uint8)
    tifffile.imwrite(
        str(path),
        img,
        photometric="rgb",
        tile=(256, 256),
        compression="deflate",
        resolution=(2e4, 2e4),
        resolutionunit="CENTIMETER",
    )
    return str(path)


@pytest.mark.parametrize(
    "downstream",
    [
        PenArtifactFilter,
        lambda: OtsuFilter(min_tissue_fraction=0.05),
        LowContrastBackgroundFilter,
        lambda: RemoveEdgeTiles(depth=1),
        ReinhardNormalizer,
        MacenkoNormalizer,
    ],
    ids=["pen", "otsu", "low_contrast", "edge", "reinhard", "macenko"],
)
def test_blank_slide_streams_no_patches(blank_slide, downstream):
    p = (
        WSIGrid([blank_slide], resolution=0.5, unit="mpp", use_gpu=False)
        .then(PatchExtractor(tile_size=256, stride=256))
        .then(OtsuFilter(min_tissue_fraction=0.05))
        .then(downstream())
        .to(NumpyStreamWriter(layout="NHWC"))
    )
    assert list(p.stream()) == []
