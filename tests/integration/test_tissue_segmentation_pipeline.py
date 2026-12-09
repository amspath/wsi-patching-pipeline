from __future__ import annotations

import numpy as np
import pytest
import tifffile

pytest.importorskip("segmentation_models_pytorch")

from wsi_patching.core import PatchExtractor, WSIGrid
from wsi_patching.filtering import TissueSegmentationFilter
from wsi_patching.writers import NumpyStreamWriter


@pytest.fixture(scope="module")
def tissue_slide(tmp_path_factory):
    """1024 x 1024 glass with a textured tissue blob over x, y in [256, 768), plus a 2x downsampled level."""
    rng = np.random.default_rng(0)
    img = np.full((1024, 1024, 3), 235, dtype=np.uint8)
    speckle = rng.random((512, 512, 1)) > 0.5
    img[256:768, 256:768] = np.where(speckle, (200, 120, 190), (120, 60, 150))
    path = tmp_path_factory.mktemp("tissue") / "tissue.tif"
    with tifffile.TiffWriter(str(path)) as tif:
        for lv in range(2):
            tif.write(
                img[:: 2**lv, :: 2**lv], tile=(256, 256), photometric="rgb", subfiletype=lv, compression="deflate"
            )
    return str(path)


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
