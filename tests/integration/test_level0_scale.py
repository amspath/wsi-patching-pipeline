import numpy as np
import pytest

from wsi_patching.core import PatchExtractor, WSIGrid
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.writers.stream_writers.stream_writer_base import StreamWriterBase

TILE = 64
QUADRANT_COLORS = np.array([[[200, 50, 50], [50, 200, 50]], [[50, 50, 200], [200, 200, 50]]])


class _BatchWriter(StreamWriterBase):
    def stream(self, batch: CollatedPatchBatch):
        yield batch


def _level0_color(x0: float, y0: float) -> np.ndarray:
    return QUADRANT_COLORS[int(y0 >= 256), int(x0 >= 256)]


@pytest.mark.parametrize(
    "grid_kwargs, expected_scale",
    [(dict(resolution=1, unit="level"), 2.0), (dict(resolution=4.0, unit="downsample", fallback_mode="resample"), 4.0)],
)
def test_scaled_coords_hit_level0_quadrant(pyramid_slide, grid_kwargs, expected_scale):
    p = (
        WSIGrid(slides=[pyramid_slide], use_gpu=False, **grid_kwargs)
        .then(PatchExtractor(tile_size=TILE, stride=TILE, max_batch_size=100))
        .to(_BatchWriter())
    )
    batches = list(p.stream())
    assert batches

    for batch in batches:
        assert batch.level0_scale == pytest.approx(expected_scale)
        centers_l0 = (batch.coords + TILE / 2) * batch.level0_scale
        for (cx, cy), patch in zip(centers_l0, batch.patches):
            np.testing.assert_allclose(patch.reshape(-1, 3).mean(axis=0), _level0_color(cx, cy), atol=10)
