"""The GPU filter chain must keep the same patches as the CPU one.

The GPU paths run fused kernels where the CPU paths stay elementwise, so these guard
the two against drifting apart -- and, with producer streams in play, guard a consumer
against reading patches before the producer's work has landed.
"""

import numpy as np
import pytest
import tifffile

from wsi_patching import LowContrastBackgroundFilter, OtsuFilter, PatchExtractor, PenArtifactFilter, WSIGrid
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.writers.stream_writers.stream_writer_base import StreamWriterBase


def _gpu():
    """The CuPy module, or None when there is no usable device."""
    try:
        import cupy

        cupy.zeros(1).sum()
        return cupy
    except Exception:
        return None


pytestmark = pytest.mark.skipif(_gpu() is None, reason="needs CuPy and a CUDA device")


@pytest.fixture(scope="module")
def textured_slide(tmp_path_factory):
    """1024x1024 with tissue-like, dark, pen-like and sparse regions, so every filter fires."""
    rng = np.random.default_rng(7)
    img = np.full((1024, 1024, 3), 245, np.uint8)
    img[:512, :512] = rng.integers(90, 190, (512, 512, 3), dtype=np.uint8)  # tissue-like
    img[:512, 512:] = rng.integers(20, 70, (512, 512, 3), dtype=np.uint8)  # dark
    img[512:, :512, 2] = 230  # blue pen
    img[512:, :512, :2] = rng.integers(20, 60, (512, 512, 2), dtype=np.uint8)
    img[512:768, 512:] = 240  # sparse: bright, with a fifth of each tile covered
    img[512:768, 512:][rng.random((256, 512)) < 0.2] = 60
    # img[768:, 512:] stays blank, so the contrast filter has something to drop
    path = tmp_path_factory.mktemp("parity") / "textured.tif"
    tifffile.imwrite(str(path), img, photometric="rgb", tile=(256, 256), compression="deflate")
    return str(path)


class Collect(StreamWriterBase):
    def stream(self, batch: CollatedPatchBatch):
        yield np.asarray(batch.coords), {k: np.asarray(batch.metadata[k]) for k in batch.metadata.columns()}


def run(slide: str, use_gpu: bool) -> dict:
    """Patch the slide and return {(x, y): {column: value}} for everything kept."""
    p = (
        WSIGrid(slides=[slide], resolution=0, unit="level", use_gpu=use_gpu)
        .then(PatchExtractor(tile_size=64, stride=64, max_batch_size=50))
        .then(LowContrastBackgroundFilter(range_threshold=0.05))
        .then(OtsuFilter(min_tissue_fraction=0.45))
        .then(PenArtifactFilter(max_pen_fraction=0.3))
        .to(Collect())
    )
    kept = {}
    for coords, meta in p.stream(num_workers=1):
        for i, (x, y) in enumerate(coords.tolist()):
            kept[(x, y)] = {k: float(np.ravel(v[i])[0]) for k, v in meta.items() if v.dtype.kind in "fiub"}
    return kept


def test_gpu_keeps_the_same_patches_as_cpu(textured_slide):
    cpu, gpu = run(textured_slide, False), run(textured_slide, True)
    assert cpu and set(cpu) == set(gpu)
    for coord, columns in cpu.items():
        for name, value in columns.items():
            assert gpu[coord][name] == pytest.approx(value, rel=1e-3, abs=1e-3), (coord, name)


def test_gpu_batches_carry_a_ready_event(textured_slide):
    seen = []

    class Watch(StreamWriterBase):
        def stream(self, batch: CollatedPatchBatch):
            seen.append(batch.ready_event)
            yield batch.wsi_id

    p = (
        WSIGrid(slides=[textured_slide], resolution=0, unit="level", use_gpu=True)
        .then(PatchExtractor(tile_size=64, stride=64, max_batch_size=50))
        .to(Watch())
    )
    assert list(p.stream(num_workers=1))
    assert seen and all(e is not None for e in seen)


def test_cpu_batches_carry_no_ready_event(textured_slide):
    seen = []

    class Watch(StreamWriterBase):
        def stream(self, batch: CollatedPatchBatch):
            seen.append(batch.ready_event)
            yield batch.wsi_id

    p = (
        WSIGrid(slides=[textured_slide], resolution=0, unit="level", use_gpu=False)
        .then(PatchExtractor(tile_size=64, stride=64, max_batch_size=50))
        .to(Watch())
    )
    assert list(p.stream(num_workers=1))
    assert seen and all(e is None for e in seen)
