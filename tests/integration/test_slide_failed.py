import shutil
from threading import Thread

import pytest

from wsi_patching.core import PatchExtractor, WSIGrid
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.writers.stream_writers.stream_writer_base import StreamWriterBase


class _RecordingWriter(StreamWriterBase):
    def stream(self, batch: CollatedPatchBatch):
        yield "batch", batch.wsi_id

    def on_slide_end(self, wsi_id: str):
        yield "end", wsi_id

    def on_slide_failed(self, wsi_id: str, error: str):
        yield "failed", wsi_id, error


@pytest.fixture
def good_corrupt_good(tmp_path, synthetic_slide):
    paths = [tmp_path / name for name in ("good_a.tif", "corrupt.tif", "good_b.tif")]
    shutil.copy(synthetic_slide[0], paths[0])
    paths[1].write_bytes(b"not a tiff" * 100)
    shutil.copy(synthetic_slide[0], paths[2])
    return [str(p) for p in paths]


def test_corrupt_slide_emits_slide_failed_and_others_complete(good_corrupt_good):
    p = (
        WSIGrid(slides=good_corrupt_good, resolution=0, unit="level", use_gpu=False)
        .then(PatchExtractor(tile_size=128, stride=128, max_batch_size=100))
        .to(_RecordingWriter())
    )
    events: list = []
    t = Thread(target=lambda: events.extend(p.stream(num_workers=2, gracefully_handle_producer_errors=True)))
    t.start()
    t.join(timeout=60)
    assert not t.is_alive(), "stream hung"

    assert sorted(e[1] for e in events if e[0] == "end") == ["good_a", "good_b"]
    failed = [e for e in events if e[0] == "failed"]
    assert len(failed) == 1
    _, wsi_id, error = failed[0]
    assert wsi_id == "corrupt"
    assert error
    assert p.failed_slides == ["corrupt"]
