from wsi_patching.core import PatchExtractor, WSIGrid
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.writers import NumpyStreamWriter
from wsi_patching.writers.stream_writers.stream_writer_base import StreamWriterBase


class _RecordingWriter(StreamWriterBase):
    def stream(self, batch: CollatedPatchBatch):
        yield "batch", batch.wsi_id

    def on_slide_end(self, wsi_id: str):
        yield "end", wsi_id


def _pipeline(slides, writer):
    return (
        WSIGrid(slides=slides, resolution=0, unit="level", use_gpu=False)
        .then(PatchExtractor(tile_size=64, stride=64, max_batch_size=8))
        .to(writer)
    )


def test_one_slide_end_per_slide_after_its_last_batch(three_slides):
    events = list(_pipeline(three_slides, _RecordingWriter()).stream(num_workers=2, writer_prefetch_factor=1))

    ids = {f"slide_{i}" for i in range(3)}
    ends = [wid for kind, wid in events if kind == "end"]
    assert sorted(ends) == sorted(ids)
    for wid in ids:
        last_batch = max(i for i, e in enumerate(events) if e == ("batch", wid))
        assert events.index(("end", wid)) > last_batch
    assert sum(kind == "batch" for kind, _ in events) == 3 * 8


def test_writer_without_hook_is_unchanged(three_slides):
    out = list(_pipeline(three_slides, NumpyStreamWriter(layout="NHWC")).stream(num_workers=2))
    assert all(len(item) == 4 for item in out)
    assert sum(imgs.shape[0] for _, imgs, _, _ in out) == 3 * 64
