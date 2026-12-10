import warnings

import numpy as np
import pytest

from wsi_patching.core.types.types import CollatedPatchBatch, TilePlan
from wsi_patching.utils.audit import AuditRecorder, set_current_audit


def make_batch(n=4, xp=np, use_gpu=False):
    patches = xp.arange(n * 2 * 2 * 3, dtype=xp.uint8).reshape(n, 2, 2, 3)
    batch = CollatedPatchBatch(
        wsi_id="w",
        coords=np.stack([np.arange(n), np.arange(n)], axis=1),
        patches=patches,
        use_gpu=use_gpu,
        wsi_dims=(64, 64),
    )
    batch.add_meta_column("score", np.arange(n, dtype=np.float32))
    return batch


def test_filter_on_mask_drops_rows_from_every_field():
    batch = make_batch()
    batch.filter_on_mask(np.array([True, False, True, False]))
    assert len(batch) == 2
    np.testing.assert_array_equal(batch.coords[:, 0], [0, 2])
    np.testing.assert_array_equal(batch.metadata["score"], [0.0, 2.0])
    assert batch.patches.shape[0] == 2


def test_filter_on_mask_keeps_everything_untouched_when_nothing_drops():
    batch = make_batch()
    patches, coords, metadata = batch.patches, batch.coords, batch.metadata
    batch.filter_on_mask(np.ones(4, dtype=bool))
    assert batch.patches is patches and batch.coords is coords and batch.metadata is metadata


@pytest.mark.parametrize("mask, error", [(np.arange(4), TypeError), (np.ones(3, dtype=bool), ValueError)])
def test_filter_on_mask_rejects_bad_masks(mask, error):
    with pytest.raises(error):
        make_batch().filter_on_mask(mask)


def test_wait_ready_is_a_no_op_without_an_event():
    batch = make_batch()
    assert batch.ready_event is None
    batch.wait_ready()
    batch.wait_ready(stream=object())  # never consulted


def test_filter_on_mask_selects_device_rows(gpu):
    batch = make_batch(xp=gpu, use_gpu=True)
    batch.filter_on_mask(np.array([False, True, True, False]))
    np.testing.assert_array_equal(batch.patches.get()[:, 0, 0, 0], [12, 24])


def test_wait_ready_waits_on_the_producer_stream(gpu):
    stream = gpu.cuda.Stream(non_blocking=True)
    with stream:
        batch = make_batch(xp=gpu, use_gpu=True)
        batch.patches = batch.patches + 1
        batch.ready_event = stream.record()

    batch.wait_ready()  # host-side: the work has landed by the time this returns
    np.testing.assert_array_equal(batch.patches.get()[:, 0, 0, 0], [1, 13, 25, 37])

    batch.wait_ready(gpu.cuda.get_current_stream())  # GPU-side ordering
    with warnings.catch_warnings():  # the raw-pointer path still goes through ExternalStream
        warnings.simplefilter("ignore", DeprecationWarning)
        batch.wait_ready(gpu.cuda.get_current_stream().ptr)


def test_wait_ready_accepts_a_torch_stream(gpu):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch has no CUDA device")

    stream = gpu.cuda.Stream(non_blocking=True)
    with stream:
        batch = make_batch(xp=gpu, use_gpu=True)
        batch.ready_event = stream.record()

    batch.wait_ready(torch.cuda.current_stream())
    assert torch.as_tensor(batch.patches)[:, 0, 0, 0].cpu().tolist() == [0, 12, 24, 36]


def test_tile_plan_filter_on_mask_keeps_tiles_and_meta_aligned_and_audits_drops():
    plan = TilePlan("w", "/w", (64, 64), 0, 0, (0, 0, 64, 64), [(0, 0), (16, 0), (32, 0)])
    plan = TilePlan(**{**vars(plan), "tile_meta": {"score": np.array([0.1, 0.9, 0.5])}})
    rec = AuditRecorder(enabled=True, slide_id="w")
    set_current_audit(rec)
    try:
        out = plan.filter_on_mask(np.array([False, True, True]))
    finally:
        set_current_audit(None)
    assert out.tiles == [(16, 0), (32, 0)]
    np.testing.assert_array_equal(out.tile_meta["score"], [0.9, 0.5])
    assert rec.snapshot()["patch_meta"] == {(0, 0): {"score": 0.1}}
    assert plan.filter_on_mask(np.ones(3, dtype=bool)) is plan
