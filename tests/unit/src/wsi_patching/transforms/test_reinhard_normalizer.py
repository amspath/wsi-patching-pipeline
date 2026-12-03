import numpy as np
import pytest

from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.transforms import reinhard_normalizer as ops
from wsi_patching.transforms.reinhard_normalizer import ReinhardNormalizer
from wsi_patching.utils.meta_typing import PipelineContext


def fake_get_xp_backend(use_gpu):
    import numpy as xp

    return xp


def _make_batch(patches: np.ndarray) -> CollatedPatchBatch:
    return CollatedPatchBatch(
        patches=patches,
        wsi_id="test",
        coords=np.zeros((len(patches), 2), dtype=np.int64),
        use_gpu=False,
        wsi_dims=(1024, 1024),
    )


def _run_normalizer(norm: ReinhardNormalizer, batch: CollatedPatchBatch) -> CollatedPatchBatch:
    norm.attach_context(PipelineContext({"use_gpu": False}))
    (out,) = list(norm([batch]))
    return out


# ---- Tests ----


def test_validate_requires_use_gpu_key():
    norm = ReinhardNormalizer()
    norm.attach_context(PipelineContext({}))
    with pytest.raises(KeyError):
        norm.validate()

    norm.attach_context(PipelineContext({"use_gpu": False}))
    norm.validate()  # should not raise


def test_output_shape_and_dtype(monkeypatch):
    monkeypatch.setattr("wsi_patching.transforms.reinhard_normalizer.get_xp_backend", fake_get_xp_backend)

    patches = np.random.randint(0, 256, (4, 32, 32, 3), dtype=np.uint8)
    batch = _make_batch(patches)
    out = _run_normalizer(ReinhardNormalizer(), batch)

    assert out.patches.shape == patches.shape
    assert out.patches.dtype == np.uint8


def test_rgb_lab_roundtrip():
    rgb = np.random.default_rng(0).integers(0, 256, (3, 16, 16, 3), dtype=np.uint8)
    lab = ops.rgb_to_lab(rgb, np)
    identity = np.zeros((3, 3), dtype=np.float32), np.ones((3, 3), dtype=np.float32), np.zeros((3, 3), dtype=np.float32)
    recovered = ops.lab_affine_to_rgb(lab, *identity, np)
    np.testing.assert_array_equal(recovered, rgb)


def test_standard_reinhard_shifts_stats_toward_reference(monkeypatch):
    monkeypatch.setattr("wsi_patching.transforms.reinhard_normalizer.get_xp_backend", fake_get_xp_backend)

    # Solid-color patch: std=0, so output Lab values collapse to ref_mean
    ref_mean = (50.0, 10.0, -10.0)
    ref_std = (8.0, 6.0, 5.0)
    patches = np.full((2, 32, 32, 3), fill_value=200, dtype=np.uint8)
    batch = _make_batch(patches)

    norm = ReinhardNormalizer(lab_reference_mean=ref_mean, lab_reference_std=ref_std)
    out = _run_normalizer(norm, batch)

    # Convert output back to Lab to check mean is close to ref_mean
    lab_out = ops.rgb_to_lab(out.patches, np)
    lab_mean = lab_out.reshape(len(lab_out), -1, 3).mean(axis=1)  # (N, 3)

    expected = np.tile(np.array(ref_mean), (len(patches), 1))
    np.testing.assert_allclose(lab_mean, expected, atol=1.5)


def test_modified_reinhard_smoke(monkeypatch):
    monkeypatch.setattr("wsi_patching.transforms.reinhard_normalizer.get_xp_backend", fake_get_xp_backend)

    patches = np.random.randint(0, 256, (4, 32, 32, 3), dtype=np.uint8)
    batch = _make_batch(patches)
    out = _run_normalizer(ReinhardNormalizer(apply_modified_reinhard=True), batch)

    assert out.patches.shape == patches.shape
    assert out.patches.dtype == np.uint8
    assert int(out.patches.min()) >= 0
    assert int(out.patches.max()) <= 255


def test_a_flat_patch_lands_exactly_on_the_reference(monkeypatch):
    monkeypatch.setattr("wsi_patching.transforms.reinhard_normalizer.get_xp_backend", fake_get_xp_backend)

    # Nothing to rescale, so the whole patch takes the reference mean. Getting there
    # needs the patch stats to be exact: the scale is 1/0 up to the epsilon guard.
    ref_mean = (68.94, 29.76, -18.97)
    norm = ReinhardNormalizer(lab_reference_mean=ref_mean)
    out = _run_normalizer(norm, _make_batch(np.full((2, 64, 64, 3), 245, dtype=np.uint8)))

    lab = ops.rgb_to_lab(out.patches, np)
    assert len(np.unique(out.patches.reshape(-1, 3), axis=0)) == 1
    np.testing.assert_allclose(lab[0, 0, 0], ref_mean, atol=0.35)


def _rgb(values):
    """(B,H,W,3) uint8 batch; `values` gives one (r,g,b) per patch."""
    return np.stack([np.full((4, 5, 3), v, dtype=np.uint8) for v in values])


# ---- Lab round trip ----
def _identity_affine(b: int):
    return np.zeros((b, 3), np.float32), np.ones((b, 3), np.float32), np.zeros((b, 3), np.float32)


def test_rgb_to_lab_known_values():
    lab = ops.rgb_to_lab(_rgb([(255, 255, 255), (0, 0, 0)]), np)
    # a/b miss zero by a few thousandths because the matrix and the white point
    # disagree in their last digits, as they do in skimage.
    np.testing.assert_allclose(lab[0, 0, 0], (100.0, 0.0, 0.0), atol=1e-2)
    np.testing.assert_allclose(lab[1, 0, 0], (0.0, 0.0, 0.0), atol=1e-2)
    assert lab.dtype == np.float32


def test_lab_affine_to_rgb_inverts_rgb_to_lab():
    rgb = np.random.default_rng(3).integers(0, 256, (2, 8, 8, 3), dtype=np.uint8)
    out = ops.lab_affine_to_rgb(ops.rgb_to_lab(rgb, np), *_identity_affine(2), np)
    np.testing.assert_array_equal(out, rgb)


def test_lab_affine_to_rgb_applies_per_patch_affine():
    rgb = np.full((2, 4, 4, 3), 128, dtype=np.uint8)
    lab = ops.rgb_to_lab(rgb, np)
    center, scale, shift = _identity_affine(2)
    # Drive the first patch to pure black and leave the second alone.
    center[0] = lab[0, 0, 0]
    out = ops.lab_affine_to_rgb(lab, center, scale, shift, np)
    np.testing.assert_array_equal(out[0], 0)
    np.testing.assert_array_equal(out[1], rgb[1])


def test_lab_affine_to_rgb_clips_out_of_gamut():
    lab = np.zeros((1, 2, 2, 3), dtype=np.float32)
    center, scale, shift = _identity_affine(1)
    shift[0] = (500.0, 0.0, 0.0)
    assert ops.lab_affine_to_rgb(lab, center, scale, shift, np).max() == 255


# ---- patch_mean_std ----
def test_patch_mean_std_is_per_patch_and_channel():
    x = np.stack([np.full((4, 4, 2), 3.0, np.float32), np.arange(32, dtype=np.float32).reshape(4, 4, 2)])
    mean, std = ops.patch_mean_std(x, np)
    np.testing.assert_allclose(mean[0], 3.0)
    np.testing.assert_allclose(std[0], 0.0)
    np.testing.assert_allclose(mean[1], x[1].reshape(-1, 2).mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(std[1], x[1].reshape(-1, 2).std(axis=0, ddof=1), rtol=1e-5)


def test_patch_mean_std_of_a_flat_patch_recovers_its_own_value():
    # A stage that recentres on this mean and divides by this std needs the mean to be
    # the pixel value itself: float32 accumulation drifts far enough to matter once the
    # near-zero std has scaled the difference up.
    x = np.full((1, 256, 256, 3), np.float32(96.5375), dtype=np.float32)
    mean, std = ops.patch_mean_std(x, np)
    np.testing.assert_array_equal(mean[0], x[0, 0, 0])
    assert std[0].max() < 1e-3
    assert np.float32(x[0, 0, 0, 0] - mean[0, 0]) == 0.0


def test_rgb_to_lab_matches_cpu(gpu):
    rgb = np.random.default_rng(5).integers(0, 256, (3, 16, 16, 3), dtype=np.uint8)
    device = ops.rgb_to_lab(gpu.asarray(rgb), gpu)
    np.testing.assert_allclose(device.get(), ops.rgb_to_lab(rgb, np), atol=2e-3)


@pytest.mark.parametrize("modified", [False, True])
def test_lab_affine_to_rgb_matches_cpu(gpu, modified):
    rng = np.random.default_rng(6)
    lab = ops.rgb_to_lab(rng.integers(0, 256, (3, 16, 16, 3), dtype=np.uint8), np)
    center, scale, shift = ops.patch_mean_std(lab, np)[0], None, None
    scale = rng.random((3, 3)).astype(np.float32) * 2.0 if modified else np.ones((3, 3), np.float32)
    shift = rng.random((3, 3)).astype(np.float32) * 10.0
    host = ops.lab_affine_to_rgb(lab, center, scale, shift, np)
    device = ops.lab_affine_to_rgb(gpu.asarray(lab), *map(gpu.asarray, (center, scale, shift)), gpu)
    assert np.abs(device.get().astype(int) - host.astype(int)).max() <= 1


def test_patch_mean_std_matches_cpu(gpu):
    x = np.random.default_rng(7).random((3, 16, 16, 3), dtype=np.float32) * 100.0
    host = ops.patch_mean_std(x, np)
    device = ops.patch_mean_std(gpu.asarray(x), gpu)
    for h, d in zip(host, device):
        np.testing.assert_allclose(d.get(), h, rtol=1e-5)
