import numpy as np
import pytest

from wsi_patching.backends import pixel_ops


def _gpu():
    """The CuPy module, or None when there is no usable device."""
    try:
        import cupy

        cupy.zeros(1).sum()
        return cupy
    except Exception:
        return None


requires_gpu = pytest.mark.skipif(_gpu() is None, reason="needs CuPy and a CUDA device")


def _rgb(values):
    """(B,H,W,3) uint8 batch; `values` gives one (r,g,b) per patch."""
    return np.stack([np.full((4, 5, 3), v, dtype=np.uint8) for v in values])


# ---- rgb_to_gray ----
def test_rgb_to_gray_uses_luminance_weights():
    gray = pixel_ops.rgb_to_gray(_rgb([(255, 0, 0), (0, 255, 0), (0, 0, 255)]), np)
    np.testing.assert_allclose(gray[:, 0, 0], pixel_ops.GRAY_WEIGHTS, rtol=1e-6)
    assert gray.shape == (3, 4, 5)
    assert gray.dtype == np.float32


def test_rgb_to_gray_float64_precision():
    gray = pixel_ops.rgb_to_gray(_rgb([(255, 255, 255)]), np, "float64")
    assert gray.dtype == np.float64
    np.testing.assert_allclose(gray, 1.0)


def test_rgb_to_gray_single_channel_passes_through():
    imgs = np.full((2, 3, 3, 1), 51, dtype=np.uint8)
    np.testing.assert_allclose(pixel_ops.rgb_to_gray(imgs, np), 0.2, rtol=1e-6)


def test_rgb_to_gray_ignores_alpha():
    rgba = np.concatenate([_rgb([(255, 0, 0)]), np.zeros((1, 4, 5, 1), np.uint8)], axis=-1)
    np.testing.assert_allclose(pixel_ops.rgb_to_gray(rgba, np)[0, 0, 0], pixel_ops.GRAY_WEIGHTS[0], rtol=1e-6)


def test_rgb_to_gray_clips_out_of_range_floats():
    imgs = np.full((1, 2, 2, 3), 400.0, dtype=np.float32)
    np.testing.assert_allclose(pixel_ops.rgb_to_gray(imgs, np), 1.0, rtol=1e-6)


@pytest.mark.parametrize("shape", [(4, 5, 3), (1, 4, 5, 2)])
def test_rgb_to_gray_rejects_bad_shapes(shape):
    with pytest.raises(ValueError):
        pixel_ops.rgb_to_gray(np.zeros(shape, np.uint8), np)


# ---- patch_minmax / bin_counts ----
def test_patch_minmax_is_per_patch():
    gray = np.array([[[0.25, 0.75]], [[0.1, 0.1]]], dtype=np.float32)
    lo, hi = pixel_ops.patch_minmax(gray)
    np.testing.assert_allclose(lo, [0.25, 0.1])
    np.testing.assert_allclose(hi, [0.75, 0.1])


def test_bin_counts_spreads_over_the_full_range():
    gray = np.linspace(0, 1, 64, dtype=np.float32).reshape(1, 8, 8)
    counts = pixel_ops.bin_counts(gray, np.float32([0.0]), np.float32([1.0]), 4, np)
    assert counts.shape == (1, 4)
    assert counts.sum() == 64
    np.testing.assert_array_equal(counts[0], [16, 16, 16, 16])


def test_bin_counts_clamps_outside_the_rescaled_range():
    gray = np.array([[[-1.0, 0.5, 2.0]]], dtype=np.float32)
    counts = pixel_ops.bin_counts(gray, np.float32([0.0]), np.float32([1.0]), 4, np)
    np.testing.assert_array_equal(counts[0], [1, 1, 0, 1])


# ---- pen_pixel_count ----
def _one_mode_lut(threshold: int):
    """A single mode that passes only pixels whose red channel is below `threshold`."""
    lut = np.zeros((1, 3, 256), dtype=np.uint32)
    lut[0, 0, :threshold] = 1
    return lut, np.array([1], dtype=np.uint32)


def test_pen_pixel_count_counts_failing_pixels():
    lut, full = _one_mode_lut(100)
    patches = _rgb([(50, 0, 0), (200, 0, 0)])
    counts = pixel_ops.pen_pixel_count(patches, lut, full, 0.0, np)
    np.testing.assert_array_equal(counts, [0, 20])


def test_pen_pixel_count_darkness_guard_keeps_dark_pixels():
    lut, full = _one_mode_lut(100)
    patches = _rgb([(200, 0, 0)])
    assert pixel_ops.pen_pixel_count(patches, lut, full, 0.0, np)[0] == 20
    # R+G+B == 200 is below the guard, so the same patch now counts as pen-free
    assert pixel_ops.pen_pixel_count(patches, lut, full, 201.0, np)[0] == 0


# ---- GPU parity ----
@requires_gpu
@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_rgb_to_gray_matches_cpu(channels, precision):
    import cupy

    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (3, 16, 16, channels), dtype=np.uint8)
    host = pixel_ops.rgb_to_gray(imgs, np, precision)
    device = pixel_ops.rgb_to_gray(cupy.asarray(imgs), cupy, precision)
    assert device.dtype == host.dtype
    np.testing.assert_allclose(device.get(), host, atol=1e-6)


@requires_gpu
@pytest.mark.parametrize("n_bins", [4, 256, pixel_ops._MAX_SHARED_BINS * 2])
def test_bin_counts_matches_cpu(n_bins):
    import cupy

    rng = np.random.default_rng(1)
    gray = rng.random((3, 16, 16), dtype=np.float32)
    lo, hi = pixel_ops.patch_minmax(gray)
    span = np.maximum(hi - lo, np.float32(1e-12))
    host = pixel_ops.bin_counts(gray, lo, span, n_bins, np)
    device = pixel_ops.bin_counts(cupy.asarray(gray), cupy.asarray(lo), cupy.asarray(span), n_bins, cupy)
    np.testing.assert_array_equal(device.get(), host)


@requires_gpu
def test_pen_pixel_count_matches_cpu():
    import cupy

    from wsi_patching.filtering.pen_artifact_filter import PenArtifactFilter
    from wsi_patching.utils.meta_typing import PipelineContext

    rng = np.random.default_rng(2)
    patches = rng.integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)

    host_filter = PenArtifactFilter()
    host_filter.attach_context(PipelineContext({"use_gpu": False}))
    host_filter.validate()
    host = pixel_ops.pen_pixel_count(patches, host_filter._lut, host_filter._full_masks, 15.0, np)

    gpu_filter = PenArtifactFilter()
    gpu_filter.attach_context(PipelineContext({"use_gpu": True}))
    gpu_filter.validate()
    device = pixel_ops.pen_pixel_count(cupy.asarray(patches), gpu_filter._lut, gpu_filter._full_masks, 15.0, cupy)
    np.testing.assert_array_equal(device.get(), host)


# ---- Lab round trip ----
def _identity_affine(b: int):
    return np.zeros((b, 3), np.float32), np.ones((b, 3), np.float32), np.zeros((b, 3), np.float32)


def test_rgb_to_lab_known_values():
    lab = pixel_ops.rgb_to_lab(_rgb([(255, 255, 255), (0, 0, 0)]), np)
    # a/b miss zero by a few thousandths because the matrix and the white point
    # disagree in their last digits, as they do in skimage.
    np.testing.assert_allclose(lab[0, 0, 0], (100.0, 0.0, 0.0), atol=1e-2)
    np.testing.assert_allclose(lab[1, 0, 0], (0.0, 0.0, 0.0), atol=1e-2)
    assert lab.dtype == np.float32


def test_lab_affine_to_rgb_inverts_rgb_to_lab():
    rgb = np.random.default_rng(3).integers(0, 256, (2, 8, 8, 3), dtype=np.uint8)
    out = pixel_ops.lab_affine_to_rgb(pixel_ops.rgb_to_lab(rgb, np), *_identity_affine(2), np)
    np.testing.assert_array_equal(out, rgb)


def test_lab_affine_to_rgb_applies_per_patch_affine():
    rgb = np.full((2, 4, 4, 3), 128, dtype=np.uint8)
    lab = pixel_ops.rgb_to_lab(rgb, np)
    center, scale, shift = _identity_affine(2)
    # Drive the first patch to pure black and leave the second alone.
    center[0] = lab[0, 0, 0]
    out = pixel_ops.lab_affine_to_rgb(lab, center, scale, shift, np)
    np.testing.assert_array_equal(out[0], 0)
    np.testing.assert_array_equal(out[1], rgb[1])


def test_lab_affine_to_rgb_clips_out_of_gamut():
    lab = np.zeros((1, 2, 2, 3), dtype=np.float32)
    center, scale, shift = _identity_affine(1)
    shift[0] = (500.0, 0.0, 0.0)
    assert pixel_ops.lab_affine_to_rgb(lab, center, scale, shift, np).max() == 255


# ---- patch_mean_std ----
def test_patch_mean_std_is_per_patch_and_channel():
    x = np.stack([np.full((4, 4, 2), 3.0, np.float32), np.arange(32, dtype=np.float32).reshape(4, 4, 2)])
    mean, std = pixel_ops.patch_mean_std(x, np)
    np.testing.assert_allclose(mean[0], 3.0)
    np.testing.assert_allclose(std[0], 0.0)
    np.testing.assert_allclose(mean[1], x[1].reshape(-1, 2).mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(std[1], x[1].reshape(-1, 2).std(axis=0, ddof=1), rtol=1e-5)


def test_patch_mean_std_of_a_flat_patch_recovers_its_own_value():
    # A stage that recentres on this mean and divides by this std needs the mean to be
    # the pixel value itself: float32 accumulation drifts far enough to matter once the
    # near-zero std has scaled the difference up.
    x = np.full((1, 256, 256, 3), np.float32(96.5375), dtype=np.float32)
    mean, std = pixel_ops.patch_mean_std(x, np)
    np.testing.assert_array_equal(mean[0], x[0, 0, 0])
    assert std[0].max() < 1e-3
    assert np.float32(x[0, 0, 0, 0] - mean[0, 0]) == 0.0


# ---- macenko_apply ----
def test_macenko_apply_is_idempotent_on_its_own_stains():
    h_mat = np.asarray([[0.65, 0.07], [0.70, 0.99], [0.29, 0.11]], dtype=np.float32)
    h_mat /= np.linalg.norm(h_mat, axis=0, keepdims=True)
    pinv_h = np.linalg.pinv(h_mat)
    patches = np.random.default_rng(4).integers(1, 256, (2, 8, 8, 3), dtype=np.uint8)
    max_sat = np.full((2,), 1e6, dtype=np.float32)  # no saturation clipping
    out = pixel_ops.macenko_apply(patches, h_mat, pinv_h, max_sat, 255.0, np)
    # The concentrations are clipped to zero, so every pixel lands on the white point.
    np.testing.assert_array_equal(out, 254)
    assert out.dtype == np.uint8


def test_macenko_apply_clamps_saturation_to_one():
    h_mat = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    patches = np.zeros((1, 2, 2, 3), dtype=np.uint8)  # black, so OD is maximal
    out = pixel_ops.macenko_apply(patches, h_mat, np.linalg.pinv(h_mat), np.ones(2, np.float32), 255.0, np)
    # Both concentrations clip at 1, which maps the first two channels to exp(-1) * 255.
    np.testing.assert_array_equal(out[0, 0, 0], (93, 93, 255))


# ---- GPU parity for the colour passes ----
@requires_gpu
def test_rgb_to_lab_matches_cpu():
    import cupy

    rgb = np.random.default_rng(5).integers(0, 256, (3, 16, 16, 3), dtype=np.uint8)
    device = pixel_ops.rgb_to_lab(cupy.asarray(rgb), cupy)
    np.testing.assert_allclose(device.get(), pixel_ops.rgb_to_lab(rgb, np), atol=2e-3)


@requires_gpu
@pytest.mark.parametrize("modified", [False, True])
def test_lab_affine_to_rgb_matches_cpu(modified):
    import cupy

    rng = np.random.default_rng(6)
    lab = pixel_ops.rgb_to_lab(rng.integers(0, 256, (3, 16, 16, 3), dtype=np.uint8), np)
    center, scale, shift = pixel_ops.patch_mean_std(lab, np)[0], None, None
    scale = rng.random((3, 3)).astype(np.float32) * 2.0 if modified else np.ones((3, 3), np.float32)
    shift = rng.random((3, 3)).astype(np.float32) * 10.0
    host = pixel_ops.lab_affine_to_rgb(lab, center, scale, shift, np)
    device = pixel_ops.lab_affine_to_rgb(cupy.asarray(lab), *map(cupy.asarray, (center, scale, shift)), cupy)
    assert np.abs(device.get().astype(int) - host.astype(int)).max() <= 1


@requires_gpu
def test_patch_mean_std_matches_cpu():
    import cupy

    x = np.random.default_rng(7).random((3, 16, 16, 3), dtype=np.float32) * 100.0
    host = pixel_ops.patch_mean_std(x, np)
    device = pixel_ops.patch_mean_std(cupy.asarray(x), cupy)
    for h, d in zip(host, device):
        np.testing.assert_allclose(d.get(), h, rtol=1e-5)


@requires_gpu
def test_macenko_apply_matches_cpu():
    import cupy

    rng = np.random.default_rng(8)
    h_mat = np.asarray([[0.65, 0.07], [0.70, 0.99], [0.29, 0.11]], dtype=np.float32)
    h_mat /= np.linalg.norm(h_mat, axis=0, keepdims=True)
    pinv_h = np.linalg.pinv(h_mat)
    max_sat = np.asarray([1.2, 0.9], dtype=np.float32)
    patches = rng.integers(0, 256, (3, 16, 16, 3), dtype=np.uint8)
    host = pixel_ops.macenko_apply(patches, h_mat, pinv_h, max_sat, 255.0, np)
    device = pixel_ops.macenko_apply(cupy.asarray(patches), *map(cupy.asarray, (h_mat, pinv_h, max_sat)), 255.0, cupy)
    assert np.abs(device.get().astype(int) - host.astype(int)).max() <= 1
