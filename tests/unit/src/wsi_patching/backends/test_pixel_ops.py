import numpy as np
import pytest

from wsi_patching.backends import pixel_ops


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


# ---- patch_minmax ----
def test_patch_minmax_is_per_patch():
    gray = np.array([[[0.25, 0.75]], [[0.1, 0.1]]], dtype=np.float32)
    lo, hi = pixel_ops.patch_minmax(gray)
    np.testing.assert_allclose(lo, [0.25, 0.1])
    np.testing.assert_allclose(hi, [0.75, 0.1])


# ---- GPU parity ----
@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_rgb_to_gray_matches_cpu(gpu, channels, precision):
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (3, 16, 16, channels), dtype=np.uint8)
    host = pixel_ops.rgb_to_gray(imgs, np, precision)
    device = pixel_ops.rgb_to_gray(gpu.asarray(imgs), gpu, precision)
    assert device.dtype == host.dtype
    np.testing.assert_allclose(device.get(), host, atol=1e-6)
