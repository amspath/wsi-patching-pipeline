import numpy as np
import pytest

import wsi_patching.backends.cupy_numpy as mod


# --- CuPy stub to avoid the real dependency -----------------
class DummyCuPyArray:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    # Mimic cupy.ndarray.get() -> numpy.ndarray
    def get(self):
        return np.array(self._arr)


class DummyCP:
    ndarray = DummyCuPyArray

    @staticmethod
    def asarray(x):
        return DummyCuPyArray(x)


def enable_dummy_cupy(monkeypatch):
    """Flip the module into 'CuPy available' mode using our stub."""
    monkeypatch.setattr(mod, "_cupy_available", True, raising=True)
    monkeypatch.setattr(mod, "cp", DummyCP, raising=False)


# ------------------- tests -------------------
def test_validate_xp_backend_raises_when_gpu_without_cupy(monkeypatch):
    monkeypatch.setattr(mod, "_cupy_available", False, raising=True)
    with pytest.raises(ImportError):
        mod.validate_xp_backend(use_gpu=True)

    # CPU path never raises
    mod.validate_xp_backend(use_gpu=False)


def test_ensure_numpy_with_numpy_passthrough():
    a = np.arange(6).reshape(2, 3)
    out = mod.ensure_numpy(a)
    assert out is a  # same object


def test_ensure_numpy_with_cupy_like(monkeypatch):
    enable_dummy_cupy(monkeypatch)
    cp_arr = DummyCuPyArray([[1, 2], [3, 4]])
    out = mod.ensure_numpy(cp_arr)
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, np.array([[1, 2], [3, 4]]))


def test_ensure_numpy_rejects_other_types(monkeypatch):
    # even if cupy is enabled, non-ndarray/list should fail
    enable_dummy_cupy(monkeypatch)
    with pytest.raises(TypeError):
        mod.ensure_numpy([1, 2, 3])  # list is not supported


def test_ensure_cupy_raises_if_cupy_unavailable(monkeypatch):
    monkeypatch.setattr(mod, "_cupy_available", False, raising=True)
    with pytest.raises(ImportError):
        mod.ensure_cupy(np.zeros((2, 2), dtype=np.uint8))


def test_ensure_cupy_with_numpy_to_cupy(monkeypatch):
    enable_dummy_cupy(monkeypatch)
    a = np.arange(4).reshape(2, 2)
    out = mod.ensure_cupy(a)
    assert isinstance(out, DummyCuPyArray)
    np.testing.assert_array_equal(out.get(), a)


def test_ensure_cupy_with_cupy_passthrough(monkeypatch):
    enable_dummy_cupy(monkeypatch)
    cp_arr = DummyCuPyArray([9, 8, 7])
    out = mod.ensure_cupy(cp_arr)
    assert out is cp_arr


def test_get_xp_backend_returns_np_or_cp(monkeypatch):
    # CPU -> numpy
    monkeypatch.setattr(mod, "_cupy_available", False, raising=True)
    assert mod.get_xp_backend(use_gpu=False) is np

    # GPU -> cp when available
    enable_dummy_cupy(monkeypatch)
    assert mod.get_xp_backend(use_gpu=True) is DummyCP

    # GPU -> error when unavailable
    monkeypatch.setattr(mod, "_cupy_available", False, raising=True)
    with pytest.raises(ImportError):
        mod.get_xp_backend(use_gpu=True)


# --- fetch_host / device_index / pinned_empty -----------------
def _gpu():
    """The CuPy module, or None when there is no usable device."""
    try:
        import cupy

        cupy.zeros(1).sum()
        return cupy
    except Exception:
        return None


requires_gpu = pytest.mark.skipif(_gpu() is None, reason="needs CuPy and a CUDA device")


def test_fetch_host_passes_host_arrays_through():
    a, b = np.arange(3), np.ones(2, dtype=bool)
    out = mod.fetch_host(a, b)
    assert out[0] is a and out[1] is b


@requires_gpu
def test_fetch_host_copies_every_array_off_the_device():
    import cupy

    counts = cupy.arange(4, dtype=cupy.int64)
    keep = cupy.asarray([True, False, True, True])
    host_counts, host_keep = mod.fetch_host(counts, keep)
    assert isinstance(host_counts, np.ndarray) and isinstance(host_keep, np.ndarray)
    np.testing.assert_array_equal(host_counts, [0, 1, 2, 3])
    np.testing.assert_array_equal(host_keep, [True, False, True, True])


@requires_gpu
def test_fetch_host_handles_non_contiguous_and_empty_arrays():
    import cupy

    strided = cupy.arange(8, dtype=cupy.float32).reshape(4, 2)[:, 0]
    (host, empty) = mod.fetch_host(strided, cupy.zeros(0, dtype=cupy.int32))
    np.testing.assert_array_equal(host, [0.0, 2.0, 4.0, 6.0])
    assert empty.shape == (0,)


@requires_gpu
def test_device_index_selects_the_masked_rows():
    import cupy

    rows = cupy.arange(12).reshape(4, 3)
    idx = mod.device_index(np.array([False, True, False, True]))
    np.testing.assert_array_equal(rows.take(idx, axis=0).get(), [[3, 4, 5], [9, 10, 11]])


@requires_gpu
def test_pinned_empty_is_writable_and_shaped():
    buf = mod.pinned_empty((2, 3), np.uint8)
    buf[:] = 7
    assert buf.shape == (2, 3) and buf.dtype == np.uint8
    assert buf.flags.c_contiguous
    np.testing.assert_array_equal(buf, np.full((2, 3), 7, np.uint8))
