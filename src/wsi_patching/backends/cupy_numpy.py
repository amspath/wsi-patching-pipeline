from __future__ import annotations

from typing import TYPE_CHECKING, Tuple, Union

try:
    import cupy as cp

    _cupy_available = True
except ImportError:
    _cupy_available = False

if TYPE_CHECKING:
    import torch

import numpy as np


def validate_xp_backend(use_gpu: bool) -> None:
    if use_gpu and not _cupy_available:
        raise ImportError("CuPy is not available. Please install CuPy to use GPU backend.")


def ensure_numpy(arr: Union[np.ndarray, "cp.ndarray"]) -> np.ndarray:
    """Ensure the input array is a NumPy ndarray. If it's a CuPy array, convert it to NumPy."""
    if _cupy_available and isinstance(arr, cp.ndarray):
        return arr.get()
    elif isinstance(arr, np.ndarray):
        return arr
    else:
        raise TypeError(f"Input must be a numpy.ndarray or cupy.ndarray, got {type(arr)}")


def ensure_cupy(arr: Union[np.ndarray, "cp.ndarray"]) -> "cp.ndarray":
    """Ensure the input array is a CuPy ndarray. If it's a NumPy array, convert it to CuPy."""
    if not _cupy_available:
        raise ImportError("CuPy is not available. Please install CuPy to use this function.")
    if isinstance(arr, np.ndarray):
        return cp.asarray(arr)
    elif isinstance(arr, cp.ndarray):
        return arr
    else:
        raise TypeError(f"Input must be a numpy.ndarray or cupy.ndarray, got {type(arr)}")


def pinned_empty(shape, dtype) -> np.ndarray:
    """Uninitialized page-locked host array, so copies to and from it can be asynchronous."""
    if not _cupy_available:
        raise ImportError("CuPy is not available. Please install CuPy to use this function.")
    n = 1
    for d in shape:
        n *= int(d)
    if n == 0:
        return np.empty(shape, dtype)
    return np.frombuffer(cp.cuda.alloc_pinned_memory(n * np.dtype(dtype).itemsize), dtype, n).reshape(shape)


def fetch_host(*arrays: Union[np.ndarray, "cp.ndarray"], copy: bool = True) -> Tuple[np.ndarray, ...]:
    """Copy device arrays to the host under a single stream synchronization.

    Every separate `.get()` waits for the device on its own, and each of those waits
    queues behind whatever else is running on the GPU. Batching a stage's copies into
    one wait is what keeps a GPU filter cheap next to a busy model. Arrays already on
    the host are returned unchanged.

    The copies land in page-locked memory, which is a limited resource, so by default
    the results are copied out of it before returning. Pass `copy=False` for an array
    whose contents are consumed and dropped right away, to skip that second copy.
    """
    if not any(is_cupy(a) for a in arrays):
        return arrays
    staged = []
    for a in arrays:
        if not is_cupy(a):
            staged.append((None, a))
            continue
        # Hold the contiguous source until the sync: its copy is still in flight.
        src = cp.ascontiguousarray(a)
        host = pinned_empty(src.shape, src.dtype)
        src.get(out=host, blocking=False)
        staged.append((src, host))
    cp.cuda.get_current_stream().synchronize()
    return tuple(host if src is None or not copy else host.copy() for src, host in staged)


def device_index(mask: np.ndarray) -> "cp.ndarray":
    """Device row indices for a host boolean mask.

    Indexing a CuPy array with a device boolean mask has to count its True values on
    the device first, which costs a synchronization. Integer indices do not.
    """
    return ensure_cupy(np.flatnonzero(mask))


def is_cupy(arr: object) -> bool:
    """Check if the given array is a CuPy ndarray."""
    return _cupy_available and isinstance(arr, cp.ndarray)


def ensure_array_matches_use_gpu(
    arr: Union[np.ndarray, "cp.ndarray"], use_gpu: bool
) -> Union[np.ndarray, "cp.ndarray"]:
    """Ensure that the array type matches the use_gpu flag. Convert if necessary."""
    if use_gpu:
        return ensure_cupy(arr)
    else:
        return ensure_numpy(arr)


def get_xp_backend(use_gpu: bool):
    """Return either numpy or cupy to use as 'xp.asarray', etc."""
    if use_gpu:
        if not _cupy_available:
            raise ImportError("CuPy is not available. Please install CuPy to use GPU backend.")
        return cp
    else:
        return np


def xp_from_tensor(t: torch.Tensor, use_gpu: bool):
    """Convert a Torch tensor to either a NumPy or CuPy array, depending on use_gpu."""
    try:
        import torch  # noqa: F401
    except ImportError:
        raise ImportError("torch is required to use xp_from_tensor. Install it with: pip install wsi-patching[gpu]")
    detached = t.detach()
    if use_gpu:
        return cp.from_dlpack(detached)
    else:
        return detached.cpu().numpy()
