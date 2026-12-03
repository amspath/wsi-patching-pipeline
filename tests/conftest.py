import pytest


@pytest.fixture(scope="session")
def gpu():
    """The CuPy module, skipping the test when there is no usable device."""
    try:
        import cupy

        cupy.zeros(1).sum()
    except Exception:
        pytest.skip("needs CuPy and a CUDA device")
    return cupy
