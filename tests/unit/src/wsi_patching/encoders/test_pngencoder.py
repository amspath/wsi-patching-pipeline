import io

import numpy as np
from PIL import Image

from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.encoders.pngencoder import PNGEncoder


def _batch(patches, use_gpu: bool) -> CollatedPatchBatch:
    return CollatedPatchBatch(
        patches=patches,
        wsi_id="test",
        coords=np.zeros((len(patches), 2), dtype=np.int64),
        use_gpu=use_gpu,
        wsi_dims=(1024, 1024),
    )


def _decode(encoded):
    return np.stack([np.asarray(Image.open(io.BytesIO(b))) for b in encoded])


def test_encodes_every_patch_losslessly():
    patches = np.random.default_rng(0).integers(0, 256, (5, 8, 8, 3), dtype=np.uint8)
    (out,) = list(PNGEncoder()(iter([_batch(patches, False)])))
    assert len(out.encoded_patches) == 5
    np.testing.assert_array_equal(_decode(out.encoded_patches), patches)


def test_a_device_batch_encodes_to_the_same_bytes(gpu):
    patches = np.random.default_rng(1).integers(0, 256, (5, 8, 8, 3), dtype=np.uint8)
    (host,) = list(PNGEncoder()(iter([_batch(patches, False)])))
    (device,) = list(PNGEncoder()(iter([_batch(gpu.asarray(patches), True)])))
    assert device.encoded_patches == host.encoded_patches
