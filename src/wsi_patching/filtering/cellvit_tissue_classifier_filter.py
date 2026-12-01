from pathlib import Path
from typing import Iterable, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torchvision.models import mobilenet_v3_small
except ImportError as e:
    raise ImportError(
        "CellVitTissueClassifierFilter requires torch and torchvision. Install them with: pip install wsi-patching[gpu]"
    ) from e

from importlib.resources import as_file, files

from wsi_patching.backends.torch_device import get_torch_device
from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import CollatedPatchBatch


class CellVitTissueClassifierFilter(Stage):
    """
    Tissue classifier Stage using a MobileNetV3-small checkpoint:
      - Expects checkpoint with key "model_state_dict"
      - Class 0 is considered 'tissue' (kept); others are filtered out
      - Adds per-patch predictions & probabilities to batch.meta
    """

    def __init__(self, model_file_path: Union[str, Path]):
        self.model_train_size = 224

        self.model: Union[nn.Module, None] = None

        # ImageNet normalization (shape [1,3,1,1] to broadcast)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        self._ckpt_resource = files("wsi_patching").joinpath(str(model_file_path))

    def validate(self):
        # Use ctx['use_gpu'] if provided by the pipeline, else prefer_gpu
        self.ctx.require_key("use_gpu")
        self.ctx.require_key("tile_size")

        self._device = get_torch_device(self.ctx["use_gpu"])

        if self.ctx["tile_size"] < 32:
            self.log.warning(
                "The tissue classifier was not trained on very small patches (<32px). Results may be poor."
            )

    def __call__(self, it: Iterable[CollatedPatchBatch]) -> Iterable[CollatedPatchBatch]:
        self._lazy_load()

        for collated_patch_batch in it:
            patches = collated_patch_batch.patches  # (N,H,W,C) uint8, np or cp
            if len(patches) == 0:
                continue

            with torch.inference_mode():
                assert self.model is not None
                probs = torch.softmax(self.model(self._preprocess_batch(patches)), dim=1)  # (N,4)

            # One host transfer: the class decision rides along with the probabilities.
            probs_np = probs.cpu().numpy()
            keep_mask = probs_np.argmax(axis=1) == 0  # class 0 == tissue -> keep

            collated_patch_batch.add_meta_column("cellvit_tissue_classifier_probs", np.round(probs_np, 2))
            collated_patch_batch.filter_on_mask(keep_mask)

            self.log.info(
                f"Yielding: wsi={collated_patch_batch.wsi_id} in={len(patches)} "
                f"kept={len(collated_patch_batch.patches)}"
            )
            yield collated_patch_batch

    def _preprocess_batch(self, batch_imgs: np.ndarray) -> torch.Tensor:
        """
        batch_imgs: uint8 (B,H,W,C) NumPy or CuPy; a CuPy batch is read in place on the device
        returns: float32 (B,3,S,S) Torch tensor on self._device
        """
        t = torch.as_tensor(batch_imgs).to(self._device, non_blocking=True)
        t = t.permute(0, 3, 1, 2).float() / 255.0  # (B,3,H,W)
        t = (t - self.mean) / self.std
        return t

    def _lazy_load(self):
        if self.model is not None:
            return

        model = mobilenet_v3_small(weights=None)

        # Replace classifier head to 4 classes
        if isinstance(model.classifier[-1], nn.Linear):
            in_features = model.classifier[-1].in_features
        else:
            # MobileNetV3 small's last layer is Linear(1024, 1000) by default
            in_features = 1024
        model.classifier[-1] = nn.Linear(in_features, 4)

        # Get a real filesystem path (works even if package is in a zip)
        with as_file(self._ckpt_resource) as ckpt_path:
            checkpoint = torch.load(ckpt_path, map_location=self._device)

        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state, strict=True)
        self.model = model.to(self._device).eval()

        # Move normalization buffers
        self.mean = self.mean.to(self._device)
        self.std = self.std.to(self._device)

        self.log.info(f"Loaded checkpoint to {self._device}")
