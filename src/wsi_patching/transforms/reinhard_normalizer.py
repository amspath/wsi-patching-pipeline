from typing import Any, Iterable, Tuple

from wsi_patching.backends.cupy_numpy import get_xp_backend
from wsi_patching.backends.pixel_ops import lab_affine_to_rgb, patch_mean_std, rgb_to_lab
from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import CollatedPatchBatch


class ReinhardNormalizer(Stage):
    """
    Per-patch Reinhard stain normalization in Lab space.

    Each incoming patch is shifted and scaled in Lab so that its per-patch
    (mean, std) matches a fixed target (lab_reference_mean, lab_reference_std).
    Operates on NHWC uint8 batches and stays on the pipeline backend (NumPy/CuPy).

    A patch with no variance has nothing to rescale and comes out flat at the
    reference mean.

    Reference stats define the target stain appearance and should be computed
    from tissue-only patches. Including background biases L high and a/b
    toward zero, which produces washed-out normalized output.

    Example of computing reference stats from a list of tissue-only RGB tensors
    of shape (3, H, W) with values in [0, 1]::

        def compute_lab_mean_std(tissue_rgb: list[torch.Tensor]):
            lab = torch.stack([rgb_to_lab(img) for img in tissue_rgb])
            mean = lab.mean(dim=(0, 2, 3)).numpy().astype(np.float32)
            std = lab.std(dim=(0, 2, 3)).numpy().astype(np.float32)
            return mean, std
    """

    def __init__(
        self,
        lab_reference_mean: Tuple[float, float, float] = (68.94, 29.76, -18.97),
        lab_reference_std: Tuple[float, float, float] = (11.52, 13.42, 8.59),
        apply_modified_reinhard: bool = False,
    ) -> None:
        """
        Args:
            lab_reference_mean: target Lab mean (L, a, b). L in [0, 100], a/b in
                ~[-128, 127]. Defaults are reasonable H&E values computed for kidney AUMC scans.
            lab_reference_std: target Lab std (L, a, b).
            apply_modified_reinhard: if True, scale L and shift a/b only when the
                source patch is less saturated than the reference.
        """
        self.lab_reference_mean = lab_reference_mean
        self.lab_reference_std = lab_reference_std
        self.apply_modified_reinhard = apply_modified_reinhard

        self._xp: Any = None
        self._ref_mean: Any = None
        self._ref_std: Any = None

        self.log.info(f"ReinhardNormalizer initialized (modified={apply_modified_reinhard})")

    def validate(self) -> None:
        self.ctx.require_key("use_gpu")

    def __call__(self, it: Iterable[CollatedPatchBatch]) -> Iterable[CollatedPatchBatch]:
        """
        Apply Reinhard normalization to each batch in the stream. Backend
        constants are allocated lazily on the first batch.

        Args:
            it: stream of CollatedPatchBatch with NHWC uint8 patches.

        Yields:
            Same batches with ``batch.patches`` replaced by the normalized NHWC uint8 array.
        """
        for batch in it:
            if len(batch.patches) == 0:
                continue

            if self._xp is None:
                self._xp = get_xp_backend(self.ctx["use_gpu"])
                self._ref_mean = self._xp.asarray(self.lab_reference_mean, dtype=self._xp.float32)
                self._ref_std = self._xp.asarray(self.lab_reference_std, dtype=self._xp.float32)

            patches = batch.patches  # NHWC uint8
            if patches.ndim != 4 or patches.shape[-1] != 3:
                raise ValueError(f"Expected NHWC with 3 channels, got {patches.shape}")
            if patches.dtype != self._xp.uint8:
                patches = patches.astype(self._xp.uint8, copy=False)

            lab = rgb_to_lab(patches, self._xp)
            mean, std = patch_mean_std(lab, self._xp)  # (N,3) each

            if not self.apply_modified_reinhard:
                center = mean
                scale = self._ref_std / (std + 1e-8)
                shift = self._xp.broadcast_to(self._ref_mean, mean.shape)
            else:
                # L is stretched only when the patch is flatter than the reference, and
                # a/b are re-centred only when it is not. Expressing both as one affine
                # keeps the decision on the device, where a mask would cost a sync.
                q = (self._ref_std[0] - std[:, 0]) / (self._ref_std[0] + 1e-8)
                q_mul = self._xp.where(q > 0, 1.0 + q, 1.05)
                flat = (q <= 0)[:, None]
                center = self._xp.concatenate([mean[:, :1], flat * mean[:, 1:]], axis=1)
                scale = self._xp.stack([q_mul, self._xp.ones_like(q_mul), self._xp.ones_like(q_mul)], axis=1)
                shift = self._xp.concatenate([mean[:, :1], flat * self._ref_mean[1:]], axis=1)

            batch.patches = lab_affine_to_rgb(lab, center, scale, shift, self._xp)

            self.log.debug(f"Normalized batch for wsi='{batch.wsi_id}' size={len(batch)}")
            yield batch
