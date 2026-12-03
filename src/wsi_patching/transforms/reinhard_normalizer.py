from functools import lru_cache
from typing import Any, Iterable, Tuple

import numpy as np

from wsi_patching.backends.cupy_numpy import get_xp_backend, is_cupy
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


# sRGB <-> CIE XYZ under a D65 white point, matching skimage's matrices.
RGB_TO_XYZ = ((0.412453, 0.357580, 0.180423), (0.212671, 0.715160, 0.072169), (0.019334, 0.119193, 0.950227))
XYZ_TO_RGB = (
    (3.2404813432005266, -1.5371515162713185, -0.4985363261688878),
    (-0.9692549499965682, 1.8759900014898907, 0.0415559265582928),
    (0.0556466391351772, -0.2040413383665112, 1.0573110696453443),
)
D65_WHITE = (0.95047, 1.0, 1.08883)


def _c_floats(values) -> str:
    return ", ".join(f"{v}f" for v in values)


@lru_cache(maxsize=2)
def _srgb_to_linear_lut(gpu: bool):
    """sRGB -> linear for every uint8 level. The forward transfer function is a `pow`
    over three channels of every pixel; off a 256-entry table it is a lookup."""
    v = np.arange(256, dtype=np.float64) / 255.0
    lut = np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92).astype(np.float32)
    if not gpu:
        return lut
    import cupy as cp

    return cp.asarray(lut)


@lru_cache(maxsize=1)
def _rgb_to_lab_kernel():
    import cupy as cp

    flat = _c_floats(v for row in RGB_TO_XYZ for v in row)
    return cp.ElementwiseKernel(
        "raw uint8 rgb, raw float32 lut",
        "raw float32 lab",
        f"""
        const float m[9] = {{{flat}}};
        const float white[3] = {{{_c_floats(D65_WHITE)}}};

        float lin[3];
        for (int c = 0; c < 3; ++c) lin[c] = lut[rgb[i * 3 + c]];
        float f[3];
        for (int c = 0; c < 3; ++c) {{
            float v = (m[c * 3] * lin[0] + m[c * 3 + 1] * lin[1] + m[c * 3 + 2] * lin[2]) / white[c];
            f[c] = v > 0.008856f ? powf(v, 1.0f / 3.0f) : 7.787f * v + 4.0f / 29.0f;
        }}
        lab[i * 3] = 116.0f * f[1] - 16.0f;
        lab[i * 3 + 1] = 500.0f * (f[0] - f[1]);
        lab[i * 3 + 2] = 200.0f * (f[1] - f[2]);
        """,
        "wsi_rgb_to_lab",
    )


@lru_cache(maxsize=1)
def _lab_affine_to_rgb_kernel():
    import cupy as cp

    flat = _c_floats(v for row in XYZ_TO_RGB for v in row)
    return cp.ElementwiseKernel(
        "raw float32 lab, raw float32 center, raw float32 scale, raw float32 shift, int64 n_pixels",
        "raw uint8 rgb",
        f"""
        const float m[9] = {{{flat}}};
        const float white[3] = {{{_c_floats(D65_WHITE)}}};
        const long long p = (i / n_pixels) * 3;

        const float lum = (lab[i * 3] - center[p]) * scale[p] + shift[p];
        const float fy = (lum + 16.0f) / 116.0f;
        float f[3] = {{
            ((lab[i * 3 + 1] - center[p + 1]) * scale[p + 1] + shift[p + 1]) / 500.0f + fy,
            fy,
            fy - ((lab[i * 3 + 2] - center[p + 2]) * scale[p + 2] + shift[p + 2]) / 200.0f,
        }};
        f[2] = f[2] < 0.0f ? 0.0f : f[2];

        float xyz[3];
        for (int c = 0; c < 3; ++c) {{
            float v = f[c] > 0.2068966f ? f[c] * f[c] * f[c] : (f[c] - 4.0f / 29.0f) / 7.787f;
            xyz[c] = v * white[c];
        }}
        for (int c = 0; c < 3; ++c) {{
            float v = m[c * 3] * xyz[0] + m[c * 3 + 1] * xyz[1] + m[c * 3 + 2] * xyz[2];
            v = v > 0.0031308f ? 1.055f * powf(v, 1.0f / 2.4f) - 0.055f : 12.92f * v;
            v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            rgb[i * 3 + c] = (unsigned char)rintf(v * 255.0f);
        }}
        """,
        "wsi_lab_affine_to_rgb",
    )


def rgb_to_lab(patches, xp):
    """Convert (B,H,W,3) uint8 patches to CIE Lab float32, same layout.

    L is in [0,100] and a/b in about [-128,127].
    """
    if is_cupy(patches):
        import cupy as cp

        lab = cp.empty(patches.shape, dtype=cp.float32)
        _rgb_to_lab_kernel()(cp.ascontiguousarray(patches), _srgb_to_linear_lut(True), lab, size=lab.size // 3)
        return lab

    lin = _srgb_to_linear_lut(False)[patches]
    xyz = (lin @ xp.asarray(RGB_TO_XYZ, dtype=xp.float32).T) / xp.asarray(D65_WHITE, dtype=xp.float32)
    f = xp.where(xyz > 0.008856, xp.clip(xyz, 0.008856, None) ** (1.0 / 3.0), 7.787 * xyz + 4.0 / 29.0)
    return xp.stack(
        [116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1
    ).astype(xp.float32)


def lab_affine_to_rgb(lab, center, scale, shift, xp):
    """Recentre and rescale each patch's Lab channels, then convert back to (B,H,W,3) uint8.

    `center`, `scale` and `shift` are (B,3): channel `c` of patch `b` becomes
    `(lab[b,...,c] - center[b,c]) * scale[b,c] + shift[b,c]`. Subtracting the centre
    before scaling is what keeps the result exact for a near-uniform patch, whose
    scale runs away. Out-of-gamut results are clipped.
    """
    if is_cupy(lab):
        import cupy as cp

        rgb = cp.empty(lab.shape, dtype=cp.uint8)
        _lab_affine_to_rgb_kernel()(
            cp.ascontiguousarray(lab),
            cp.ascontiguousarray(center, dtype=cp.float32),
            cp.ascontiguousarray(scale, dtype=cp.float32),
            cp.ascontiguousarray(shift, dtype=cp.float32),
            np.int64(lab.size // (3 * lab.shape[0])),
            rgb,
            size=lab.size // 3,
        )
        return rgb

    lab = (lab - center[:, None, None, :]) * scale[:, None, None, :] + shift[:, None, None, :]
    fy = (lab[..., 0] + 16.0) / 116.0
    f = xp.stack([lab[..., 1] / 500.0 + fy, fy, xp.clip(fy - lab[..., 2] / 200.0, 0.0, None)], axis=-1)
    xyz = xp.where(f > 0.2068966, f * f * f, (f - 4.0 / 29.0) / 7.787) * xp.asarray(D65_WHITE, dtype=xp.float32)
    lin = xyz @ xp.asarray(XYZ_TO_RGB, dtype=xp.float32).T
    srgb = xp.where(lin > 0.0031308, 1.055 * xp.clip(lin, 0.0031308, None) ** (1 / 2.4) - 0.055, 12.92 * lin)
    return xp.round(xp.clip(srgb, 0.0, 1.0) * 255.0).astype(xp.uint8)


def patch_mean_std(x, xp):
    """Per-patch mean and sample standard deviation of (B,H,W,C), as two (B,C) arrays.

    Accumulated in double, because a stage that divides by a patch's standard
    deviation needs a flat patch to come out at exactly zero rather than at float32
    noise. On the host the reduction also runs along the contiguous axes: reducing
    over the interleaved channel axis is several times slower there.
    """
    if is_cupy(x):
        mean = x.mean(axis=(1, 2), dtype=xp.float64)
        return mean.astype(x.dtype), x.std(axis=(1, 2), ddof=1, dtype=xp.float64).astype(x.dtype)

    n = x.shape[1] * x.shape[2]
    total = x.sum(axis=1, dtype=xp.float64).sum(axis=1)
    mean = total / n
    var = xp.clip((xp.einsum("bhwc,bhwc->bc", x, x, dtype=xp.float64) - total * mean) / (n - 1), 0.0, None)
    return mean.astype(x.dtype), xp.sqrt(var).astype(x.dtype)
