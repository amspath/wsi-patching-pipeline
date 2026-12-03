"""GPU patching throughput alone, next to a busy model, and feeding one.

Reproduces https://github.com/amspath/wsi-patching-pipeline/issues/92. Three numbers:

  alone        the pipeline on its own
  loaded       the pipeline while a model saturates the GPU on its own stream
  consumed     the pipeline feeding a model one step per batch, as wsi-embed runs it

`consumed` sits between max(pipeline, model) with perfect overlap and their sum when
fully serial, so it says how much of the available overlap is realized.

Usage: python benchmarks/gpu_contention_bench.py [--slides N] [--size PX] [--workers N]
"""

import argparse
import statistics
import tempfile
import threading
import time
from pathlib import Path
from typing import Tuple

import cupy as cp
import numpy as np
import tifffile
import torch

from wsi_patching import OtsuFilter, PatchExtractor, PenArtifactFilter, WSIGrid
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.writers.stream_writers.stream_writer_base import StreamWriterBase

MODEL_DIM = 4096


def make_slides(d: Path, n: int, size: int) -> list[str]:
    """`n` symlinks to one synthetic slide with blob-shaped tissue on a bright background."""
    path = d / "slide.tif"
    if not path.exists():
        rng = np.random.default_rng(0)
        img = np.full((size, size, 3), 245, np.uint8)
        yy, xx = np.mgrid[:size, :size]
        for _ in range(12):
            cy, cx, r = *rng.uniform(size / 8, size - size / 8, 2), rng.uniform(size / 14, size / 6)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 < r**2
            img[m] = np.clip(rng.normal((200, 120, 170), 20, (int(m.sum()), 3)), 0, 255)
        with tifffile.TiffWriter(path, bigtiff=True) as tif:
            for lv in range(3):
                sub = img[:: 2**lv, :: 2**lv]
                tif.write(
                    sub,
                    tile=(256, 256),
                    photometric="rgb",
                    compression="deflate",
                    subfiletype=lv,
                    resolution=(2e4 / 2**lv, 2e4 / 2**lv),
                    resolutionunit="CENTIMETER",
                )
    for i in range(n):
        link = d / f"s{i}.tif"
        if not link.exists():
            link.symlink_to(path)
    return [str(d / f"s{i}.tif") for i in range(n)]


class Raw(StreamWriterBase):
    def stream(self, batch: CollatedPatchBatch):
        yield batch.patches


def build(slides: list[str]):
    return (
        WSIGrid(slides, resolution=0.5, unit="mpp", use_gpu=True)
        .then(PatchExtractor(tile_size=256, stride=256))
        .then(OtsuFilter(min_tissue_fraction=0.05))
        .then(PenArtifactFilter())
        .to(Raw())
    )


def model_step(weights: torch.Tensor, state: torch.Tensor, matmuls: int) -> torch.Tensor:
    """Stand-in for a ViT forward pass: a chain of fp16 matmuls."""
    for _ in range(matmuls):
        state = state @ weights
    return state


def pipe_seconds(slides: list[str], workers: int, consume=None) -> Tuple[float, int]:
    n = 0
    t = time.perf_counter()
    for batch in build(slides).stream(num_workers=workers):
        n += 1
        if consume is not None:
            consume(batch)
    cp.cuda.Device().synchronize()
    return time.perf_counter() - t, n


def saturate(stop: threading.Event, matmuls: int) -> None:
    """Keep the GPU busy from another thread, on its own non-blocking stream."""
    stream = torch.cuda.Stream()
    weights = torch.randn(MODEL_DIM, MODEL_DIM, device="cuda", dtype=torch.float16)
    with torch.cuda.stream(stream):
        state = torch.zeros_like(weights)
        while not stop.is_set():
            state = model_step(weights, state, matmuls)
            stream.synchronize()


def median(f, repeats: int) -> float:
    return statistics.median(f()[0] for _ in range(repeats))


def model_step_seconds(matmuls: int) -> float:
    """Wall time of one model step on an idle GPU."""
    weights = torch.randn(MODEL_DIM, MODEL_DIM, device="cuda", dtype=torch.float16)
    state = torch.zeros_like(weights)
    for _ in range(3):
        state = model_step(weights, state, matmuls)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        state = model_step(weights, state, matmuls)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", type=int, default=8)
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--matmuls", type=int, default=8, help=f"{MODEL_DIM}^2 fp16 matmuls per model step")
    ap.add_argument("--slide-dir", type=Path, help="reuse (and keep) generated slides here")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        d = args.slide_dir or Path(tmp)
        d.mkdir(parents=True, exist_ok=True)
        slides = make_slides(d, args.slides, args.size)
        pipe_seconds(slides, args.workers)  # warm up kernels, caches and the CUDA context

        alone = median(lambda: pipe_seconds(slides, args.workers), args.repeats)

        stop = threading.Event()
        load = threading.Thread(target=saturate, args=(stop, args.matmuls))
        load.start()
        try:
            loaded = median(lambda: pipe_seconds(slides, args.workers), args.repeats)
        finally:
            stop.set()
            load.join()

        step = model_step_seconds(args.matmuls)
        stream = torch.cuda.Stream()
        weights = torch.randn(MODEL_DIM, MODEL_DIM, device="cuda", dtype=torch.float16)
        state = torch.zeros_like(weights)
        batches = 0

        def consume(_batch):
            """One forward pass per batch, waited for as a real consumer would."""
            nonlocal state, batches
            batches += 1
            with torch.cuda.stream(stream):
                state = model_step(weights, state, args.matmuls)
            stream.synchronize()

        pipe_seconds(slides, args.workers, consume)  # warm up the model's allocator too
        batches = 0
        consumed = median(lambda: pipe_seconds(slides, args.workers, consume), args.repeats)
        model = step * batches / args.repeats

    print(f"{torch.cuda.get_device_name()}, {args.slides} slides of {args.size}px, {args.workers} workers")
    print(f"  alone    {alone:5.2f}s")
    print(f"  loaded   {loaded:5.2f}s  ({loaded / alone - 1:+.0%} vs alone)")
    print(
        f"  consumed {consumed:5.2f}s  (model alone {model:.2f}s; overlapped {max(alone, model):.2f}s, "
        f"serial {alone + model:.2f}s)"
    )


if __name__ == "__main__":
    main()
