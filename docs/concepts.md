# Concepts

## Pipeline builder

Pipelines are built with a fluent API:

```python
pipeline = (
    WSIGrid(...)          # source stage
    .then(AttachROIs(...))
    .then(PatchExtractor(...))
    .then(PNGEncoder())   # optional intermediate stages
    .to(WebDatasetWriter(...))  # sink
)
```

Each `.then()` call returns a new `Pipeline` object with the stage appended. `.to()` attaches the writer and seals the pipeline. **Type compatibility between consecutive stages is checked at construction time**, not at run time. Each `Stage` subclass declares `input_type` and `output_type` as class attributes; the pipeline raises a `TypeError` immediately if any adjacent pair is incompatible.

You cannot add stages after `.to()` — the writer is always the last element.

---

## Threading model

Running a pipeline spawns three categories of threads:

```
┌────────────────────────────────────────────────────────┐
│  Supervisor thread                                     │
│  - tracks which slides are done                        │
│  - spawns new producer threads as capacity frees up    │
└────────────┬───────────────────────────────────────────┘
             │ spawns up to num_workers threads
  ┌──────────▼──────────┐  ┌──────────────────────┐
  │ Producer (slide A)  │  │ Producer (slide B)   │  ...
  │ runs all stages     │  │ runs all stages      │
  └──────────┬──────────┘  └──────────┬───────────┘
             │                        │
             └──────────┬─────────────┘
                        │ bounded Queue
                        │ maxsize = writer_prefetch_factor * num_workers
             ┌──────────▼──────────┐
             │ Writer              │
             │ .stream()  → generator in caller's thread  │
             │ .materialize() → dedicated writer thread   │
             └─────────────────────┘
```

- **Producer threads** each run an independent copy of the full stage chain for one slide. When a producer finishes a slide it puts an `EndOfStream(wsi_id)` sentinel on the queue to signal the slide boundary. Stream writers receive it through `on_slide_end(wsi_id)`. If the producer fails, it puts a `SlideFailed(wsi_id, error)` instead, which stream writers receive through `on_slide_failed(wsi_id, error)`. The supervisor then spawns a new producer for the next pending slide.
- **The queue** is bounded (`maxsize = writer_prefetch_factor × num_workers`, default 8). This provides natural backpressure: producers block when the writer is slow rather than accumulating unbounded memory.
- **`EndOfQueue`** is put onto the queue once all slides are done, signalling the writer to stop.
- In **`.stream()` mode** the writer runs as a generator in the caller's thread — each iteration of `for wsi_id, images, ... in p.stream()` drives the writer forward.
- In **`.materialize()` mode** the writer runs in a dedicated thread and the call blocks until all slides complete.

---

## PipelineContext

`PipelineContext` is a shared key-value store (dict-like) that stages use to communicate configuration values without tight coupling.

**Lifecycle:**

1. Before the pipeline starts, `export_context(ctx)` is called on every stage in order. Each stage writes its own keys (e.g. `WSIGrid` writes `ctx["tile_size"]`, `ctx["use_gpu"]`, etc.).
2. Then `attach_context(ctx)` is called on every stage, making the fully-populated context available as `self.ctx`.
3. Then `validate()` is called on every stage so each can assert required keys exist and check cross-stage constraints.

Because `export_context` runs before `validate`, a downstream stage can safely call `self.ctx.require_key("tile_size")` in its `validate()` and be guaranteed the key was set by an upstream stage.

```python
def export_context(self, ctx: PipelineContext) -> None:
    ctx["my_param"] = self.my_param

def validate(self) -> None:
    self.ctx.require_key("use_gpu")  # raises KeyError with a clear message if missing
```

---

## Resolution and fallback modes

`WSIGrid` takes a `resolution` + `unit` pair to select which pyramid level to read from:

| `unit` | `resolution` meaning |
|---|---|
| `"level"` | Pyramid level index (0 = full resolution) |
| `"mpp"` | Microns per pixel |
| `"downsample"` | Downsample factor relative to level 0 |

If the slide does not have an exact match for the requested resolution, `fallback_mode` controls what happens:

| `fallback_mode` | Behaviour |
|---|---|
| `"error"` | Raises an error if no exact match |
| `"nearest"` *(default)* | Picks the closest available level, provided it is within `max_relative_deviation` of the request |
| `"floor"` | Picks the highest resolution level that is ≤ the request |
| `"ceil"` | Picks the lowest resolution level that is ≥ the request |
| `"resample"` | Reads from a finer level, then downsamples with `cv2.resize` to hit the exact target. Not valid with `unit="level"`. |

`max_relative_deviation` guards `fallback_mode="nearest"`: if the closest level deviates from the requested resolution by more than this fraction (default `0.05`, i.e. 5%), an error is raised instead of silently patching at the wrong resolution. Pass `None` to disable the check. The other fallback modes ignore it.

`resample_interpolation` controls the interpolation method when `fallback_mode="resample"` (default `"lanczos"`; options: `"nearest"`, `"linear"`, `"cubic"`, `"area"`, `"lanczos"`).

---

## Profiling

Enable profiling by passing `profile=True` to `.stream()` or `.materialize()`. After the pipeline completes, call `.print_profile()` or `.get_profile()`:

```python
p.materialize(num_workers=4, profile=True)
p.print_profile()
```

Output:

```
=== Pipeline Profile (isolated timings only) ===
Stage                              Yields     Wall (s)   Avg (ms/yield)
PatchExtractor                         10        3.215          321.500
PNGEncoder                             10        1.540          154.000
WSIGrid                                 2        0.004            2.000

--- Per slide breakdown ---
[slide_a]
  PatchExtractor               yields=     5 wall=   1.604s avg= 320.800ms
  PNGEncoder                   yields=     5 wall=   0.762s avg= 152.400ms
  WSIGrid                      yields=     1 wall=   0.002s avg=   2.000ms
[slide_b]
  PatchExtractor               yields=     5 wall=   1.611s avg= 322.200ms
  PNGEncoder                   yields=     5 wall=   0.778s avg= 155.600ms
  WSIGrid                      yields=     1 wall=   0.002s avg=   2.000ms
```

The pipeline times every stage on its own: each stage's time excludes the stages it pulls from. A stage yields once per output item, so for batch stages `Yields` counts batches. On a GPU run the profiler waits for the producer's CUDA stream after each pull, so GPU work counts against the stage that launched it. That wait slows the run, so profile separately from timed runs. See [Extending — Profiling](extending.md#profiling-your-component) to time a part of a custom stage.

---

## Sharing the GPU with a model

A `use_gpu=True` pipeline is built to run next to a model on the same device: patch and
filter on one side, inference on the other. Two things make that work.

**Each producer gets its own CUDA stream.** On the legacy default stream a producer's
kernels are ordered against every other blocking stream in the process, so a model
sharing the device stalls the patching between batches. Producers instead run on a
non-blocking stream at the highest priority the device offers, which lets the GPU
interleave patching with inference and gets patching's small kernels in ahead of a
model's long ones. Nothing to configure: it happens whenever `use_gpu=True`.

**Each batch carries the point in that stream where its patches are complete.** Because
producers are on their own stream, nothing a consumer does is ordered after them until
it waits. Writers wait for you before calling `stream()` or `write()`. By default they
wait on the host. A custom writer that runs its own GPU work can set `consumer_stream`
to wait on the GPU instead, which leaves the host free:

```python
class Embed(StreamWriterBase):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.consumer_stream = torch.cuda.current_stream()  # no host sync

    def stream(self, batch: CollatedPatchBatch):
        yield self.model(torch.as_tensor(batch.patches).permute(0, 3, 1, 2).float())
```

Work you queue on any other stream must wait on `consumer_stream` itself.
`consumer_stream` and `batch.wait_ready(stream)` take a CuPy stream, anything following
the CUDA stream protocol (a `torch.cuda.Stream`), or a raw stream pointer; with no stream
the calling thread blocks instead. It is a no-op on CPU pipelines, where
`batch.ready_event` is `None`.

A stage *inside* the pipeline needs none of this. Stages run in the producer thread, and
torch is pointed at the producer's stream for the duration, so a model used as a filter
(`CellVitTissueClassifierFilter`, say) is ordered against the patching automatically and
inherits its priority.

!!! tip "Measuring it"
    `benchmarks/gpu_contention_bench.py` times patching on its own, next to a model that
    saturates the GPU, and feeding a model one forward pass per batch. Run it after
    changing anything on the GPU path.

### What costs throughput

Every device-to-host copy waits for the GPU, and that wait queues behind whatever else
is running, so syncs -- not copies -- are what a busy device makes expensive. The
built-in GPU stages keep to one wait per batch: they compute every statistic, then fetch
them together with `fetch_host`. Custom stages should do the same.

```python
from wsi_patching.backends.cupy_numpy import fetch_host

score = ...          # (B,) on the device
keep = score >= self.threshold
score, keep = fetch_host(score, keep)       # one wait, not two
batch.add_meta_column("score", score)
batch.filter_on_mask(keep)
```

`filter_on_mask` takes a host mask and returns immediately when it keeps everything, so
a filter that drops nothing costs nothing.

Keep per-pixel work in a single pass as well. Written as array expressions, a per-pixel
formula allocates and re-reads a whole batch-sized temporary per step, which moves an
order of magnitude more memory than the patches themselves and leaves that much more work
to contend with. Every built-in stage that touches pixels does it in one fused kernel
instead, each next to the stage that uses it: the per-patch histogram in `OtsuFilter`, the
LUT lookup in `PenArtifactFilter`, the sRGB/Lab round trip in `ReinhardNormalizer`, the
stain projection in `MacenkoNormalizer`. `wsi_patching.backends.pixel_ops` holds the two
that more than one stage shares, grayscale conversion and per-patch min/max. Read any of
them for the pattern before writing array expressions over patches.

A stage that hands patches to host code needs the same discipline in reverse. `PNGEncoder`
fetches the whole batch once and encodes from the host copy; fetching per patch instead
would wait on the device once per patch, from every worker thread.
