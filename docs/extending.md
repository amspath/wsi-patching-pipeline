# Extending

All base classes and relevant types are importable from `wsi_patching.custom_component`.

```python
from wsi_patching.custom_component import (
    Stage,
    StreamWriterBase,
    MaterializeWriterBase,
    PipelineContext,
    # types you may need for annotations:
    CollatedPatchBatch,
    EncodedCollatedPatchBatch,
    Slide,
    SlideWithROIs,
)
```

---

## Custom Stage

A `Stage` is a callable that accepts an iterable and yields transformed items. Implement it as a generator.

```python
from typing import Iterable
from wsi_patching.custom_component import Stage, PipelineContext, CollatedPatchBatch

class MyFilter(Stage):
    input_type = CollatedPatchBatch   # checked against the preceding stage's output_type
    output_type = CollatedPatchBatch  # checked against the succeeding stage's input_type

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def export_context(self, ctx: PipelineContext) -> None:
        # Optional: write values that other stages may need
        ctx["my_filter_threshold"] = self.threshold

    def validate(self) -> None:
        # Optional: assert preconditions using the fully-populated context
        self.ctx.require_key("use_gpu")  # raises KeyError with a clear message if missing

    def __call__(self, it: Iterable[CollatedPatchBatch]) -> Iterable[CollatedPatchBatch]:
        for batch in it:
            filtered = self._apply(batch)
            if filtered is not None:
                yield filtered

    def _apply(self, batch: CollatedPatchBatch):
        ...
```

**Key rules:**

- `input_type` and `output_type` are class attributes used for preflight type checking. Set them to the exact types from `wsi_patching.custom_component` (or `object` to opt out of checking).
- `export_context` and `validate` are optional — omit them if you have nothing to export or validate.
- `validate` runs after the full context is populated, so `self.ctx["key"]` is safe to read there.
- The `__call__` method **must be a generator** (use `yield`). Do not return a list.

---

## Custom StreamWriter

Implement `stream()` as a generator that yields whatever your downstream consumer expects.

```python
from typing import Any, Iterator
from wsi_patching.custom_component import StreamWriterBase, CollatedPatchBatch

class MyStreamWriter(StreamWriterBase):
    input_type = CollatedPatchBatch

    def stream(self, batch: CollatedPatchBatch) -> Iterator[tuple[str, Any]]:
        # Called once per batch produced by the pipeline
        yield batch.wsi_id, batch.patches
```

`stream()` is called once per queue item. The pipeline handles threading and queue management; you only need to focus on the transformation.

Override `on_slide_end(wsi_id)` to act when a slide is done. It is called once per slide, after that slide's last batch, and anything it yields is streamed like `stream()` output. The default does nothing.

Override `on_slide_failed(wsi_id, error)` to act when a producer fails on a slide. It is called instead of `on_slide_end` for that slide. Batches of that slide that were already streamed stay streamed. With `gracefully_handle_producer_errors=True` the other slides keep going. The default does nothing.

---

## Custom MaterializeWriter

Implement `open()`, `write()`, and `close()` — called once, repeatedly, and once respectively.

```python
import csv
from typing import Any, Optional
from wsi_patching.custom_component import MaterializeWriterBase, CollatedPatchBatch

class CsvWriter(MaterializeWriterBase):
    input_type = CollatedPatchBatch

    def __init__(self, path: str):
        super().__init__()
        self.path = path
        self._file = None
        self._writer = None

    def open(self) -> None:
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["wsi_id", "x", "y"])

    def write(self, batch: CollatedPatchBatch) -> None:
        for coord in batch.coords:
            self._writer.writerow([batch.wsi_id, coord[0], coord[1]])

    def close(self) -> None:
        if self._file:
            self._file.close()

    def get_output(self) -> Optional[str]:
        # Optional: return something after materialization completes
        return self.path
```

!!! note
    `close()` is always called, even if an error occurred during `write()`. Use it for cleanup (closing file handles, flushing buffers).

---

## Profiling your component

With `profile=True`, the pipeline times every stage for you, custom stages included. Each stage's row holds its own time, not the time of the stages it pulls from. You do not need to add anything to show up in the profile.

To time a part of a stage, add your own row with the built-in profiler:

```python
import time
from typing import Iterable
from wsi_patching.custom_component import Stage, CollatedPatchBatch

class MyStage(Stage):
    input_type = CollatedPatchBatch
    output_type = CollatedPatchBatch

    def __call__(self, it: Iterable[CollatedPatchBatch]) -> Iterable[CollatedPatchBatch]:
        prof = self.get_current_profiler()  # None outside a producer
        for batch in it:
            t0 = time.perf_counter()
            result = self._process(batch)
            if prof:
                prof.add_time("MyStage.process", time.perf_counter() - t0, yielded=result is not None)
            if result is not None:
                yield result
```

- `yielded=True` means this timing window produced output. `yielded=False` means it filtered the item.
- The profiler is per slide and per thread. The pipeline aggregates the results.
- When `profile=False`, `add_time` does nothing. `get_current_profiler()` returns `None` when the stage runs outside a producer, so guard with `if prof:`.

---

## Type flow

The pipeline validates that each stage's `output_type` is a subclass of the next stage's `input_type`. This check runs at pipeline construction (in `.then()` and `.to()`), not at run time.

```
WSIGrid          → output_type = Slide
AttachROIs       → input_type  = Slide,          output_type = SlideWithROIs
PatchExtractor   → input_type  = SlideWithROIs,  output_type = CollatedPatchBatch
PNGEncoder       → input_type  = CollatedPatchBatch, output_type = EncodedCollatedPatchBatch
WebDatasetWriter → input_type  = EncodedCollatedPatchBatch
```

Set `input_type = object` or `output_type = object` on your custom component to opt out of the check for that boundary.

Unset, they are read off the annotations on `__call__` (for a stage) or `write`/`stream` (for a writer), and forward references are resolved against the module the component is defined in. So `from __future__ import annotations` is fine. A name that module cannot reach stays unresolved, and the preflight says so instead of reporting a mismatch between a class and its own name.
