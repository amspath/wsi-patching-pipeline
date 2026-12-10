[![Unit tests](https://github.com/amspath/wsi-patching-pipeline/actions/workflows/unit_tests.yaml/badge.svg)](https://github.com/amspath/wsi-patching-pipeline/actions/workflows/unit_tests.yaml)
[![Integration tests](https://github.com/amspath/wsi-patching-pipeline/actions/workflows/integration_tests.yaml/badge.svg)](https://github.com/amspath/wsi-patching-pipeline/actions/workflows/integration_tests.yaml)

# wsi-patching-pipeline
A pragmatic pipeline for streaming whole-slide image (WSI) patches with region prefetch, per-WSI multiprocessing producers, and an async writer. It's ideal for building pipelines that create datasets, or for patching in a streaming fashion during inference without overloading your memory. It’s designed as a runnable skeleton you can extend: swap in your own ROI logic, classifiers, encoders, or sinks by building components on the `custom_component` module facilities.

✨ What you get
- Streaming, regionized tiling of WSIs.
- Per-slide producers (theading) feeding a bounded queue.
- Single writer process for continuous writing in the sink (i.e. to a webdataset, or numpy arrays).
- Batched GPU steps, on a per-producer CUDA stream so patching keeps its throughput next to a model on the same device.
- Per-stage profiling of every stage, per slide + aggregated stats.
- Auditing + interactive visualization of what each stage keeps vs. drops (great for tuning).


## 1) Library install

Python ≥3.11 is supported, and 3.11 through 3.14 are tested in CI.
```
# CPU install
pip install wsi-patching

# GPU install
pip install wsi-patching[gpu]
```
> For some stages, GPUs are required, and thus the GPU install is required. 


## 2) Checkout the examples
`torch_stream_writer_demo.py` shows you how to build a basic pipeline for patching up a wsi in memory, without the need of writing to disk (RAM heavy for larger datasets, obviously).
```python
p = (
    WSIGrid(slides=slides, resolution=2, unit="level", use_gpu=True)
    .then(PatchExtractor(tile_size=256, stride=256))
    .then(PenArtifactFilter())
    .then(ReinhardNormalizer())
    .to(TorchStreamWriter(layout="NCHW"))
)
stream = p.stream(num_workers=4)
for wsi_id, final_images, final_coords, meta in stream:
    ...
```

To drop background before it is read, split `PatchExtractor` into its sub-stages and put `PlanTissueFilter` after the `TilePlanner`. This is the fastest setup for slides with lots of glass.
```python
p = (
    WSIGrid(slides=slides, resolution=0, unit="level", use_gpu=True)
    .then(TilePlanner(tile_size=224, stride=224))
    .then(PlanTissueFilter())
    .then(ReadWindowChunker())
    .then(RegionReadAndBatch())
    .to(TorchStreamWriter(layout="NCHW"))
)
```

> Useful to know: Stream writers do not order the patches per WSI. This improves speed. You can check the wsi_id returned from the stream to check which WSI each batch belongs to. If you per se want ordered batches, you can set the num_workers to 1. 

`webdataset_materialize_writer_demo.py` shows you how to build a basic pipeline for creating a WebDataset (A materializing pipeline)
```python
p = (
  WSIGrid(slides=slides, resolution=0, unit="level")
  .then(AttachROIs(providers=[RectROIProvider(rois_dict)]))
  .then(PatchExtractor(tile_size=224, stride=224))
  .then(PNGEncoder())
  .to(WebDatasetWriter(shard_size=300, shuffle_buffer_size=500))
)
p.materialize(num_workers=4)
```

### Auditing: see what each stage throws out, and tune it live
Struggling to pick tile sizes and filter thresholds? Audit the pipeline to see, per stage, exactly which patches are kept vs. dropped — then **drag a slider to retune the filters and watch the overlay update instantly**. `dry_run()` runs the filters **without writing any output** (no encoding, no files) so you can iterate fast. See `examples/audit_and_visualize_demo.ipynb`.
```python
from wsi_patching import WSIGrid, PatchExtractor, OtsuFilter, RemoveEdgeTiles, visualize_audit

p = (
    WSIGrid(slides=slides, resolution=2, unit="level")
    .then(PatchExtractor(tile_size=224, stride=224))
    .then(OtsuFilter(min_tissue_fraction=0.35))
    .then(RemoveEdgeTiles(depth=1))
)
p.dry_run()          # audit only — nothing is written
p.print_audit()      # per-stage keep/drop funnel table
visualize_audit(p, slides[0])   # interactive overlay (renders inline in Jupyter; .save("r.html") too)
```
```
=== Audit: RBIO-GC072-HE-01 ===
Stage                                  In        Out    Dropped   Drop %
PatchExtractor                        252        252          0     0.0%
OtsuFilter                            252         85        167    66.3%
RemoveEdgeTiles                        85         42         43    50.6%
```
`visualize_audit()` draws kept patches (green) and dropped patches colored by the stage that removed them, with hover tooltips of the metadata behind each decision — plus a **slider for every tunable filter parameter**. Dragging one re-decides keep/drop for every patch in the browser (no Python re-run, so it works in the saved HTML too) and prints a config you can paste back into your pipeline.

You can also audit a real run with `p.materialize(audit=True)` / `p.stream(audit=True)`. See the [auditing docs](docs/auditing.md).

To keep a record of what was patched, add `SlidePreview` after your last filter. Each slide gets a PNG with the kept tiles, the tiles each stage dropped and the tissue mask. Use `"out/{slide_id}/preview.png"` for a folder per slide:
```python
p = p.then(SlidePreview("previews/{slide_id}.png")).to(writer)
```

## 3) Check out the currently available components:
#### Core components
- `WSIGrid`: Your starter block
- `AttachROIs`: Attach an ROI provider class to ensure that only your regions of interest are patched up. There are two basic ROI providers implemented, being a `RectROIProvider`, and a `RectROIfromXMLProvider`. More to come when needed.
- `PatchExtractor`: A necessary component in every pipeline. This will nicely read and batch up all your patches. The PatchExtractor is a composite stage, which contains three stages. If you want to adapt the PatchExtractor logic, you can individually add the substages to your pipeline and swap out stages for custom ones.
- A sink component to define what the output should be. There are two types of writers:
  - `MaterializeWriterBase` writers: For writers that materialize data (i.e. write to disk). These types of writers are particularly useful for making large training datasets. Examples include:
    - `WebdatasetWriter`: For writing to/creating a webdataset.
  - `StreamWriterBase` writers: For writers that stream batches of data to memory. These types of writers are particularly useful for patching during inference or in any situation where you don't necessarily want to write to your disk. Examples include:
    - `NumpyStreamWriter`: For obtaining numpy patches. 
    - `TorchStreamWriter`: For obtaining torch tensors.

#### Other components
- Filters: For filtering out your patches that you do not need
  - `LowContrastBackgroundFilter`: A simple filter for filtering out background with very little difference between pixels.
  - `OtsuFilter`: Applying otsu's method and filtering on a threshold.
  - `PenArtifactFilter`: Applying histolabs blue, green and red pen filters, but using our own batched, gpu accelerated implementation.
  - `TissueSegmentationFilter`: Segments tissue once per slide on a thumbnail with a U-Net++ trained on kidney slides from eight centres, then drops patches outside the mask.
  - `PlanTissueFilter`: The same mask, applied to the tile plan, so background tiles are never read. Prefer it over `TissueSegmentationFilter`, which reads every tile first. See the example below.
- Transforms: For transforming your patches 
  - `Macenko Normalizer`: Applies Macenko normalizer, fitting on the first batch it encounters (watch out for the first batch being a background batch).
  - `Reinhard Normalizer`: Applies Reinhard normalizer with the reference LAB color mean and std statistics provided. Uses this configuration by default (computed for "golden" kidney AUMC scans):
    ```
        lab_reference_mean = [68.94, 29.76, -18.97]
        lab_reference_std = [11.52, 13.42, 8.59]
    ``` 
- `SlidePreview`: Writes a PNG per slide of the kept and dropped tiles and the tissue mask. See the auditing section above.
- Encoders: For encoding your patches into the right format
  - `PNGEncoder` Transforming your patches into PNGs. Particularly useful for the WebDatasetWriter.


More to come! Request if you would like your stage to be in the library.

## 4) Build your own components
This library is setup such that you can easily build your own components to suit your own needs and pop it into the pipeline. Components can either extend the `Stage` (a processing stage) or `WriterBase` (a sink) components. 

#### Creating a stage component:
```python
from wsi_patching.custom_component import Stage, PipelineContext, # <PreviousStageOutputType> and <NextStageInputType> can also be found here

class CustomStage(Stage):
    def __init__(self, ...):
            ...
    
    def export_context(self, ctx: "PipelineContext") -> None:
            # Optional: Seed/override global grid parameters for other stages to read, i.e.
            ctx["tile_size"] = self.tile_size
    def validate(self) -> None:
            # Optional: Validate your class before starting processing, i.e.
            self.ctx.require_key("use_gpu")
            if self.ctx['some_key'] < self.some_init_param:
                    ...
    
    def __call__(self, it: Iterable[<PreviousStageOutputType>]) -> Iterable[<NextStageInputType>]:
            # The logic of your stage. You should specifiy the type of your call function. 
            # These should align with the preceeding and succeeding stages (checked at initialization).
            ...
```

#### Creating a custom sink component:
```python
from wsi_patching.custom_component import StreamWriterBase, MaterializeWriterBase, # <PreviousStageOutputType> can also be found here

class CustomWriter(MaterializeWriterBase):
    def __init__(self, ...):
            ...
    def open(self) -> None:
            # Opening your writer
    
    def write(self, sample: <PreviousStageOutputType>) -> None:
            # What to do with a single sample
    def close(self) -> None:
            # Closing up the buffer
    
    def get_output(self) -> Any:
            # Optional: if you want to output something in memory.

# StreamWriterBase is slightly simpler
```

#### Profiling runtime of a custom component:
Every stage, custom ones included, is timed for you with `profile=True`. To time a part of a stage, add your own row:
```python
import time

class CustomStage(Stage/WriterBase):
    ...

    def __call__(self, it: ...):
        prof = self.get_current_profiler()
        for something in it:
            # Start measuring the iteration
            t0 = time.perf_counter()

            # Do some heavy operation
            output = ...

            # Stop the clock
            dt = time.perf_counter() - t0
            if output:
                prof.add_time("CustomStage.heavy_op", dt, yielded=True)
                yield output
            else:
                prof.add_time("CustomStage.heavy_op", dt, yielded=False)
```
The profile then shows each stage, and your own rows, per slide:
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

## 5) Development install

Python ≥3.11 is recommended. UV is also recommended as the package manager
```
git clone https://github.com/amspath/wsi-patching-pipeline.git
cd wsi-patching-pipeline
uv sync --extra dev,gpu
```


## 6) More will come
- [ ] Retrained MobileNet classifier for tissue detection with proper documentation. 
- [ ] Controlled batch sizes in each of the shipped writers

## 7) Contributing
Feel free to contribute by opening a pull request or adding an issue to the github. We develop this library based on our own usage of it. So if something is not implemented, we just haven´t had the need for it yet. However, we are very open to add new functionality.