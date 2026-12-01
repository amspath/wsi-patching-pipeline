"""Stages and writers declared under `from __future__ import annotations`.

Postponed evaluation hands the metaclasses a string for every annotation, and a string
never matches the class it names when the pipeline checks stage types. These guard the
resolution step that turns those strings back into classes.
"""

from __future__ import annotations

from typing import Iterable, Iterator, Union

from wsi_patching.core.pipeline import Pipeline, Stage
from wsi_patching.core.types.types import CollatedPatchBatch, EncodedCollatedPatchBatch
from wsi_patching.writers.stream_writers.stream_writer_base import StreamWriterBase


class Source(Stage):
    def __call__(self, it: Iterable[str]) -> Iterable[CollatedPatchBatch]:
        return iter(())


class EitherBatch(Stage):
    def __call__(
        self, it: Iterable[Union[CollatedPatchBatch, EncodedCollatedPatchBatch]]
    ) -> Iterable[CollatedPatchBatch]:
        return it


class Count(StreamWriterBase):
    def stream(self, batch: CollatedPatchBatch) -> Iterator[int]:
        yield len(batch)


def test_stage_annotations_resolve_to_classes():
    assert Source.input_type is str
    assert Source.output_type is CollatedPatchBatch


def test_writer_annotation_resolves_to_a_class():
    assert Count.input_type is CollatedPatchBatch


def test_union_payload_still_unwraps_after_resolution():
    assert EitherBatch.input_type == (CollatedPatchBatch, EncodedCollatedPatchBatch)
    assert EitherBatch.output_type is CollatedPatchBatch


def test_pipeline_preflight_accepts_a_postponed_writer():
    assert Pipeline([Source()]).to(Count()).writer is not None
