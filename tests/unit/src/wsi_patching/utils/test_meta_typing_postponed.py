"""Stages and writers declared under `from __future__ import annotations`.

Postponed evaluation hands the metaclasses a string for every annotation, and a string
never matches the class it names when the pipeline checks stage types.
"""

from __future__ import annotations

from typing import Iterable, Iterator

import pytest

from wsi_patching.core.pipeline import Pipeline, Stage
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.writers.stream_writers.stream_writer_base import StreamWriterBase


class Source(Stage):
    def __call__(self, it: Iterable[str]) -> Iterable[CollatedPatchBatch]:
        return iter(())


class Count(StreamWriterBase):
    def stream(self, batch: CollatedPatchBatch) -> Iterator[int]:
        yield len(batch)


class Mystery(Stage):
    def __call__(self, it: Iterable[CollatedPatchBatch]) -> Iterable[NeverDefined]:  # noqa: F821
        return it


def test_annotations_resolve_to_classes():
    assert Source.output_type is CollatedPatchBatch
    assert Count.input_type is CollatedPatchBatch


def test_pipeline_preflight_accepts_postponed_annotations():
    assert Pipeline([Source()]).to(Count()).writer is not None


def test_an_unresolvable_annotation_defines_the_class_and_is_named_in_the_error():
    assert Mystery.output_type == "Iterable[NeverDefined]"
    with pytest.raises(TypeError, match="unresolved annotation"):
        Pipeline([Mystery()]).to(Count())
