import time
from typing import Any, Iterable, List, Union

import pytest

from wsi_patching.core.pipeline import Pipeline, Stage
from wsi_patching.core.types.types import TilePlan
from wsi_patching.utils.audit import AuditRecorder, set_current_audit
from wsi_patching.utils.profiling import Profiler, get_current_profiler, set_current_profiler
from wsi_patching.writers.materialize_writers.materialize_writer_base import MaterializeWriterBase


# ----------------- helpers & fakes -----------------
class SourceStage(Stage):
    """Source that ignores input, yields a fixed sequence. Pretend it has slides (used by Pipeline.run)."""

    def __init__(self, values: List[int], slides: Union[List[str], None] = None):
        self.values = values
        self.slides = slides or []

    def __call__(self, it: Iterable[Any]) -> Iterable[int]:
        return iter(self.values)


class MapToStr(Stage):
    """Maps ints to strings. Used to trigger type mismatch / runtime asserts."""

    input_type = int
    output_type = str

    def __call__(self, it: Iterable[int]) -> Iterable[str]:
        for x in it:
            yield str(x)


class PassThrough(Stage):
    """Pass-through stage with explicit types for compatibility tests."""

    def __init__(self, input_t=object, output_t=object):
        self.input_type = input_t
        self.output_type = output_t

    def __call__(self, it: Iterable[Any]) -> Iterable[Any]:
        for x in it:
            yield x


class DummyWriter(MaterializeWriterBase):
    """Minimal writer-like object (only used for type preflight on .to())."""

    def __init__(self, input_type=object):
        self.input_type = input_type


class FakeQueue:
    def __init__(self):
        self.items: List[Any] = []

    def put(self, x: Any):
        self.items.append(x)

    def get(self, timeout: Union[float, None] = None):
        if not self.items:
            raise RuntimeError("Queue empty")
        return self.items.pop(0)


# ----------------- tests -----------------
def test_pipeline_type_preflight_ok():
    p = Pipeline([SourceStage([1, 2]), MapToStr()])
    out = list(p(iter(())))
    assert out == ["1", "2"]


def test_pipeline_type_preflight_mismatch_raises():
    s1 = PassThrough(input_t=object, output_t=int)
    s2 = PassThrough(input_t=int, output_t=int)
    s3 = PassThrough(input_t=float, output_t=float)
    with pytest.raises(TypeError) as ei:
        _ = Pipeline([s1, s2, s3])
    msg = str(ei.value)
    assert "Pipeline type preflight failed" in msg
    assert "Type mismatch" in msg


def test_pipeline_then_disallows_after_writer():
    p = Pipeline([SourceStage([1])]).to(DummyWriter(input_type=int))
    with pytest.raises(RuntimeError):
        p.then(PassThrough())


def test_pipeline_to_keeps_stages_and_sets_writer():
    ok_writer = DummyWriter(input_type=str)
    p2 = Pipeline([SourceStage([1, 2]), MapToStr()]).to(ok_writer)
    out = list(p2(iter(())))
    assert out == ["1", "2"]


def test_runtime_type_assertion_catches_wrong_yield_type():
    class BadStage(Stage):
        output_type = int

        # IMPORTANT: annotate return so StageMeta sets output_type=int
        def __call__(self, it: Iterable[Any]) -> Iterable[int]:
            yield "oops"  # wrong type

    p = Pipeline([BadStage()])
    with pytest.raises(TypeError) as ei:
        _ = list(p(iter(())))
    assert "yielded str, expected int" in str(ei.value)


def test_get_and_print_profile_without_aggregator(capsys):
    p = Pipeline([SourceStage([1])])
    assert p.get_profile() == {"by_stage": {}, "by_slide": {}}


def test_failed_slides_initial_empty():
    """failed_slides should start as an empty list on a new Pipeline."""
    p = Pipeline([SourceStage([1])])
    assert p.failed_slides == []


def test_failed_slides_attribute_is_list():
    """failed_slides should be a list."""
    p = Pipeline([SourceStage([1])])
    assert isinstance(p.failed_slides, list)


class Sleepy(Stage):
    """Sleeps `dt` per item and keeps every `keep`-th one."""

    def __init__(self, dt: float, keep: int = 1):
        self.dt = dt
        self.keep = keep
        self.input_type = self.output_type = object

    def __call__(self, it: Iterable[Any]) -> Iterable[Any]:
        for i, x in enumerate(it):
            time.sleep(self.dt)
            if i % self.keep == 0:
                yield x


@pytest.fixture
def profiler():
    prof = Profiler(enabled=True, slide_id="s")
    set_current_profiler(prof)
    yield prof
    set_current_profiler(None)


def test_profile_times_each_stage_on_its_own(profiler):
    """Each stage gets its own time, not the time of the stages it pulls from."""
    out = list(Pipeline([SourceStage(list(range(4))), Sleepy(0.02), Sleepy(0.01, keep=2)])(iter(())))

    assert out == [0, 2]
    stages = profiler.serialize()["stages"]
    assert {k: v["yields"] for k, v in stages.items()} == {"SourceStage": 4, "Sleepy": 4 + 2}
    assert stages["SourceStage"]["wall_time_sec"] < 0.01
    assert 0.12 <= stages["Sleepy"]["wall_time_sec"] < 0.2


def test_profile_syncs_after_each_pull(profiler):
    calls = []
    profiler.sync = lambda: calls.append(1)
    list(Pipeline([SourceStage([1, 2]), PassThrough()])(iter(())))
    assert len(calls) == 2 * 3


def test_profile_off_leaves_stream_untouched():
    set_current_profiler(Profiler(enabled=False, slide_id="s"))
    try:
        assert list(Pipeline([SourceStage([1, 2])])(iter(()))) == [1, 2]
        assert get_current_profiler().serialize()["stages"] == {}
    finally:
        set_current_profiler(None)


def test_audit_records_tile_plans_and_stages_that_emit_nothing():
    plan = TilePlan("w", "/w", (64, 32), 0, 0, (0, 0, 64, 32), [(0, 0), (16, 0)])
    rec = AuditRecorder(enabled=True, slide_id="w")
    p = Pipeline([PassThrough()])
    set_current_audit(rec)
    try:
        list(p._wrap_audit(iter(["slide"]), "Source", 0))
        list(p._wrap_audit(iter([plan]), "Planner", 1))
        list(p._wrap_audit(iter(["task"]), "Chunker", 2))
        list(p._wrap_audit(iter([]), "DropAll", 3))
    finally:
        set_current_audit(None)
    stages = rec.snapshot()["stages"]
    assert sorted(stages) == [1, 3]
    assert stages[1]["coords"].tolist() == [[0, 0], [16, 0]] and stages[1]["wsi_dims"] == (64, 32)
    assert len(stages[3]["coords"]) == 0
