import logging
from queue import Empty, Queue
from threading import Event
from typing import Any, Iterable, Iterator, Optional

from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.core.types.util_types import EndOfQueue, EndOfStream, SlideFailed
from wsi_patching.utils.logging_config import LogLevel, init_logging
from wsi_patching.utils.meta_typing import ContextAware, WriterMeta


class StreamWriterBase(ContextAware, metaclass=WriterMeta):
    """
    Base class for generator sink stages (writers).
    To be used for pipelines that are written to memory, instead of to disk.
    By using a generator writer, you can process your patches in a streaming fashion.
    This is useful for large datasets that do not fit into memory, or for real-time processing

    Implementers override:
      - stream(self, batch: Any) -> Iterator[Any]         # yield items for a batch
      - on_slide_end(self, wsi_id: str) -> Iterable[Any]  # optional; yield items after a slide's last batch
      - on_slide_failed(self, wsi_id: str, error: str) -> Iterable[Any]  # optional; yield items when a slide fails

    Single-process usage: writer(it) will consume the iterable and write everything.
    Multi-process usage: writer.start_writer(queue) will block and consume messages from producers.
    """

    consumer_stream: Any = None
    """Stream each batch is ordered before, so the host never waits on it. None blocks the host instead.
    Anything `CollatedPatchBatch.wait_ready` takes."""

    def __init__(self) -> None:
        self._is_open = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.log = logging.getLogger(f"{cls.__name__}")

    def stream(self, batch: Any) -> Iterator[Any]:
        """Stream a batch of items. Must be implemented by subclass."""
        raise NotImplementedError

    def on_slide_end(self, wsi_id: str) -> Iterable[Any]:
        """Called once per slide, after its last batch. Yielded items are streamed. Default: no-op."""
        return ()

    def on_slide_failed(self, wsi_id: str, error: str) -> Iterable[Any]:
        """Called instead of `on_slide_end` when a producer fails on a slide. Yielded items are streamed.

        Batches of that slide streamed before the failure are not retracted. Default: no-op.
        """
        return ()

    def start_writer(
        self, queue: Queue, verbosity_level: LogLevel, stop_event: Optional[Event] = None, poll_s: float = 0.5
    ) -> Iterable[Any]:
        """
        Start the writer. This will block and consume messages from the queue.
        It will yield items as they are written.
        """
        init_logging(verbosity_level)

        self.log.info("Starting generator writer...")
        try:
            while True:
                try:
                    msg = queue.get(timeout=poll_s)
                except Empty:
                    if stop_event is not None and stop_event.is_set():
                        self.log.info("Stop event set; writer exiting.")
                        break
                    continue

                if isinstance(msg, SlideFailed):
                    self.log.info(f"Received SlideFailed for {msg.wsi_id}: {msg.error}")
                    yield from self.on_slide_failed(msg.wsi_id, msg.error)
                    continue
                if isinstance(msg, EndOfStream):
                    self.log.info("Received EndOfStream signal.")
                    if msg.wsi_id is not None:
                        yield from self.on_slide_end(msg.wsi_id)
                    continue
                elif isinstance(msg, EndOfQueue):
                    self.log.info("Received EndOfQueue signal. Finishing writer.")
                    break
                else:
                    self.log.debug("Received batch of size %d", len(msg))
                    # The producer ran on its own CUDA stream; nothing here is ordered
                    # after it until we wait. Set `consumer_stream` to wait on the GPU.
                    if isinstance(msg, CollatedPatchBatch):
                        msg.wait_ready(self.consumer_stream)
                    for item in self.stream(msg):
                        yield item

        except Exception as e:
            self.log.exception(f"Exception in writer: {e}")
            raise
        finally:
            self.log.info("Writer finished.")
