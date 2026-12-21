from queue import Empty, Queue
from typing import Optional, Tuple, Union

import imagingcontrol4 as ic4

from . import _image


class _TriggerListener(ic4.QueueSinkListener):
    def __init__(self) -> None:
        self.frames: Queue[Optional[ic4.ImageBuffer]] = Queue()

    def sink_connected(self, sink: ic4.QueueSink, image_type: ic4.ImageType, min_buffers_required: int) -> bool:
        # 同じシンクの再開時も、停止通知は旧ストリームの読み出し側に残す。
        self.frames = Queue()
        sink.alloc_and_queue_buffers(min_buffers_required + 1)
        return True

    def frames_queued(self, sink: ic4.QueueSink) -> None:
        # SDK の出力キューに画像を残すと、read まで通知が繰り返される。
        while not sink.is_cancel_requested:
            buffer = sink.try_pop_output_buffer()
            if buffer is None:
                break
            self.frames.put(buffer)

    def sink_disconnected(self, sink: ic4.QueueSink) -> None:
        while True:
            try:
                buffer = self.frames.get_nowait()
            except Empty:
                break
            if buffer is not None:
                buffer.release()
        self.frames.put(None)


class _TriggerSink(ic4.QueueSink):
    """他のカメラを読み出している間に届いた画像も保持する。"""

    def __init__(self, pixel_format: ic4.PixelFormat) -> None:
        self._listener = _TriggerListener()
        super().__init__(self._listener, accepted_pixel_formats=[pixel_format])

    def snap_single(self, timeout_ms: int) -> ic4.ImageBuffer:
        """受信済みの画像を優先し、空なら期限まで到着を待つ。"""
        try:
            buffer = self._listener.frames.get(timeout=timeout_ms / 1000)
        except Empty:
            raise ic4.IC4Exception(ic4.ErrorCode.Timeout, "画像の到着を待機中にタイムアウトしました。") from None
        if buffer is None:
            raise ic4.IC4Exception(ic4.ErrorCode.SinkNotConnected, "撮影が停止しました。")
        return buffer


_Sink = Union[ic4.SnapSink, _TriggerSink]


def create_sink(pixel_format: ic4.PixelFormat, software_trigger: bool) -> _Sink:
    """トリガー発行後に read を開始しても画像を受け取れるようにする。"""
    if software_trigger:
        return _TriggerSink(pixel_format)
    return ic4.SnapSink(accepted_pixel_formats=[pixel_format])


def setup_stream(
    grabber: ic4.Grabber, output_format: ic4.PixelFormat, software_trigger: bool
) -> Tuple[_Sink, bool]:
    """撮影を開始し、受信先と Mono8 から BGR8 への変換要否を返す。"""
    sink = create_sink(output_format, software_trigger)
    try:
        grabber.stream_setup(sink)
    except ic4.IC4Exception as error:
        if error.code != ic4.ErrorCode.ConversionNotSupported or output_format != ic4.PixelFormat.BGR8:
            raise
        source = _image.source_format(grabber.device_property_map)
        if source is None or not source.name.startswith("Mono"):
            raise
        if "Mono8" not in _image.available_output_formats(source, current=None):
            raise
        sink = create_sink(ic4.PixelFormat.Mono8, software_trigger)
        grabber.stream_setup(sink)
        return sink, True
    return sink, False
