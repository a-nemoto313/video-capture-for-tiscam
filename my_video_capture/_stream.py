"""撮影方式に合わせて IC4 の画像受信先を選び、ストリームを開始する。"""

from queue import Empty, Queue
from typing import Optional, Tuple, Union

import imagingcontrol4 as ic4

from . import _image


class _TriggerListener(ic4.QueueSinkListener):
    """トリガー撮影で届いた画像を読み出し側に受信順で渡す。

    Attributes:
        frames: 未取得の画像バッファを保持するキュー。None はストリームの停止を示す。
    """

    def __init__(self) -> None:
        """最初の接続に備えて空の受信キューを用意する。"""
        self.frames: Queue[Optional[ic4.ImageBuffer]] = Queue()

    def sink_connected(self, sink: ic4.QueueSink, image_type: ic4.ImageType, min_buffers_required: int) -> bool:
        """新しいストリーム専用の受信キューと画像バッファを用意する。

        Args:
            sink: 接続先のキューシンク。
            image_type: シンクが受信する画像の形式とサイズ。
            min_buffers_required: IC4 がストリームの維持に必要とする最小バッファ数。

        Returns:
            バッファの確保に成功し、ストリームの開始を許可する場合は True。
        """
        # 同じシンクの再開時も、停止通知は旧ストリームの読み出し側に残す。
        self.frames = Queue()
        sink.alloc_and_queue_buffers(min_buffers_required + 1)
        return True

    def frames_queued(self, sink: ic4.QueueSink) -> None:
        """到着済みの画像を IC4 の出力キューから受信キューへ移す。

        出力キューが空になるか、停止要求を受け取った時点で処理を終える。

        Args:
            sink: 画像の到着を通知したキューシンク。
        """
        # SDK の出力キューに画像を残すと、read まで通知が繰り返される。
        while not sink.is_cancel_requested:
            buffer = sink.try_pop_output_buffer()
            if buffer is None:
                break
            self.frames.put(buffer)

    def sink_disconnected(self, sink: ic4.QueueSink) -> None:
        """未取得の画像バッファを解放し、画像を待つ読み出し側に停止を通知する。

        Args:
            sink: ストリームが停止したキューシンク。
        """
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
        """トリガー発行後に届く画像を保持するシンクを初期化する。

        Args:
            pixel_format: シンクで受け取る画像の画素形式。
        """
        self._listener = _TriggerListener()
        super().__init__(self._listener, accepted_pixel_formats=[pixel_format])

    def snap_single(self, timeout_ms: int) -> ic4.ImageBuffer:
        """受信キューから最も古い画像を取り出し、空なら到着を待つ。

        Args:
            timeout_ms: 画像を待つ時間（ミリ秒）。0 の場合は待機しない。

        Returns:
            受信した画像バッファ。呼び出し側で使用後に release() を呼ぶ。

        Raises:
            ValueError: 待機時間が負の場合。
            ic4.IC4Exception: 待機時間を過ぎた場合、または停止通知を受け取った場合。
        """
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
