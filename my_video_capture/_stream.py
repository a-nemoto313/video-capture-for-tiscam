"""撮影方式に合わせて IC4 の画像受信先（シンク）を選び、撮影を開始する。

通常は SnapSink を使って read() の呼び出し時に画像を取得する。
ソフトウェアトリガー撮影では QueueSink を継承した _TriggerSink を使い、
read() より先に到着した画像も受信順に保持する。
setup_stream() による撮影再開では新しいシンクを作る。
IC4 の設定画面による撮影再開では既存のシンクを再利用する場合がある。
"""

from queue import Empty, Queue
from typing import Optional, Tuple, Union

import imagingcontrol4 as ic4

from . import _image


class _TriggerListener(ic4.QueueSinkListener):
    """トリガー撮影で届いた画像を読み出し側に受信順で渡す。

    IC4 の QueueSink は受信した画像バッファを内部の出力キューに入れる。
    到着通知を受けたリスナーがバッファを Python の queue.Queue（frames）に移すことで、
    read() は先に届いた画像を別スレッドから受信順に取り出せる。
    バッファは使用後または撮影停止時に IC4 に返す。

    Attributes:
        frames: read() で未取得の画像バッファを保持する Python のキュー。
            None は画像の到着を待っている read() に撮影停止を知らせる特別な値。
    """

    def __init__(self) -> None:
        """最初の接続に備えて空の受信キューを用意する。"""
        self.frames: Queue[Optional[ic4.ImageBuffer]] = Queue()

    def sink_connected(self, sink: ic4.QueueSink, image_type: ic4.ImageType, min_buffers_required: int) -> bool:
        """新しいストリーム専用の受信キューと画像バッファを用意する。

        シンクを再利用する場合も新しい frames を用意し、以前のキューで待機中の
        読み出し側に停止通知を残す。必要最小数に 1 個加えた画像バッファを確保し、
        IC4 の空きバッファ用キューに登録する。

        Args:
            sink: カメラからの画像を受信する IC4 の QueueSink。
            image_type: シンクが受信する画像の形式とサイズ。
            min_buffers_required: IC4 がストリームの維持に必要とする最小バッファ数。

        Returns:
            バッファの確保に成功し、ストリームの開始を許可する場合は True。
        """
        self.frames = Queue()
        sink.alloc_and_queue_buffers(min_buffers_required + 1)
        return True

    def frames_queued(self, sink: ic4.QueueSink) -> None:
        """到着済みの画像バッファを IC4 の出力キューから Python の frames キューへ移す。

        出力キューに画像を残すと到着通知が繰り返されるため、
        取り出せるバッファがなくなるか停止要求を受けるまで移動を続ける。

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

        frames に残っている画像バッファを IC4 に返し、停止を示す None を投入する。
        待機中の snap_single() は None を受け取ると SinkNotConnected の例外を送出する。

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
    """他のカメラを読み出している間に届いた画像も保持する。

    SnapSink と共通の snap_single() インターフェースを設けることで、
    MyVideoCapture の画像取得処理から両方のシンクを同様に扱える。
    """

    def __init__(self, pixel_format: ic4.PixelFormat) -> None:
        """トリガー発行後に届く画像を保持するシンクを初期化する。

        Args:
            pixel_format: シンクで受け取る画像の画素形式。
        """
        self._listener = _TriggerListener()
        super().__init__(self._listener, accepted_pixel_formats=[pixel_format])

    def snap_single(self, timeout_ms: int) -> ic4.ImageBuffer:
        """Python の frames キューから最も古い画像を取り出し、空なら到着を待つ。

        Args:
            timeout_ms: 画像を待つ時間（ミリ秒）。0 の場合は待機しない。

        Returns:
            受信した画像バッファ。呼び出し側が NumPy 配列への変換などを終えてから
            release() を呼び、IC4 に返す。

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


def _create_sink(pixel_format: ic4.PixelFormat, use_trigger_queue: bool) -> _Sink:
    """撮影方式と要求画素形式に合う画像受信用シンクを生成する。

    Args:
        pixel_format: シンクが受信する画像の画素形式。
        use_trigger_queue: True なら _TriggerSink、False なら IC4 の SnapSink を生成する。

    Returns:
        Grabber にまだ接続されていない画像受信用シンク。
    """
    if use_trigger_queue:
        return _TriggerSink(pixel_format)
    return ic4.SnapSink(accepted_pixel_formats=[pixel_format])


def setup_stream(
    grabber: ic4.Grabber, output_format: ic4.PixelFormat, use_trigger_queue: bool
) -> Tuple[_Sink, bool]:
    """撮影を開始し、受信先と Mono8 から BGR8 への変換要否を返す。

    指定された画素形式を受け入れるシンクを作り、Grabber の stream_setup() で
    カメラと画像受信先を結び付けて撮影を開始する。
    カメラから IC4 へ送られる画像の画素形式とシンクの受信形式は異なる場合があり、
    その場合は IC4 が画像を変換する。
    BGR8 を指定して ConversionNotSupported が発生し、カメラの画素形式名が Mono で始まり
    Mono8 に変換できる場合に限り、Mono8 用シンクで再試行する。
    この場合、read() に BGR8 を返せるよう _image.convert_frame() が 3 チャンネルに展開する。

    Args:
        grabber: 対象カメラを開いている Grabber。
        output_format: read() が返す画像の画素形式。
        use_trigger_queue: トリガー発行後のフレームをキューに保持する方式なら True。

    Returns:
        撮影中の画像受信用シンクと、受信した Mono8 を BGR8 に展開する必要があるかを示す真偽値。
        True の場合は指定された BGR8 の代わりに Mono8 のシンクで撮影している。

    Raises:
        ic4.IC4Exception: ストリームを開始できないか、指定の形式へ変換できない場合。
    """
    sink = _create_sink(output_format, use_trigger_queue)
    try:
        grabber.stream_setup(sink)
    except ic4.IC4Exception as error:
        if error.code != ic4.ErrorCode.ConversionNotSupported or output_format != ic4.PixelFormat.BGR8:
            raise
        source_format = _image.source_format(grabber.device_property_map)
        if source_format is None or not source_format.name.startswith("Mono"):
            raise
        if "Mono8" not in _image.list_available_output_formats(source_format, current=None):
            raise
        sink = _create_sink(ic4.PixelFormat.Mono8, use_trigger_queue)
        grabber.stream_setup(sink)
        return sink, True
    return sink, False
