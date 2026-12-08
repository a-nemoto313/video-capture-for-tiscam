from operator import index
from pathlib import Path
from threading import Lock

import imagingcontrol4 as ic4


_library_lock = Lock()


class MyVideoCapture:
    """IC Imaging Control 4 を使ってカメラ 1 台から画像を取得する。"""

    def __init__(self, config_file_path=""):
        """カメラを開いて画像取得を開始する。

        Args:
            config_file_path: IC4 のデバイス状態 JSON のパス。省略時は最初に検出したカメラを開く。

        Raises:
            ConnectionError: 設定を指定せずに起動し、IC4 対応デバイスが見つからなかった場合。
            ic4.IC4Exception: デバイスを開けなかった場合や画像取得を開始できなかった場合。
        """
        # IC4 の初期化はプロセス全体で共有されるため、カメラを閉じる際も維持する。
        with _library_lock:
            try:
                ic4.Library.get_version_info(ic4.VersionInfoFlags.IC4)
            except RuntimeError:
                ic4.Library.init()

        self._lock = Lock()
        self._grabber = ic4.Grabber()
        self._sink = None

        try:
            if config_file_path:
                self._grabber.device_open_from_state_file(str(config_file_path))
            else:
                devices = ic4.DeviceEnum.devices()
                if not devices:
                    raise ConnectionError("IC4 対応カメラが見つかりません。")
                self._grabber.device_open(devices[0])
            self._start_stream()
        except BaseException:
            self._close_device()
            raise

    def read(self, timeout_ms=-1):
        """次のフレームを取得する。

        Args:
            timeout_ms: 待機時間（ミリ秒）。-1 は無期限。

        Returns:
            tuple: 成功時は (True, BGR の uint8 配列)、タイムアウトやストリーム停止時は (False, None)。

        Raises:
            ValueError: 待機時間が -1 未満の場合。
            ic4.IC4Exception: IC4 で予期しない画像取得エラーが発生した場合。
        """
        timeout_ms = index(timeout_ms)
        if timeout_ms < -1:
            raise ValueError("タイムアウトは -1 または 0 以上の整数で指定してください。")

        sink = self._sink
        if sink is None:
            return False, None

        # フレーム待機中も別スレッドからストリームを閉じられるようにする。
        while sink is self._sink:
            try:
                buffer = sink.snap_single(1000 if timeout_ms == -1 else timeout_ms)
            except ic4.IC4Exception as error:
                if error.code == ic4.ErrorCode.Timeout and timeout_ms == -1:
                    continue
                if error.code not in (
                    ic4.ErrorCode.Timeout,
                    ic4.ErrorCode.SnapAborted,
                    ic4.ErrorCode.SinkNotConnected,
                    ic4.ErrorCode.DeviceInvalid,
                ):
                    raise
                return False, None

            try:
                frame = buffer.numpy_copy()
            finally:
                buffer.release()

            if sink is self._sink:
                return True, frame
        return False, None

    def release(self):
        """画像取得を終了してカメラを解放する。"""
        with self._lock:
            self._close_device()

    def save_properties(self, file_path):
        """カメラの識別情報と現在の設定を IC4 のデバイス状態 JSON に保存する。

        Args:
            file_path: 保存先のパス。
        """
        with self._lock:
            self._grabber.device_save_state_to_file(str(file_path))

    def load_properties(self, config_file_path):
        """IC4 のデバイス状態 JSON に記録されたカメラを開き、設定を適用する。

        Args:
            config_file_path: 読み込む設定ファイルのパス。

        Raises:
            FileNotFoundError: 設定ファイルが見つからなかった場合。
            ic4.IC4Exception: カメラの設定復元やストリーム開始に失敗した場合。
        """
        config_path = Path(config_file_path)
        if not config_path.is_file():
            raise FileNotFoundError(f"カメラ設定ファイルが見つかりません。{config_path}")

        with self._lock:
            previous_state = self._grabber.device_save_state() if self._grabber.is_device_valid else None
            # 新しいストリームを開き、設定切り替え前のフレームを残さない。
            self._close_device()
            try:
                self._grabber.device_open_from_state_file(str(config_path))
                self._start_stream()
            except ic4.IC4Exception as load_error:
                self._close_device()
                if previous_state is not None:
                    try:
                        self._grabber.device_open_from_state(previous_state)
                        self._start_stream()
                    except ic4.IC4Exception as restore_error:
                        self._close_device()
                        raise load_error from restore_error
                raise

    def set_exposure_ms(self, exposure_ms):
        """画像取得を続けたまま手動露光に切り替える。

        Args:
            exposure_ms: 露光時間（ミリ秒）。

        Raises:
            ValueError: 露光時間が設定範囲外の場合。
            RuntimeError: カメラが露光設定の変更を受け付けなかった場合。
        """
        with self._lock:
            try:
                properties = self._grabber.device_property_map
                try:
                    auto_mode = properties.get_value_str(ic4.PropId.EXPOSURE_AUTO)
                except ic4.IC4Exception as error:
                    if error.code not in (ic4.ErrorCode.GenICamFeatureNotFound, ic4.ErrorCode.GenICamNotImplemented):
                        raise
                    auto_mode = "Off"

                if auto_mode != "Off":
                    properties.set_value(ic4.PropId.EXPOSURE_AUTO, "Off")
                try:
                    exposure = properties.find_float(ic4.PropId.EXPOSURE_TIME)
                    minimum, maximum = exposure.minimum, exposure.maximum
                    # GenICam の ExposureTime はマイクロ秒単位。
                    exposure_us = float(exposure_ms) * 1000
                    if not minimum <= exposure_us <= maximum:
                        raise ValueError(f"露光時間は {minimum / 1000:g}～{maximum / 1000:g} ms で指定してください。")
                    exposure.value = exposure_us
                except (ValueError, TypeError, ic4.IC4Exception):
                    if auto_mode != "Off":
                        properties.set_value(ic4.PropId.EXPOSURE_AUTO, auto_mode)
                    raise
            except ic4.IC4Exception as error:
                raise RuntimeError(f"露光時間を設定できませんでした。{error.message}") from error

    def show_property_dialog(self):
        """Windows 標準の IC4 カメラ設定ダイアログを開く。"""
        with self._lock:
            ic4.Dialogs.grabber_device_properties(
                self._grabber, parent=0, flags=ic4.PropertyDialogFlags.ALLOW_STREAM_RESTART
            )

    def list_available_properties(self):
        """カメラが公開している利用可能なプロパティの名前を表示する。"""
        with self._lock:
            for prop in self._grabber.device_property_map.all():
                if prop.is_available and prop.type != ic4.PropertyType.CATEGORY:
                    print(prop.name)

    @property
    def width(self):
        """取得画像の幅を返す。取得停止時は 0 を返す。"""
        with self._lock:
            return self._sink.output_image_type.width if self._grabber.is_streaming else 0

    @property
    def height(self):
        """取得画像の高さを返す。取得停止時は 0 を返す。"""
        with self._lock:
            return self._sink.output_image_type.height if self._grabber.is_streaming else 0

    def _start_stream(self):
        """OpenCV で扱える BGR8 のストリームを開始する。"""
        sink = ic4.SnapSink(accepted_pixel_formats=[ic4.PixelFormat.BGR8])
        self._grabber.stream_setup(sink)
        self._sink = sink

    def _close_device(self):
        """カメラを閉じ、IC4 に現在のストリームを停止させる。"""
        if self._grabber.is_device_open:
            self._grabber.device_close()
        self._sink = None
