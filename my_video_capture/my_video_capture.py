import logging
from contextlib import contextmanager
from math import ceil
from operator import index
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from time import monotonic
from types import TracebackType
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, SupportsIndex, Tuple, Type, Union
from weakref import ReferenceType, ref

import imagingcontrol4 as ic4
import numpy as np

from . import _config, _image, _properties, _stream
from ._config import _Config, _Path


_Callback = Callable[[], object]
_ReadResult = Union[Tuple[Literal[True], np.ndarray], Tuple[Literal[False], None]]
_library_lock = Lock()
_logger = logging.getLogger(__name__)


def _init_library() -> None:
    """カメラの列挙と撮影でプロセス共通の SDK 初期化を共有する。"""
    with _library_lock:
        try:
            ic4.Library.get_version_info(ic4.VersionInfoFlags.IC4)
        except RuntimeError:
            ic4.Library.init()


def list_devices() -> List[Dict[str, str]]:
    """設定ファイルを作成する際に、接続中のカメラを列挙する。

    Returns:
        カメラごとの型番（model_name）とシリアル番号（serial）を持つ辞書のリスト。
        カメラを検出できなければ空のリスト。
    """
    _init_library()
    return [{"model_name": item.model_name, "serial": item.serial} for item in ic4.DeviceEnum.devices()]


class MyVideoCapture:
    """IC Imaging Control 4 を使ってカメラ 1 台から画像を取得する。

    Attributes:
        is_connected (bool): IC4 がカメラにアクセスできる場合は True。
        width (int): 取得画像の幅（ピクセル）。取得停止時は 0。
        height (int): 取得画像の高さ（ピクセル）。取得停止時は 0。
    """

    def __init__(
        self,
        config_file_path: _Path = "",
        *,
        device: Optional[str] = None,
        on_disconnect: Optional[_Callback] = None,
        auto_reconnect: bool = False,
        on_reconnect: Optional[_Callback] = None,
    ) -> None:
        """カメラを開いて画像取得を開始する。

        Args:
            config_file_path: ライブラリ設定、IC4 デバイス状態、または IC Capture 4 の設定 JSON。
            device: 開くカメラのシリアル番号。IC Capture 4 の複数台設定では必須。
            on_disconnect: カメラが切断されたときに別スレッドで呼ぶ引数なしの関数。省略時は通知しない。
            auto_reconnect: True の場合は同じカメラが戻ったときに最新の設定を復元し、画像取得を再開する。
            on_reconnect: 自動再接続で画像取得を再開したときに別スレッドで呼ぶ引数なしの関数。

        Raises:
            ValueError: IC Capture 4 以外の設定とシリアル番号を同時に指定した場合。
            TypeError: device が文字列でも None でもない場合や、通知用の引数が呼び出せない場合。
            FileNotFoundError: 指定した設定ファイルが存在しない場合。
            ConnectionError: 設定を指定せずに起動し、IC4 対応デバイスが見つからなかった場合。
            ic4.IC4Exception: デバイスを開けなかった場合や画像取得を開始できなかった場合。
        """
        for name, callback in (("on_disconnect", on_disconnect), ("on_reconnect", on_reconnect)):
            if callback is not None and not callable(callback):
                raise TypeError(f"{name} には引数なしの関数を指定してください。")

        if device is not None and not isinstance(device, str):
            raise TypeError("device にはシリアル番号を文字列で指定してください。")
        _init_library()

        self._lock = Lock()
        self._grabber = ic4.Grabber()
        self._stream_changed = Condition()
        self._sink: Optional[_stream._Sink] = None
        self._software_trigger = False
        self._software_flip_axes: Tuple[int, ...] = ()
        self._output_format = ic4.PixelFormat.BGR8
        self._expand_mono8_to_bgr8 = False
        self._on_disconnect = on_disconnect
        self._on_reconnect = on_reconnect
        self._device_lost_token: Optional[ic4.Grabber.DeviceLostNotificationToken] = None
        self._auto_reconnect = auto_reconnect
        self._reconnect_event: Optional[Event] = None
        # 同じ個体に設定を復元するため、一意名とデバイス状態を組で保持する。
        self._reconnect_state: Optional[Tuple[str, bytearray]] = None
        self._dialog_open = False
        self._close_after_dialog = False

        with self._lock:
            try:
                self._register_disconnect_callback()
                if config_file_path:
                    path = Path(config_file_path)
                    self._open_config(path, _config.read_config(path, device))
                else:
                    devices = ic4.DeviceEnum.devices()
                    if device is not None:
                        devices = [item for item in devices if item.serial == device]
                        if not devices:
                            raise ConnectionError(f"シリアル番号 {device!r} のカメラが見つかりません。")
                        if len(devices) > 1:
                            raise ConnectionError(f"シリアル番号 {device!r} のカメラを一意に特定できません。")
                    if not devices:
                        raise ConnectionError("IC4 対応カメラが見つかりません。")
                    self._grabber.device_open(devices[0])
                self._start_after_open()
                self._remember_camera_state()
            except BaseException:
                self._release_resources()
                raise

    def __enter__(self) -> "MyVideoCapture":
        """コンテキスト内で利用するカメラを返す。"""
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        """コンテキストの終了時にカメラと通知登録を解放する。"""
        self.release()

    def __del__(self) -> None:
        """破棄時に残っているカメラと通知登録の解放を試みる。"""
        if hasattr(self, "_close_after_dialog"):
            try:
                with self._lock:
                    self._release_resources()
            except Exception:
                # インタープリター終了時は IC4 が既に終了していることがある。
                pass

    def read(self, timeout_ms: SupportsIndex = -1) -> _ReadResult:
        """次のフレームを取得する。

        Args:
            timeout_ms: 待機時間（ミリ秒）。自動再接続の待ち時間を含む。-1 は無期限。

        Returns:
            成功時は (True, frame)。既定は BGR の uint8 配列。モノクロ指定時は2次元配列。
            取得できなければ (False, None)。自動再接続中は指定した期限まで復帰を待つ。

        Raises:
            ValueError: 待機時間が -1 未満の場合。
            ic4.IC4Exception: IC4 で予期しない画像取得エラーが発生した場合。
        """
        timeout_ms = index(timeout_ms)
        if timeout_ms < -1:
            raise ValueError("タイムアウトは -1 または 0 以上の整数で指定してください。")

        reconnect_event = self._reconnect_event
        sink = self._sink
        if reconnect_event is None:
            return self._read_frame(sink, timeout_ms)

        deadline = None if timeout_ms == -1 else monotonic() + timeout_ms / 1000
        while reconnect_event is self._reconnect_event:
            if sink is None or not self.is_connected:
                sink = self._wait_for_stream(reconnect_event, deadline)
                if sink is None:
                    break
            wait_ms = -1 if deadline is None else max(0, ceil((deadline - monotonic()) * 1000))
            result = self._read_frame(sink, wait_ms)
            if result[0] or self.is_connected or (deadline is not None and monotonic() >= deadline):
                return result
            sink = None
        return False, None

    def _read_frame(self, sink: Optional[_stream._Sink], timeout_ms: int) -> _ReadResult:
        """指定されたストリームから次のフレームを取得する。"""
        if sink is None:
            return False, None

        # フレーム待機中も別スレッドからストリームを閉じられるようにする。
        expand_mono8_to_bgr8 = self._expand_mono8_to_bgr8
        output_format = self._output_format
        while sink is self._sink and self.is_connected:
            try:
                buffer = sink.snap_single(1000 if timeout_ms == -1 else timeout_ms)
            except ic4.IC4Exception as error:
                if error.code == ic4.ErrorCode.Timeout and timeout_ms == -1:
                    continue
                if error.code in (
                    ic4.ErrorCode.Timeout,
                    ic4.ErrorCode.SnapAborted,
                    ic4.ErrorCode.SinkNotConnected,
                    ic4.ErrorCode.DeviceInvalid,
                ) or sink is not self._sink or not self.is_connected:
                    return False, None
                raise

            try:
                frame = _image.convert_frame(
                    buffer, output_format, self._software_flip_axes, expand_mono8_to_bgr8
                )
            finally:
                buffer.release()

            if sink is self._sink and self.is_connected:
                return True, frame
        return False, None

    def restart_stream(self) -> None:
        """接続中のカメラで、現在の出力形式のまま撮影を停止・再開する。

        フレームが途絶えたときに呼び、再開後の read() で復帰を確認する。
        新しいストリームの開始に失敗した場合、auto_reconnect が有効なら再接続を試みる。

        Raises:
            ConnectionError: カメラに接続されていない場合。
            RuntimeError: カメラの設定画面が開いている場合。
            ic4.IC4Exception: ストリームの停止または再開に失敗した場合。
        """
        with self._lock:
            self._check_dialog_closed()
            if not self.is_connected:
                raise ConnectionError("カメラに接続されていません。")
            if self._grabber.is_streaming:
                self._grabber.stream_stop()
            self._sink = None
            try:
                self._start_stream()
            finally:
                if self._sink is None and self._reconnect_event is not None:
                    self._reconnect_event.set()

    def release(self) -> None:
        """画像取得と通知を終了する。設定画面の表示中は、画面を閉じた後にデバイスを閉じる。"""
        with self._lock:
            self._release_resources()

    def save_properties(self, file_path: _Path) -> None:
        """デバイス状態と画像の向きを同じ JSON に保存する。

        通常は rotation に 0 または 180 を保存する。片軸だけの反転は回転角で
        表現できないため、flip に左右・上下の順で真偽値を保存する。

        Args:
            file_path: 保存先のパス。
        """
        with self._lock:
            flips = _properties.get_flip(self._grabber.device_property_map, self._software_flip_axes)
            _config.save_config(file_path, self._grabber.device_save_state(), flips)

    def _open_config(self, path: Path, config: _Config) -> None:
        """撮影開始前にデバイスを開き、指定された向きを適用する。"""
        if config is None:
            self._grabber.device_open_from_state_file(str(path))
            self._software_flip_axes = ()
            return
        state, flips = config
        self._grabber.device_open_from_state(state)
        if flips is None:
            # IC Capture 4 の ReverseX/Y はデバイス状態に含まれるため上書きしない。
            self._software_flip_axes = ()
            return
        self._software_flip_axes = ()
        self._apply_flip({ic4.PropId.REVERSE_X: flips[0], ic4.PropId.REVERSE_Y: flips[1]})

    def _start_after_open(self) -> None:
        """カメラを開いた直後の設定に合わせて受信方式を選ぶ。"""
        self._software_trigger = _properties.detect_software_trigger(self._grabber.device_property_map)
        self._start_stream()

    def load_properties(self, config_file_path: _Path, *, device: Optional[str] = None) -> None:
        """設定 JSON に記録されたカメラを開き、撮影設定を適用する。

        Args:
            config_file_path: 読み込む設定ファイルのパス。
            device: IC Capture 4 の設定から選択するカメラのシリアル番号。

        Raises:
            TypeError: device が文字列でも None でもない場合。
            ValueError: IC Capture 4 以外の設定とシリアル番号を同時に指定した場合。
            FileNotFoundError: 設定ファイルが見つからなかった場合。
            RuntimeError: カメラの設定画面が開いている場合。
            ic4.IC4Exception: カメラの設定復元やストリーム開始に失敗した場合。
        """
        if device is not None and not isinstance(device, str):
            raise TypeError("device にはシリアル番号を文字列で指定してください。")
        config_path = Path(config_file_path)

        with self._lock:
            self._check_dialog_closed()
            config = _config.read_config(config_path, device)
            self._register_disconnect_callback()
            previous_state = self._grabber.device_save_state() if self._grabber.is_device_valid else None
            previous_axes = self._software_flip_axes
            previous_trigger = self._software_trigger
            # 新しいストリームを開き、設定切り替え前のフレームを残さない。
            self._close_device()
            try:
                self._open_config(config_path, config)
                self._start_after_open()
                self._remember_camera_state()
            except (FileNotFoundError, ic4.IC4Exception) as load_error:
                self._close_device()
                self._software_flip_axes = previous_axes
                self._software_trigger = previous_trigger
                if previous_state is not None:
                    try:
                        self._grabber.device_open_from_state(previous_state)
                        self._start_after_open()
                    except ic4.IC4Exception as restore_error:
                        self._close_device()
                        # 設定変更による切断では、SDK の切断通知が届かないことがある。
                        if self._reconnect_event is not None:
                            self._reconnect_event.set()
                        raise load_error from restore_error
                raise

    def set_software_trigger(self, enabled: bool) -> None:
        """撮影を再開し、ソフトウェアトリガー撮影と連続撮影を切り替える。

        Args:
            enabled: True でトリガー待ち、False で連続撮影。
        """
        if not isinstance(enabled, bool):
            raise TypeError("enabled には bool を指定してください。")
        with self._camera_setting_change("トリガー", restart_stream=True):
            _properties.set_software_trigger(self._grabber.device_property_map, enabled)
            self._software_trigger = enabled

    def software_trigger(self) -> None:
        """画像の到着を待たずに、接続中のカメラにトリガーを発行する。

        Raises:
            RuntimeError: トリガーが無効、または設定画面が開いている場合。
            ConnectionError: 撮影中のカメラに接続できない場合。
            ic4.IC4Exception: コマンドの実行に失敗した場合。
        """
        with self._lock:
            self._check_dialog_closed()
            if not self._software_trigger:
                raise RuntimeError("先に set_software_trigger(True) を呼び出してください。")
            if self._sink is None or not self.is_connected:
                raise ConnectionError("カメラが撮影中ではありません。")
            self._grabber.device_property_map.execute_command(ic4.PropId.TRIGGER_SOFTWARE)

    def set_exposure_ms(self, exposure_ms: float, *, restart_stream: bool = False) -> None:
        """手動露光に切り替える。

        Args:
            exposure_ms: 露光時間（ミリ秒）。
            restart_stream: True なら撮影を停止して露光を設定する。次の read() で
                変更前のストリームの画像を受け取りたくない場合に使う。既定は撮影を継続する。

        Raises:
            ValueError: 露光時間が設定範囲外の場合。
            RuntimeError: カメラが露光設定の変更を受け付けなかった場合や設定画面が開いている場合。
            ConnectionError: 露光変更後にカメラとの接続が失われた場合。
            ic4.IC4Exception: ストリームの停止、再開、再接続用の状態保存に失敗した場合。
        """
        with self._manual_setting_change("露光時間", restart_stream=restart_stream) as properties:
            _properties.set_exposure_ms(properties, exposure_ms)

    def set_gain(self, gain: float, *, restart_stream: bool = False) -> None:
        """自動ゲインを解除して手動ゲインを設定する。

        Args:
            gain: カメラの Gain プロパティが使用する単位で指定するゲイン値。
            restart_stream: True なら撮影を停止してゲインを設定する。次の read() で
                変更前のストリームの画像を受け取りたくない場合に使う。既定は撮影を継続する。

        Raises:
            ValueError: ゲインが設定範囲外の場合や、整数型のゲインに小数を指定した場合。
            RuntimeError: カメラがゲイン設定の変更を受け付けなかった場合や設定画面が開いている場合。
            ConnectionError: ゲイン変更後にカメラとの接続が失われた場合。
            ic4.IC4Exception: ストリームの停止、再開、再接続用の状態保存に失敗した場合。
        """
        with self._manual_setting_change("ゲイン", restart_stream=restart_stream) as properties:
            _properties.set_gain(properties, gain)

    def set_property(self, name: str, value: Union[int, float, bool, str]) -> None:
        """撮影を続けたまま、指定したデバイスプロパティに値を書き込む。

        Args:
            name: カメラが公開するプロパティ名。
            value: カメラの単位で指定する値。列挙型では選択肢名を指定できる。

        Raises:
            RuntimeError: カメラの設定画面が開いている場合。
            TypeError: IC4 が対応していない型の値を渡した場合。
            ic4.IC4Exception: 書き込みや再接続用の状態保存に失敗した場合。
        """
        with self._camera_setting_change(name, restart_stream=False):
            self._grabber.device_property_map.set_value(name, value)

    def get_property_info(self, name: str) -> Dict[str, Any]:
        """デバイスプロパティの値と設定条件を取得する。

        Args:
            name: カメラが公開するプロパティ名。

        Returns:
            型、現在値、書き込み制限、数値の範囲と刻み幅、列挙型の選択肢を持つ辞書。
            該当しない範囲や選択肢は None。
        """
        with self._lock:
            return _properties.get_property_info(self._grabber.device_property_map, name)

    def get_exposure_ms(self) -> Dict[str, Any]:
        """露光時間、範囲、刻み幅をミリ秒で返し、自動露光の状態を含める。"""
        with self._lock:
            return _properties.get_exposure_ms(self._grabber.device_property_map)

    def get_gain(self) -> Dict[str, Any]:
        """ゲインの型、値、範囲、刻み幅と自動ゲインの状態を返す。"""
        with self._lock:
            return _properties.get_gain(self._grabber.device_property_map)

    def available_output_formats(self) -> Tuple[str, ...]:
        """撮影を続けながら、現在の入力で選べる出力形式を調べる。

        Returns:
            read() で NumPy 配列として取得できる形式名のタプル。

        Raises:
            ConnectionError: カメラに接続されていない場合。
        """
        with self._lock:
            if not self.is_connected:
                raise ConnectionError("カメラに接続されていません。")
            return self._available_output_formats(_image.source_format(self._grabber.device_property_map))

    def _available_output_formats(self, source: Optional[ic4.PixelFormat]) -> Tuple[str, ...]:
        current = self._output_format if self._sink is not None else None
        return _image.available_output_formats(source, current)

    def set_output_format(self, pixel_format: str) -> None:
        """撮影を一時停止し、read() が返す配列の形式を切り替える。

        OpenCV 向けの既定は BGR8。モノクロの階調を Mono16 で取得する場合や、
        Bayer 配列を利用側で処理する場合に切り替える。

        Args:
            pixel_format: available_output_formats() に含まれる形式名。

        Raises:
            ValueError: 現在の入力で選べない形式を指定した場合。
            RuntimeError: カメラの設定画面が開いている場合。
            ConnectionError: カメラに接続されていない場合。
            ic4.IC4Exception: カメラの入力を指定形式に変換できない場合など。
        """
        with self._lock:
            self._check_dialog_closed()
            if not self.is_connected:
                raise ConnectionError("カメラに接続されていません。")
            available = self._available_output_formats(_image.source_format(self._grabber.device_property_map))
            if pixel_format not in available:
                raise ValueError(f"現在の入力で選べる出力形式は {', '.join(available)} です。")
            requested = ic4.PixelFormat[pixel_format]
            if requested == self._output_format and self._sink is not None:
                return
            if self._grabber.is_streaming:
                self._grabber.stream_stop()
            self._sink = None
            try:
                self._start_stream(requested)
            except ic4.IC4Exception:
                if self.is_connected:
                    try:
                        self._start_stream()
                    except ic4.IC4Exception:
                        _logger.exception("出力形式 %s で撮影を再開できませんでした。", self._output_format.name)
                raise
            finally:
                if self._sink is None and self._reconnect_event is not None:
                    self._reconnect_event.set()

    def set_flip(self, *, horizontal: Optional[bool] = None, vertical: Optional[bool] = None) -> None:
        """撮影を一時停止して反転を設定し、カメラが対応しない軸は取得時に反転する。

        鏡像の補正など、左右・上下を個別に変更するときに使う。
        カメラの取り付け方向を 0 度または 180 度に合わせるには set_rotation() を使う。

        Args:
            horizontal: 左右反転の有効・無効。None なら現在値を保持する。
            vertical: 上下反転の有効・無効。None なら現在値を保持する。

        Raises:
            TypeError: 軸の指定が bool または None 以外の場合。
            RuntimeError: カメラの設定画面が開いている場合。
            ConnectionError: 反転設定の変更後に接続が失われた場合。
            ic4.IC4Exception: デバイスへのアクセスやストリームの再開などに失敗した場合。
        """
        axes = {ic4.PropId.REVERSE_X: horizontal, ic4.PropId.REVERSE_Y: vertical}
        requested = {axis: value for axis, value in axes.items() if value is not None}
        if not all(isinstance(value, bool) for value in requested.values()):
            raise TypeError("反転設定には bool または None を指定してください。")
        if not requested:
            return

        with self._camera_setting_change("反転設定", restart_stream=True):
            self._apply_flip(requested)

    def set_rotation(self, rotation: int) -> None:
        """カメラの取り付け方向に合わせて画像を回転する。

        Args:
            rotation: 回転角（度）。0 で両軸の反転を解除し、180 で両軸を反転する。

        Raises:
            ValueError: 回転角が整数の 0 または 180 以外の場合。
        """
        _config.validate_rotation(rotation)
        self.set_flip(horizontal=rotation == 180, vertical=rotation == 180)

    def _apply_flip(self, requested: Dict[str, bool]) -> None:
        self._software_flip_axes = _properties.apply_flip(
            self._grabber.device_property_map, self._software_flip_axes, requested
        )

    def show_property_dialog(self, *, blocking: bool = True) -> None:
        """Windows 標準の IC4 カメラ設定ダイアログを開く。

        Args:
            blocking: False は別スレッドで表示し、呼び出し元のプレビューを継続する。

        Raises:
            ConnectionError: カメラが未接続または解放済みの場合。
            RuntimeError: カメラの設定画面が既に開いている場合。
            ic4.IC4Exception: 接続中のカメラで設定画面の表示に失敗した場合。
        """
        with self._lock:
            self._check_dialog_closed()
            if not self.is_connected:
                raise ConnectionError("カメラに接続されていません。")
            self._dialog_open = True

            if not blocking:
                try:
                    Thread(target=self._run_property_dialog, daemon=True).start()
                except RuntimeError:
                    self._dialog_open = False
                    raise
                return
        self._run_property_dialog()

    def _run_property_dialog(self) -> None:
        """ダイアログを表示し、終了後に設定保存または保留中の解放を行う。"""
        dialog_closed = False
        try:
            ic4.Dialogs.grabber_device_properties(
                self._grabber, parent=0, flags=ic4.PropertyDialogFlags.ALLOW_STREAM_RESTART
            )
            dialog_closed = True
        except ic4.IC4Exception:
            if self.is_connected:
                raise
        finally:
            with self._lock:
                self._dialog_open = False
                try:
                    if self._close_after_dialog:
                        self._close_after_dialog = False
                        self._close_device()
                    elif dialog_closed and self.is_connected:
                        try:
                            enabled = _properties.detect_software_trigger(self._grabber.device_property_map)
                            if enabled != self._software_trigger:
                                if self._grabber.is_streaming:
                                    self._grabber.stream_stop()
                                self._sink = None
                                self._software_trigger = enabled
                                self._start_stream()
                            self._remember_camera_state()
                        except ic4.IC4Exception:
                            if self.is_connected:
                                raise
                finally:
                    if self._reconnect_event is not None:
                        self._reconnect_event.set()

    def list_available_properties(self) -> List[str]:
        """カメラが公開している利用可能なプロパティの名前を返す。"""
        with self._lock:
            return [
                prop.name for prop in self._grabber.device_property_map.all
                if prop.is_available and prop.type != ic4.PropertyType.CATEGORY
            ]

    @property
    def is_connected(self) -> bool:
        """開いているカメラに IC4 がアクセスできる場合に True を返す。"""
        return self._grabber.is_device_valid

    @property
    def width(self) -> int:
        """取得画像の幅を返す。取得停止時は 0 を返す。"""
        image_type = self._stream_image_type()
        return image_type.width if image_type is not None else 0

    @property
    def height(self) -> int:
        """取得画像の高さを返す。取得停止時は 0 を返す。"""
        image_type = self._stream_image_type()
        return image_type.height if image_type is not None else 0

    def _stream_image_type(self) -> Optional[ic4.ImageType]:
        """設定画面によるストリームの一時停止中は画像の型を返さない。"""
        with self._lock:
            if self._sink is None or not self._grabber.is_streaming:
                return None
            try:
                return self._sink.output_image_type
            except ic4.IC4Exception as error:
                if error.code == ic4.ErrorCode.SinkNotConnected or not self.is_connected:
                    return None
                raise

    def _check_dialog_closed(self) -> None:
        """ネイティブの設定画面が使用中のデバイスを変更する処理を防ぐ。"""
        if self._dialog_open:
            raise RuntimeError("カメラの設定画面を閉じてから操作してください。")

    def _wait_for_stream(self, reconnect_event: Event, deadline: Optional[float]) -> Optional[_stream._Sink]:
        """自動再接続でストリームが準備されるまで待つ。

        Args:
            reconnect_event: 待機を開始した時点の再接続イベント。解放時に無効になる。
            deadline: monotonic() と同じ時計で表した期限（秒）。None は無期限。

        Returns:
            再開したストリーム。期限切れ、解放、または復元する状態がない場合は None。
        """
        with self._stream_changed:
            while reconnect_event is self._reconnect_event:
                if self._sink is not None and self.is_connected:
                    return self._sink
                if self._reconnect_state is None:
                    break
                remaining = None if deadline is None else deadline - monotonic()
                if remaining is not None and remaining <= 0:
                    break
                self._stream_changed.wait(timeout=remaining)
        return None

    @contextmanager
    def _manual_setting_change(self, label: str, *, restart_stream: bool) -> Iterator[ic4.PropertyMap]:
        """露光・ゲインのプロパティ取得と設定で発生した SDK 例外だけを変換する。"""
        with self._camera_setting_change(label, restart_stream=restart_stream):
            try:
                yield self._grabber.device_property_map
            except ic4.IC4Exception as error:
                raise RuntimeError(f"{label}を設定できませんでした。{error.message}") from error

    @contextmanager
    def _camera_setting_change(self, label: str, *, restart_stream: bool) -> Iterator[None]:
        """設定変更中の排他制御と撮影の再開、再接続用の状態保存を行う。"""
        with self._lock:
            self._check_dialog_closed()
            if restart_stream:
                if self._grabber.is_streaming:
                    self._grabber.stream_stop()
                # 変更前から待機していた read() に古いストリームの画像を返させない。
                self._sink = None
            try:
                yield
                self._remember_camera_state()
            finally:
                if restart_stream:
                    try:
                        if self.is_connected:
                            self._start_stream()
                    finally:
                        # 再開時の例外でも、元のエラーを保ったまま復旧処理を起こす。
                        if self._sink is None and self._reconnect_event is not None:
                            self._reconnect_event.set()

            if restart_stream and self._sink is None:
                raise ConnectionError(f"{label}の変更後にカメラとの接続が切断されました。")

    def _start_stream(self, requested: Optional[ic4.PixelFormat] = None) -> None:
        """指定形式で撮影を開始し、必要に応じてモノクロ入力を Mono8 経由で BGR 化する。"""
        output_format = self._output_format if requested is None else requested
        sink, expand_mono8_to_bgr8 = _stream.setup_stream(self._grabber, output_format, self._software_trigger)
        with self._stream_changed:
            self._expand_mono8_to_bgr8 = expand_mono8_to_bgr8
            self._output_format = output_format
            self._sink = sink
            self._stream_changed.notify_all()

    def _register_disconnect_callback(self) -> None:
        """IC4 がデバイスの切断を検出したときの通知を登録する。"""
        callback = self._on_disconnect
        if self._device_lost_token is not None or (callback is None and not self._auto_reconnect):
            return

        reconnect_event = Event() if self._auto_reconnect else None

        def notify(_grabber: ic4.Grabber) -> None:
            # IC4 の通知スレッドの外で、カメラの操作や呼び出し側への通知を行う。
            if reconnect_event is not None:
                reconnect_event.set()
            if callback is not None:
                Thread(target=callback, daemon=True).start()

        self._device_lost_token = self._grabber.event_add_device_lost(notify)
        if reconnect_event is not None:
            self._reconnect_event = reconnect_event
            Thread(target=self._wait_for_reconnect, args=(ref(self), reconnect_event), daemon=True).start()

    def _remember_camera_state(self) -> None:
        """再接続時に復元する設定と対象の個体を記録する。"""
        if self._auto_reconnect:
            device_name = self._grabber.device_info.unique_name
            self._reconnect_state = (device_name, self._grabber.device_save_state())

    @staticmethod
    def _wait_for_reconnect(capture_ref: "ReferenceType[MyVideoCapture]", reconnect_event: Event) -> None:
        """切断通知を待ち、対象のカメラが戻るまで再接続を試行する。"""
        retry_after = None
        while True:
            reconnect_event.wait(timeout=retry_after)
            reconnect_event.clear()
            capture = capture_ref()
            if capture is None:
                return
            callback = None
            try:
                with capture._lock:
                    if reconnect_event is not capture._reconnect_event:
                        return
                    if (
                        capture._dialog_open
                        or capture._reconnect_state is None
                        or (capture.is_connected and capture._sink is not None)
                    ):
                        retry_after = None
                        continue

                    # ドライバーの再検出や一時的なオープン失敗に備えて再試行する。
                    retry_after = 1.0
                    try:
                        if capture._try_reconnect(*capture._reconnect_state):
                            retry_after = None
                            callback = capture._on_reconnect
                    except ic4.IC4Exception:
                        _logger.debug("カメラの再接続に失敗しました。", exc_info=True)
            finally:
                # 待機中はインスタンスの破棄を妨げない。
                del capture
            if callback is not None:
                Thread(target=callback, daemon=True).start()
                del callback

    def _try_reconnect(self, device_name: str, state: bytearray) -> bool:
        """呼び出し側が _lock を保持し、復元用の状態を確認した後に同じ個体の撮影再開を試みる。"""
        self._close_device()
        if not any(device.unique_name == device_name for device in ic4.DeviceEnum.devices()):
            return False

        try:
            self._grabber.device_open_from_state(state)
            if self._grabber.device_info.unique_name != device_name:
                return False
            self._start_after_open()
            return True
        finally:
            if self._sink is None:
                self._close_device()

    def _release_resources(self) -> None:
        """通知登録を解除し、カメラを閉じる。"""
        with self._stream_changed:
            reconnect_event = self._reconnect_event
            self._reconnect_event = None
            self._reconnect_state = None
            self._sink = None
            self._stream_changed.notify_all()
        if reconnect_event is not None:
            reconnect_event.set()

        try:
            if self._device_lost_token is not None:
                self._grabber.event_remove_device_lost(self._device_lost_token)
                self._device_lost_token = None
        finally:
            if self._dialog_open:
                self._close_after_dialog = True
            else:
                self._close_device()

    def _close_device(self) -> None:
        """カメラを閉じ、IC4 に現在のストリームを停止させる。"""
        self._sink = None
        if self._grabber.is_device_open:
            self._grabber.device_close()
