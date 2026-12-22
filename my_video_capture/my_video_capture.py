"""IC4 カメラの撮影、設定変更、切断通知と自動再接続を管理する。"""

import logging
from contextlib import contextmanager
from errno import ENOENT
from functools import wraps
from math import ceil
from operator import index
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from time import monotonic
from types import TracebackType
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, SupportsIndex, Tuple, Type, TypeVar, Union, cast
from weakref import ReferenceType, ref

import imagingcontrol4 as ic4
import numpy as np

from . import _config, _image, _properties, _stream
from ._config import _Config, _Path
from ._errors import CameraConfigError, CameraConnectionError, CameraError, CameraStateError


_Callback = Callable[[], object]
_Method = TypeVar("_Method", bound=Callable[..., Any])
_ReadResult = Union[Tuple[Literal[True], np.ndarray], Tuple[Literal[False], None]]
_library_lock = Lock()
_logger = logging.getLogger(__name__)


def _translate_camera_errors(method: _Method) -> _Method:
    """内部での再試行や復元を終えても残った SDK の例外を公開用に変換する。"""

    @wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """元のメソッドが送出した IC4Exception を CameraError に変換する。

        Args:
            *args: 元のメソッドに渡す位置引数。
            **kwargs: 元のメソッドに渡すキーワード引数。

        Returns:
            元のメソッドの戻り値。

        Raises:
            CameraError: IC4 の操作に失敗した場合。元の例外は __cause__ に保持する。
        """
        try:
            return method(*args, **kwargs)
        except ic4.IC4Exception as error:
            if error.code in (ic4.ErrorCode.DeviceNotFound, ic4.ErrorCode.DeviceInvalid):
                raise CameraConnectionError(error.message) from error
            if error.code == ic4.ErrorCode.InvalidOperation:
                raise CameraStateError(error.message) from error
            raise CameraError(error.message) from error

    return cast(_Method, wrapper)


def _init_library() -> None:
    """カメラの列挙と撮影でプロセス共通の SDK 初期化を共有する。"""
    with _library_lock:
        try:
            ic4.Library.get_version_info(ic4.VersionInfoFlags.IC4)
            return
        except RuntimeError:
            # 未初期化時の例外は、初期化そのものの失敗と区別する。
            pass

        try:
            ic4.Library.init()
        except (RuntimeError, FileNotFoundError) as error:
            raise CameraError(str(error)) from error


class MyVideoCapture:
    """IC Imaging Control 4 を使ってカメラ 1 台から画像を取得する。

    Attributes:
        is_connected (bool): IC4 がカメラにアクセスできる場合は True。
        width (int): 取得画像の幅（ピクセル）。取得停止時は 0。
        height (int): 取得画像の高さ（ピクセル）。取得停止時は 0。
    """

    @_translate_camera_errors
    def __init__(
        self,
        config_file_path: _Path = "",
        *,
        on_disconnect: Optional[_Callback] = None,
        auto_reconnect: bool = False,
        on_reconnect: Optional[_Callback] = None,
    ) -> None:
        """カメラを開いて画像取得を開始する。

        Args:
            config_file_path: ライブラリ設定、IC4 デバイス状態、または IC Capture 4 の設定 JSON。
            on_disconnect: カメラが切断されたときに別スレッドで呼ぶ引数なしの関数。省略時は通知しない。
            auto_reconnect: True の場合は同じカメラが戻ったときに最新の設定を復元し、画像取得を再開する。
            on_reconnect: 自動再接続で画像取得を再開したときに別スレッドで呼ぶ引数なしの関数。

        Raises:
            TypeError: 通知用の引数が呼び出せない場合。
            FileNotFoundError: 指定した設定ファイルが存在しない場合。
            CameraConfigError: 設定ファイルを読み取れないか、形式が不正な場合。
            CameraConnectionError: 対象のカメラが見つからないか、接続が失われた場合。
            CameraError: カメラの初期化、設定の適用、画像取得の開始に失敗した場合。
        """
        for name, callback in (("on_disconnect", on_disconnect), ("on_reconnect", on_reconnect)):
            if callback is not None and not callable(callback):
                raise TypeError(f"{name} には引数なしの関数を指定してください。")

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
        self._reconnect_generation = 0
        # 同じ個体に設定を復元するため、一意名とデバイス状態を組で保持する。
        self._reconnect_state: Optional[Tuple[str, bytearray]] = None
        self._dialog_open = False
        self._released = False

        with self._lock:
            try:
                self._register_disconnect_callback()
                if config_file_path:
                    path = Path(config_file_path)
                    self._open_config(path, _config.read_config(path))
                else:
                    devices = ic4.DeviceEnum.devices()
                    if not devices:
                        raise CameraConnectionError("IC4 対応カメラが見つかりません。")
                    self._grabber.device_open(devices[0])
                self._start_after_open()
                self._remember_camera_state()
            except BaseException:
                self._release_resources()
                raise

    def __enter__(self) -> "MyVideoCapture":
        """カメラを with ブロックで利用できるようにする。

        Returns:
            このカメラインスタンス。
        """
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        """with ブロックの終了時にカメラと通知登録を解放する。

        Args:
            exc_type: ブロック内で発生した例外の型。正常終了時は None。
            exc_value: 発生した例外。正常終了時は None。
            traceback: 例外のトレースバック。正常終了時は None。

        Raises:
            CameraError: カメラや通知登録の解放に失敗した場合。
        """
        self.release()

    def __del__(self) -> None:
        """破棄時に残っているカメラと通知登録の解放を試みる。"""
        if hasattr(self, "_released"):
            try:
                with self._lock:
                    self._release_resources()
            except Exception:
                # インタープリター終了時は IC4 が既に終了していることがある。
                pass

    @_translate_camera_errors
    def read(self, timeout_ms: SupportsIndex = -1) -> _ReadResult:
        """次のフレームを取得する。

        Args:
            timeout_ms: 自動再接続を含む待機時間（ミリ秒）。-1 は無期限、0 は待機なし。

        Returns:
            成功時は (True, frame)。既定は BGR の uint8 配列。モノクロ指定時は2次元配列。
            取得できなければ (False, None)。自動再接続中は指定した期限まで復帰を待つ。

        Raises:
            TypeError: 待機時間を整数として扱えない場合。
            ValueError: 待機時間が -1 未満の場合。
            CameraError: 画像取得中に予期しないエラーが発生した場合。
        """
        timeout_ms = index(timeout_ms)
        if timeout_ms < -1:
            raise ValueError("タイムアウトは -1 または 0 以上の整数で指定してください。")

        reconnect_event = self._reconnect_event
        if reconnect_event is None:
            return self._read_frame(self._sink, timeout_ms)

        deadline = None if timeout_ms == -1 else monotonic() + timeout_ms / 1000
        while reconnect_event is self._reconnect_event:
            stream = self._wait_for_stream(reconnect_event, deadline)
            if stream is None:
                break
            sink, generation = stream
            wait_ms = -1 if deadline is None else max(0, ceil((deadline - monotonic()) * 1000))
            result = self._read_frame(sink, wait_ms)
            if result[0] or (deadline is not None and monotonic() >= deadline):
                return result
            # 旧ストリームの中断を受け取る前に再接続が完了している場合も、新しい画像を待つ。
            if self.is_connected and generation == self._reconnect_generation:
                return result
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

    @_translate_camera_errors
    def restart_stream(self) -> None:
        """接続中のカメラで、現在の出力形式のまま撮影を停止・再開する。

        フレームが途絶えたときに呼び、再開後の read() で復帰を確認する。
        新しいストリームの開始に失敗した場合、auto_reconnect が有効なら再接続を試みる。

        Raises:
            CameraConnectionError: カメラに接続されていない場合。
            CameraStateError: カメラが解放済みか、設定画面が開いている場合。
            CameraError: ストリームの停止または再開に失敗した場合。
        """
        with self._lock:
            self._check_dialog_closed()
            self._check_connected()
            if self._grabber.is_streaming:
                self._grabber.stream_stop()
            self._sink = None
            try:
                self._start_stream()
            finally:
                if self._sink is None and self._reconnect_event is not None:
                    self._reconnect_event.set()

    @_translate_camera_errors
    def release(self) -> None:
        """画像取得、通知、再接続の待機を終了する。

        設定画面の表示中は、画面を閉じた後にデバイスを閉じる。

        Raises:
            CameraError: IC4 の通知登録の解除やデバイスの解放に失敗した場合。
        """
        with self._lock:
            self._release_resources()

    @_translate_camera_errors
    def save_properties(self, file_path: _Path) -> None:
        """デバイス状態と画像の向きを同じ JSON に保存する。

        flip に左右・上下の順で反転の有無を保存する。

        Args:
            file_path: 保存先のパス。

        Raises:
            CameraConnectionError: カメラに接続されていない場合。
            CameraStateError: カメラが解放済みの場合。
            CameraError: デバイス状態や画像の向きを取得できなかった場合。
            OSError: 設定ファイルの書き込みや置き換えに失敗した場合。
        """
        with self._lock:
            self._check_connected()
            flips = _properties.get_flip(self._grabber.device_property_map, self._software_flip_axes)
            _config.save_config(file_path, _config.save_device_state(self._grabber), flips)

    def _open_config(self, path: Path, config: _Config) -> None:
        """撮影開始前にデバイスを開き、指定された向きを適用する。"""
        try:
            if config is None:
                self._grabber.device_open_from_state_file(str(path))
                flips = None
            else:
                state, flips = config
                self._grabber.device_open_from_state(state)
        except ic4.IC4Exception as error:
            # 設定が一部でも適用された可能性のある失敗は、読み取りエラーに含めない。
            if config is None and error.code == ic4.ErrorCode.FilePathNotFound:
                raise FileNotFoundError(ENOENT, error.message, str(path)) from error
            if error.code == ic4.ErrorCode.ParseError or (
                config is None and error.code in (ic4.ErrorCode.FileAccessDenied, ic4.ErrorCode.FileFailedToReadData)
            ):
                raise CameraConfigError(f"設定を読み込めません。{path}: {error.message}") from error
            raise

        self._software_flip_axes = ()
        # IC Capture 4 の ReverseX/Y はデバイス状態に含まれるため上書きしない。
        if flips is not None:
            self._apply_flip({ic4.PropId.REVERSE_X: flips[0], ic4.PropId.REVERSE_Y: flips[1]})

    def _start_after_open(self) -> None:
        """カメラを開いた直後の設定に合わせて受信方式を選ぶ。"""
        self._software_trigger = _properties.detect_software_trigger(self._grabber.device_property_map)
        self._start_stream()

    def _update_trigger_mode(self) -> bool:
        """受信方式が変わった場合は旧ストリームを停止し、再開が必要なことを返す。"""
        enabled = _properties.detect_software_trigger(self._grabber.device_property_map)
        if enabled == self._software_trigger:
            return False
        # restart_stream=True の場合は書き込み前に停止済み。
        if self._sink is not None and self._grabber.is_streaming:
            self._grabber.stream_stop()
        self._sink = None
        self._software_trigger = enabled
        return True

    @_translate_camera_errors
    def load_properties(self, config_file_path: _Path) -> None:
        """設定 JSON に記録されたカメラを開き、撮影設定を適用する。

        Args:
            config_file_path: 読み込む設定ファイルのパス。

        Raises:
            FileNotFoundError: 設定ファイルが見つからなかった場合。
            CameraConfigError: 設定ファイルを読み取れないか、形式が不正な場合。
            CameraConnectionError: 設定に記録されたカメラが見つからないか、接続が失われた場合。
            CameraStateError: カメラの設定画面が開いている場合。
            CameraError: カメラの設定復元やストリーム開始に失敗した場合。
        """
        config_path = Path(config_file_path)

        with self._lock:
            self._check_dialog_closed()
            config = _config.read_config(config_path)
            self._register_disconnect_callback()
            previous_state = _config.save_device_state(self._grabber) if self._grabber.is_device_valid else None
            previous_axes = self._software_flip_axes
            previous_trigger = self._software_trigger
            # 新しいストリームを開き、設定切り替え前のフレームを残さない。
            self._close_device()
            try:
                self._open_config(config_path, config)
                self._start_after_open()
                self._remember_camera_state()
            except (FileNotFoundError, CameraConfigError, ic4.IC4Exception) as load_error:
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
                        if isinstance(load_error, (FileNotFoundError, CameraConfigError)):
                            # 元の撮影状態にも戻れなければ、読み取りだけの失敗として扱えない。
                            raise
                        raise load_error from restore_error
                raise
            self._released = False

    @_translate_camera_errors
    def set_software_trigger(self, enabled: bool) -> None:
        """撮影を再開し、ソフトウェアトリガー撮影と連続撮影を切り替える。

        Args:
            enabled: True でトリガー待ち、False で連続撮影。

        Raises:
            TypeError: enabled が bool 以外の場合。
            CameraStateError: カメラが解放済みか、設定画面が開いている場合。
            CameraConnectionError: カメラが未接続か、設定変更中に接続が失われた場合。
            CameraError: トリガーの設定、撮影の停止・再開、状態保存に失敗した場合。
        """
        if not isinstance(enabled, bool):
            raise TypeError("enabled には bool を指定してください。")
        with self._camera_setting_change("トリガー", restart_stream=True):
            _properties.set_software_trigger(self._grabber.device_property_map, enabled)
            self._software_trigger = enabled

    @_translate_camera_errors
    def software_trigger(self) -> None:
        """画像の到着を待たずに、接続中のカメラにトリガーを発行する。

        Raises:
            CameraStateError: 解放済み、設定画面の表示中、トリガー無効、または撮影停止中の場合。
            CameraConnectionError: カメラに接続されていない場合。
            CameraError: コマンドの実行に失敗した場合。
        """
        with self._lock:
            self._check_dialog_closed()
            self._check_connected()
            if not self._software_trigger:
                raise CameraStateError("先に set_software_trigger(True) を呼び出してください。")
            if self._sink is None or not self._grabber.is_streaming:
                raise CameraStateError("カメラが撮影中ではありません。")
            self._grabber.device_property_map.execute_command(ic4.PropId.TRIGGER_SOFTWARE)

    @_translate_camera_errors
    def set_property(
        self, name: str, value: Union[int, float, bool, str], *, restart_stream: bool = False
    ) -> None:
        """入力を検証し、指定項目の自動調整が有効なら解除してから値を設定する。

        Args:
            name: プロパティ名。旧型カメラでも露光時間には ExposureTime を指定できる。
            value: ExposureTime はマイクロ秒（µs）、その他はカメラの単位で指定する値。
                数値は int または float、真偽値は bool、文字列と列挙型の選択肢は str で指定する。
                IC4 が真偽値に対応付けられる列挙型には bool、PixelFormat には数値コードも指定できる。
            restart_stream: True なら撮影を停止してから設定し、新しいストリームで再開する。
                既定でも TriggerMode・TriggerSource の変更で受信方式が変わるときは撮影を再開する。

        Raises:
            ValueError: 範囲、刻み幅、整数値、選択肢、文字列長、出力形式などの制約に合わない場合。
            TypeError: 指定した値の型がプロパティに合わない場合。
            CameraStateError: カメラが解放済みか、設定画面が開いている場合。
            CameraConnectionError: カメラが未接続か、設定変更中に接続が失われた場合。
            CameraError: プロパティの取得・設定、撮影の停止・再開、状態保存に失敗した場合。
        """
        with self._camera_setting_change(name, restart_stream=restart_stream):
            _properties.set_property(self._grabber.device_property_map, name, value, self._output_format)

    @_translate_camera_errors
    def get_property_info(self, name: str) -> Dict[str, Any]:
        """デバイスプロパティの値と設定条件を取得する。

        Args:
            name: プロパティ名。旧型カメラでも露光時間には ExposureTime を指定できる。

        Returns:
            型、現在値、書き込み制限、数値の範囲と刻み幅、列挙型の選択肢を持つ辞書。
            該当しない範囲や選択肢は None。ExposureTime の数値はすべてマイクロ秒（µs）。
            自動調整との対応が定義された項目は auto に現在の状態を返す。未対応なら None。

        Raises:
            CameraConnectionError: カメラに接続されていない場合。
            CameraStateError: カメラが解放済みの場合。
            CameraError: 指定したプロパティが見つからないか、情報を取得できない場合。
        """
        with self._lock:
            self._check_connected()
            return _properties.get_property_info(self._grabber.device_property_map, name)

    @_translate_camera_errors
    def available_output_formats(self) -> Tuple[str, ...]:
        """撮影を続けながら、現在の入力で選べる出力形式を調べる。

        Returns:
            read() で NumPy 配列として取得できる形式名のタプル。

        Raises:
            CameraConnectionError: カメラに接続されていない場合。
            CameraStateError: カメラが解放済みの場合。
            CameraError: 入力形式や変換可能な形式を取得できなかった場合。
        """
        with self._lock:
            self._check_connected()
            return self._available_output_formats(_image.source_format(self._grabber.device_property_map))

    def _available_output_formats(self, source: Optional[ic4.PixelFormat]) -> Tuple[str, ...]:
        """入力形式と撮影中の出力形式から、選択できる出力形式を求める。

        Args:
            source: カメラの入力形式。IC4 が識別できない場合は None。

        Returns:
            出力形式名のタプル。入力形式が不明な場合は使用中の形式だけを返し、
            撮影も停止していれば空のタプルを返す。
        """
        current = self._output_format if self._sink is not None else None
        return _image.available_output_formats(source, current)

    @_translate_camera_errors
    def set_output_format(self, pixel_format: str) -> None:
        """撮影を一時停止し、read() が返す配列の形式を切り替える。

        OpenCV 向けの既定は BGR8。モノクロの階調を Mono16 で取得する場合や、
        Bayer 配列を利用側で処理する場合に切り替える。

        Args:
            pixel_format: available_output_formats() に含まれる形式名。

        Raises:
            ValueError: 現在の入力で選べない形式を指定した場合。
            CameraStateError: カメラが解放済みか、設定画面が開いている場合。
            CameraConnectionError: カメラに接続されていない場合。
            CameraError: カメラの入力を指定形式に変換できない場合など。
        """
        with self._lock:
            self._check_dialog_closed()
            self._check_connected()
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

    @_translate_camera_errors
    def set_flip(self, *, horizontal: Optional[bool] = None, vertical: Optional[bool] = None) -> None:
        """撮影を一時停止して反転を設定し、カメラが対応しない軸は取得時に反転する。

        左右・上下の両方を True にすると画像が 180 度回転する。

        Args:
            horizontal: 左右反転の有効・無効。None なら現在値を保持する。
            vertical: 上下反転の有効・無効。None なら現在値を保持する。

        Raises:
            TypeError: 軸の指定が bool または None 以外の場合。
            CameraStateError: カメラが解放済みか、設定画面が開いている場合。
            CameraConnectionError: カメラが未接続か、設定変更中に接続が失われた場合。
            CameraError: デバイスへのアクセスやストリームの再開などに失敗した場合。
        """
        axes = {ic4.PropId.REVERSE_X: horizontal, ic4.PropId.REVERSE_Y: vertical}
        requested = {axis: value for axis, value in axes.items() if value is not None}
        if not all(isinstance(value, bool) for value in requested.values()):
            raise TypeError("反転設定には bool または None を指定してください。")
        if not requested:
            return

        with self._camera_setting_change("反転設定", restart_stream=True):
            self._apply_flip(requested)

    def _apply_flip(self, requested: Dict[str, bool]) -> None:
        """カメラ側で可能な反転を適用し、画像取得時に反転する軸を更新する。

        Args:
            requested: ReverseX（左右）と ReverseY（上下）のうち、変更する軸と反転の有無。
                指定しなかった軸は現在の設定を維持する。
        """
        self._software_flip_axes = _properties.apply_flip(
            self._grabber.device_property_map, self._software_flip_axes, requested
        )

    def show_property_dialog(self, *, blocking: bool = True) -> None:
        """Windows 標準の IC4 カメラ設定ダイアログを開く。

        Args:
            blocking: False は別スレッドで表示し、呼び出し元のプレビューを継続する。

        Raises:
            CameraConnectionError: カメラに接続されていない場合。
            CameraStateError: カメラが解放済みか、設定画面が既に開いている場合。
            CameraError: 接続中のカメラで設定画面の表示に失敗した場合。
        """
        with self._lock:
            self._check_dialog_closed()
            self._check_connected()
            self._dialog_open = True

            if not blocking:
                try:
                    Thread(target=self._run_property_dialog, daemon=True).start()
                except RuntimeError as error:
                    self._dialog_open = False
                    raise CameraError(str(error)) from error
                return
        self._run_property_dialog()

    @_translate_camera_errors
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
                    if self._released:
                        self._close_device()
                    elif dialog_closed and self.is_connected:
                        try:
                            if self._update_trigger_mode():
                                self._start_stream()
                            self._remember_camera_state()
                        except ic4.IC4Exception:
                            if self.is_connected:
                                raise
                finally:
                    if self._reconnect_event is not None:
                        self._reconnect_event.set()

    @_translate_camera_errors
    def list_available_properties(self) -> List[str]:
        """カメラが公開している利用可能なプロパティの名前を返す。

        Returns:
            カテゴリーを除いた、現在利用できるプロパティ名のリスト。

        Raises:
            CameraConnectionError: カメラに接続されていない場合。
            CameraStateError: カメラが解放済みの場合。
            CameraError: 接続中のカメラでプロパティの列挙に失敗した場合。
        """
        with self._lock:
            self._check_connected()
            return [
                prop.name for prop in self._grabber.device_property_map.all
                if prop.is_available and prop.type != ic4.PropertyType.CATEGORY
            ]

    @property
    @_translate_camera_errors
    def is_connected(self) -> bool:
        """開いているカメラに IC4 がアクセスできる場合に True を返す。"""
        return self._grabber.is_device_valid

    @property
    @_translate_camera_errors
    def width(self) -> int:
        """取得画像の幅を返す。取得停止時は 0 を返す。"""
        image_type = self._stream_image_type()
        return image_type.width if image_type is not None else 0

    @property
    @_translate_camera_errors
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

    def _check_connected(self) -> None:
        """明示的な解放と、再接続できる可能性がある切断を区別する。"""
        if self._released:
            raise CameraStateError("カメラは解放済みです。")
        if not self.is_connected:
            raise CameraConnectionError("カメラに接続されていません。")

    def _check_dialog_closed(self) -> None:
        """ネイティブの設定画面が使用中のデバイスを変更する処理を防ぐ。"""
        if self._dialog_open:
            raise CameraStateError("カメラの設定画面を閉じてから操作してください。")

    def _wait_for_stream(
        self, reconnect_event: Event, deadline: Optional[float]
    ) -> Optional[Tuple[_stream._Sink, int]]:
        """自動再接続でストリームが準備されるまで待つ。

        Args:
            reconnect_event: 待機を開始した時点の再接続イベント。解放時に無効になる。
            deadline: monotonic() と同じ時計で表した期限（秒）。None は無期限。

        Returns:
            ストリームと再接続の世代。期限切れ、解放、または復元する状態がない場合は None。
        """
        with self._stream_changed:
            while reconnect_event is self._reconnect_event:
                generation = self._reconnect_generation
                sink = self._sink
                if sink is not None and self.is_connected:
                    return sink, generation
                if self._reconnect_state is None:
                    break
                remaining = None if deadline is None else deadline - monotonic()
                if remaining is not None and remaining <= 0:
                    break
                self._stream_changed.wait(timeout=remaining)
        return None

    @contextmanager
    def _camera_setting_change(self, setting: str, *, restart_stream: bool) -> Iterator[None]:
        """設定変更中の排他制御と撮影の再開、再接続用の状態保存を行う。"""
        with self._lock:
            self._check_dialog_closed()
            self._check_connected()
            # 入力形式は実際に変換できた時点で確定する。露光などは一時的な切断時も変更を維持する。
            save_after_restart = restart_stream and setting == ic4.PropId.PIXEL_FORMAT
            if restart_stream:
                if self._grabber.is_streaming:
                    self._grabber.stream_stop()
                # 変更前から待機していた read() に古いストリームの画像を返させない。
                self._sink = None
            change_succeeded = False
            try:
                yield
                if setting in (ic4.PropId.TRIGGER_MODE, ic4.PropId.TRIGGER_SOURCE) and self._update_trigger_mode():
                    restart_stream = True
                if not save_after_restart:
                    self._remember_camera_state()
                change_succeeded = True
            finally:
                if restart_stream:
                    try:
                        if self.is_connected:
                            self._start_stream()
                    except Exception:
                        if change_succeeded:
                            raise
                        _logger.exception("%sの変更に失敗した後、撮影も再開できませんでした。", setting)
                    finally:
                        if self._sink is None and self._reconnect_event is not None:
                            self._reconnect_event.set()

            if restart_stream and self._sink is None:
                raise CameraConnectionError(f"{setting}の変更後にカメラとの接続が切断されました。")
            if save_after_restart:
                self._remember_camera_state()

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
            """切断時に再接続の待機を解除し、登録済みのコールバックを別スレッドで呼ぶ。

            Args:
                _grabber: IC4 が切断を検出したグラバー。
            """
            # IC4 の通知スレッドの外で、カメラの操作や呼び出し側への通知を行う。
            if reconnect_event is not None:
                reconnect_event.set()
            if callback is not None:
                Thread(target=callback, daemon=True).start()

        self._device_lost_token = self._grabber.event_add_device_lost(notify)
        if reconnect_event is not None:
            try:
                Thread(target=self._wait_for_reconnect, args=(ref(self), reconnect_event), daemon=True).start()
            except RuntimeError as error:
                # 解放後の load_properties() でも、次回は通知と待機を登録し直せるようにする。
                self._grabber.event_remove_device_lost(self._device_lost_token)
                self._device_lost_token = None
                raise CameraError(str(error)) from error
            self._reconnect_event = reconnect_event

    def _remember_camera_state(self) -> None:
        """再接続時に復元する設定と対象の個体を記録する。"""
        if self._auto_reconnect:
            device_name = self._grabber.device_info.unique_name
            self._reconnect_state = (device_name, _config.save_device_state(self._grabber))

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

        # デバイスを開くとストリームの準備前でも is_connected が True になる。
        self._reconnect_generation += 1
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
        self._released = True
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
            if not self._dialog_open:
                self._close_device()

    def _close_device(self) -> None:
        """カメラを閉じ、IC4 に現在のストリームを停止させる。"""
        self._sink = None
        if self._grabber.is_device_open:
            self._grabber.device_close()
