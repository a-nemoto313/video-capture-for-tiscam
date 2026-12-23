"""IC4 カメラの撮影、設定変更、切断通知と自動再接続を管理する。

MyVideoCapture は IC4 の Grabber（カメラの接続と撮影を管理するオブジェクト）と
シンク（撮影した画像を受け取るオブジェクト）を持つ。
カメラからシンクへの画像転送をストリームと呼ぶ。
_stream はシンクの生成と受信、_image は read() が返す画像の画素形式の選択と配列変換、
_properties はカメラごとの設定操作、_config はカメラの識別情報と撮影設定の保存・読み込みを担当する。
"""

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
    """内部での再試行や復元を終えても残った SDK の例外を公開用に変換する。

    対象のメソッドを呼び出し、メソッド内で処理しきれなかった IC4Exception を捕捉する。
    カメラが見つからないかアクセスできない場合は CameraConnectionError、操作が無効な場合は
    CameraStateError、それ以外の IC4Exception は CameraError に変換する。
    元の SDK 例外は __cause__ に保持する。

    Args:
        method: SDK の例外を変換する対象のメソッド。

    Returns:
        元のメソッドに引数を渡して実行する関数。引数の情報や Docstring も引き継ぐ。
    """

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
    """カメラの列挙と撮影でプロセス共通の SDK 初期化を共有する。

    複数のカメラを同時に開いても SDK の初期化が競合しないよう、
    _library_lock 内でバージョン情報を取得して初期化済みか確認する。
    未初期化による RuntimeError が発生した場合は Library.init() を呼ぶ。

    Raises:
        CameraError: SDK の初期化に必要な DLL が見つからないか、初期化に失敗した場合。
    """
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

    _grabber でカメラを開き、_sink を接続して撮影を開始する。
    read() は画像バッファ（IC4 が管理する画像データのメモリ領域）を NumPy 配列に変換して返す。
    _lock によりカメラの接続・解放、設定変更、撮影の停止・再開が同時に行われるのを防ぐ。
    read() は画像を待つ間にこのロックを保持しないため、別スレッドから撮影を停止できる。
    自動再接続では以下の 2 種類の通知を使う。

    * _reconnect_event（Event）: 再接続専用スレッドに再接続の必要性を確認させる。
    * _stream_changed（Condition）: 撮影開始や解放を、撮影再開を待っている read() に通知する。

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

        SDK を初期化し、切断通知と自動再接続に必要な情報を準備する。
        設定が指定されていれば記録された個体を開いて設定を適用し、省略時は
        最初に検出したカメラを開く。その後、カメラの設定に応じて受信方式を選び、
        既定の BGR8 出力で撮影を開始する。自動再接続が有効ならカメラの識別情報と撮影設定を保存する。
        初期化途中で失敗した場合は、確保済みのカメラや通知登録を解放する。

        Args:
            config_file_path: ライブラリ独自形式、IC4 形式のカメラの識別情報と撮影設定、
                または IC Capture 4 の設定 JSON のパス。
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
                    self._open_device_from_config(path, _config.read_config(path))
                else:
                    devices = ic4.DeviceEnum.devices()
                    if not devices:
                        raise CameraConnectionError("IC4 対応カメラが見つかりません。")
                    self._grabber.device_open(devices[0])
                self._start_capture_after_open()
                self._save_reconnect_state()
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
        """破棄時に残っているカメラと通知登録の解放を試みる。

        初期化途中のインスタンスも対象になるため、解放に必要な属性が存在するか確認する。
        インタープリター終了時などの解放エラーはここで抑制する。
        """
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

        自動再接続が有効な場合は、撮影の再開と画像の到着を共通の期限まで待つ。
        取得に失敗しても、切断中または待機中に再接続が試行された場合は残り時間で再度取得を試みる。
        _reconnect_generation の値を取得前後で比較することで、
        自動再接続の試行と手動の撮影再開による中断を区別する。

        Args:
            timeout_ms: 自動再接続を含む待機時間（ミリ秒）。-1 は無期限、0 は待機なし。

        Returns:
            成功時は (True, frame)。既定は BGR の uint8 配列。Mono8・Mono16 指定時は 2 次元配列。
            取得できなければ (False, None)。

        Raises:
            TypeError: 待機時間を整数として扱えない場合。
            ValueError: 待機時間が -1 未満の場合。
            CameraError: 画像取得中に想定外の IC4Exception が発生した場合。
            RuntimeError: 取得画像の画素形式が IC4 の NumPy 配列化に対応していない場合。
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
            # 中断の検出より先に再接続が完了した場合も、新しい画像を待つ。
            if self.is_connected and generation == self._reconnect_generation:
                return result
        return False, None

    def _read_frame(self, sink: Optional[_stream._Sink], timeout_ms: int) -> _ReadResult:
        """指定されたストリームから次のフレームを取得する。

        フレームの待機中に停止や再接続ができるよう _lock を保持せずに画像を待つ。
        無期限待機は 1 秒ずつ繰り返し、タイムアウトするたびに指定された sink が
        現在の self._sink と同じオブジェクトか、カメラが接続中かを確認する。
        取得した画像バッファのデータは NumPy 配列にコピーし、必ずバッファを解放する。
        取得後にも同じ確認を行い、シンクが切り替わっていたりカメラが切断されていたりすれば
        取得した画像を破棄する。

        Args:
            sink: 取得対象のシンク。使用可能なシンクがなければ None。
            timeout_ms: 待機時間（ミリ秒）。-1 は無期限、0 は待機なし。

        Returns:
            取得成功時は (True, frame)。タイムアウト、ストリームの停止・切り替え、
            またはカメラの切断で取得できなければ (False, None)。

        Raises:
            ic4.IC4Exception: 画像取得時に想定外の SDK エラーが発生した場合。
            RuntimeError: 取得画像の画素形式が IC4 の NumPy 配列化に対応していない場合。
        """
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
    def save_config(self, config_file_path: _Path) -> None:
        """カメラの識別情報と撮影設定、画像の向きを同じ JSON に保存する。

        flip に左右・上下の順で反転の有無を保存する。

        Args:
            config_file_path: 保存先のパス。

        Raises:
            CameraConnectionError: カメラに接続されていない場合。
            CameraStateError: カメラが解放済みの場合。
            CameraError: カメラの識別情報や撮影設定、画像の向きを取得できなかった場合。
            OSError: 設定ファイルの書き込みや置き換えに失敗した場合。
        """
        with self._lock:
            self._check_connected()
            flips = _properties.get_flip(self._grabber.device_property_map, self._software_flip_axes)
            _config.save_config(config_file_path, _config.get_device_state(self._grabber), flips)

    def _open_device_from_config(self, path: Path, config: _Config) -> None:
        """撮影開始前にデバイスを開き、指定された向きを適用する。

        _config.read_config() が返した内容に応じ、SDK に IC4 形式の JSON ファイルを直接読み込ませるか、
        カメラの識別情報と撮影設定を含むバイト列でデバイスを開く。以前のソフトウェア反転軸は初期化する。
        独自形式の反転設定がある場合は適用し、IC4・IC Capture 4 形式では
        撮影設定に含まれる反転設定を使用する。

        Args:
            path: 設定ファイルのパス。SDK がファイルを直接読む場合とエラー表示に使用する。
            config: 検証済みのカメラの識別情報と撮影設定を含むバイト列、および反転設定の組。
                IC4 形式の JSON ファイルなら None。

        Raises:
            FileNotFoundError: SDK が直接読み込むファイルが存在しない場合。
            CameraConfigError: SDK による設定の読み取り・解析に失敗した場合。
            ic4.IC4Exception: デバイスの接続や撮影設定の適用、反転設定に失敗した場合など。
        """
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

    def _start_capture_after_open(self) -> None:
        """カメラを開いた直後の設定に合わせて受信方式を選ぶ。

        起動、設定ファイルの適用、再接続に共通の処理。
        開いたカメラのトリガー設定を読み直して _software_trigger を更新し、
        現在要求されている出力形式で撮影を開始する。

        Raises:
            ic4.IC4Exception: トリガー設定の取得やストリームの開始に失敗した場合。
        """
        self._software_trigger = _properties.detect_software_trigger(self._grabber.device_property_map)
        self._start_stream()

    def _refresh_trigger_mode(self) -> bool:
        """設定変更後のトリガー状態を読み直し、受信方式の変更を反映する。

        ソフトウェアトリガー用の受信キューが必要か以前の判定と比較する。
        必要性が変化したときだけ撮影を停止し、self._sink を None にする。
        呼び出し側は戻り値が True の場合に、新しい受信方式で撮影を開始する。

        Returns:
            受信方式が変わり、新しいストリームの開始が必要なら True。

        Raises:
            ic4.IC4Exception: トリガー設定の取得や撮影の停止に失敗した場合。
        """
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
    def load_config(self, config_file_path: _Path) -> None:
        """設定 JSON に記録されたカメラを開き、撮影設定を適用する。

        ファイルの読み取りと基本形式の検証は撮影の停止前に行い、不必要な撮影中断を防ぐ。
        現在の接続を閉じた後にファイルの読み込みエラーや SDK エラーが発生した場合は、
        保存できていれば変更前の設定で撮影の復元を試みる。
        自動再接続が有効なら、新しい設定への切り替えに成功した場合は再接続用の設定を更新し、
        変更前の撮影の復元にも失敗した場合は再接続を要求する。
        解放済みのインスタンスにも新しい設定を読み込める。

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
            previous_state = _config.get_device_state(self._grabber) if self._grabber.is_device_valid else None
            previous_axes = self._software_flip_axes
            previous_trigger = self._software_trigger
            # 新しいストリームを開き、設定切り替え前のフレームを残さない。
            self._close_device()
            try:
                self._open_device_from_config(config_path, config)
                self._start_capture_after_open()
                self._save_reconnect_state()
            except (FileNotFoundError, CameraConfigError, ic4.IC4Exception) as load_error:
                self._close_device()
                self._software_flip_axes = previous_axes
                self._software_trigger = previous_trigger
                if previous_state is not None:
                    try:
                        self._grabber.device_open_from_state(previous_state)
                        self._start_capture_after_open()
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
    def set_software_trigger_enabled(self, enabled: bool) -> None:
        """撮影を再開し、ソフトウェアトリガー撮影と連続撮影を切り替える。

        設定前に撮影を停止する。有効時はトリガー用のキューシンク、無効時は
        SnapSink を作り直し、以前のストリームで到着した未取得フレームを破棄する。

        Args:
            enabled: True でトリガー待ち、False で連続撮影。

        Raises:
            TypeError: enabled が bool 以外の場合。
            CameraStateError: カメラが解放済みか、設定画面が開いている場合。
            CameraConnectionError: カメラが未接続か、設定変更中に接続が失われた場合。
            CameraError: トリガーの設定、撮影の停止・再開、再接続用の識別情報や撮影設定の保存に失敗した場合。
        """
        if not isinstance(enabled, bool):
            raise TypeError("enabled には bool を指定してください。")
        with self._camera_setting_change("トリガー", restart_stream=True):
            _properties.set_software_trigger_enabled(self._grabber.device_property_map, enabled)
            self._software_trigger = enabled

    @_translate_camera_errors
    def fire_software_trigger(self) -> None:
        """画像の到着を待たずに、接続中のカメラにトリガーを発行する。

        TriggerSoftware コマンドを実行する。撮影済みの画像はキューシンクに保持され、
        次の read() で受信順に取り出す。

        Raises:
            CameraStateError: 解放済み、設定画面の表示中、トリガー無効、または撮影停止中の場合。
            CameraConnectionError: カメラに接続されていない場合。
            CameraError: コマンドの実行に失敗した場合。
        """
        with self._lock:
            self._check_dialog_closed()
            self._check_connected()
            if not self._software_trigger:
                raise CameraStateError("先に set_software_trigger_enabled(True) を呼び出してください。")
            if self._sink is None or not self._grabber.is_streaming:
                raise CameraStateError("カメラが撮影中ではありません。")
            self._grabber.device_property_map.execute_command(ic4.PropId.TRIGGER_SOFTWARE)

    @_translate_camera_errors
    def set_property(
        self, name: str, value: Union[int, float, bool, str], *, restart_stream: bool = False
    ) -> None:
        """入力を検証し、指定項目の自動調整が有効なら解除してから値を設定する。

        プロパティ固有の検証と書き込みは _properties に委ねる。
        設定変更の排他制御、撮影の停止・再開、再接続用の識別情報と撮影設定の更新は
        _camera_setting_change() で行う。

        Args:
            name: プロパティ名。DirectShow の Exposure を公開する機種でも、露光時間は ExposureTime で指定する。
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
            CameraError: プロパティの取得・設定、撮影の停止・再開、再接続用の識別情報や撮影設定の保存に失敗した場合。
        """
        with self._camera_setting_change(name, restart_stream=restart_stream):
            _properties.set_property(self._grabber.device_property_map, name, value, self._output_format)

    @_translate_camera_errors
    def get_property_info(self, name: str) -> Dict[str, Any]:
        """デバイスプロパティの値と設定条件を取得する。

        Args:
            name: プロパティ名。DirectShow の Exposure を公開する機種でも、露光時間は ExposureTime で指定する。

        Returns:
            型、現在値、書き込み制限、数値の範囲と刻み幅、列挙型の選択肢を持つ辞書。
            unit は ExposureTime を含むマイクロ秒の項目では "µs"、その他はカメラが公開する単位。
            該当しない単位、範囲、選択肢は None。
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
    def list_available_output_formats(self) -> Tuple[str, ...]:
        """撮影を続けながら、現在の PixelFormat から read() が返せる画像の画素形式を調べる。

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

    def _available_output_formats(self, source_format: Optional[ic4.PixelFormat]) -> Tuple[str, ...]:
        """カメラが送信する画像から read() が返せる画素形式を求める。

        Args:
            source_format: カメラが IC4 へ送信する画像の画素形式。IC4 が識別できない場合は None。

        Returns:
            read() が返せる画素形式名のタプル。カメラが送信する画素形式が不明なら、
            シンクが設定されている場合は現在の出力形式のみ、シンクがなければ空のタプル。
        """
        current = self._output_format if self._sink is not None else None
        return _image.list_available_output_formats(source_format, current)

    @_translate_camera_errors
    def set_output_format(self, pixel_format: str) -> None:
        """撮影を一時停止し、read() が返す配列の形式を切り替える。

        OpenCV 向けの既定は BGR8。モノクロの階調を Mono16 で取得する場合や、
        Bayer 配列を利用側で処理する場合に切り替える。
        list_available_output_formats() で選べる形式に限り設定できる。
        同じ出力形式のシンクをすでに使用中ならそのまま撮影を続ける。
        SDK のエラーで開始できなければ、接続状態に応じて元の出力形式での再開を試みる。

        Args:
            pixel_format: list_available_output_formats() に含まれる形式名。

        Raises:
            ValueError: カメラが現在送信している画素形式から変換できない形式を指定した場合。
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
            requested_output_format = ic4.PixelFormat[pixel_format]
            if requested_output_format == self._output_format and self._sink is not None:
                return
            if self._grabber.is_streaming:
                self._grabber.stream_stop()
            self._sink = None
            try:
                self._start_stream(requested_output_format)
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
        requested_flips = {axis: value for axis, value in axes.items() if value is not None}
        if not all(isinstance(value, bool) for value in requested_flips.values()):
            raise TypeError("反転設定には bool または None を指定してください。")
        if not requested_flips:
            return

        with self._camera_setting_change("反転設定", restart_stream=True):
            self._apply_flip(requested_flips)

    def _apply_flip(self, requested_flips: Dict[str, bool]) -> None:
        """カメラ側で可能な反転を適用し、画像取得時に反転する軸を更新する。

        カメラ側の機能で反転できない場合に備え、反転が必要な NumPy 配列の軸を
        _software_flip_axes に保持する。配列の変換時にこの情報を使う。

        Args:
            requested_flips: ReverseX（左右）と ReverseY（上下）のうち、変更する軸と反転の有無。
                指定しなかった軸は現在の設定を維持する。

        Raises:
            ic4.IC4Exception: 反転プロパティの設定などに失敗した場合。
        """
        self._software_flip_axes = _properties.apply_flip(
            self._grabber.device_property_map, self._software_flip_axes, requested_flips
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
        """ダイアログを表示し、終了後に設定保存または保留中の解放を行う。

        表示中にも画像やカメラの識別情報・撮影設定を取得できるよう _lock を保持せずに
        IC4 のダイアログを開く。IC4 による一時的なストリームの停止・再開を許可する。
        ダイアログの終了処理では _lock を取得して表示中フラグを解除し、
        解放要求があればデバイスを閉じる。正常終了して接続中ならトリガー設定を確認し、
        必要に応じてストリームを再開して、再接続用の識別情報と撮影設定を更新する。
        ダイアログの表示や表示後の設定更新で SDK エラーが発生した場合、
        接続を失っていればその例外を抑制する。最後に自動再接続が有効ならワーカーに通知する。

        Raises:
            CameraError: 接続中にダイアログの表示、撮影の再開、再接続用の識別情報や撮影設定の保存などに
                失敗した場合。
        """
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
                            if self._refresh_trigger_mode():
                                self._start_stream()
                            self._save_reconnect_state()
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
        """現在のストリームの出力画像の形式とサイズを取得する。

        _lock でストリーム変更との競合を防ぐ。

        Returns:
            シンクの出力画像の型。シンクがない場合、撮影停止中、または切断やシンク未接続による
            SDK エラーで画像の型を取得できない場合は None。

        Raises:
            ic4.IC4Exception: 切断やシンク未接続以外の理由で画像の型を取得できない場合。
        """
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
        """カメラの解放状態と接続状態を検証する。

        Raises:
            CameraStateError: 明示的に解放済みの場合。
            CameraConnectionError: IC4 がデバイスにアクセスできない場合。
        """
        if self._released:
            raise CameraStateError("カメラは解放済みです。")
        if not self.is_connected:
            raise CameraConnectionError("カメラに接続されていません。")

    def _check_dialog_closed(self) -> None:
        """ネイティブの設定画面が使用中のデバイスを変更する処理を防ぐ。

        Raises:
            CameraStateError: カメラの設定ダイアログを表示中の場合。
        """
        if self._dialog_open:
            raise CameraStateError("カメラの設定画面を閉じてから操作してください。")

    def _wait_for_stream(
        self, reconnect_event: Event, deadline: Optional[float]
    ) -> Optional[Tuple[_stream._Sink, int]]:
        """自動再接続で使用可能なシンクが用意されるまで待つ。

        接続中かつ self._sink が存在する場合は、残り時間を確認する前にシンクを返す。
        シンクをまだ使用できない場合は _stream_changed.wait() で期限まで通知を待ち、
        接続状態とシンクの有無を再確認する。

        Args:
            reconnect_event: 待機を開始した時点の再接続イベント。解放時に無効になる。
            deadline: monotonic() と同じ時計で表した期限（秒）。None は無期限。

        Returns:
            使用するシンクと取得時点の再接続カウンター値の組。
            利用可能なシンクがない状態で期限切れや復元用の設定の欠如を検出した場合、
            または解放された場合は None。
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
        """設定変更中の排他制御と撮影の再開、再接続用の識別情報と撮影設定の保存を行う。

        コンテキストマネージャーとして _lock を保持し、接続状態と設定画面を確認する。
        撮影停止を指定された場合は撮影を停止し、_sink を None にしてから設定変更を実行する。
        トリガー関連の設定が成功して受信方式が変わった場合も撮影再開の対象とする。

        通常は設定変更の直後に再接続用の識別情報と撮影設定を保存するが、PixelFormat の変更で
        撮影再開を指定された場合は、変更後のカメラの画素形式から現在の read() の出力形式へ
        変換でき、撮影を開始できたことを確認してから保存する。
        設定変更に失敗した場合も接続が維持されていれば停止した撮影の再開を試みる。
        再開にも失敗した場合はログに記録して元の設定変更エラーを保持する。
        シンクを復旧できなければ自動再接続が有効な場合にワーカーを起こす。

        Args:
            setting: 変更対象のプロパティ名または設定の名称。
            restart_stream: 設定前に撮影を停止し、設定後に再開する場合は True。

        Yields:
            None: _lock を保持した状態で呼び出し側の設定変更を実行できる。

        Raises:
            CameraStateError: 解放済みか、設定画面を表示中の場合。
            CameraConnectionError: 未接続か、設定変更後に撮影を再開できる接続状態でない場合。
            ic4.IC4Exception: 撮影の停止・再開や再接続用の識別情報と撮影設定の保存に失敗した場合。
        """
        with self._lock:
            self._check_dialog_closed()
            self._check_connected()
            # 入力形式は実際に変換できた時点で確定する。露光などは一時的な切断時も変更を維持する。
            save_after_restart = restart_stream and setting == ic4.PropId.PIXEL_FORMAT
            if restart_stream:
                if self._grabber.is_streaming:
                    self._grabber.stream_stop()
                # 設定変更前から待機していた read() に、変更前のストリームの画像を返させない。
                self._sink = None
            change_succeeded = False
            try:
                yield
                if setting in (ic4.PropId.TRIGGER_MODE, ic4.PropId.TRIGGER_SOURCE) and self._refresh_trigger_mode():
                    restart_stream = True
                if not save_after_restart:
                    self._save_reconnect_state()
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
                self._save_reconnect_state()

    def _start_stream(self, requested_output_format: Optional[ic4.PixelFormat] = None) -> None:
        """指定形式で撮影を開始し、新しいシンクを画像取得側に通知する。

        受信する画素形式と Mono8 から BGR8 への変換要否の判定は _stream.setup_stream() が行う。
        撮影開始に成功してから _stream_changed 内でシンク、要求出力形式、変換の要否を更新し、
        notify_all() で待機中の read() に通知する。

        Args:
            requested_output_format: read() が返す画像の画素形式。None の場合は現在の要求形式で再開する。

        Raises:
            ic4.IC4Exception: ストリームの開始に失敗した場合。
        """
        output_format = self._output_format if requested_output_format is None else requested_output_format
        sink, expand_mono8_to_bgr8 = _stream.setup_stream(self._grabber, output_format, self._software_trigger)
        with self._stream_changed:
            self._expand_mono8_to_bgr8 = expand_mono8_to_bgr8
            self._output_format = output_format
            self._sink = sink
            self._stream_changed.notify_all()

    def _register_disconnect_callback(self) -> None:
        """IC4 がデバイスの切断を検出したときの通知を登録する。

        切断通知または自動再接続が必要な場合にだけ登録し、登録トークンで二重登録を防ぐ。
        IC4 の通知処理は再接続イベントの通知と利用側コールバックのスレッド起動にとどめる。
        自動再接続を担当するワーカーはインスタンスの弱参照を受け取り、通常はイベントを待つ。
        ワーカーの起動に失敗した場合は登録を取り消し、次回の登録を可能にする。

        Raises:
            ic4.IC4Exception: 切断通知の登録や登録解除に失敗した場合。
            CameraError: 再接続ワーカーの起動に失敗した場合。
        """
        callback = self._on_disconnect
        if self._device_lost_token is not None or (callback is None and not self._auto_reconnect):
            return

        reconnect_event = Event() if self._auto_reconnect else None

        def notify(_grabber: ic4.Grabber) -> None:
            """切断時に再接続の待機を解除し、登録済みのコールバックを別スレッドで呼ぶ。

            Args:
                _grabber: 切断されたカメラの Grabber。
            """
            # IC4 の通知スレッドの外で、カメラの操作や呼び出し側への通知を行う。
            if reconnect_event is not None:
                reconnect_event.set()
            if callback is not None:
                Thread(target=callback, daemon=True).start()

        self._device_lost_token = self._grabber.event_add_device_lost(notify)
        if reconnect_event is not None:
            try:
                Thread(target=self._run_reconnect_worker, args=(ref(self), reconnect_event), daemon=True).start()
            except RuntimeError as error:
                # 解放後の load_config() でも、次回は通知と待機を登録し直せるようにする。
                self._grabber.event_remove_device_lost(self._device_lost_token)
                self._device_lost_token = None
                raise CameraError(str(error)) from error
            self._reconnect_event = reconnect_event

    def _save_reconnect_state(self) -> None:
        """自動再接続が有効な場合に復元用のカメラの識別情報と撮影設定を更新する。

        同じ機種の別個体に設定を適用しないよう、一意名とカメラの識別情報・撮影設定を含む
        バイト列を組にして保持する。バイト列の取得には撮影範囲の位置を補完する
        _config.get_device_state() を使う。
        ソフトウェア反転軸や要求出力形式はインスタンスの属性として保持する。

        Raises:
            ic4.IC4Exception: カメラの識別情報や撮影設定の取得に失敗した場合。
        """
        if self._auto_reconnect:
            device_name = self._grabber.device_info.unique_name
            self._reconnect_state = (device_name, _config.get_device_state(self._grabber))

    @staticmethod
    def _run_reconnect_worker(capture_ref: "ReferenceType[MyVideoCapture]", reconnect_event: Event) -> None:
        """バックグラウンドで切断通知を待ち、同じ個体への再接続を試行する。

        イベントを受信すると _lock を取得して、解放状態、ダイアログの表示状態、
        復元用の識別情報と撮影設定の有無、現在の接続とストリームの状態を確認する。
        再接続が必要であれば保存した設定を使って試行し、失敗した場合は次の通知または 1 秒後に再試行する。
        設定画面が表示中の場合は終了時の通知を待つ。
        成功時はロックの外で利用側の再接続コールバックを別スレッドで呼び出す。
        イベントが差し替え・解除された場合や参照先が破棄された場合はワーカーを終了する。

        Args:
            capture_ref: 待機中にインスタンスの破棄を妨げないようにする弱参照。
            reconnect_event: 切断や設定変更、解放時に通知されるイベント。
        """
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
        """検出されたカメラが復元対象の個体であることを確認し、撮影を再開する。

        呼び出し側は _lock を保持する。再接続前のカメラとの接続を終了し、カメラを再列挙して
        一意名を照合した後、保存済みのカメラの識別情報と撮影設定を使って開く。
        カメラを開き直す試行の直前に再接続カウンター _reconnect_generation を 1 増やす。
        開いた個体を再確認し、トリガー設定を読み直して現在の出力形式で撮影を開始する。
        デバイスを開いた後にストリームの準備が失敗した場合はデバイスを閉じる。

        Args:
            device_name: 再接続対象のカメラの一意名。
            state: 復元に使うカメラの識別情報と撮影設定を含むバイト列。

        Returns:
            対象カメラの撮影を再開できた場合は True。
            個体が検出できないか、開いた個体が一致しない場合は False。

        Raises:
            ic4.IC4Exception: デバイスの操作、設定の復元、ストリームの開始に失敗した場合。
        """
        self._close_device()
        if not any(device.unique_name == device_name for device in ic4.DeviceEnum.devices()):
            return False

        # デバイスを開くとストリームの準備前でも is_connected が True になる。
        self._reconnect_generation += 1
        try:
            self._grabber.device_open_from_state(state)
            if self._grabber.device_info.unique_name != device_name:
                return False
            self._start_capture_after_open()
            return True
        finally:
            if self._sink is None:
                self._close_device()

    def _release_resources(self) -> None:
        """撮影と再接続を終了し、通知登録を解除してデバイスを閉じる。

        呼び出し側は _lock を保持する。解放済みフラグを立て、シンクと再接続用の情報を解除し、
        _stream_changed で撮影再開を待つ read() に通知する。
        解除前の再接続イベントがあれば通知する。ワーカーは自分が保持するイベントと現行のイベントが
        一致しないことを検出し、自身のスレッドで終了する。
        SDK の切断通知を解除し、デバイスを閉じる。設定画面を表示中の場合は画面の終了処理に
        デバイスのクローズを委ねる。

        Raises:
            ic4.IC4Exception: 通知登録の解除やデバイスのクローズに失敗した場合。
        """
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
        """カメラを閉じ、IC4 に現在のストリームを停止させる。

        SDK でデバイスを閉じる前に _sink を None にして、取得中の read() が停止前のシンクからの画像を
        返さないようにする。返却済みの NumPy 配列は独立したメモリで利用できる。
        デバイスが開いている場合だけ device_close() を呼び、撮影を停止する。
        デバイスの開き直しにも使う処理なので、解放フラグや切断通知の登録は個別に扱う。

        Raises:
            ic4.IC4Exception: デバイスのクローズに失敗した場合。
        """
        self._sink = None
        if self._grabber.is_device_open:
            self._grabber.device_close()
