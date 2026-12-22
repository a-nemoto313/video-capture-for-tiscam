"""カメラの設定ファイルを読み書きし、再接続に使うカメラの識別情報と撮影設定を保存する。

保存形式は IC4 のカメラの識別情報と撮影設定、画像の反転設定を含む独自の JSON。
読み込み時は独自形式、IC4 形式、IC Capture 4 の設定 JSON に対応する。
IC4 の撮影設定にセンサー上の撮影範囲の位置を補う処理は、
ファイル保存、自動再接続、設定復元で共通に使う。
"""

import base64
import json
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Optional, Tuple, Union

import imagingcontrol4 as ic4

from . import _properties
from ._errors import CameraConfigError, CameraError


_Path = Union[str, PathLike]
_Config = Optional[Tuple[bytearray, Optional[Tuple[bool, bool]]]]


def _build_state_from_ic_capture(devices: Any) -> bytearray:
    """IC Capture 4 のカメラ設定から IC4 形式のカメラの識別情報と撮影設定を生成する。

    1 台分の設定に含まれる name を IC4 が検出したカメラの unique_name と照合する。
    一致したカメラの一意名・モデル名・シリアル番号を device に、
    state に含まれる露光時間や解像度などの撮影設定を properties に格納する。
    driver_properties を空の辞書とし、IC4 がカメラを開いて設定を復元できる形式に組み立てる。

    Args:
        devices: IC Capture 4 の設定 JSON に含まれるカメラ設定のリスト。1 台分のみ指定できる。

    Returns:
        IC4 が device_open_from_state() で読み込める UTF-8 の JSON バイト列。

    Raises:
        ValueError: カメラ設定が 1 台分でないか、必須項目の型や値が不正な場合。
        ic4.IC4Exception: 一意名に一致するカメラが見つからない場合など。
        CameraError: 一致するカメラが複数あり、個体を確定できない場合。
    """
    if not isinstance(devices, list) or not devices:
        raise ValueError("devices にカメラ設定が必要です。")
    if len(devices) > 1:
        raise ValueError("IC Capture 4 の設定は 1 台分だけ指定してください。")
    entry = devices[0]
    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"]:
        raise ValueError("カメラの name が必要です。")
    properties = entry.get("state")
    if not isinstance(properties, dict):
        raise ValueError("カメラの state が必要です。")
    matches = [item for item in ic4.DeviceEnum.devices() if item.unique_name == entry["name"]]
    if not matches:
        raise ic4.IC4Exception(ic4.ErrorCode.DeviceNotFound, f"設定に記録されたカメラ「{entry['name']}」が見つかりません。")
    if len(matches) > 1:
        raise CameraError(f"設定と接続中のカメラを一意に照合できません。{entry['name']}")
    device = matches[0]
    state = {
        "device": {"unique_name": device.unique_name, "model_name": device.model_name, "serial": device.serial},
        "driver_properties": {},
        "properties": properties,
    }
    return bytearray(json.dumps(state), "utf-8")


def read_config(path: Path) -> _Config:
    """撮影を止める前に設定ファイルの形式と向きを確認する。

    devices を持ち、device と ic4_state を持たない IC Capture 4 の設定は
    IC4 形式のカメラの識別情報と撮影設定に変換する。
    ic4_state を持つ独自形式では Base64 文字列を元のバイト列に戻し、
    flip が左右・上下の真偽値 2 個であることを確認する。
    それ以外の JSON オブジェクトは呼び出し側が IC4 にファイルから直接読み込ませる。

    Args:
        path: 読み込む設定ファイルのパス。

    Returns:
        カメラの識別情報と撮影設定を含むバイト列、および反転設定の組。
        IC Capture 4 の設定は反転設定を None として返す。
        IC4 に直接読み込ませる形式の場合は戻り値全体が None になる。

    Raises:
        FileNotFoundError: 設定ファイルが存在しない場合。
        CameraConfigError: ファイルの読み取りや JSON、Base64、反転設定の検証に失敗した場合。
        ic4.IC4Exception: IC Capture 4 の設定に記録されたカメラを取得できない場合など。
        CameraError: IC Capture 4 の設定に一致するカメラを一意に特定できない場合。
    """
    try:
        config = json.loads(path.read_bytes())
        if not isinstance(config, dict):
            raise ValueError("設定には JSON オブジェクトが必要です。")
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as error:
        raise CameraConfigError(f"設定を読み込めません。{path}: {error}") from error
    capture = "devices" in config and "device" not in config and "ic4_state" not in config
    try:
        if capture:
            return _build_state_from_ic_capture(config["devices"]), None
        if "ic4_state" not in config:
            return None
        encoded = config["ic4_state"]
        if not isinstance(encoded, str) or not encoded:
            raise ValueError("ic4_state には Base64 の文字列が必要です。")
        state = bytearray(base64.b64decode(encoded, validate=True))
        flips = config.get("flip")
        if not isinstance(flips, list) or len(flips) != 2 or not all(type(v) is bool for v in flips):
            raise ValueError("flip には左右・上下の順で 2 つの真偽値を指定してください。")
    except ValueError as error:
        raise CameraConfigError(f"設定を読み込めません。{path}: {error}") from error
    return state, (flips[0], flips[1])


def get_device_state(grabber: ic4.Grabber) -> bytearray:
    """カメラの識別情報と撮影設定を取得し、センサー上の撮影範囲の位置を補う。

    Grabber.device_save_state() でカメラの識別情報と撮影設定を取得する。
    IC4 の出力に撮影範囲の位置が含まれない場合があるため、JSON の properties に
    OffsetAutoCenter（中央への自動配置）と、手動配置時は保存可能な OffsetX・OffsetY
    （センサー上の撮影範囲の位置）を追加または上書きする。
    補完対象がない場合や取得したデータが既知の JSON 構造と異なる場合は、元のバッファを返す。

    Args:
        grabber: 対象カメラを開いている Grabber。

    Returns:
        保存や復元に使用するカメラの識別情報と撮影設定を含むバイト列。

    Raises:
        ic4.IC4Exception: カメラの識別情報や撮影設定、撮影範囲のプロパティの取得に失敗した場合。
    """
    state = grabber.device_save_state()
    offsets = _properties.get_offsets_for_state(grabber.device_property_map)
    if not offsets:
        return state
    # IC4 のバッファが既知の JSON 形式でない場合は元のまま復元に使う。
    try:
        data = json.loads(state)
    except ValueError:
        return state
    if not isinstance(data, dict) or not isinstance(data.get("properties"), dict):
        return state
    data["properties"].update(offsets)
    return bytearray(json.dumps(data), "utf-8")


def save_config(file_path: _Path, state: bytearray, flips: Tuple[bool, bool]) -> None:
    """カメラの識別情報と撮影設定、画像の向きを一時ファイル経由で保存する。

    カメラの識別情報と撮影設定のバイト列を JSON 内で扱えるよう Base64 文字列に変換して ic4_state に格納し、
    左右・上下の反転設定を flip に格納する。
    保存先と同じディレクトリの一時ファイルに JSON を書き込み、閉じてから保存先を置換する。
    書き込み途中の失敗で既存の設定が失われないようにし、不要になった一時ファイルを削除する。

    Args:
        file_path: 保存先のパス。
        state: IC4 形式のカメラの識別情報と撮影設定を含むバイト列。
        flips: 左右・上下の順で指定した最終的な画像の反転状態。

    Raises:
        OSError: 一時ファイルの作成、書き込み、置換、削除などに失敗した場合。
    """
    config = {"ic4_state": base64.b64encode(state).decode("ascii"), "flip": flips}
    path = Path(file_path).resolve()
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(temp.name)
    try:
        with temp:
            json.dump(config, temp, indent=2)
        # Windows では一時ファイルを閉じてから同じボリューム内で置換する。
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
