import base64
import json
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Optional, Tuple, Union

import imagingcontrol4 as ic4

from . import _properties


_Path = Union[str, PathLike]
_Config = Optional[Tuple[bytearray, Optional[Tuple[bool, bool]]]]


def validate_rotation(rotation: int) -> None:
    """設定ファイルと API で使用できる回転角を確認する。"""
    if type(rotation) is not int or rotation not in (0, 180):
        raise ValueError("rotation には 0 または 180 を指定してください。")


def _capture_state(devices: Any) -> bytearray:
    """IC Capture 4 のカメラ設定を IC4 のデバイス状態に変換する。"""
    if not isinstance(devices, list) or not devices:
        raise ValueError("devices にカメラ設定が必要です。")
    if len(devices) > 1:
        raise ValueError("IC Capture 4 の設定は 1 台分だけ指定してください。")
    entry = devices[0]
    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"]:
        raise ValueError("カメラの name が必要です。")
    matches = [item for item in ic4.DeviceEnum.devices() if item.unique_name == entry["name"]]
    if len(matches) != 1:
        raise ValueError(f"設定と接続中のカメラを一意に照合できません。{entry['name']}")
    device = matches[0]
    properties = entry.get("state")
    if not isinstance(properties, dict):
        raise ValueError("カメラの state が必要です。")
    state = {
        "device": {"unique_name": device.unique_name, "model_name": device.model_name, "serial": device.serial},
        "driver_properties": {},
        "properties": properties,
    }
    return bytearray(json.dumps(state), "utf-8")


def read_config(path: Path) -> _Config:
    """撮影を止める前に設定ファイルの形式と向きを確認する。"""
    try:
        config = json.loads(path.read_bytes())
        if not isinstance(config, dict):
            raise ValueError("設定には JSON オブジェクトが必要です。")
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as error:
        raise ic4.IC4Exception(ic4.ErrorCode.InvalidParamVal, f"設定を読み込めません。{path}: {error}") from error
    capture = "devices" in config and "device" not in config and "ic4_state" not in config
    try:
        if capture:
            return _capture_state(config["devices"]), None
        if "ic4_state" not in config:
            return None
        state = bytearray(base64.b64decode(config["ic4_state"], validate=True))
        if "rotation" in config:
            rotation = config["rotation"]
            validate_rotation(rotation)
            flips = [rotation == 180] * 2
        else:
            flips = config.get("flip", [])
            if not isinstance(flips, list) or len(flips) != 2 or not all(type(v) is bool for v in flips):
                raise ValueError("回転角または 2 軸の反転設定が必要です。")
    except (ValueError, TypeError) as error:
        raise ic4.IC4Exception(ic4.ErrorCode.InvalidParamVal, f"設定を読み込めません。{path}: {error}") from error
    return state, (flips[0], flips[1])


def save_device_state(grabber: ic4.Grabber) -> bytearray:
    """IC4 が保存しないことのある撮影範囲の位置をデバイス状態に補う。"""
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
    """デバイス状態と画像の向きを一時ファイル経由で保存する。"""
    config: Dict[str, Any] = {"ic4_state": base64.b64encode(state).decode("ascii")}
    if flips[0] == flips[1]:
        config["rotation"] = 180 if flips[0] else 0
    else:
        config["flip"] = flips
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
