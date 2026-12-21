import base64
import json
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Optional, Tuple, Union

import imagingcontrol4 as ic4


_Path = Union[str, PathLike]
_Config = Optional[Tuple[bytearray, Optional[Tuple[bool, bool]]]]


def validate_rotation(rotation: int) -> None:
    """設定ファイルと API で使用できる回転角を確認する。"""
    if type(rotation) is not int or rotation not in (0, 180):
        raise ValueError("rotation には 0 または 180 を指定してください。")


def _capture_state(devices: Any, serial: Optional[str]) -> bytearray:
    """IC Capture 4 のカメラ設定を IC4 のデバイス状態に変換する。"""
    if not isinstance(devices, list) or not devices:
        raise ValueError("devices にカメラ設定が必要です。")
    if len(devices) > 1 and serial is None:
        raise ValueError("複数台の設定では device にシリアル番号を指定してください。")
    # 一意名で照合し、device 指定時はシリアル番号でさらに絞り込む。
    connected = ic4.DeviceEnum.devices()
    matches = []
    for entry in devices:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"]:
            raise ValueError("カメラの name が必要です。")
        for item in connected:
            if item.unique_name == entry["name"] and (serial is None or item.serial == serial):
                matches.append((item, entry.get("state")))
    if len(matches) != 1:
        target = serial if serial is not None else devices[0]["name"]
        raise ValueError(f"設定と接続中のカメラを一意に照合できません。{target}")
    device, properties = matches[0]
    if not isinstance(properties, dict):
        raise ValueError("カメラの state が必要です。")
    state = {
        "device": {"unique_name": device.unique_name, "model_name": device.model_name, "serial": device.serial},
        "driver_properties": {},
        "properties": properties,
    }
    return bytearray(json.dumps(state), "utf-8")


def read_config(path: Path, serial: Optional[str] = None) -> _Config:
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
    if serial is not None and not capture:
        raise ValueError("device を併用できるのは IC Capture 4 の設定だけです。")
    try:
        if capture:
            return _capture_state(config["devices"], serial), None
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
