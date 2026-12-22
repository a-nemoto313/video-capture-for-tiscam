"""IC4 のカメラプロパティの検証、単位換算、自動調整と反転の設定を行う。"""

import logging
from math import isclose
from typing import Any, Dict, Optional, Tuple, Union

import imagingcontrol4 as ic4

from . import _image


# 分離前のロガー名を維持し、利用側のログ設定を引き続き適用する。
_logger = logging.getLogger("my_video_capture.my_video_capture")
_missing_feature_codes = (ic4.ErrorCode.GenICamFeatureNotFound, ic4.ErrorCode.GenICamNotImplemented)
_AutoValue = Union[str, bool]
# 共有される自動調整もあるため、名前の部分一致で解除対象を推測しない。
_auto_names = {
    ic4.PropId.EXPOSURE_TIME: (ic4.PropId.EXPOSURE_AUTO, "Exposure_Auto"),
    ic4.PropId.GAIN: (ic4.PropId.GAIN_AUTO, "Gain_Auto"),
    ic4.PropId.EXPOSURE_AUTO_UPPER_LIMIT: (ic4.PropId.EXPOSURE_AUTO_UPPER_LIMIT_AUTO,),
    ic4.PropId.BALANCE_RATIO: (ic4.PropId.BALANCE_WHITE_AUTO,),
    ic4.PropId.BALANCE_WHITE_TEMPERATURE: (ic4.PropId.BALANCE_WHITE_AUTO,),
    ic4.PropId.FOCUS: (ic4.PropId.FOCUS_AUTO,),
    ic4.PropId.IRIS: (ic4.PropId.IRIS_AUTO,),
    ic4.PropId.OFFSET_X: (ic4.PropId.OFFSET_AUTO_CENTER,),
    ic4.PropId.OFFSET_Y: (ic4.PropId.OFFSET_AUTO_CENTER,),
    ic4.PropId.TONE_MAPPING_INTENSITY: ("ToneMappingAuto",),
    ic4.PropId.TONE_MAPPING_GLOBAL_BRIGHTNESS: ("ToneMappingAuto",),
}


def detect_software_trigger(props: ic4.PropertyMap) -> bool:
    """現在のカメラ設定からソフトウェアトリガーの使用可否を判定する。"""
    try:
        if props.get_value_str(ic4.PropId.TRIGGER_MODE) != "On":
            return False
        try:
            return props.get_value_str(ic4.PropId.TRIGGER_SOURCE) == "Software"
        except ic4.IC4Exception as error:
            if error.code not in _missing_feature_codes:
                raise
        # 入力を選択できない機種では外部入力とソフトウェア発行を区別できない。
        props.find_command(ic4.PropId.TRIGGER_SOFTWARE)
        return True
    except ic4.IC4Exception as error:
        if error.code in _missing_feature_codes:
            return False
        raise


def set_software_trigger(props: ic4.PropertyMap, enabled: bool) -> None:
    """対応機種ではトリガー入力もソフトウェアに切り替える。"""
    if enabled:
        props.find_command(ic4.PropId.TRIGGER_SOFTWARE)
        # TriggerSource を持たず、TriggerMode だけで発行できる機種もある。
        try:
            props.set_value(ic4.PropId.TRIGGER_SOURCE, "Software")
        except ic4.IC4Exception as error:
            if error.code not in _missing_feature_codes:
                raise
    props.set_value(ic4.PropId.TRIGGER_MODE, "On" if enabled else "Off")


def get_property_info(properties: ic4.PropertyMap, name: str) -> Dict[str, Any]:
    """プロパティの現在値と設定条件を返す。"""
    prop: ic4.Property
    if name in (ic4.PropId.EXPOSURE_TIME, ic4.PropId.GAIN):
        prop, native_scale = _find_manual_property(properties, name)
    else:
        prop, native_scale = properties.find(name), 1
    info: Dict[str, Any] = {
        "read_only": prop.is_readonly or prop.is_locked,
        "minimum": None, "maximum": None, "increment": None, "choices": None,
    }
    if isinstance(prop, (ic4.PropFloat, ic4.PropInteger)):
        info.update(_numeric_info(prop, native_scale))
    else:
        info["type"] = prop.type.name.lower()
        info["value"] = getattr(prop, "value", None)
        if isinstance(prop, ic4.PropEnumeration):
            info["choices"] = tuple(entry.name for entry in prop.entries if entry.is_available)
    if name in _auto_names:
        auto = _find_auto_property(properties, name)
        info["auto"] = auto.value if auto is not None else None
    return info


def _numeric_info(prop: Union[ic4.PropFloat, ic4.PropInteger], scale: float) -> Dict[str, Any]:
    """数値と範囲を呼び出し側の単位に換算する。"""
    info: Dict[str, Any] = {
        "type": "int" if isinstance(prop, ic4.PropInteger) else "float",
        "value": prop.value, "minimum": prop.minimum, "maximum": prop.maximum,
        "increment": prop.increment if prop.increment_mode == ic4.PropertyIncrementMode.INCREMENT else None,
    }
    if scale != 1:
        for key in ("value", "minimum", "maximum", "increment"):
            if info[key] is not None:
                info[key] *= scale
    return info


def _find_auto_property(
    properties: ic4.PropertyMap, name: str
) -> Optional[Union[ic4.PropEnumeration, ic4.PropBoolean]]:
    """指定項目の自動調整を返す。状態を持たないコマンドは対象外とする。"""
    for candidate in _auto_names.get(name, ()):
        try:
            prop = properties.find(candidate)
        except ic4.IC4Exception as error:
            if error.code not in _missing_feature_codes:
                raise
            continue
        if isinstance(prop, (ic4.PropEnumeration, ic4.PropBoolean)) and prop.is_available:
            return prop
    return None


def _numeric_value(
    prop: Union[ic4.PropFloat, ic4.PropInteger],
    name: str,
    value: Union[int, float, bool, str],
    scale: float = 1,
) -> Union[int, float]:
    """暗黙の丸めを防ぎ、カメラの単位で書き込める数値を返す。"""
    label = {ic4.PropId.EXPOSURE_TIME: "露光時間", ic4.PropId.GAIN: "ゲイン"}.get(name, name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label}には数値を指定してください。")
    mode = prop.increment_mode
    if isinstance(prop, ic4.PropFloat) and mode == ic4.PropertyIncrementMode.VALUE_SET:
        # 範囲の端でも単精度の読み戻し値を受け付け、書き込みには候補値そのものを使う。
        target = value / scale
        candidate = min(prop.valid_value_set, key=lambda item: abs(item - target), default=None)
        if candidate is not None and isclose(target, candidate, rel_tol=1e-7):
            return candidate
        raise ValueError(f"{label}にはカメラが許可する値を指定してください。")
    minimum, maximum = prop.minimum, prop.maximum
    if not minimum * scale <= value <= maximum * scale:
        bounds = f"{minimum * scale:g}～{maximum * scale:g}"
        unit = " µs" if name == ic4.PropId.EXPOSURE_TIME else ""
        raise ValueError(f"{label}は {bounds}{unit} で指定してください。")

    native: Union[int, float]
    if isinstance(prop, ic4.PropInteger):
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{label}は整数で指定してください。")
        native = int(value)
    else:
        native = value / scale

    if mode == ic4.PropertyIncrementMode.VALUE_SET and native not in prop.valid_value_set:
        raise ValueError(f"{label}にはカメラが許可する値を指定してください。")
    if mode == ic4.PropertyIncrementMode.INCREMENT:
        step = prop.increment
        if isinstance(prop, ic4.PropInteger):
            aligned = (native - minimum) % step == 0
        else:
            # Gamma などで最小値や読み戻し値が単精度に丸められる。
            steps = (native - minimum) / step
            nearest = minimum + round(steps) * step
            aligned = isclose(native, nearest, rel_tol=1e-7, abs_tol=step * 1e-6)
        if not aligned:
            raise ValueError(f"{label}は {minimum * scale:g} から {step * scale:g} 刻みで指定してください。")
    return native


def _validate_pixel_format(entry: ic4.PropEnumEntry, output_format: ic4.PixelFormat) -> None:
    """現在の出力形式を維持できない入力形式を、書き込み前に拒否する。"""
    source: Optional[ic4.PixelFormat]
    try:
        source = ic4.PixelFormat(entry.value)
    except ValueError:
        source = ic4.PixelFormat.__members__.get(entry.name)
    # メーカー固有の未知の形式は実際のストリーム構築で判定する。
    if source is not None and output_format.name not in _image.available_output_formats(source, current=None):
        raise ValueError(f"PixelFormat {entry.name} は {output_format.name} に変換できません。")


def _validate_property_value(
    prop: ic4.Property, name: str, value: Union[int, float, bool, str], output_format: ic4.PixelFormat
) -> None:
    """IC4 に渡す前に数値以外の型と選択肢を確認する。"""
    if isinstance(prop, ic4.PropBoolean):
        if not isinstance(value, bool):
            raise TypeError(f"{name}には bool を指定してください。")
    elif isinstance(prop, ic4.PropString):
        if not isinstance(value, str):
            raise TypeError(f"{name}には文字列を指定してください。")
        if len(value) > prop.max_length:
            raise ValueError(f"{name}は {prop.max_length} 文字以内で指定してください。")
    elif isinstance(prop, ic4.PropEnumeration):
        if isinstance(value, bool):
            # 真偽値と列挙名の対応は機種ごとに異なるため、IC4 に解決を任せる。
            return
        # IC4 は PixelFormat に限り数値コードも受け付ける。
        code = name == ic4.PropId.PIXEL_FORMAT and isinstance(value, int)
        if not isinstance(value, str) and not code:
            raise TypeError(f"{name}には選択肢名を指定してください。")
        entries = [entry for entry in prop.entries if entry.is_available]
        for entry in entries:
            matches = value == entry.value if code else value in (entry.name, entry.display_name)
            if not matches:
                continue
            if name == ic4.PropId.PIXEL_FORMAT:
                _validate_pixel_format(entry, output_format)
            return
        choices = ", ".join(entry.name for entry in entries)
        raise ValueError(f"{name}は利用可能な選択肢（{choices}）から指定してください。")
    elif isinstance(prop, ic4.PropCommand):
        if not isinstance(value, (int, str)):
            raise TypeError(f"{name}にはコマンドの実行値を指定してください。")
        if value not in (1, "1", "True", "execute", "once"):
            raise ValueError(f"{name}を実行するには True を指定してください。")


def set_property(
    properties: ic4.PropertyMap, name: str, value: Union[int, float, bool, str], output_format: ic4.PixelFormat
) -> None:
    """入力を検証してから自動調整を解除し、書き込み失敗時は元の状態に戻す。"""
    manual = None
    if name in (ic4.PropId.EXPOSURE_TIME, ic4.PropId.GAIN):
        manual, scale = _find_manual_property(properties, name)
        manual_value = _numeric_value(manual, name, value, scale)
    else:
        prop = properties.find(name)
        if isinstance(prop, (ic4.PropFloat, ic4.PropInteger)):
            value = _numeric_value(prop, name, value)
        else:
            _validate_property_value(prop, name, value, output_format)

    auto = _find_auto_property(properties, name)
    previous_auto: Optional[_AutoValue] = None
    if auto is not None:
        current = auto.value
        off: _AutoValue = False if isinstance(auto, ic4.PropBoolean) else "Off"
        if current != off:
            properties.set_value(auto.name, off)
            previous_auto = current

    try:
        if manual is not None:
            manual.value = manual_value
        else:
            properties.set_value(name, value)
    except (ValueError, TypeError, OverflowError, ic4.IC4Exception):
        if auto is not None and previous_auto is not None:
            try:
                properties.set_value(auto.name, previous_auto)
            except ic4.IC4Exception:
                _logger.exception("自動調整 %s を元の値 %s に戻せませんでした。", auto.name, previous_auto)
        raise


def _find_manual_property(
    properties: ic4.PropertyMap, property_id: str
) -> Tuple[Union[ic4.PropFloat, ic4.PropInteger], float]:
    """手動調整のプロパティと、カメラの値を設定時の単位に換算する倍率を返す。"""
    try:
        return properties.find_float(property_id), 1
    except ic4.IC4Exception as error:
        if property_id == ic4.PropId.EXPOSURE_TIME and error.code in _missing_feature_codes:
            # DirectShow の Exposure は秒、ExposureTime はマイクロ秒。
            return properties.find_float("Exposure"), 1_000_000
        if property_id == ic4.PropId.GAIN and error.code == ic4.ErrorCode.GenICamTypeMismatch:
            return properties.find_integer(property_id), 1
        raise


def get_offsets_for_state(properties: ic4.PropertyMap) -> Dict[str, Union[str, bool, int]]:
    """中央配置の設定と、手動配置時に復元できる撮影範囲の位置を返す。"""
    auto = _find_auto_property(properties, ic4.PropId.OFFSET_X)
    if auto is None:
        return {}
    mode = auto.value
    offsets: Dict[str, Union[str, bool, int]] = {ic4.PropId.OFFSET_AUTO_CENTER: mode}
    # 自動配置中の座標は解像度に依存し、手動では書き込めない。
    if mode == "Off" or mode is False:
        for name in (ic4.PropId.OFFSET_X, ic4.PropId.OFFSET_Y):
            try:
                prop = properties.find(name)
            except ic4.IC4Exception as error:
                if error.code not in _missing_feature_codes:
                    raise
                continue
            if isinstance(prop, ic4.PropInteger) and prop.is_available and not prop.is_readonly:
                offsets[name] = prop.value
    return offsets


def get_flip(properties: ic4.PropertyMap, axes: Tuple[int, ...]) -> Tuple[bool, bool]:
    """カメラ側とソフトウェア側の反転を合成する。"""
    flips = []
    for axis, dimension in ((ic4.PropId.REVERSE_X, 1), (ic4.PropId.REVERSE_Y, 0)):
        try:
            hardware = properties.get_value_bool(axis)
        except ic4.IC4Exception as error:
            if error.code not in _missing_feature_codes:
                raise
            hardware = False
        flips.append(bool(hardware) != (dimension in axes))
    return flips[0], flips[1]


def apply_flip(
    properties: ic4.PropertyMap, axes: Tuple[int, ...], requested: Dict[str, bool]
) -> Tuple[int, ...]:
    """カメラに反転を適用し、ソフトウェアで反転する軸を返す。"""
    software_axes = set(axes)
    changed = []
    try:
        for axis, value in requested.items():
            dimension = 1 if axis == ic4.PropId.REVERSE_X else 0
            current = False
            try:
                current = properties.get_value_bool(axis)
                if current != value:
                    properties.set_value(axis, value)
                    changed.append((axis, current))
            except ic4.IC4Exception as error:
                if error.code not in _missing_feature_codes:
                    raise
                if current != value:
                    software_axes.add(dimension)
                    continue
            software_axes.discard(dimension)
    except ic4.IC4Exception:
        for axis, previous in reversed(changed):
            try:
                properties.set_value(axis, previous)
            except ic4.IC4Exception:
                _logger.exception("反転設定 %s を元の値 %s に戻せませんでした。", axis, previous)
        raise
    return tuple(sorted(software_axes))
