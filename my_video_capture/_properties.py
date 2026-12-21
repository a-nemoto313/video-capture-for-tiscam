import logging
from typing import Any, Dict, Optional, Tuple, Union

import imagingcontrol4 as ic4


# 分離前のロガー名を維持し、利用側のログ設定を引き続き適用する。
_logger = logging.getLogger("my_video_capture.my_video_capture")
_missing_feature_codes = (ic4.ErrorCode.GenICamFeatureNotFound, ic4.ErrorCode.GenICamNotImplemented)
_AutoOptions = Tuple[Tuple[str, Union[str, bool]], ...]

_exposure_auto: _AutoOptions = ((ic4.PropId.EXPOSURE_AUTO, "Off"), ("Exposure_Auto", False))
_gain_auto: _AutoOptions = ((ic4.PropId.GAIN_AUTO, "Off"), ("Gain_Auto", False))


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
    prop = properties.find(name)
    kind = prop.type.name.lower()
    info: Dict[str, Any] = {
        "type": kind, "read_only": prop.is_readonly or prop.is_locked,
        "minimum": None, "maximum": None, "increment": None, "choices": None,
    }
    if isinstance(prop, (ic4.PropFloat, ic4.PropInteger)):
        info.update(_numeric_info(prop, 1))
    else:
        info["value"] = getattr(prop, "value", None)
        if isinstance(prop, ic4.PropEnumeration):
            info["choices"] = tuple(entry.name for entry in prop.entries if entry.is_available)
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
                info[key] /= scale
    return info


def get_manual_info(
    properties: ic4.PropertyMap, name: str, options: _AutoOptions, scale: float
) -> Dict[str, Any]:
    """手動設定と同じプロパティから現在値と自動調整状態を取得する。"""
    prop, scale = _find_manual_property(properties, name, scale)
    info = _numeric_info(prop, scale)
    info["auto"] = None
    for candidate, off in options:
        try:
            read = properties.get_value_bool if isinstance(off, bool) else properties.get_value_str
            info["auto"] = read(candidate)
            break
        except ic4.IC4Exception as error:
            if error.code not in _missing_feature_codes:
                raise
    return info


def _apply_manual_value(
    properties: ic4.PropertyMap,
    property_id: str,
    auto_options: _AutoOptions,
    value: float,
    *,
    label: str,
    unit: str,
    scale: float,
) -> None:
    """対象の自動調整を解除し、設定に失敗した場合はその自動調整の状態を戻す。"""
    previous_auto: Optional[Tuple[str, Union[str, bool]]] = None
    # DirectShow の自動調整は、GenICam の列挙型に対して bool で公開される。
    for candidate_id, candidate_off in auto_options:
        try:
            auto_mode: Union[str, bool]
            if isinstance(candidate_off, bool):
                auto_mode = properties.get_value_bool(candidate_id)
            else:
                auto_mode = properties.get_value_str(candidate_id)
        except ic4.IC4Exception as error:
            if error.code not in _missing_feature_codes:
                raise
        else:
            if auto_mode != candidate_off:
                properties.set_value(candidate_id, candidate_off)
                previous_auto = (candidate_id, auto_mode)
            break

    try:
        prop, scale = _find_manual_property(properties, property_id, scale)
        minimum, maximum = prop.minimum, prop.maximum
        native_value = float(value) * scale
        if not minimum <= native_value <= maximum:
            bounds = f"{minimum / scale:g}～{maximum / scale:g} {unit}".rstrip()
            raise ValueError(f"{label}は {bounds} で指定してください。")
        if isinstance(prop, ic4.PropInteger):
            integer_value = int(native_value)
            if integer_value != native_value:
                raise ValueError(f"{label}は整数で指定してください。")
            native_value = integer_value
        prop.value = native_value
    except (ValueError, TypeError, ic4.IC4Exception):
        if previous_auto is not None:
            properties.set_value(*previous_auto)
        raise


def _find_manual_property(
    properties: ic4.PropertyMap, property_id: str, scale: float
) -> Tuple[Union[ic4.PropFloat, ic4.PropInteger], float]:
    """カメラが公開する手動調整のプロパティと単位変換係数を返す。"""
    try:
        return properties.find_float(property_id), scale
    except ic4.IC4Exception as error:
        if property_id == ic4.PropId.EXPOSURE_TIME and error.code in _missing_feature_codes:
            # DirectShow の Exposure は秒単位。
            return properties.find_float("Exposure"), 0.001
        if property_id == ic4.PropId.GAIN and error.code == ic4.ErrorCode.GenICamTypeMismatch:
            return properties.find_integer(property_id), scale
        raise


def set_exposure_ms(properties: ic4.PropertyMap, value: float) -> None:
    """露光時間をミリ秒から機種に応じた単位に変換して設定する。"""
    _apply_manual_value(
        properties, ic4.PropId.EXPOSURE_TIME, _exposure_auto, value, label="露光時間", unit="ms", scale=1000
    )


def set_gain(properties: ic4.PropertyMap, value: float) -> None:
    """機種に応じた数値型でゲインを設定する。"""
    _apply_manual_value(properties, ic4.PropId.GAIN, _gain_auto, value, label="ゲイン", unit="", scale=1)


def get_exposure_ms(properties: ic4.PropertyMap) -> Dict[str, Any]:
    """露光時間の値と範囲をミリ秒で返す。"""
    return get_manual_info(properties, ic4.PropId.EXPOSURE_TIME, _exposure_auto, 1000)


def get_gain(properties: ic4.PropertyMap) -> Dict[str, Any]:
    """ゲインの値と範囲を返す。"""
    return get_manual_info(properties, ic4.PropId.GAIN, _gain_auto, 1)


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
