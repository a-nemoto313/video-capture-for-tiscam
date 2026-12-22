"""IC4 のカメラプロパティの検証、単位換算、自動調整と反転の設定を行う。

IC4 の PropertyMap は、カメラの設定項目（プロパティ）を名前で検索し、
現在値、設定可能な範囲、選択肢などを取得したり、値を書き込んだりするためのオブジェクト。
このモジュールは機種ごとのプロパティ名、型、単位や設定条件の違いに対応する。
書き込み前に入力値を検証し、例えば露光時間を手動で設定する際は露光の自動調整だけを解除する。
撮影の停止・再開、設定変更の排他制御、再接続用のカメラの識別情報と撮影設定の保存は MyVideoCapture が担当する。
"""

import logging
from math import isclose
from typing import Any, Dict, Optional, Tuple, Union

import imagingcontrol4 as ic4

from . import _image


# MyVideoCapture とロガー名を共通にし、利用側のログ設定を適用する。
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


def detect_software_trigger(properties: ic4.PropertyMap) -> bool:
    """現在のカメラ設定に対してトリガー用の受信キューが必要か判定する。

    TriggerMode が On かつ TriggerSource が Software の場合に有効と判定する。
    TriggerSource を持たない機種では、TriggerMode が On で TriggerSoftware コマンドが
    存在すれば有効とする。必要な機能が未対応の場合は False を返す。

    Args:
        properties: 対象カメラの PropertyMap。

    Returns:
        トリガー用の受信キューを使う場合は True。

    Raises:
        ic4.IC4Exception: 機能が存在しないか未実装である場合以外の SDK エラー。
    """
    try:
        if properties.get_value_str(ic4.PropId.TRIGGER_MODE) != "On":
            return False
        try:
            return properties.get_value_str(ic4.PropId.TRIGGER_SOURCE) == "Software"
        except ic4.IC4Exception as error:
            if error.code not in _missing_feature_codes:
                raise
        # 入力を選択できない機種では外部入力とソフトウェア発行を区別できない。
        properties.find_command(ic4.PropId.TRIGGER_SOFTWARE)
        return True
    except ic4.IC4Exception as error:
        if error.code in _missing_feature_codes:
            return False
        raise


def set_software_trigger_enabled(properties: ic4.PropertyMap, enabled: bool) -> None:
    """カメラのプロパティでソフトウェアトリガー撮影を有効・無効にする。

    有効にする場合は TriggerSoftware コマンドの存在を確認し、TriggerSource が
    対応していれば Software を設定した後に TriggerMode を On にする。
    無効にする場合は TriggerMode のみを Off にする。

    Args:
        properties: 対象カメラの PropertyMap。
        enabled: True でソフトウェアトリガー撮影、False で連続撮影。

    Raises:
        ic4.IC4Exception: 必要なコマンドの取得やトリガー設定に失敗した場合。
    """
    if enabled:
        properties.find_command(ic4.PropId.TRIGGER_SOFTWARE)
        # TriggerSource を持たず、TriggerMode だけで発行できる機種もある。
        try:
            properties.set_value(ic4.PropId.TRIGGER_SOURCE, "Software")
        except ic4.IC4Exception as error:
            if error.code not in _missing_feature_codes:
                raise
    properties.set_value(ic4.PropId.TRIGGER_MODE, "On" if enabled else "Off")


def get_property_info(properties: ic4.PropertyMap, name: str) -> Dict[str, Any]:
    """プロパティの現在値と設定条件を返す。

    露光時間とゲインは機種に対応する設定項目を選び、露光時間はマイクロ秒に換算する。
    数値は範囲と刻み幅、列挙型は利用可能な選択肢を取得する。
    自動調整との対応が定義されている項目には、その現在値も付加する。

    Args:
        properties: 対象カメラの PropertyMap。
        name: 取得するプロパティ名。

    Returns:
        type、value、unit、read_only、minimum、maximum、increment、choices を含む辞書。
        unit はマイクロ秒を "µs" に統一し、その他はカメラの単位を返す。単位がなければ None。
        該当しない範囲、刻み幅、選択肢は None。read_only は読み取り専用またはロック中を示す。
        自動調整との対応が定義された項目は auto も持ち、利用可能な自動調整がなければ None。

    Raises:
        ic4.IC4Exception: プロパティや現在の設定条件を取得できない場合。
    """
    prop: ic4.Property
    if name in (ic4.PropId.EXPOSURE_TIME, ic4.PropId.GAIN):
        prop, native_scale = _find_manual_property(properties, name)
    else:
        prop, native_scale = properties.find(name), 1
    info: Dict[str, Any] = {
        "unit": None,
        "read_only": prop.is_readonly or prop.is_locked,
        "minimum": None, "maximum": None, "increment": None, "choices": None,
    }
    if isinstance(prop, (ic4.PropFloat, ic4.PropInteger)):
        info.update(_numeric_info(prop, native_scale))
        unit = "µs" if name == ic4.PropId.EXPOSURE_TIME else prop.unit
        info["unit"] = "µs" if unit in ("us", "μs") else (unit or None)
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
    """数値プロパティの現在値、範囲、刻み幅を利用側の単位に換算する。

    Args:
        prop: IC4 の浮動小数点型または整数型のプロパティ。
        scale: SDK の値に掛ける換算倍率。秒をマイクロ秒に変換する場合は 1_000_000。

    Returns:
        type、value、minimum、maximum、increment を含む辞書。
        刻み幅による制約がない場合、increment は None。
    """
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
    """指定項目に対応する自動調整のプロパティを探す。

    _auto_names に定義された候補を順番に探す。例えば ExposureTime では ExposureAuto と
    Exposure_Auto を調べ、利用可能な列挙型（Off、Continuous など）または真偽値型を選ぶ。
    実行するだけで設定値を保持しないコマンドや未対応の機能は除外する。

    Args:
        properties: 対象カメラの PropertyMap。
        name: 手動調整するプロパティ名。

    Returns:
        最初に見つかった利用可能な自動調整プロパティ。該当する候補がなければ None。

    Raises:
        ic4.IC4Exception: 機能が存在しないか未実装である場合以外の SDK エラー。
    """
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
    """入力値の型と数値制約を検証し、カメラの単位に換算する。

    浮動小数点型で設定可能な値が一覧（valid_value_set）として定義されている場合は、
    カメラの単位に換算した値と最も近い候補を比較し、誤差の許容範囲内なら候補値を返す。
    その他の場合は最小値・最大値を確認し、刻み幅や設定可能な値の一覧が指定されていれば
    その制約も確認する。
    整数型には小数部分を持つ値を許可しない。

    カメラによっては Gamma などの値が単精度（32 ビット浮動小数点）に丸められるため、
    浮動小数点型の候補値や刻み幅の比較ではわずかな誤差を許容する。
    刻み幅の検証に成功した場合は、入力値をカメラの単位に換算した数値を返す。

    Args:
        prop: IC4 の浮動小数点型または整数型のプロパティ。
        name: 利用側が指定したプロパティ名。エラー表示の項目名と単位の決定にも使う。
        value: 利用側の単位で指定された値。
        scale: カメラの値に掛けると利用側の単位になる倍率。書き込み時は浮動小数点の入力値を
            この倍率で割ってカメラの単位に戻す。

    Returns:
        カメラに書き込む整数または浮動小数点数。

    Raises:
        TypeError: 値が int または float でないか、bool の場合。
        ValueError: 値が範囲、整数、刻み幅、許容値集合のいずれかの制約に合わない場合。
        ic4.IC4Exception: プロパティの数値制約を取得できない場合。
    """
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
    """カメラが送信する画素形式の変更前に、read() の出力形式を維持できるか確認する。

    選択肢の整数コードまたは列挙名から IC4 の PixelFormat を特定し、
    read() が返す画素形式が NumPy 配列として取り出せる変換先に含まれるか確認する。
    IC4 が認識できないメーカー固有の形式は事前に変換可否を判定できないため、
    実際にカメラと画像受信用シンクを接続して撮影を開始する際に判定する。

    Args:
        entry: 書き込む PixelFormat の列挙型の選択肢。
        output_format: 現在 read() が返す画像の画素形式。

    Raises:
        ValueError: カメラの変更後の画素形式から read() が現在返す形式へ変換できない場合。
    """
    source_format: Optional[ic4.PixelFormat]
    try:
        source_format = ic4.PixelFormat(entry.value)
    except ValueError:
        source_format = ic4.PixelFormat.__members__.get(entry.name)
    # メーカー固有の未知の形式は実際のストリーム構築で判定する。
    if source_format is not None and output_format.name not in _image.list_available_output_formats(
        source_format, current=None
    ):
        raise ValueError(f"PixelFormat {entry.name} は {output_format.name} に変換できません。")


def _validate_property_value(
    prop: ic4.Property, name: str, value: Union[int, float, bool, str], output_format: ic4.PixelFormat
) -> None:
    """IC4 に渡す前に数値以外のプロパティの型と設定条件を確認する。

    真偽値の型、文字列の長さ、利用可能な列挙型の選択肢、コマンドの実行値を検証する。
    列挙型は選択肢名・表示名を受け付け、PixelFormat では数値コードと変換先も確認する。
    bool と列挙型の選択肢の対応付けは IC4 に委ねる。

    Args:
        prop: 検証対象の IC4 プロパティ。
        name: 利用側が指定したプロパティ名。
        value: 書き込む値またはコマンドの実行値。
        output_format: 現在 read() が返す画像の画素形式。PixelFormat の検証に使用する。

    Raises:
        TypeError: 値の型がプロパティに合わない場合。
        ValueError: 文字列長、選択肢、出力形式、コマンドの制約に合わない場合。
        ic4.IC4Exception: プロパティの設定条件を取得できない場合。
    """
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
    """入力を検証してから対応する自動調整を解除し、プロパティを書き込む。

    露光時間・ゲインは機種に対応するカメラの設定項目を選び、必要に応じて書き込む単位に換算する。
    数値とそれ以外の入力をそれぞれ検証し、成功した後に _auto_names で対応する自動調整を解除する。
    OffsetX と OffsetY のように同じ自動調整（OffsetAutoCenter）を共有する項目では、
    片方を手動で設定すると共通の自動調整が解除される。
    値の書き込みに失敗した場合は変更前の自動調整状態への復元を試みる。
    自動調整の復元にも SDK エラーが発生した場合はログに記録し、元の書き込みエラーを送出する。

    Args:
        properties: 対象カメラの PropertyMap。
        name: 設定するプロパティ名。
        value: 設定値。露光時間はマイクロ秒、その他はカメラの単位で指定する。
        output_format: 現在 read() が返す画像の画素形式。PixelFormat 変更後も変換できるかの検証に使う。

    Raises:
        TypeError: 値の型がプロパティに合わない場合。
        ValueError: 値が設定条件に合わない場合。
        OverflowError: 値が SDK で扱える数値の範囲を超える場合。
        ic4.IC4Exception: プロパティの取得、自動調整の解除、設定値の書き込みに失敗した場合。
    """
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
    """露光時間・ゲインの機種ごとのプロパティと単位換算倍率を求める。

    通常は指定された浮動小数点型のプロパティを使用する。
    ExposureTime が未対応の場合は DirectShow の Exposure（秒）に切り替える。
    Gain が型不一致の場合は整数型のプロパティを取得する。

    Args:
        properties: 対象カメラの PropertyMap。
        property_id: ExposureTime または Gain のプロパティ ID。

    Returns:
        手動調整のプロパティと、カメラの値を利用側の単位に換算する倍率の組。
        DirectShow の Exposure では 1_000_000、それ以外では 1。

    Raises:
        ic4.IC4Exception: 対応するプロパティを取得できない場合。
    """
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
    """保存する撮影設定に補うセンサー上の撮影範囲の位置を取得する。

    OffsetAutoCenter はセンサー上で撮影範囲を自動的に中央に配置する設定。
    この設定を取得し、自動配置が無効の場合に限って、撮影範囲の位置を示す
    OffsetX・OffsetY のうち利用可能で読み取り専用でない整数型の値を取得する。
    自動配置が有効なら復元時の解像度に合わせてカメラが位置を決めるため、
    そのときの OffsetX・OffsetY は保存対象に加えない。

    Args:
        properties: 対象カメラの PropertyMap。

    Returns:
        OffsetAutoCenter と復元可能な手動座標を含む辞書。
        対応する自動調整プロパティがなければ空の辞書。

    Raises:
        ic4.IC4Exception: 撮影範囲のプロパティの取得に失敗した場合。
    """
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


def get_flip(properties: ic4.PropertyMap, software_flip_axes: Tuple[int, ...]) -> Tuple[bool, bool]:
    """カメラ側とソフトウェア側の反転を合成する。

    ReverseX・ReverseY の現在値とソフトウェア反転軸を比較する。
    同じ軸で両方が有効なら反転が打ち消される。未対応のカメラ側の軸は False として扱う。

    Args:
        properties: 対象カメラの PropertyMap。
        software_flip_axes: ソフトウェア反転の軸。0 は上下、1 は左右。

    Returns:
        左右・上下の順で並べた、最終的な画像の反転状態を示す真偽値の組。

    Raises:
        ic4.IC4Exception: 未対応以外の理由でカメラ側の反転状態を取得できない場合。
    """
    flips = []
    for axis, dimension in ((ic4.PropId.REVERSE_X, 1), (ic4.PropId.REVERSE_Y, 0)):
        try:
            hardware = properties.get_value_bool(axis)
        except ic4.IC4Exception as error:
            if error.code not in _missing_feature_codes:
                raise
            hardware = False
        flips.append(bool(hardware) != (dimension in software_flip_axes))
    return flips[0], flips[1]


def apply_flip(
    properties: ic4.PropertyMap, software_flip_axes: Tuple[int, ...], requested_flips: Dict[str, bool]
) -> Tuple[int, ...]:
    """カメラに反転を適用し、ソフトウェアで反転する軸を返す。

    指定された軸ごとに ReverseX・ReverseY の設定を試みる。
    カメラ側で指定した反転設定にできれば、同じ軸のソフトウェア反転は解除する。
    カメラ側が未対応で、現在のカメラ側の反転の有無と指定値が異なる場合は、
    NumPy 配列の変換時にその軸を反転する。指定されなかった軸は保持する。
    SDK エラーで途中の設定に失敗した場合、変更済みのカメラ側の軸を逆順に復元する。
    復元にも失敗した場合はログに記録し、元の例外を送出する。

    Args:
        properties: 対象カメラの PropertyMap。
        software_flip_axes: 現在のソフトウェア反転軸。0 は上下、1 は左右。
        requested_flips: ReverseX・ReverseY のうち、変更する軸と要求する反転の有無。

    Returns:
        画像取得時にソフトウェアで反転する軸を昇順に並べたタプル。

    Raises:
        ic4.IC4Exception: 機能が未対応である場合以外の反転設定エラー。
    """
    software_axes = set(software_flip_axes)
    changed = []
    try:
        for axis, value in requested_flips.items():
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
