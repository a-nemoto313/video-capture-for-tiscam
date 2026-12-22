"""カメラの入力形式から出力候補を求め、IC4 の画像バッファを NumPy 配列に変換する。"""

from typing import Optional, Tuple

import imagingcontrol4 as ic4
import numpy as np


# IC4 の numpy_wrap / numpy_copy が配列化できる形式に限る。パック形式は変換先から選ぶ。
_array_formats = {
    "Mono8", "Mono16", "BGR8", "BGRa8", "BGRa16",
    "BayerBG8", "BayerGB8", "BayerGR8", "BayerRG8",
    "BayerBG16", "BayerGB16", "BayerGR16", "BayerRG16",
    "PolarizedMono8", "PolarizedMono16", "PolarizedBayerBG8", "PolarizedBayerBG16",
    "PolarizedADIMono8", "PolarizedADIMono16", "PolarizedADIRGB8", "PolarizedADIRGB16",
    "PolarizedQuadMono8", "PolarizedQuadMono16", "PolarizedQuadBG8", "PolarizedQuadBG16",
}


def source_format(properties: ic4.PropertyMap) -> Optional[ic4.PixelFormat]:
    """メーカー固有の整数値では、SDK が認識する列挙名も確認する。"""
    value = properties.get_value_int("PixelFormat")
    try:
        return ic4.PixelFormat(value)
    except ValueError:
        return ic4.PixelFormat.__members__.get(properties.get_value_str("PixelFormat"))


def available_output_formats(
    source: Optional[ic4.PixelFormat], current: Optional[ic4.PixelFormat]
) -> Tuple[str, ...]:
    """入力と SDK の変換先から NumPy 配列として返せる形式を求める。"""
    if source is None:
        return (current.name,) if current is not None else ()
    targets = {source, *ic4.PixelFormat.enum_transforms(source)}
    if source.name.startswith("Mono") and ic4.PixelFormat.Mono8 in targets:
        targets.add(ic4.PixelFormat.BGR8)
    return tuple(sorted(f.name for f in targets if isinstance(f, ic4.PixelFormat) and f.name in _array_formats))


def convert_frame(
    buffer: ic4.ImageBuffer,
    output_format: ic4.PixelFormat,
    axes: Tuple[int, ...],
    expand_mono8_to_bgr8: bool,
) -> np.ndarray:
    """SDK バッファの解放後も使用できる配列に変換する。"""
    if expand_mono8_to_bgr8:
        mono = buffer.numpy_wrap()
        if axes:
            mono = np.flip(mono, axis=axes)
        frame = np.broadcast_to(mono, (*mono.shape[:2], 3)).copy(order="C")
    elif axes:
        # SDK バッファの寿命内に反転し、返却用の連続配列へ一度だけコピーする。
        frame = np.flip(buffer.numpy_wrap(), axis=axes).copy(order="C")
    else:
        frame = buffer.numpy_copy()
    if output_format != ic4.PixelFormat.BGR8 and frame.shape[2] == 1:
        frame = frame[:, :, 0]
    return frame
