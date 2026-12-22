"""カメラが送信する画素形式から read() が返せる形式を求め、画像を NumPy 配列に変換する。

入力形式はカメラから IC4 に送られる画像の画素形式（PixelFormat）、
出力形式は read() が呼び出し元に返す NumPy 配列の画素形式を指す。
例えば 12 ビットの画素を詰めて転送する Mono12p を受信する場合は、
IC4 で変換可能な Mono16 などから出力形式を選ぶ。
"""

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
    """カメラが送信する画像の画素形式を IC4 の PixelFormat 列挙型に変換する。

    まずプロパティの整数値を列挙型に変換する。未知の整数値の場合は
    プロパティの文字列表現を取得し、IC4 の列挙名と照合する。

    Args:
        properties: 対象カメラの PropertyMap。

    Returns:
        カメラが送信する画像に対応する IC4 の画素形式。整数値でも列挙名でも特定できなければ None。

    Raises:
        ic4.IC4Exception: PixelFormat の値の取得に失敗した場合。
    """
    value = properties.get_value_int("PixelFormat")
    try:
        return ic4.PixelFormat(value)
    except ValueError:
        return ic4.PixelFormat.__members__.get(properties.get_value_str("PixelFormat"))


def available_output_formats(
    source: Optional[ic4.PixelFormat], current: Optional[ic4.PixelFormat]
) -> Tuple[str, ...]:
    """カメラが送信する画素形式から NumPy 配列で返せる形式を求める。

    カメラが送信する画素形式と IC4 の PixelFormat.enum_transforms() が列挙する
    変換可能な画素形式を候補とする。形式名が Mono で始まり Mono8 に変換できる場合には、
    Python 側で 3 チャンネルに展開できる BGR8 も追加する。
    その中から _array_formats に登録されている、NumPy 配列として取り出せる形式だけを返す。

    Args:
        source: カメラから IC4 に送信される画像の画素形式。特定できない場合は None。
        current: 現在 read() に設定している出力形式。シンクが設定されていなければ None。

    Returns:
        出力形式名を昇順に並べたタプル。カメラが送信する画素形式が不明なら現在の形式のみ、
        現在の形式も不明なら空のタプル。

    Raises:
        ic4.IC4Exception: SDK による変換先の列挙に失敗した場合。
    """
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
    """IC4 が管理する画像バッファから、解放後も使用できる NumPy 配列を作成する。

    numpy_wrap() は画像データをコピーせず、IC4 が管理するバッファを参照する配列を返す。
    バッファの解放後はそのメモリが次の画像の受信などに再利用されるため、
    read() が返す配列を独立したメモリへコピーする必要がある。

    Mono8 経由の BGR8 出力では numpy_wrap() で得た配列を必要に応じて反転し、
    1 画素の輝度値を B・G・R の 3 チャンネルに複製する配列へコピーする。
    反転のみの場合も np.flip() で反転した参照配列を作り、その結果を
    C 連続（各行の画素データを順番に連続して格納するメモリ配置）の配列に一度だけコピーする。
    反転も 3 チャンネル展開も不要な場合は、最初から独立した配列を作る numpy_copy() を使う。
    最後に BGR8 以外の単一チャンネル画像は末尾のチャンネル次元を除いて 2 次元にする。

    Args:
        buffer: IC4 が管理する画像データのメモリ領域。呼び出し側が変換後に解放する。
        output_format: read() が返す画像の画素形式。シンクで受信した形式と異なる場合がある。
        axes: ソフトウェアで反転する NumPy 配列の軸。0 は上下、1 は左右。
        expand_mono8_to_bgr8: Mono8 の各画素を BGR8 の 3 チャンネルに展開する場合は True。

    Returns:
        SDK バッファから独立した NumPy 配列。形状とデータ型は出力形式に従う。
        BGR8 は高さ・幅・3 チャンネルの uint8、Mono8 と Mono16 は高さ・幅の
        uint8 または uint16 の配列。

    Raises:
        ic4.IC4Exception: SDK のバッファを NumPy 配列として取得できない場合。
        RuntimeError: バッファの画素形式が IC4 の NumPy 配列化に対応していない場合。
    """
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
