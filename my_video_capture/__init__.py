"""The Imaging Source 製カメラから画像を取得するための Python ライブラリ。

MyVideoCapture がカメラの接続、撮影、設定変更、自動再接続を管理する。
IC4 固有の画像受信、配列変換、プロパティ操作、設定ファイル処理は内部モジュールが担当する。
利用側には MyVideoCapture と CameraError の例外階層を公開する。
"""

from ._errors import CameraConfigError, CameraConnectionError, CameraError, CameraStateError
from .my_video_capture import MyVideoCapture

__all__ = ["CameraError", "CameraConfigError", "CameraConnectionError", "CameraStateError", "MyVideoCapture"]
