"""カメラの制御と設定ファイルの読み込みで共通の公開例外。"""


class CameraError(Exception):
    """カメラの初期化、画像取得、設定などに関する例外の基底クラス。"""


class CameraConfigError(CameraError):
    """設定ファイルを読み取れないか、形式が不正であることを示す。"""


class CameraConnectionError(CameraError):
    """対象のカメラが見つからないか、接続が失われたことを示す。"""


class CameraStateError(CameraError):
    """カメラの現在の状態では指定された操作ができないことを示す。"""
