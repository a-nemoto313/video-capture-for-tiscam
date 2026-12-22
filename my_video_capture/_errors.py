"""カメラの制御と設定ファイルの読み込みで共通の公開例外。

内部処理では IC4Exception のエラーコードを使って再試行や設定の復元を判断する。
MyVideoCapture のメソッドから呼び出し元に伝える IC4Exception は、用途に応じて CameraError または
その派生クラスに変換する。変換元の例外は __cause__ で確認できる。
"""


class CameraError(Exception):
    """カメラの初期化、画像取得、設定などに関する例外の基底クラス。

    SDK の初期化失敗、カメラによる設定の拒否、設定の復元失敗などに使う。
    派生例外を含むカメラ固有のエラーを一括して捕捉できる。
    """


class CameraConfigError(CameraError):
    """設定ファイルを読み取れないか、形式が不正であることを示す。

    JSON、Base64、反転設定の検証失敗などに使う。ファイルが存在しない場合は
    FileNotFoundError が送出される。
    """


class CameraConnectionError(CameraError):
    """対象のカメラが見つからないか、接続が失われたことを示す。

    read() のタイムアウトや切断による取得失敗は通常 (False, None) で通知する。
    """


class CameraStateError(CameraError):
    """カメラの現在の状態では指定された操作ができないことを示す。

    解放後の設定変更、設定画面の二重表示、ソフトウェアトリガーが無効な状態での発行などに使う。
    """
