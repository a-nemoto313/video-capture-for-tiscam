# video-capture-for-tiscam

The Imaging Source 製 USB カメラから IC Imaging Control 4 で画像を取得する Python ライブラリです。

## インストール

Windows では、使用するカメラに対応した GenTL Producer をインストールしてください。旧型カメラで Legacy Devices 用の Producer を使う場合は、対応する DirectShow ドライバーも必要です。[対応機種とドライバー](https://www.theimagingsource.com/en-us/product/software/)

このリポジトリの作業ディレクトリで実行します。OpenCV は次のプレビュー例で使います。

```powershell
python -m pip install . opencv-python
```

## クイックスタート

```python
import cv2

from my_video_capture.my_video_capture import MyVideoCapture

cap = MyVideoCapture()
try:
    cv2.namedWindow("cam")
    while True:
        ok, frame = cap.read(timeout_ms=1000)
        if ok:
            cv2.imshow("cam", frame)
        elif not cap.is_connected:
            print("カメラに接続できません。")
            break
        if cv2.waitKey(1) & 0xFF == 27:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
```

設定ファイルを省略すると、IC4 が最初に検出したカメラを開きます。既定の取得画像は BGR の `uint8` 配列で、`cap.width` と `cap.height` で解像度を確認できます。外部トリガーを使う場合も、`read(timeout_ms=...)` は指定時間内に画像が届かなければ `(False, None)` を返します。

`cap.available_output_formats()` は、接続したカメラの現在の入力形式と IC4 の変換能力から、NumPy 配列で取得できる出力形式名を返します。撮影中に一覧を確認できます。たとえば一覧に `"Mono16"` があれば、`cap.set_output_format("Mono16")` で、以降の `read()` は2次元の `uint16` 配列を返します。`"Mono8"` は2次元の `uint8`、`"BGR8"` は既定の3チャンネルに戻します。形式を変更すると撮影を再開します。モノクロ入力から BGR8 へ直接変換できず、Mono8 が利用できる場合は、Mono8 の輝度値を B・G・R に複製します。出力形式はインスタンス単位の設定です。

OpenCV の表示ループでは、`cv2.waitKey()` を定期的に呼べるように、上の例のように `timeout_ms` を指定してください。`auto_reconnect=True` で既定の `read()` を使うと、切断中も復帰まで無期限に待機します。

`read()` が失敗したときに `cap.is_connected` が `False` なら、切断などでカメラにアクセスできない状態です。カメラの接続状態は撮影停止中も確認できます。

## 切断通知

`MyVideoCapture(on_disconnect=...)` に引数なしの関数を渡すと、`read()` を呼んでいない間も IC4 の切断イベントを受け取れます。関数は別のスレッドで呼ばれます。

```python
from threading import Event

from my_video_capture import MyVideoCapture

disconnected = Event()
cap = MyVideoCapture(on_disconnect=disconnected.set)
try:
    disconnected.wait()
    print("カメラが切断されました。")
finally:
    cap.release()
```

## 自動再接続

`MyVideoCapture(auto_reconnect=True, on_reconnect=...)` を使うと、切断後に同じカメラで撮影を再開した時点で、引数なしの関数を別スレッドで呼び出せます。

切断中に `cap.read(timeout_ms=1000)` を呼ぶと、再接続とフレーム取得を合わせて最大 1000 ms 待ちます。時間内に撮影が再開し、フレームが届けば画像を返します。時間切れの場合は `(False, None)` を返します。`timeout_ms=-1` は無期限、`timeout_ms=0` は待機なしです。

再接続時は、起動時や公開メソッドで設定を変更したときに保存した最新の状態を復元します。SDK のプロパティマップを直接変更した場合は、変更後に `cap.refresh_reconnect_state()` を呼ぶと、その設定も復元対象になります。

```python
from my_video_capture import MyVideoCapture

with MyVideoCapture(auto_reconnect=True, on_reconnect=lambda: print("撮影を再開しました。")) as cap:
    ok, frame = cap.read(timeout_ms=1000)
```

コンテキストの終了時や `cap.release()` を呼んだときに、カメラと再接続の待機を解放します。

## カメラ設定

- `cap.show_property_dialog()` で Windows の IC4 設定画面を開き、`cap.list_available_properties()` で利用可能な項目名を表示できます。未接続または解放後の呼び出しは `ConnectionError` になります。画面の表示中に切断した場合は、画面を閉じてからデバイスを開き直します。
- `cap.set_exposure_ms(5.0)` で撮影を続けたまま自動露光を解除し、手動露光を 5 ms に設定します。
- `cap.set_exposure_ms(5.0, restart_stream=True)` は撮影を停止して露光を変更し、新しいストリームで再開します。続く `cap.read(timeout_ms=1000)` は再開後のフレームを待ちます。外部トリガーを使う場合はフレームの取得にトリガーが必要です。
- DirectShow の `Exposure_Auto` と `Exposure` を使う機種も、`set_exposure_ms()` の引数はミリ秒です。
- `cap.set_gain(6.0)` で撮影を続けたまま自動ゲインを解除し、手動ゲインを設定します。値の単位はカメラが公開する `Gain` プロパティに従います。dB の機種では `6.0` は 6 dB です。`cap.set_gain(6.0, restart_stream=True)` で撮影を一時停止してから変更できます。露光とゲインはそれぞれ必要なときに変更できます。
- `Gain` が整数型の機種では整数値を指定します。
- `cap.set_flip(horizontal=True, vertical=True)` で撮影を一時停止し、左右・上下の反転を設定して再開します。180 度回して設置する場合は両方を有効にします。`cap.set_flip(vertical=False)` のように片方だけ指定すると、もう一方の設定を保持します。各軸でカメラ側の `ReverseX`・`ReverseY` を優先し、未対応の軸は `read()` で反転します。ソフトウェア側の設定は同じインスタンスの自動再接続後も有効です。デバイス状態 JSON には保存されないため、新しいインスタンスの作成時や `load_properties()` で JSON を読み込んだ後は、必要なソフトウェア反転を再度指定してください。
- `cap.save_properties("camera_config.json")` でカメラの識別情報と設定を保存します。`MyVideoCapture(config_file_path="camera_config.json")` または `cap.load_properties("camera_config.json")` で、保存されたカメラと設定を復元します。

IC3 の XML を使っていた場合は、IC4 の設定画面で各項目を設定し直し、JSON に保存してください。IC3 のコンストラクター引数 `dll_path` と `load_properties()` の引数 `should_open_device` は廃止しました。

## LICENSE
Copyright (C) 2022, サイトー株式会社, all rights reserved.
