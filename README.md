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
        if cv2.waitKey(1) & 0xFF == 27:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
```

設定ファイルを省略すると、IC4 が最初に検出したカメラを開きます。取得した画像は BGR の `uint8` 配列で、`cap.width` と `cap.height` で解像度を確認できます。外部トリガーを使う場合も、`read(timeout_ms=...)` は指定時間内に画像が届かなければ `(False, None)` を返します。

## カメラ設定

- `cap.show_property_dialog()` で Windows の IC4 設定画面を開き、`cap.list_available_properties()` で利用可能な項目名を表示できます。
- `cap.set_exposure_ms(5.0)` で撮影を続けたまま自動露光を解除し、手動露光を 5 ms に設定します。
- `cap.save_properties("camera_config.json")` でカメラの識別情報と設定を保存します。`MyVideoCapture(config_file_path="camera_config.json")` または `cap.load_properties("camera_config.json")` で、保存されたカメラと設定を復元します。

IC3 の XML を使っていた場合は、IC4 の設定画面で各項目を設定し直し、JSON に保存してください。IC3 のコンストラクター引数 `dll_path` と `load_properties()` の引数 `should_open_device` は廃止しました。

## LICENSE
Copyright (C) 2022, サイトー株式会社, all rights reserved.
