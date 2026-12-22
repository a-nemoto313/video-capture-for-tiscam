# video-capture-for-tiscam

The Imaging Source 製 USB カメラから IC Imaging Control 4 で画像を取得する Python ライブラリです。

## インストール

Windows では、使用するカメラに対応した GenTL Producer をインストールしてください。旧型カメラで Legacy Devices 用の Producer を使う場合は、対応する DirectShow ドライバーも必要です。[対応機種とドライバー](https://www.theimagingsource.com/en-us/product/software/)

```powershell
uv pip install git+https://github.com/a-nemoto313/video-capture-for-tiscam.git
```

### 依存Pythonライブラリ

- `imagingcontrol4 >= 1.6.0.3579, < 2`
- `numpy`
- `opencv-python`（クイックスタートの映像表示に必要）

### 旧版（IC Imaging Control 3.4）

旧版を使う場合は、タグ `v1.2.0` を指定し、旧版で必要な NumPy も一緒にインストールします。

```powershell
uv pip install numpy git+https://github.com/a-nemoto313/video-capture-for-tiscam.git@v1.2.0
```

使い方は[旧版の README](https://github.com/a-nemoto313/video-capture-for-tiscam/blob/v1.2.0/README.md)を参照してください。

## クイックスタート

通常は、使用するカメラの設定ファイルを指定して起動します。次の例は、保存済みの `camera.json` に記録されたカメラを開き、撮影設定と画像の向きを復元します。

```python
import cv2

from my_video_capture import MyVideoCapture

cap = MyVideoCapture(config_file_path="camera.json")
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

カメラを開いた直後や再接続直後は、最初のフレームが届くまでに 1 秒以上かかることがあります。上の例では、接続中にタイムアウトしても次のループで取得を続けます。初回のタイムアウトだけでフレーム停止と判断しないでください。

設定ファイルを省略すると、IC4 が最初に検出したカメラを開きます。既定の取得画像は BGR の `uint8` 配列で、`cap.width` と `cap.height` で解像度を確認できます。外部トリガーを使う場合も、`read(timeout_ms=...)` は指定時間内に画像が届かなければ `(False, None)` を返します。

`cap.available_output_formats()` は、接続したカメラの現在の入力形式と IC4 の変換能力から、NumPy 配列で取得できる出力形式名を返します。撮影中に一覧を確認できます。たとえば一覧に `"Mono16"` があれば、`cap.set_output_format("Mono16")` で、以降の `read()` は2次元の `uint16` 配列を返します。`"Mono8"` は2次元の `uint8`、`"BGR8"` は既定の3チャンネルに戻します。形式を変更すると撮影を再開します。モノクロ入力から BGR8 へ直接変換できず、Mono8 が利用できる場合は、Mono8 の輝度値を B・G・R に複製します。出力形式はインスタンス単位の設定です。

初めて設定ファイルを作るときは、対象のカメラだけを接続して設定を保存します。

```python
from my_video_capture import MyVideoCapture

with MyVideoCapture() as cap:
    cap.show_property_dialog()
    cap.save_properties("camera.json")
```

設定ファイルの指定にかかわらず、対象のカメラが見つからなければ `CameraConnectionError` になります。

OpenCV の表示ループでは、`cv2.waitKey()` を定期的に呼べるように、上の例のように `timeout_ms` を指定してください。`auto_reconnect=True` で既定の `read()` を使うと、切断中も復帰まで無期限に待機します。

`read()` が失敗したときに `cap.is_connected` が `False` なら、切断などでカメラにアクセスできない状態です。カメラの接続状態は撮影停止中も確認できます。

## エラー処理

カメラ固有の例外は `except CameraError` でまとめて捕捉できます。呼び出し側で `imagingcontrol4` をインポートする必要はありません。

接続や操作状態に応じて処理を分ける場合は、`CameraError` の派生クラスを先に捕捉します。

| 例外 | 発生する状況の例 |
| --- | --- |
| `CameraConfigError` | 設定ファイルの読み取り失敗、JSON・Base64・反転設定の形式不正 |
| `CameraConnectionError` | 対象のカメラが見つからない、設定変更中に接続が失われた |
| `CameraStateError` | 解放後の設定変更、設定画面の二重表示、ソフトウェアトリガーが無効な状態での `software_trigger()` |
| `CameraError` | SDK の初期化失敗、カメラによる設定の拒否、設定の一部しか復元できなかった場合 |

```python
from my_video_capture import CameraConfigError, CameraConnectionError, CameraError, CameraStateError, MyVideoCapture

try:
    with MyVideoCapture("camera.json") as cap:
        ok, frame = cap.read(timeout_ms=1000)
        if not ok and not cap.is_connected:
            print("画像の取得中にカメラが切断されました。")
except FileNotFoundError:
    print("設定ファイルが見つかりません。")
except CameraConfigError as error:
    print(f"設定ファイルを確認してください。{error}")
except CameraConnectionError:
    print("カメラの接続を確認してください。")
except CameraStateError as error:
    print(f"現在は操作できません: {error}")
except CameraError as error:
    print(f"カメラエラー: {error}")
```

`read()` はタイムアウトや切断で画像を取得できなかった場合に `(False, None)` を返します。切断は `cap.is_connected` または[切断通知](#切断通知)で確認してください。[自動再接続](#自動再接続)が有効な場合は、指定した時間内に撮影が再開して画像が届けば取得できます。

引数の型や値の誤りは `TypeError` や `ValueError`、指定した設定ファイルが見つからない場合は `FileNotFoundError` が発生します。SDK の初期化に必要な DLL が見つからない場合は `CameraError` です。

SDK の例外を変換した場合は `error.__cause__` から元の例外を確認できます。設定変更とその後の撮影再開が両方失敗した場合は、設定変更時の例外を呼び出し元に返し、撮影再開時の例外をログに記録します。

### 検証時に設定ファイルなしで起動する

設定ファイルが不要な場合は `MyVideoCapture()` で起動します。ファイルを指定した場合、ライブラリは読み込みに失敗しても自動で別のカメラを開きません。

次の例では、ファイルの未作成、読み取り失敗、形式不正の場合に限り、呼び出し側で警告を記録して設定ファイルなしで起動し直します。

```python
import logging

from my_video_capture import CameraConfigError, MyVideoCapture

try:
    cap = MyVideoCapture("camera.json")
except (FileNotFoundError, CameraConfigError) as error:
    logging.warning("設定ファイルを使わずに起動します。%s", error)
    cap = MyVideoCapture()

with cap:
    ok, frame = cap.read(timeout_ms=1000)
```

`MyVideoCapture()` は最初に検出したカメラを開きます。対象のカメラや撮影条件が判定結果に影響する場合は、設定ファイルなしでの再試行を避けてください。上の例では、未接続や設定の適用途中の失敗、撮影開始の失敗はそのまま呼び出し元に伝わります。

### 以前のコードからの移行

新しい例外は組み込みの `ConnectionError` や `RuntimeError` を継承しません。カメラ操作の例外を個別に捕捉する場合は、インポートと `except` を次のように変更してください。

- 未接続や切断は `ConnectionError` から `CameraConnectionError` に変更します。
- 解放後の操作は `ConnectionError` から、設定画面の表示中やトリガー無効時の操作は `RuntimeError` から、それぞれ `CameraStateError` に変更します。
- SDK の `IC4Exception` を捕捉していた場合は `CameraError` に変更します。

## 複数カメラのソフトウェアトリガー撮影

各カメラを一度だけトリガー待ちに設定し、全台に発行してから画像を読み出します。先に届いた画像はカメラごとのキューに保持されます。

設定ファイルなしの起動時や再接続時も、カメラのトリガー設定を自動判定します。`show_property_dialog()` の設定画面を閉じると再判定し、受信方式が変わった場合だけ撮影を再開します。このとき未取得の画像は破棄されます。

```python
from my_video_capture import MyVideoCapture

with MyVideoCapture("left.json") as left, MyVideoCapture("right.json") as right:
    cameras = (left, right)
    for cap in cameras:
        cap.set_software_trigger(True)
    for cap in cameras:
        cap.software_trigger()
    results = [cap.read(timeout_ms=3000) for cap in cameras]
    if all(ok for ok, _ in results):
        left_frame, right_frame = (frame for _, frame in results)
    for cap in cameras:
        cap.set_software_trigger(False)
```

単体でも同じ手順です。`set_software_trigger()` は撮影を停止・再開します。連続撮影に戻すときは `set_software_trigger(False)` を呼びます。

`set_property()` で `TriggerMode` や `TriggerSource` を変更した場合も、カメラの設定を読み直して受信方式を判定します。既定では受信方式が変わるときだけ撮影を停止・再開し、未取得の画像を破棄します。`restart_stream=True` を指定すると、設定前に撮影を停止し、変更後の受信方式で撮影を再開します。

ソフトウェアトリガー待ちで保存した設定をコンストラクターや `load_properties()` で読み込むと、トリガー待ちが復元されます。`set_software_trigger(True)` は省略できます。画像はトリガーが届くまで取得できないので、先に `software_trigger()` を呼んでください。`TriggerSource` がない機種では、`TriggerMode` が On で `TriggerSoftware` があれば、外部入力と区別できないため同じ受信キューを使います。

発行は順番に行うため、露光開始時刻にはずれがあります。厳密な同期には共通の外部トリガーを使ってください。タイムアウトは各 `read()` ごとに適用されます。次の発行前に全台の画像を回収してください。タイムアウト後に遅れて届く画像との混同を防ぐには、全台の `restart_stream()` でキューを作り直してから再試行します。

## フレーム停止からの復帰

カメラが接続中のまま画像が届かなくなった場合は、`cap.restart_stream()` で現在の出力形式を維持して撮影を停止・再開できます。外部トリガー撮影では再起動後もトリガーが必要です。

次の例は、最初のフレームを取得済みで、通常は 1 秒以内に次の画像が届く連続撮影を想定しています。再開後の最初のフレームは最大 3 秒待ちます。外部トリガーでは、トリガー発行後にフレームを期待する時間に合わせて判定してください。

```python
ok, frame = cap.read(timeout_ms=1000)
if not ok and cap.is_connected:
    cap.restart_stream()
    ok, frame = cap.read(timeout_ms=3000)
```

再開に失敗すると例外が呼び出し元に返ります。`auto_reconnect=True` では、新しいストリームを開始できなかった場合に同じカメラへの再接続も開始します。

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

再接続時は、起動時や公開メソッドで設定を変更したときに保存した最新の状態を復元します。設定画面での変更も、画面を閉じたときに保存します。

```python
from my_video_capture import MyVideoCapture

with MyVideoCapture(auto_reconnect=True, on_reconnect=lambda: print("撮影を再開しました。")) as cap:
    ok, frame = cap.read(timeout_ms=3000)
```

コンテキストの終了時や `cap.release()` を呼んだときに、カメラと再接続の待機を解放します。

## カメラ設定

`cap.set_property(name, value)` でカメラの設定を変更し、`cap.get_property_info(name)` で現在値と設定条件を確認できます。

```python
cap.set_property("ExposureTime", 5000)  # 5000 µs（5 ms）
cap.set_property("Gain", 6.0)

exposure = cap.get_property_info("ExposureTime")
gain = cap.get_property_info("Gain")
print(exposure["value"], exposure["auto"])
print(gain["value"], gain["auto"])
```

- `ExposureTime` は設定・取得ともに **マイクロ秒（µs）** です。現在値、最小値、最大値、刻み幅はすべて同じ単位です。DirectShow の `Exposure` が秒単位の機種でも、`ExposureTime` を指定すると自動で換算します。
- `set_exposure_ms()`、`get_exposure_ms()`、`set_gain()`、`get_gain()` は廃止しました。以前の露光設定値は 1000 倍して指定してください。取得した露光時間を ms で使う場合は `exposure["value"] / 1000` で換算できます。
- `Gain` は、dB などカメラが公開する単位で指定します。
- 既定では、トリガーの受信方式が変わる場合を除き、撮影を続けたまま設定します。`cap.set_property("ExposureTime", 5000, restart_stream=True)` のように指定すると、撮影を停止してから設定し、次の `read()` は再開後のフレームを待ちます。外部トリガーを使う場合は、再開後にトリガーが必要です。
- その他のプロパティはカメラが公開する名前、単位、範囲、列挙型の選択肢に従います。たとえば、`Gamma` が書き込み可能で 1.0 が範囲内なら、`cap.set_property("Gamma", 1.0)` で設定できます。
- `cap.show_property_dialog()` で Windows の IC4 設定画面を開き、`cap.list_available_properties()` で利用可能な項目名を文字列のリストとして取得できます。未接続時は `CameraConnectionError`、`release()` 後は `CameraStateError` になります。画面の表示中に切断した場合は、画面を閉じてからデバイスを開き直します。
- `cap.set_flip(horizontal=True, vertical=True)` で左右・上下を反転して画像を 180 度回転します。`cap.set_flip(horizontal=False, vertical=False)` で両方を解除します。`cap.set_flip(vertical=False)` のように片方だけ指定すると、もう一方の設定を保持します。変更時は撮影を一時停止し、設定後に再開します。各軸でカメラ側の `ReverseX`・`ReverseY` を優先し、未対応の軸は `read()` で反転します。
- プレビューのキー操作から設定画面を開くときは `cap.show_property_dialog(blocking=False)` を使います。呼び出し元はフレーム取得と表示を続けられます。既定の `blocking=True` は画面を閉じるまで待ちます。表示中の再表示、設定変更、設定の読み込みは `CameraStateError` になります。終了時に自動再接続用の状態を更新します。非同期表示開始後の例外はダイアログスレッドで報告されます。
- `cap.get_property_info(name)` は、現在値 `value`、型 `type`、範囲 `minimum`・`maximum`、刻み幅 `increment`、列挙型の選択肢 `choices`、現在書き込めないことを示す `read_only` を持つ辞書を返します。該当しない値や範囲は `None` です。

`set_property()` で値の型が合わない場合は `TypeError`、範囲・刻み幅・選択肢・文字列長などの制約に合わない場合は `ValueError` が発生します。

数値には `int` または `float` を指定します。整数型の項目には、整数を表す `float` も指定できます。整数でない値を指定すると、丸めずに `ValueError` が発生します。数値の文字列や真偽値は数値として扱いません。

真偽値には `True` または `False`、列挙型には利用可能な選択肢名または表示名を指定します。IC4 が真偽値から選択肢を一意に決められる列挙型には `bool` も指定できます。`PixelFormat` は数値コードでも指定できます。

`PixelFormat` を変更するとき、現在の出力形式に変換できないと事前に判定できた場合は、カメラに書き込む前に `ValueError` が発生します。`restart_stream=True` で入力形式を変更した場合は、撮影の再開に成功してから自動再接続用の設定を更新します。

カメラが設定を拒否した場合は、露光時間やゲインを含むすべての項目で `CameraError` が発生します。

画像の向きは `set_flip()` で指定してください。`set_property()` で `ReverseX`・`ReverseY` を直接変更すると、ソフトウェア反転が有効な軸では、指定した値と取得画像の反転方向が一致しない場合があります。

`get_property_info()` の `type` は数値型を `"int"`・`"float"` で返し、その他の型を IC4 の型名の小文字（例：`"boolean"`、`"enumeration"`）で返します。利用できないプロパティの値を読み出すと `CameraError` が発生する場合があります。

### 自動調整

`set_property()` は入力を検証してから、指定した項目の自動調整がオンのときだけ解除します。入力エラーの場合は自動調整を変更しません。すでにオフなら手動値だけを書き込みます。手動値の書き込みに失敗した場合は自動調整を元に戻します。復元にも失敗した場合はログに記録し、最初の書き込みエラーを呼び出し元に伝えます。

| 指定する項目 | 対応する自動調整 |
| --- | --- |
| `ExposureTime` | `ExposureAuto`（旧型は `Exposure_Auto`） |
| `Gain` | `GainAuto`（旧型は `Gain_Auto`） |
| `ExposureAutoUpperLimit` | `ExposureAutoUpperLimitAuto` |
| `BalanceRatio`、`BalanceWhiteTemperature` | `BalanceWhiteAuto` |
| `Focus` | `FocusAuto` |
| `Iris` | `IrisAuto` |
| `OffsetX`、`OffsetY` | `OffsetAutoCenter` |
| `ToneMappingIntensity`、`ToneMappingGlobalBrightness` | `ToneMappingAuto` |

上表の項目では、`get_property_info()` の `auto` に列挙名（`"Off"`、`"Continuous"` など）または真偽値が入ります。自動調整が未対応、利用不可、または状態を持たないコマンドの場合は `None` です。表にない項目の辞書には `auto` は含まれません。

たとえば露光時間を変更しても自動ゲインは維持されます。`OffsetX` と `OffsetY` のように自動調整を共有する場合は、片方を設定すると両方の自動調整が解除されます。自動調整を再び有効にするには、`cap.set_property("ExposureAuto", "Continuous")` のように自動調整の項目を直接指定します。

### 設定ファイル

`cap.save_properties("camera.json")` は IC4 のデバイス状態（Base64 の `ic4_state`）と反転設定 `flip` を 1 つの JSON に保存します。`ic4_state` を含む設定ファイルでは `flip` が必須です。左右・上下の順に真偽値を指定します。反転なしは `"flip": [false, false]`、左右反転は `"flip": [true, false]`、180 度回転は `"flip": [true, true]` です。

対応機種では `OffsetAutoCenter` も保存します。`On` なら復元時の解像度に合わせて撮影範囲を中央に配置し、`Off` なら手動で設定した `OffsetX` と `OffsetY` を復元します。これらの項目を含まない既存の JSON から保存時の位置は復元できないため、必要な位置に設定してから保存し直してください。

`MyVideoCapture(config_file_path="camera.json")` と `cap.load_properties("camera.json")` はこの形式と従来の IC4 デバイス状態 JSON を読み込めます。ファイルが存在しなければ `FileNotFoundError`、読み取り不能や形式不正の場合は `CameraConfigError`、記録されたカメラが見つからない場合は `CameraConnectionError` になります。`release()` 後も `load_properties()` でカメラを開き直せます。

`load_properties()` は、撮影を止める前に JSON や反転設定の形式を検証します。カメラを閉じた後に SDK が設定の読み取りに失敗した場合は、元の撮影状態への復元を試みます。復元にも失敗した場合は、復元時の例外を呼び出し元に伝えます。

IC Capture 4 の設定 JSON はカメラごとに 1 ファイルずつ用意してください。複数台が登録されたファイルは、起動時も再読み込み時も `CameraConfigError` になります。
接続中のカメラの一意名と `devices` 内の `name` を照合し、一致するカメラが 1 台のときだけ `state` 内の露光、ゲイン、解像度などを適用します。自動調整中に保存されなかった手動値や、アプリのフィルター・表示設定は復元しません。

読み込み時に元ファイルの変更や中間ファイルの作成は行いません。`save_properties()` はライブラリ独自形式で保存するため、元の設定を残す場合は別の保存先を指定してください。

IC3 の XML を使っていた場合は、IC4 の設定画面で各項目を設定し直し、JSON に保存してください。IC3 のコンストラクター引数 `dll_path` と `load_properties()` の引数 `should_open_device` は廃止しました。

## LICENSE
Copyright (C) 2022, サイトー株式会社, all rights reserved.
