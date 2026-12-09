# 拍子プライミング・瞳孔計測

このPCで刺激を提示し、行動動画とカメラの同期用音声を記録します。瞳孔は専用カメラで別録画し、その後に時刻を合わせます。

## 準備

WindowsのNI-DAQmxドライバーと `uv` を使用します。Pythonのバージョンとパッケージはプロジェクトで固定しています。DirectShow対応の `ffmpeg.exe` と `ffprobe.exe` は `tools/ffmpeg/` に置きます。再配置する場合は、配布元のSHA-256と照合してから展開します。[FFmpeg Windows ビルド](https://www.gyan.dev/ffmpeg/builds/)

```powershell
uv sync --locked
uv run kobayashi devices
uv run kobayashi acquire --rat-id RAT001 --order duple-first
```

ドライランでWAV、24試行の順序、標的時刻と所要時間を確認できます。既定シードは `20261202` で、`--seed` で変更できます。`config.toml` の初期値は、このPCで確認できた Innomaker カメラ、`Microphone (USB Audio)`、`Dev1/ao0` です。録画機器が変わった場合は `devices` の表示名に合わせます。

## 計測

```powershell
uv run kobayashi acquire --rat-id RAT001 --order duple-first --run
```

1. 事前に動物を入れず、AO0の配線と音量、7発の同期クリックをマイクが収録できることを確認します。通知用の短い同期クリックと実験用WAVは別々にレベルを設定します。
2. `Behavior recording started` の表示後に専用瞳孔カメラの録画を確認し、両方の画面に映る光を3回点滅させます。点灯の長さと間隔を少しずつ変え、3回を15秒以内に収めます。Enterでクリック列の出力と実験を開始します。3回の点滅とクリックを各録画の冒頭120秒に収めます。
3. 5分の無音馴化後に24秒の試行を24回提示します。同じ拍子の12試行が1ブロックです。ブロック内の試行間隔は15〜25秒、ブロック間の休憩は7分です。馴化開始から最終試行までは27分06秒〜30分46秒です。中断には Ctrl+C を使います。

`output/<ID>/` に `behavior.mkv`、設定と結果の `session.json`、予定の `schedule.csv` と `marker_schedule.csv`、DAQが出力した範囲を確認して追記した `events.csv` を保存します。刺激波形と予定表は公称192 kHzで作成し、実行ログと動画同期の時刻計算にはDAQmxから読み戻した出力クロック値を使います。

## 瞳孔動画の同期

`output/<ID>/pupil/` に `pupil.avi` と `frame_times.csv` を置きます。時刻CSVの列は0始まりのAVIフレーム番号 `frame_number` と、秒単位の `timestamp_s` です。時刻が欠けたフレームを詰めずに元の番号を保ち、欠損数を同期結果に記録します。専用系統で算出した瞳孔径は同じフォルダに `pupil_diameter.csv` として置くか、`--pupil-diameter` で指定します。瞳孔径CSVの列は `source_frame`、`pupil_diameter`、`pupil_diameter_valid` です。

```powershell
uv run kobayashi align --session SESSION_ID
```

オフライン同期の結果は `alignment.json` に保存します。瞳孔径CSVを取り込んだ場合は `target_samples.csv` も出力し、標的アクセントからの相対時刻を記録します。標的拍までDAQ出力を確認できた試行が対象です。中断した試行は `incomplete` とし、出力を確認できた時点までを保存します。時刻のあるフレームで、無効または欠損した瞳孔径は空欄になります。

## テスト

```powershell
uv run --locked python -m unittest discover -s tests -v
```
