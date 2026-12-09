# 拍子プライミング・瞳孔計測

AO0で音刺激を提示し、このPCで行動動画を連続記録します。瞳孔動画は専用カメラで記録し、馴化の冒頭に両方の動画に写した点滅で時刻を揃えます。

## 準備

WindowsのNI-DAQmxドライバーと uv を使用します。DirectShow対応の ffmpeg.exe、ffprobe.exe、ffplay.exe は tools/ffmpeg/ に置きます。再配置する場合は、配布元のSHA-256と照合してから展開します。[FFmpeg Windows ビルド](https://www.gyan.dev/ffmpeg/builds/)

~~~powershell
uv sync --locked
uv run kobayashi devices
uv run kobayashi acquire --rat-id RAT001
~~~

機器名、AO0ゲイン、シード、反復数、馴化時間、光同期の探索時間、ITIは [config.yaml](config.yaml) で設定します。馴化時間 `experiment.habituation_s` の単位は秒で、5分にする場合は `300` を指定します。ドライランで刺激ファイルと試行順を確認できます。刺激の条件表は [conditions.csv](audio/conditions.csv) です。

`--run` で行動録画を開始すると、ライブ映像の **Behavior Monitor** が開きます。ウィンドウを閉じても行動録画は続きます。プレビューを開始時から無効にするには、`config.yaml` の `behavior.monitor_enabled` を `false` にします。プレビューの起動ログはセッションフォルダの `behavior.preview.log` に保存します。

## 計測

~~~powershell
uv run kobayashi acquire --rat-id RAT001 --run
~~~

1. AO0を音声アンプに接続します。音声出力には `config.yaml` の `daq.gain_v_per_full_scale` を使います。既定値は1.0 V/full-scaleで、ソフトウェア出力の上限は8 Vです。動物位置で測った音圧、ゲイン、測定条件を記録します。
2. 瞳孔録画を始めたら、すぐに上のコマンドを実行します。行動録画が立ち上がると無音馴化が自動で始まります。端末に案内が出たら、**両カメラに映る光をすぐに3回点滅**させます。点灯の長さや点滅の間隔を少しずつ変え、表示された同期時間内に3回を終えます。
3. 設定した馴化時間が経過すると第1試行が始まります。標準の試行数は12条件×3セットの36試行です。試行中とITI中は両方の録画を継続します。完了後に瞳孔録画を停止します。プログラムを途中で止める場合は `Ctrl+C` を使います。

同じ拍子または同じアクセント周目が3回続かないよう、セット境界を含めて順序を決めます。既定のITIは15〜20秒の一様乱数で、最終試行後のITIは0秒です。各WAVの前半12秒がプライミングです。120 BPMで1拍は500 ms、音は各拍の先頭100 msです。WAVに収録済みの5 msフェードを使います。

| 標的の周目 | 第4拍 | 第5拍 | 試行長 |
|---|---:|---:|---:|
| 2周目 | 16.5秒 | 17.0秒 | 24秒 |
| 3周目 | 19.5秒 | 20.0秒 | 27秒 |
| 4周目 | 22.5秒 | 23.0秒 | 30秒 |

時刻は試行開始からの公称値です。音声はAO0から提示し、DAQmxが読み戻した実出力レートをイベントログに記録します。標準設定の刺激とITIは合計24分57秒〜27分52秒です。実験の所要時間には設定した馴化時間が加わります。

## 保存ファイル

`results/YYYYMMDD_HHMMSS/` に `behavior.mkv`、`schedule.csv`、`session.json`、`settings_and_schedule.mat`、`events.csv`、`events.mat` を保存します。試行中の例外は `error.mat` に記録します。`events.csv` には試行状態、DAQ開始時のPC時刻、実出力レート、出力サンプル数、実測の試行間隔が入ります。`session.json` に保存する行動動画の時刻原点と馴化開始時刻を使って、動画内の光同期の区間を選びます。

## 瞳孔データの同期

対象セッションの pupil/ に次のファイルを置きます。

| ファイル | 内容 |
|---|---|
| pupil.avi | 専用カメラで録画した動画 |
| frame_times.csv | 0始まりのAVIフレーム番号 frame_number と timestamp_s |
| pupil_diameter.csv | 任意。外部で計測した source_frame,pupil_diameter,pupil_diameter_valid |

行動動画では馴化開始後、瞳孔動画では録画冒頭から、`experiment.light_sync_window_s` の範囲で対応する3回の点滅を探します。行動動画の探索は馴化終了までです。

~~~powershell
uv run kobayashi align --session SESSION_ID
~~~

`alignment.json` に光同期の結果、`target_samples.csv` に標的拍を0秒とした瞳孔フレームの相対時刻を保存します。瞳孔径の入力があればフレーム番号で結合します。標的拍の時刻は、このPCのDAQ開始時刻と実出力レートから推定します。光同期は2台のカメラの時刻差を求めるために使います。

## テスト

~~~powershell
uv run --locked python -m unittest discover -s tests -v
~~~
