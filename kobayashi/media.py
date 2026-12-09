import json
from pathlib import Path
import socket
import subprocess
import sys
import time


def tool(root: Path, name: str) -> str:
    path = root / "tools" / "ffmpeg" / f"{name}.exe"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Install the project-local FFmpeg tools.")
    return str(path)


def run(arguments: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(arguments, capture_output=True)
    if result.returncode:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{Path(arguments[0]).name}: {stderr[-2000:]}")
    return result


def probe(root: Path, path: Path, *options: str) -> dict:
    result = run([tool(root, "ffprobe"), "-v", "error", "-of", "json", *options, str(path)])
    return json.loads(result.stdout)


def devices(root: Path) -> str:
    result = subprocess.run(
        [tool(root, "ffmpeg"), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True,
    )
    # DirectShow lists devices on stderr and returns without opening the dummy input.
    output = result.stderr.decode("utf-8", errors="replace").strip()
    if not output:
        raise RuntimeError("FFmpeg did not return a DirectShow device listing")
    return output


class Camera:
    def __init__(self, root: Path, video: Path, camera: str, microphone: str, *, monitor_enabled: bool):
        self.root = root
        self.video = video
        self.monitor_enabled = monitor_enabled
        epoch_s = time.time_ns() // 1_000_000_000
        self.video_epoch_ns = epoch_s * 1_000_000_000
        self.command = [
            tool(root, "ffmpeg"), "-hide_banner", "-loglevel", "warning", "-n", "-copyts",
            "-use_wallclock_as_timestamps", "1",
            "-f", "dshow", "-rtbufsize", "256M", "-framerate", "30",
            "-video_size", "1920x1080", "-vcodec", "mjpeg",
            "-i", f"video={camera}:audio={microphone}",
            "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", "-c:a", "aac",
            "-avoid_negative_ts", "disabled", "-output_ts_offset", f"-{epoch_s}",
            "-flush_packets", "1", str(video),
        ]
        self.log = video.with_suffix(".ffmpeg.log")
        self.monitor_log = video.with_suffix(".preview.log")
        self.process = None
        self.monitor = None

    def start(self) -> None:
        if self.monitor_enabled:
            self._start_monitor()
        try:
            with self.log.open("wb") as stderr:
                self.process = subprocess.Popen(
                    self.command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr,
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
        except OSError:
            self._close_monitor()
            raise
        start = time.monotonic()
        while time.monotonic() - start < 15:
            self.check()
            if time.monotonic() - start >= 5 and self.video.exists() and self.video.stat().st_size > 0:
                if self.monitor is not None and self.monitor.poll() is not None:
                    print(f"Behavior preview closed. See {self.monitor_log}", file=sys.stderr, flush=True)
                return
            time.sleep(0.1)
        raise RuntimeError(f"Camera did not start recording. See {self.log}")

    def _start_monitor(self) -> None:
        try:
            player = tool(self.root, "ffplay")
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as port_socket:
                port_socket.bind(("127.0.0.1", 0))
                port = port_socket.getsockname()[1]
            address = f"udp://127.0.0.1:{port}"
            with self.monitor_log.open("wb") as stderr:
                self.monitor = subprocess.Popen(
                    [
                        player, "-hide_banner", "-loglevel", "warning",
                        "-fflags", "nobuffer", "-flags", "low_delay", "-framedrop", "-an",
                        "-f", "mpegts", "-probesize", "32768", "-analyzeduration", "0",
                        "-window_title", "Behavior Monitor", address,
                    ],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except (OSError, ValueError) as exc:
            print(f"Behavior preview unavailable: {exc}", file=sys.stderr, flush=True)
            return

        # Keep the optional network destination from blocking or ending the recording.
        monitor_sink = (
            "[onfail=ignore:f=mpegts:use_fifo=1:fifo_options=drop_pkts_on_overflow=1]"
            f"{address}?pkt_size=1316|[f=null]-"
        )
        self.command.extend([
            "-map", "0:v:0", "-an", "-vf", "setpts=PTS-STARTPTS,scale=960:540",
            "-c:v", "mpeg1video", "-g", "12", "-f", "tee", monitor_sink,
        ])

    def check(self) -> None:
        code = self.process.poll()
        if code is not None:
            raise RuntimeError(f"Behavior recording stopped (FFmpeg code {code}). See {self.log}")

    def close(self) -> None:
        try:
            self._close_recording()
        finally:
            self._close_monitor()

    def _close_monitor(self) -> None:
        process, self.monitor = self.monitor, None
        if process is None or process.poll() is not None:
            return
        try:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Could not close behavior preview: {exc}", file=sys.stderr, flush=True)

    def _close_recording(self) -> None:
        if self.process is None:
            return
        try:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write(b"q\n")
                    self.process.stdin.flush()
                except BrokenPipeError:
                    pass
            if self.process.wait(timeout=15) != 0:
                raise RuntimeError(f"FFmpeg could not finalize the behavior video. See {self.log}")
        except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
            self.process.kill()
            self.process.wait(timeout=5)
            raise RuntimeError(f"FFmpeg did not finish closing the behavior video. See {self.log}") from exc
        finally:
            self.process.stdin.close()


def verify_behavior_video(root: Path, video: Path, minimum_seconds: float) -> None:
    data = probe(
        root, video, "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate:format=duration",
    )
    videos = [item for item in data["streams"] if item["codec_type"] == "video"]
    audios = [item for item in data["streams"] if item["codec_type"] == "audio"]
    if len(videos) != 1 or len(audios) != 1:
        raise RuntimeError("Behavior recording is missing its video or microphone stream")
    stream = videos[0]
    settings = (stream["codec_name"], stream["width"], stream["height"])
    if settings != ("mjpeg", 1920, 1080) or "30/1" not in {stream["r_frame_rate"], stream["avg_frame_rate"]}:
        raise RuntimeError(f"Unexpected behavior video settings: {stream}")
    if float(data["format"]["duration"]) < minimum_seconds:
        raise RuntimeError("Behavior recording ended before the protocol finished")
