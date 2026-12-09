import json
from pathlib import Path
import subprocess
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
    def __init__(self, root: Path, video: Path, camera: str, microphone: str):
        self.video = video
        self.command = [
            tool(root, "ffmpeg"), "-hide_banner", "-loglevel", "warning", "-n",
            "-f", "dshow", "-rtbufsize", "256M", "-framerate", "30",
            "-video_size", "1920x1080", "-vcodec", "mjpeg",
            "-i", f"video={camera}:audio={microphone}",
            "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", "-c:a", "aac",
            "-flush_packets", "1", str(video),
        ]
        self.log = video.with_suffix(".ffmpeg.log")
        self.process = None

    def start(self) -> None:
        with self.log.open("wb") as stderr:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        start = time.monotonic()
        while time.monotonic() - start < 15:
            self.check()
            if time.monotonic() - start >= 5 and self.video.exists() and self.video.stat().st_size > 0:
                return
            time.sleep(0.1)
        raise RuntimeError(f"Camera did not start recording. See {self.log}")

    def check(self) -> None:
        code = self.process.poll()
        if code is not None:
            raise RuntimeError(f"Behavior recording stopped (FFmpeg code {code}). See {self.log}")

    def close(self) -> None:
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
    data = probe(root, video, "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate:format=duration")
    videos = [item for item in data["streams"] if item["codec_type"] == "video"]
    audios = [item for item in data["streams"] if item["codec_type"] == "audio"]
    if len(videos) != 1 or len(audios) != 1:
        raise RuntimeError("Behavior recording is missing its video or microphone stream")
    stream = videos[0]
    settings = (stream["codec_name"], stream["width"], stream["height"], stream["r_frame_rate"])
    if settings != ("mjpeg", 1920, 1080, "30/1"):
        raise RuntimeError(f"Unexpected behavior video settings: {settings}")
    if float(data["format"]["duration"]) < minimum_seconds:
        raise RuntimeError("Behavior recording ended before the protocol finished")
