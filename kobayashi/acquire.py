import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import file_digest
import json
import math
from pathlib import Path
import time
import tomllib
from typing import TextIO

from . import media, protocol

EVENT_COLUMNS = [
    "event", "sample", "time_s", "mono_ns", "anchor_span_ns",
    "trial", "block", "meter", "accent", "congruent", "beat", "beat_type",
]


@dataclass(frozen=True)
class Settings:
    camera: str
    microphone: str
    channel: str
    stimulus_scale_v: float
    sync_peak_v: float

    @classmethod
    def load(cls, path: Path):
        with path.open("rb") as file:
            data = tomllib.load(file)
        behavior, sound = data["behavior"], data["sound"]
        settings = cls(
            behavior["camera"], behavior["microphone"], sound["channel"],
            float(sound["stimulus_scale_v"]), float(sound["sync_peak_v"]),
        )
        for value in (settings.camera, settings.microphone, settings.channel):
            if not isinstance(value, str):
                raise ValueError("Camera, microphone and DAQ channel must be text")
        if not settings.channel.strip():
            raise ValueError("Set the DAQ channel in config.toml")
        for label, value in [("stimulus_scale_v", settings.stimulus_scale_v), ("sync_peak_v", settings.sync_peak_v)]:
            if not math.isfinite(value) or not 0 < value <= 10:
                raise ValueError(f"{label} must be greater than 0 and at most 10 V")
        return settings


def event_row(event: protocol.Event) -> dict:
    trial = event.trial
    return {
        "event": event.event, "sample": event.sample, "time_s": event.sample / protocol.RATE,
        "trial": trial.trial if trial else None, "block": trial.block if trial else None,
        "meter": trial.meter if trial else "", "accent": trial.accent if trial else "",
        "congruent": trial.congruent if trial else None,
        "beat": event.beat, "beat_type": event.beat_type,
    }


class EventLog:
    def __init__(self, file: TextIO, events: list[protocol.Event]):
        self.file = file
        self.events = events
        self.index = 0
        self.samples_generated = 0
        self.rate = protocol.RATE
        self.writer = csv.DictWriter(file, fieldnames=EVENT_COLUMNS)
        self.writer.writeheader()
        self.file.flush()

    def publish(self, samples_generated: int, anchor_ns: int, anchor_span_ns: int = 0) -> None:
        self.samples_generated = max(self.samples_generated, samples_generated)
        previous_index = self.index
        while self.index < len(self.events):
            event = self.events[self.index]
            if event.required_samples > self.samples_generated:
                break
            seconds = event.sample / self.rate
            self.writer.writerow(event_row(event) | {
                "time_s": seconds, "mono_ns": anchor_ns + round(seconds * 1e9), "anchor_span_ns": anchor_span_ns,
            })
            self.index += 1
            if event.event == "trial_start":
                trial = event.trial
                print(f"Trial {trial.trial}/24: {trial.meter}/{trial.accent}", flush=True)
        if self.index != previous_index:
            self.file.flush()

    def record_status(self, status: str) -> None:
        self.writer.writerow({
            "event": f"recording_{status}", "sample": self.samples_generated, "mono_ns": time.monotonic_ns(),
        })
        self.file.flush()


def stream_output(chunks, *, total, buffer_size, write, start, generated, done, check_camera, on_progress):
    queued = 0
    blocks = iter(chunks)
    pending = next(blocks, None)

    def queue(chunk):
        nonlocal queued
        if not 0 < len(chunk) <= buffer_size or queued + len(chunk) > total:
            raise RuntimeError("Wrong DAQ waveform length")
        if write(chunk) != len(chunk):
            raise RuntimeError("Incomplete DAQ write")
        queued += len(chunk)

    while pending is not None and queued + len(pending) <= buffer_size:
        queue(pending)
        pending = next(blocks, None)
    if queued == 0:
        raise RuntimeError("No waveform queued for DAQ")
    check_camera()
    before = time.monotonic_ns()
    start()
    after = time.monotonic_ns()
    anchor = ((before + after) // 2, after - before)
    on_progress(generated(), anchor)
    while pending is not None:
        check_camera()
        queue(pending)
        on_progress(generated(), anchor)
        pending = next(blocks, None)
    if queued != total:
        raise RuntimeError(f"Expected {total} output samples, queued {queued}")
    deadline = time.monotonic() + buffer_size / protocol.RATE + 3
    while True:
        check_camera()
        count = generated()
        if done():
            count = generated()
            on_progress(count, anchor)
            if count != total:
                raise RuntimeError(f"DAQ stopped after {count} samples, expected {total}")
            return
        on_progress(count, anchor)
        if time.monotonic() > deadline:
            raise RuntimeError("DAQ did not finish the last buffered samples")
        time.sleep(0.01)


def play(settings: Settings, trials, sounds, camera: media.Camera, log: EventLog) -> None:
    import nidaqmx
    from nidaqmx.constants import AcquisitionType, AOIdleOutputBehavior, RegenerationMode, TaskMode
    from nidaqmx.stream_writers import AnalogSingleChannelWriter

    total = protocol.end_sample(trials)
    chunk_size = protocol.RATE // 20
    buffer_size = protocol.RATE
    started = False
    try:
        with nidaqmx.Task() as task:
            channel = task.ao_channels.add_ao_voltage_chan(settings.channel, min_val=-10, max_val=10)
            try:
                channel.ao_idle_output_behavior = AOIdleOutputBehavior.ZERO_VOLTS
            except nidaqmx.DaqError:
                # Some AO devices do not expose this property. The cleanup task writes zero.
                pass
            task.timing.cfg_samp_clk_timing(
                protocol.RATE, sample_mode=AcquisitionType.FINITE, samps_per_chan=total,
            )
            task.out_stream.output_buf_size = buffer_size
            task.out_stream.regen_mode = RegenerationMode.DONT_ALLOW_REGENERATION
            task.control(TaskMode.TASK_COMMIT)
            log.rate = task.timing.samp_clk_rate
            if not math.isclose(log.rate, protocol.RATE, rel_tol=0.001):
                raise RuntimeError(f"Unexpected DAQ sample clock rate: {log.rate:g} Hz")
            writer = AnalogSingleChannelWriter(task.out_stream, auto_start=False)

            def start():
                nonlocal started
                started = True
                task.start()

            stream_output(
                protocol.chunks(trials, sounds, settings.sync_peak_v, chunk_size),
                total=total, buffer_size=buffer_size,
                write=lambda chunk: writer.write_many_sample(chunk, timeout=2),
                start=start, generated=lambda: int(task.out_stream.total_samp_per_chan_generated),
                done=task.is_task_done, check_camera=camera.check,
                on_progress=lambda count, anchor: log.publish(count, *anchor),
            )
    finally:
        if started:
            with nidaqmx.Task() as reset:
                reset.ao_channels.add_ao_voltage_chan(settings.channel, min_val=-10, max_val=10)
                reset.write(0.0, auto_start=True)


def write_plan(directory: Path, trials, events) -> None:
    columns = [
        "trial", "block", "meter", "accent", "congruent", "start_sample", "start_from_habituation_s",
        "target_sample", "offset_sample", "rest_after_s",
    ]
    with (directory / "schedule.csv").open("w", newline="", encoding="utf-8") as file:
        out = csv.DictWriter(file, fieldnames=columns)
        out.writeheader()
        for trial in trials:
            out.writerow({
                "trial": trial.trial, "block": trial.block, "meter": trial.meter, "accent": trial.accent,
                "congruent": trial.congruent, "start_sample": trial.start_sample,
                "start_from_habituation_s": (trial.start_sample - protocol.SYNC_SAMPLES) / protocol.RATE,
                "target_sample": trial.start_sample + trial.target_offset_samples,
                "offset_sample": trial.offset_sample, "rest_after_s": trial.wait_samples / protocol.RATE,
            })
    with (directory / "marker_schedule.csv").open("w", newline="", encoding="utf-8") as file:
        out = csv.DictWriter(file, fieldnames=[key for key in EVENT_COLUMNS if key not in ("mono_ns", "anchor_span_ns")])
        out.writeheader()
        out.writerows(event_row(event) for event in events if event.event == "beat")


def save_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_acquisition(root: Path, settings: Settings, rat_id: str, order: str, seed: int) -> int:
    if not settings.camera.strip() or not settings.microphone.strip():
        raise ValueError("Set both DirectShow device names in config.toml (uv run kobayashi devices)")
    media.tool(root, "ffprobe")
    sounds = protocol.load_sounds(root / "audio")
    for sound in sounds.values():
        sound *= settings.stimulus_scale_v
    hashes = {}
    for name in protocol.FILES.values():
        with (root / "audio" / name).open("rb") as file:
            hashes[name] = file_digest(file, "sha256").hexdigest()

    trials = protocol.schedule(order, seed)
    events = protocol.timeline(trials)
    now = datetime.now(timezone.utc)
    session = now.strftime("%Y%m%dT%H%M%S_%fZ")
    directory = root / "output" / session
    video = directory / "behavior.mkv"
    camera = media.Camera(root, video, settings.camera, settings.microphone)
    directory.mkdir(parents=True)
    write_plan(directory, trials, events)
    metadata = {
        "session_id": session, "created_utc": now.isoformat(), "rat_id": rat_id, "order": order, "seed": seed,
        "sample_rate": protocol.RATE, "planned_samples": protocol.end_sample(trials),
        "habituation_s": protocol.HABITUATION_SAMPLES / protocol.RATE,
        "experiment_duration_s": protocol.end_sample(trials) / protocol.RATE - protocol.SYNC_SECONDS,
        "sync": {"duration_s": protocol.SYNC_SECONDS, "pulse_width_s": 0.002, "pulse_offsets_s": protocol.SYNC_OFFSETS},
        "settings": asdict(settings), "recording": {"behavior": True, "usv": False},
        "audio_sha256": hashes, "behavior_video": video.name, "camera_command": camera.command,
        "status": "running",
    }
    save_json(directory / "session.json", metadata)
    print(f"Session: {directory}", flush=True)
    status = "failed"
    errors = []
    with (directory / "events.csv").open("w", newline="", encoding="utf-8") as file:
        log = EventLog(file, events)
        try:
            camera.start()
            print("Behavior recording started.", flush=True)
            input("Start the pupil recording and flash the shared light three times. Press Enter to start the protocol: ")
            camera.check()
            play(settings, trials, sounds, camera, log)
            status = "completed"
        except (KeyboardInterrupt, EOFError):
            status = "stopped"
        except Exception as exc:
            errors.append(str(exc))
        finally:
            try:
                camera.close()
                if status == "completed":
                    media.verify_behavior_video(root, video, protocol.end_sample(trials) / log.rate)
            except Exception as exc:
                status = "failed"
                errors.append(str(exc))
            log.record_status(status)
            metadata.update(
                status=status, output_samples_confirmed=log.samples_generated, errors=errors,
                actual_sample_rate=log.rate if log.samples_generated else None,
            )
            save_json(directory / "session.json", metadata)
    print(f"Session {status}.")
    for error in errors:
        print(error)
    return {"completed": 0, "stopped": 130, "failed": 1}[status]
