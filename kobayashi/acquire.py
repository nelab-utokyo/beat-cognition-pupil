import csv
import json
import math
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from scipy.io import savemat

from . import media, protocol


@dataclass(frozen=True)
class Settings:
    camera: str
    microphone: str
    monitor_enabled: bool
    device: str
    gain: float
    seed: int
    repetitions: int
    habituation_s: float
    light_sync_window_s: float
    iti_min_s: float
    iti_max_s: float
    max_attempts: int

    @classmethod
    def load(cls, path: Path):
        with path.open(encoding="utf-8-sig") as file:
            try:
                data = yaml.safe_load(file)
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML in {path.name}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("config.yaml must contain a mapping")
        try:
            behavior, daq, experiment = data["behavior"], data["daq"], data["experiment"]
            habituation_s = experiment["habituation_s"]
            light_sync_window_s = experiment["light_sync_window_s"]
            for name, value in [
                ("habituation_s", habituation_s), ("light_sync_window_s", light_sync_window_s),
            ]:
                if type(value) not in (int, float) or not 0 < value < math.inf:
                    raise ValueError(f"{name} must be a finite positive number")
            settings = cls(
                behavior["camera"], behavior["microphone"], behavior["monitor_enabled"], daq["device"],
                float(daq["gain_v_per_full_scale"]), experiment["random_seed"],
                experiment["repetitions_per_condition"], float(habituation_s), float(light_sync_window_s),
                float(experiment["iti_min_s"]), float(experiment["iti_max_s"]), experiment["max_shuffle_attempts"],
            )
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid or missing setting in config.yaml: {exc}") from exc
        for value in (settings.camera, settings.microphone, settings.device):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Set the camera, microphone and DAQ device in config.yaml")
        if type(settings.monitor_enabled) is not bool:
            raise ValueError("behavior.monitor_enabled must be true or false")
        if not math.isfinite(settings.gain) or settings.gain <= 0:
            raise ValueError("gain_v_per_full_scale must be finite and positive")
        if type(settings.seed) is not int:
            raise ValueError("random_seed must be an integer")
        if type(settings.repetitions) is not int or settings.repetitions < 1:
            raise ValueError("repetitions_per_condition must be a positive integer")
        if type(settings.max_attempts) is not int or not 1 <= settings.max_attempts <= 30_000:
            raise ValueError("max_shuffle_attempts must be an integer from 1 through 30000")
        if not 0 < settings.iti_min_s <= settings.iti_max_s < math.inf:
            raise ValueError("ITI bounds must be positive, ordered and finite")
        return settings

    def schedule(self, conditions: list[protocol.Condition]) -> list[protocol.Trial]:
        return protocol.schedule(
            conditions, self.seed, repetitions=self.repetitions, iti_min_s=self.iti_min_s,
            iti_max_s=self.iti_max_s, max_attempts=self.max_attempts,
        )


def stream_output(
    waveform, *, chunk_size, buffer_size, write, start, generated, done, check_camera, on_progress,
):
    total = len(waveform)
    position = 0

    def write_through(limit):
        nonlocal position
        stop = min(position + chunk_size, limit)
        block = waveform[position:stop]
        if write(block) != stop - position:
            raise RuntimeError("Incomplete DAQ write")
        position = stop

    while position < min(total, buffer_size):
        write_through(min(total, buffer_size))
    check_camera()
    start()
    while position < total:
        check_camera()
        on_progress(generated())
        write_through(total)
    deadline = time.monotonic() + buffer_size / protocol.RATE + 3
    while True:
        check_camera()
        if done():
            count = generated()
            on_progress(count)
            if count != total:
                raise RuntimeError(f"DAQ stopped after {count} samples per channel; expected {total}")
            return time.monotonic()
        on_progress(generated())
        if time.monotonic() > deadline:
            raise RuntimeError("DAQ did not finish the last buffered samples")
        time.sleep(0.01)


def play(device, waveform, *, check_camera, before_start, on_start, on_progress) -> float:
    import nidaqmx
    from nidaqmx.constants import AcquisitionType, AOIdleOutputBehavior, RegenerationMode, TaskMode
    from nidaqmx.stream_writers import AnalogSingleChannelWriter

    channel_name = f"{device}/ao0"
    total = len(waveform)
    chunk_size = protocol.RATE // 20
    buffer_size = min(total, protocol.RATE)
    started = False
    try:
        with nidaqmx.Task() as task:
            channel = task.ao_channels.add_ao_voltage_chan(channel_name, min_val=-10, max_val=10)
            try:
                channel.ao_idle_output_behavior = AOIdleOutputBehavior.ZERO_VOLTS
            except nidaqmx.DaqError:
                # The on-demand reset below also covers devices without the idle property.
                pass
            task.timing.cfg_samp_clk_timing(
                protocol.RATE, sample_mode=AcquisitionType.FINITE, samps_per_chan=total,
            )
            task.out_stream.output_buf_size = buffer_size
            task.out_stream.regen_mode = RegenerationMode.DONT_ALLOW_REGENERATION
            task.control(TaskMode.TASK_COMMIT)
            rate = task.timing.samp_clk_rate
            if not math.isclose(rate, protocol.RATE, rel_tol=0.001):
                raise RuntimeError(f"Unexpected DAQ sample clock rate: {rate:g} Hz")
            writer = AnalogSingleChannelWriter(task.out_stream, auto_start=False)

            def start():
                nonlocal started
                before_start()
                check_camera()
                started = True
                before_ns = time.time_ns()
                task.start()
                start_ns = (before_ns + time.time_ns()) // 2
                on_start(time.monotonic(), start_ns)

            return stream_output(
                waveform, chunk_size=chunk_size, buffer_size=buffer_size,
                write=lambda block: writer.write_many_sample(block, timeout=2),
                start=start, generated=lambda: int(task.out_stream.total_samp_per_chan_generated),
                done=task.is_task_done, check_camera=check_camera,
                on_progress=lambda count: on_progress(count, rate),
            )
    finally:
        if started:
            with nidaqmx.Task() as reset:
                reset.ao_channels.add_ao_voltage_chan(channel_name, min_val=-10, max_val=10)
                reset.write(0.0, auto_start=True)


def save_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_csv(path: Path, fields, rows) -> None:
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_mat(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".mat.tmp")
    savemat(temporary, data, appendmat=False, long_field_names=True)
    temporary.replace(path)


def mat_rows(rows: list[dict]) -> np.ndarray:
    return np.array([tuple(row.values()) for row in rows], dtype=[(key, object) for key in rows[0]])


def schedule_row(trial: protocol.Trial) -> dict:
    condition = trial.condition
    return {
        "trial": trial.trial, "set": trial.set_number, **asdict(condition),
        "post_accent_s": condition.duration_s - condition.accent_time_s, "iti_s": trial.iti_s,
    }


def wait_with_camera_check(seconds: float, check_camera) -> None:
    end = time.monotonic() + seconds
    while (remaining := end - time.monotonic()) > 0:
        check_camera()
        time.sleep(min(remaining, 0.1))


def run_acquisition(root: Path, settings: Settings, rat_id: str) -> int:
    assets = protocol.load_assets(root / "audio")
    peak = max(protocol.peak_full_scale(audio) for audio in assets.values())
    protocol.validate_gain(settings.gain, peak)
    trials = settings.schedule(list(assets))
    schedule = [schedule_row(trial) for trial in trials]
    now = datetime.now().astimezone()
    session = now.strftime("%Y%m%d_%H%M%S")
    directory = root / "results" / session
    video = directory / "behavior.mkv"
    camera = media.Camera(
        root, video, settings.camera, settings.microphone, monitor_enabled=settings.monitor_enabled,
    )
    directory.mkdir(parents=True)
    save_csv(directory / "schedule.csv", schedule[0], schedule)
    cfg = {
        "camera": settings.camera, "microphone": settings.microphone, "device": settings.device,
        "behavior_monitor_enabled": settings.monitor_enabled,
        "fs": protocol.RATE, "rngSeed": settings.seed, "gainVPerFullScale": settings.gain,
        "maxAbsOutputV": protocol.MAX_OUTPUT_V,
        "repetitions_per_condition": settings.repetitions, "habituation_s": settings.habituation_s,
        "light_sync_window_s": settings.light_sync_window_s,
        "iti_min_s": settings.iti_min_s,
        "iti_max_s": settings.iti_max_s, "max_shuffle_attempts": settings.max_attempts,
    }
    metadata = {
        "session_id": session, "created_at": now.isoformat(), "rat_id": rat_id,
        "behavior_video": video.name, "behavior_video_epoch_ns": camera.video_epoch_ns,
        "camera_command": camera.command,
        "audio_pcm_sha256": {c.filename: sha256(audio).hexdigest() for c, audio in assets.items()},
        "status": "running",
    }
    log = [
        row | {
            "status": "pending", "host_start": "", "host_start_unix_ns": "", "host_end": "", "daq_duration_s": "",
            "iti_actual_s": "", "actual_sample_rate": "", "samples_generated": 0, "error": "",
        }
        for row in schedule
    ]

    def save_settings():
        save_mat(directory / "settings_and_schedule.mat", {"cfg": cfg, "schedule": mat_rows(schedule), "runID": session})
        save_json(directory / "session.json", metadata | {"settings": cfg})

    def save_log():
        save_csv(directory / "events.csv", log[0], log)
        save_mat(directory / "events.mat", {"log": mat_rows(log), "cfg": cfg, "schedule": mat_rows(schedule)})

    def save_error(exc: BaseException, message: str):
        save_mat(directory / "error.mat", {"error": {
            "trial": row["trial"] if row else 0,
            "type": type(exc).__name__, "message": message, "traceback": traceback.format_exc(),
        }})

    save_settings()
    save_log()
    print(f"Session: {directory}", flush=True)
    status = "failed"
    errors = []
    row = None
    write_start = None
    protocol_start = None
    previous = None
    try:
        camera.start()
        protocol_start = time.monotonic()
        metadata["habituation_start_unix_ns"] = time.time_ns()
        sync_window = min(settings.habituation_s, settings.light_sync_window_s)
        print(
            f"Habituation started ({settings.habituation_s:g} s). "
            f"Flash the light three times in view of both cameras within {sync_window:g} s.",
            flush=True,
        )
        save_settings()
        wait_with_camera_check(max(0.0, settings.habituation_s - (time.monotonic() - protocol_start)), camera.check)
        for trial, row in zip(trials, log, strict=True):
            write_start = None
            condition = trial.condition
            data = protocol.waveform(assets[condition], settings.gain)
            row["status"] = "started"
            save_log()
            print(f"Trial {trial.trial}/{len(trials)}: {condition.filename}", flush=True)

            def before_start():
                if previous is not None:
                    prior_row, prior_end = previous
                    remaining = prior_row["iti_s"] - (time.monotonic() - prior_end)
                    wait_with_camera_check(max(0.0, remaining), camera.check)

            def record_start(stamp, unix_ns):
                nonlocal write_start
                write_start = stamp
                row["host_start"] = datetime.now().astimezone().isoformat()
                row["host_start_unix_ns"] = unix_ns
                if previous is not None:
                    prior_row, prior_end = previous
                    prior_row["iti_actual_s"] = stamp - prior_end
                save_log()

            def update_progress(count, actual_rate):
                row.update(samples_generated=count, actual_sample_rate=actual_rate)

            audio_end = play(
                settings.device, data, check_camera=camera.check, before_start=before_start,
                on_start=record_start, on_progress=update_progress,
            )
            row.update(
                status="completed", host_end=datetime.now().astimezone().isoformat(),
                daq_duration_s=audio_end - write_start,
            )
            if trial.iti_s == 0:
                row["iti_actual_s"] = 0.0
            save_log()
            previous = row, audio_end
        status = "completed"
    except KeyboardInterrupt as exc:
        status = "stopped"
        if row and row["status"] == "started":
            errors.append("Trial interrupted")
            save_error(exc, errors[-1])
    except Exception as exc:
        errors.append(str(exc))
        save_error(exc, errors[-1])
    finally:
        if row and row["status"] == "started":
            row.update(
                status="error", host_end=datetime.now().astimezone().isoformat(),
                daq_duration_s=time.monotonic() - write_start if write_start is not None else "",
                error=errors[-1] if errors else "Trial interrupted",
            )
        elapsed = time.monotonic() - protocol_start if protocol_start is not None else 0
        try:
            camera.close()
            if status == "completed":
                media.verify_behavior_video(root, video, elapsed)
        except Exception as exc:
            status = "failed"
            errors.append(str(exc))
            if not (directory / "error.mat").exists():
                save_error(exc, errors[-1])
        metadata.update(status=status, errors=errors, host_elapsed_s=elapsed)
        save_log()
        save_settings()
    print(f"Session {status}.")
    for error in errors:
        print(error)
    return {"completed": 0, "stopped": 130, "failed": 1}[status]
