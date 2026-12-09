import csv
from itertools import pairwise
import json
import math
from pathlib import Path
import re

import numpy as np

from . import media
from .acquire import save_csv, save_json
from .protocol import RATE


def read_rows(path: Path, fields: set[str]) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: requires {', '.join(sorted(fields))}")
        return list(reader)


def load_frame_times(path: Path, frame_count: int) -> np.ndarray:
    times = np.full(frame_count, np.nan)
    previous_frame = -1
    previous_time = -math.inf
    for row in read_rows(path, {"frame_number", "timestamp_s"}):
        frame = int(row["frame_number"])
        stamp = float(row["timestamp_s"])
        if not previous_frame < frame < frame_count:
            raise ValueError(f"{path.name}: out-of-range, duplicate or unordered frame {frame}")
        if not math.isfinite(stamp) or stamp <= previous_time:
            raise ValueError(f"{path.name}: frame timestamps must be finite and strictly increasing")
        times[frame] = stamp
        previous_frame, previous_time = frame, stamp
    if previous_frame < 0:
        raise ValueError(f"{path.name}: no frame timestamps")
    return times


def capture_luminance(
    root: Path, video: Path, *, window: tuple[float, float] | None = None, frame_limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    args = [media.tool(root, "ffmpeg"), "-hide_banner", "-nostats", "-copyts"]
    if window is not None:
        start, stop = window
        container = media.probe(root, video, "-show_entries", "format=start_time")
        try:
            video_start = float(container["format"]["start_time"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{video.name}: missing recording start timestamp") from exc
        if not math.isfinite(video_start):
            raise ValueError(f"{video.name}: invalid recording start timestamp")
        start = max(start, video_start)
        if start >= stop:
            raise ValueError(f"{video.name}: recording starts after the light synchronization window")
        args.extend(["-ss", f"{start - video_start:.6f}", "-t", f"{stop - start:.6f}"])
    args.extend([
        "-i", str(video), "-map", "0:v:0", "-an", "-vf", "scale=32:32:flags=area,format=gray,showinfo",
        "-fps_mode", "passthrough",
    ])
    if frame_limit is not None:
        args.extend(["-frames:v", str(frame_limit)])
    result = media.run([*args, "-f", "null", "-"])
    records = re.findall(
        r"\bn:\s*(\d+)\s+pts:.*?pts_time:\s*([-\d.eE+]+).*?mean:\[(\d+)\]",
        result.stderr.decode("utf-8", errors="replace"),
    )
    if frame_limit is not None:
        records = records[:frame_limit]
    if not records or any(int(record[0]) != index for index, record in enumerate(records)):
        raise ValueError(f"{video.name}: cannot read consecutive video frames for light synchronization")
    times = np.array([float(pts) for _, pts, _ in records])
    light = np.array([float(mean) for _, _, mean in records])
    if window is not None:
        within = (times >= start) & (times < stop)
        times, light = times[within], light[within]
    return times, light


def flash_sequences(times: np.ndarray, luminance: np.ndarray) -> list[np.ndarray]:
    if len(times) != len(luminance) or len(times) < 6:
        return []
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Video timestamps for light synchronization must be increasing and finite")
    diff = np.diff(luminance)
    threshold = max(2.0, float(np.median(np.abs(diff - np.median(diff)))) * 10)
    edges = []
    for index in np.flatnonzero(np.abs(diff) >= threshold):
        stamp = times[index + 1]
        delta = diff[index]
        if edges and stamp - edges[-1][0] < 0.10 and np.sign(delta) == np.sign(edges[-1][1]):
            if abs(delta) > abs(edges[-1][1]):
                edges[-1] = (stamp, delta)
        else:
            edges.append((stamp, delta))
    flashes = [
        (on, off) for ((on, rise), (off, fall)) in pairwise(edges)
        if rise > 0 > fall and 0.15 <= off - on <= 3.0
    ]
    return [
        np.array(triple).reshape(6)
        for triple in zip(flashes, flashes[1:], flashes[2:])
        if triple[-1][1] - triple[0][0] <= 15
    ]


def flash_offset(
    behavior_times: np.ndarray, behavior_light: np.ndarray, pupil_times: np.ndarray, pupil_light: np.ndarray,
) -> float:
    behavior = flash_sequences(behavior_times, behavior_light)
    pupil = flash_sequences(pupil_times, pupil_light)
    matches = []
    for pattern in behavior:
        for other in pupil:
            offsets = pattern - other
            center = float(np.median(offsets))
            residual = float(np.max(np.abs(offsets - center)))
            if residual <= 0.15:
                matches.append((residual, center))
    if not matches:
        raise ValueError("No matching sequence of three light flashes was found in the two videos")
    matches.sort()
    best_residual, offset = matches[0]
    if any(error <= best_residual + 0.04 and abs(other - offset) > 0.15 for error, other in matches[1:]):
        raise ValueError("Ambiguous light flash alignment between behavior and pupil videos")
    return offset


def unique_trials(rows: list[dict], filename: str) -> dict[int, dict]:
    trials = {int(row["trial"]): row for row in rows}
    if len(trials) != len(rows) or set(trials) != set(range(1, len(rows) + 1)):
        raise ValueError(f"{filename}: expected one row per trial numbered from 1")
    return trials


def read_trial_times(directory: Path, video_epoch_ns: int) -> list[dict]:
    schedule = unique_trials(read_rows(directory / "schedule.csv", {
        "trial", "set", "meter", "accent_loop", "accent_beat", "accent_time_s", "duration_s",
    }), "schedule.csv")
    events = unique_trials(read_rows(directory / "events.csv", {
        "trial", "status", "host_start_unix_ns", "actual_sample_rate", "samples_generated",
    }), "events.csv")
    if not schedule or events.keys() != schedule.keys():
        raise ValueError("events.csv trial numbers differ from schedule.csv")
    trials = []
    for trial, plan in schedule.items():
        event = events[trial]
        status = event["status"]
        if status not in {"completed", "pending", "started", "error"}:
            raise ValueError(f"Unknown status for trial {trial}: {status}")
        if status == "pending":
            continue
        try:
            generated = int(event["samples_generated"])
            duration = round(float(plan["duration_s"]) * RATE)
            target = round(float(plan["accent_time_s"]) * RATE)
            if not 0 <= generated <= duration or not 0 <= target < duration:
                raise ValueError("Invalid generated sample count or target")
            if status == "completed" and generated != duration:
                raise ValueError("A completed trial requires the full sample count")
            if generated == 0:
                continue
            rate = float(event["actual_sample_rate"])
            start_s = (int(event["host_start_unix_ns"]) - video_epoch_ns) / 1e9
            if not math.isfinite(rate) or rate <= 0 or start_s < 0:
                raise ValueError("Invalid DAQ start time or rate")
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid DAQ timing for trial {trial}: {exc}") from exc
        trials.append({
            **plan, "trial_status": "completed" if status == "completed" else "incomplete",
            "start_s": start_s, "stop_s": start_s + generated / rate,
            "target_s": start_s + target / rate if target < generated else None,
        })
    return trials


def write_target_samples(
    output: Path, diameter: Path | None, pupil_times: np.ndarray, trials: list[dict], offset_s: float,
) -> int:
    measurements = {}
    if diameter is not None:
        for row in read_rows(diameter, {"source_frame", "pupil_diameter", "pupil_diameter_valid"}):
            frame = int(row["source_frame"])
            if not 0 <= frame < len(pupil_times) or frame in measurements:
                raise ValueError(f"{diameter.name}: unexpected or duplicate source_frame {frame}")
            value = row["pupil_diameter"].strip()
            valid = row["pupil_diameter_valid"].strip().lower() in {"true", "1"}
            measurements[frame] = value if valid and value and math.isfinite(float(value)) else ""

    timed_frames = np.flatnonzero(np.isfinite(pupil_times))
    times = pupil_times[timed_frames] + offset_s
    trial_fields = ["trial", "trial_status", "set", "meter", "accent_loop", "accent_beat"]
    fields = trial_fields + ["source_frame", "pupil_time_s", "behavior_time_s", "time_from_target_s"]
    if diameter is not None:
        fields += ["pupil_diameter", "pupil_diameter_valid"]
    rows = []
    overlaps = False
    for trial in trials:
        left, right = times.searchsorted([trial["start_s"], trial["stop_s"]])
        overlaps |= right > left
        if trial["target_s"] is None:
            continue
        for index in range(left, right):
            frame = int(timed_frames[index])
            row = {field: trial[field] for field in trial_fields} | {
                "source_frame": frame, "pupil_time_s": pupil_times[frame], "behavior_time_s": times[index],
                "time_from_target_s": times[index] - trial["target_s"],
            }
            if diameter is not None:
                value = measurements.get(frame, "")
                row.update(pupil_diameter=value, pupil_diameter_valid=bool(value))
            rows.append(row)
    if trials and not overlaps:
        raise ValueError("The aligned pupil recording does not overlap any logged DAQ trial")
    save_csv(output, fields, rows)
    return len(rows)


def align_session(root: Path, directory: Path, diameter: Path | None = None) -> None:
    metadata = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    if metadata["status"] not in {"completed", "stopped", "failed"}:
        raise ValueError("The session must be finalized before light synchronization")
    video_epoch_ns = metadata.get("behavior_video_epoch_ns")
    habituation_ns = metadata.get("habituation_start_unix_ns")
    if type(habituation_ns) is not int or habituation_ns <= 0:
        raise ValueError("The session has no recorded habituation start")
    if type(video_epoch_ns) is not int or video_epoch_ns <= 0:
        raise ValueError("The session has no recorded behavior video clock origin")
    start_s = (habituation_ns - video_epoch_ns) / 1e9
    settings = metadata["settings"]
    search_s = float(settings["light_sync_window_s"])
    habituation_s = float(settings["habituation_s"])
    if not 0 < search_s < math.inf or not 0 < habituation_s < math.inf or start_s < 0:
        raise ValueError("Invalid habituation timing for light synchronization")
    window = (start_s, start_s + min(search_s, habituation_s))
    pupil_dir = directory / "pupil"
    pupil_video = pupil_dir / "pupil.avi"
    frames = media.probe(
        root, pupil_video, "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
    )["streams"]
    if len(frames) != 1 or not frames[0].get("nb_read_frames", "").isdigit():
        raise ValueError("Pupil video does not contain a readable video stream")
    pupil_times = load_frame_times(pupil_dir / "frame_times.csv", int(frames[0]["nb_read_frames"]))
    time_indices = np.flatnonzero(np.isfinite(pupil_times))
    first_time = pupil_times[time_indices[0]]
    sync_indices = time_indices[pupil_times[time_indices] < first_time + search_s]
    behavior_times, behavior_light = capture_luminance(root, directory / metadata["behavior_video"], window=window)
    _, pupil_light = capture_luminance(root, pupil_video, frame_limit=int(sync_indices[-1]) + 1)
    if sync_indices[-1] >= len(pupil_light):
        raise ValueError("Pupil frame times extend beyond the decoded light synchronization frames")
    offset_s = flash_offset(behavior_times, behavior_light, pupil_times[sync_indices], pupil_light[sync_indices])
    trials = read_trial_times(directory, video_epoch_ns)
    if diameter is None and (pupil_dir / "pupil_diameter.csv").is_file():
        diameter = pupil_dir / "pupil_diameter.csv"
    target_rows = write_target_samples(directory / "target_samples.csv", diameter, pupil_times, trials, offset_s)
    result = {
        "session_id": metadata["session_id"], "camera_sync_source": "shared_light_flashes",
        "trial_timing_source": "estimated_from_daq_host_start_and_sample_rate",
        "behavior_sync_window_s": list(window), "pupil_to_behavior_offset_s": offset_s,
        "pupil_frame_count": len(pupil_times),
        "pupil_missing_frame_times": int(np.count_nonzero(~np.isfinite(pupil_times))),
        "target_trial_count": sum(trial["target_s"] is not None for trial in trials),
        "completed_trial_count": sum(trial["trial_status"] == "completed" for trial in trials),
        "target_sample_rows": target_rows,
    }
    output = directory / "alignment.json"
    save_json(output, result)
    print(f"Alignment: {output}")
