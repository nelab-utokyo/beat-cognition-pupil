import csv
from itertools import pairwise
import json
import math
from pathlib import Path
import re

import numpy as np

from . import media, protocol
from .acquire import save_json

SEARCH_SECONDS = 120


def audio_offset(
    waveform: np.ndarray, rate: int, audio_pts: float, pulse_offsets=protocol.SYNC_OFFSETS,
) -> float:
    """Return the PTS of DAQ sample zero using the staggered click train."""
    bin_size = rate // 1000
    bins = len(waveform) // bin_size
    peak = np.abs(waveform[:bins * bin_size]).reshape(bins, bin_size).max(axis=1)
    offsets = [round(offset * rate / bin_size) for offset in pulse_offsets]
    count = bins - offsets[-1]
    if count <= 0:
        raise ValueError("Recording is too short to contain the sync click train")
    # Accept modest variation in the microphone impulse response and pulse timing.
    padded = np.pad(peak, (3, 3))
    widened = np.maximum.reduce([padded[shift:shift + bins] for shift in range(7)])
    candidates = np.stack([widened[offset:offset + count] for offset in offsets])
    floor = max(0.0001, float(np.median(peak)) * 5, float(np.median(np.abs(peak - np.median(peak)))) * 12)
    hits = np.count_nonzero(candidates > floor, axis=0)
    score = np.where(hits >= 6, np.median(candidates, axis=0), 0)
    start = int(np.argmax(score))
    best = score[start]
    if best <= floor:
        raise ValueError("Sync click train not found in the behavior microphone audio")
    nearby = round(0.030 * rate / bin_size)
    score[max(0, start - nearby):start + nearby + 1] = 0
    if score.max() >= 0.85 * best:
        raise ValueError("Ambiguous sync click train in the behavior microphone audio")

    # The first candidate maximum may be the edge of the widened window.
    measured = []
    for offset, expected_s in zip(offsets, pulse_offsets, strict=True):
        expected = start + offset
        left = max(0, expected - 4)
        window = peak[left:expected + 5]
        strongest = int(np.argmax(window))
        if window[strongest] > floor:
            measured.append((left + strongest) * bin_size / rate - expected_s)
    return audio_pts + float(np.median(measured))


def flash_sequences(times: np.ndarray, luminance: np.ndarray) -> list[np.ndarray]:
    if len(times) != len(luminance) or len(times) < 6:
        raise ValueError("Too few valid video frames to locate light flashes")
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


def load_frame_times(path: Path, frame_count: int) -> np.ndarray:
    times = np.full(frame_count, np.nan)
    previous_frame = -1
    previous_time = -math.inf
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        if "frame_number" not in fields or "timestamp_s" not in fields:
            raise ValueError(f"{path.name}: expected frame_number and timestamp_s")
        for row in reader:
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


def capture_luminance(root: Path, video: Path) -> tuple[np.ndarray, np.ndarray]:
    result = media.run([
        media.tool(root, "ffmpeg"), "-hide_banner", "-nostats", "-copyts", "-i", str(video),
        "-map", "0:v:0", "-an", "-vf", "scale=32:32:flags=area,format=gray,showinfo",
        "-frames:v", "7200", "-t", str(SEARCH_SECONDS), "-fps_mode", "passthrough", "-f", "null", "-",
    ])
    records = re.findall(
        r"\bn:\s*(\d+)\s+pts:.*?pts_time:\s*([-\d.eE+]+).*?mean:\[(\d+)\]",
        result.stderr.decode("utf-8", errors="replace"),
    )
    if not records:
        raise ValueError(f"Could not decode video timestamps and luminance from {video.name}")
    indices = [int(frame) for frame, _, _ in records]
    if indices != list(range(len(indices))):
        raise ValueError(f"{video.name}: discontinuous sync-frame indices")
    return np.array([float(pts) for _, pts, _ in records]), np.array([float(light) for _, _, light in records])


def behavior_audio_offset(root: Path, video: Path, clock_rate: float) -> float:
    streams = media.probe(root, video, "-select_streams", "a:0", "-show_entries", "stream=start_time")["streams"]
    if len(streams) != 1 or "start_time" not in streams[0]:
        raise ValueError("Behavior video does not contain a timestamped microphone stream")
    rate = 48000
    result = media.run([
        media.tool(root, "ffmpeg"), "-v", "error", "-i", str(video), "-map", "0:a:0", "-vn",
        "-t", str(SEARCH_SECONDS), "-ar", str(rate), "-ac", "1", "-f", "f32le", "-",
    ])
    offsets = [round(seconds * protocol.RATE) / clock_rate for seconds in protocol.SYNC_OFFSETS]
    return audio_offset(np.frombuffer(result.stdout, dtype="<f4"), rate, float(streams[0]["start_time"]), offsets)


def write_target_samples(
    output: Path, diameter: Path, pupil_times: np.ndarray, daq_at_pupil_zero: float, targets: list[dict],
    clock_rate: float = protocol.RATE,
) -> int:
    measurements = {}
    with diameter.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = {"source_frame", "pupil_diameter", "pupil_diameter_valid"}
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError(f"{diameter.name}: requires {', '.join(sorted(fields))}")
        for row in reader:
            frame = int(row["source_frame"])
            if not 0 <= frame < len(pupil_times) or frame in measurements:
                raise ValueError(f"{diameter.name}: unexpected or duplicate source_frame {frame}")
            value = row["pupil_diameter"].strip()
            valid = row["pupil_diameter_valid"].strip().lower() in {"true", "1"}
            measurements[frame] = value if valid and value and math.isfinite(float(value)) else ""

    timed_frames = np.flatnonzero(np.isfinite(pupil_times))
    daq_times = pupil_times[timed_frames] + daq_at_pupil_zero
    columns = [
        "trial", "trial_status", "meter", "accent", "congruent", "source_frame", "pupil_time_s",
        "time_from_target_s", "pupil_diameter", "pupil_diameter_valid",
    ]
    mapped = 0
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for target in targets:
            target_time = int(target["sample"]) / clock_rate
            target_offset = (19.5 if target["accent"] == "beat4" else 20.0) * protocol.RATE / clock_rate
            start = target_time - target_offset
            left = int(np.searchsorted(daq_times, start))
            stop = int(np.searchsorted(daq_times, int(target["stop_sample"]) / clock_rate))
            for index in range(left, stop):
                frame = timed_frames[index]
                value = measurements.get(frame, "")
                writer.writerow({
                    **{field: target[field] for field in ("trial", "trial_status", "meter", "accent", "congruent")},
                    "source_frame": frame, "pupil_time_s": pupil_times[frame],
                    "time_from_target_s": daq_times[index] - target_time,
                    "pupil_diameter": value, "pupil_diameter_valid": bool(value),
                })
                mapped += 1
    if not mapped:
        temporary.unlink()
        raise ValueError("The pupil recording does not overlap any confirmed target trial")
    temporary.replace(output)
    return mapped


def align_session(root: Path, directory: Path, diameter: Path | None = None) -> None:
    metadata = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    video = directory / "behavior.mkv"
    pupil_dir = directory / "pupil"
    pupil_video = pupil_dir / "pupil.avi"
    with (directory / "events.csv").open(newline="", encoding="utf-8") as file:
        events = list(csv.DictReader(file))
    if metadata["status"] == "running" or not any(row["event"] == "sync_end" for row in events):
        raise ValueError("Session must be finalized and have a confirmed DAQ sync train")
    clock_rate = float(metadata["actual_sample_rate"])
    if not math.isfinite(clock_rate) or clock_rate <= 0:
        raise ValueError("Session does not contain a valid DAQ clock rate")
    frames = media.probe(
        root, pupil_video, "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
    )["streams"]
    if len(frames) != 1 or not frames[0].get("nb_read_frames", "").isdigit():
        raise ValueError("Pupil video does not contain a readable video stream")
    pupil_times = load_frame_times(pupil_dir / "frame_times.csv", int(frames[0]["nb_read_frames"]))
    behavior_times, behavior_light = capture_luminance(root, video)
    _, pupil_light = capture_luminance(root, pupil_video)
    if len(pupil_light) > len(pupil_times):
        raise ValueError("Decoded sync frames outnumber pupil timestamps")
    behavior_zero = behavior_audio_offset(root, video, clock_rate)
    sync_times = pupil_times[:len(pupil_light)]
    timed_sync = np.isfinite(sync_times)
    pupil_to_behavior = flash_offset(behavior_times, behavior_light, sync_times[timed_sync], pupil_light[timed_sync])
    daq_at_pupil_zero = pupil_to_behavior - behavior_zero
    completed = {event["trial"]: int(event["sample"]) for event in events if event["event"] == "trial_end"}
    targets = [
        event | {
            "stop_sample": completed.get(event["trial"], metadata["output_samples_confirmed"]),
            "trial_status": "completed" if event["trial"] in completed else "incomplete",
        }
        for event in events if event["beat_type"] == "test_target_accent"
    ]
    if diameter is None and (pupil_dir / "pupil_diameter.csv").is_file():
        diameter = pupil_dir / "pupil_diameter.csv"
    result = {
        "session_id": metadata["session_id"], "actual_sample_rate": clock_rate,
        "daq_zero_on_behavior_s": behavior_zero, "pupil_to_behavior_offset_s": pupil_to_behavior,
        "daq_s_at_pupil_time_zero": daq_at_pupil_zero, "pupil_frame_count": len(pupil_times),
        "pupil_missing_frame_times": int(np.count_nonzero(~np.isfinite(pupil_times))),
        "confirmed_target_count": len(targets),
    }
    if diameter is not None:
        result["target_sample_rows"] = write_target_samples(
            directory / "target_samples.csv", diameter, pupil_times, daq_at_pupil_zero, targets, clock_rate,
        )
    save_json(directory / "alignment.json", result)
    print(f"Alignment: {directory / 'alignment.json'}")
