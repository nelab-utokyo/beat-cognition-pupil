import csv
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from random import Random

import numpy as np

RATE = 192_000
BEAT_SAMPLES = RATE // 2
MAX_OUTPUT_V = 8.0


@dataclass(frozen=True)
class Condition:
    meter: str
    accent_loop: int
    accent_beat: int
    filename: str
    accent_time_s: float
    duration_s: int

    @property
    def accent_sample(self) -> int:
        return round(self.accent_time_s * RATE)


@dataclass(frozen=True)
class Trial:
    trial: int
    set_number: int
    condition: Condition
    iti_s: float


def load_wave(path: Path, duration_s: int) -> np.ndarray:
    frames = duration_s * RATE
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                raise ValueError(f"{path.name}: expected mono 16-bit PCM at 192000 Hz")
            if wav.getnframes() != frames:
                raise ValueError(f"{path.name}: expected exactly {duration_s} seconds")
            raw = wav.readframes(frames)
    except (EOFError, wave.Error) as exc:
        raise ValueError(f"{path.name}: invalid PCM WAV") from exc
    if len(raw) != frames * 2:
        raise ValueError(f"{path.name}: truncated PCM data")
    return np.frombuffer(raw, dtype="<i2")


def load_assets(directory: Path) -> dict[Condition, np.ndarray]:
    expected = {
        (meter, loop, beat)
        for meter in ("duple", "triple")
        for loop in (2, 3, 4)
        for beat in (4, 5)
    }
    assets = {}
    with (directory / "conditions.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            meter, loop, beat = row["meter"], int(row["accent_loop"]), int(row["accent_beat"])
            key = (meter, loop, beat)
            if key not in expected:
                raise ValueError(f"Unexpected or duplicate condition: {key}")
            name = f"{meter}_loop{loop}_beat{beat}_100ms_120bpm_192k.wav"
            time_s = 12 + ((loop - 1) * 6 + beat - 1) / 2
            length = 12 + (loop + 2) * 3
            if (row["filename"], float(row["accent_time_s"]), int(row["duration_s"])) != (name, time_s, length):
                raise ValueError(f"conditions.csv disagrees with the specified filename or timing for {key}")
            condition = Condition(meter, loop, beat, name, time_s, length)
            assets[condition] = load_wave(directory / name, length)
            expected.remove(key)
    if expected:
        raise ValueError(f"Missing conditions in conditions.csv: {sorted(expected)}")
    return assets


def schedule(
    conditions: list[Condition], seed: int, *, repetitions: int, iti_min_s: float,
    iti_max_s: float, max_attempts: int,
) -> list[Trial]:
    rng = Random(seed)
    chosen = []
    for set_number in range(1, repetitions + 1):
        candidate = list(conditions)
        for _ in range(max_attempts):
            rng.shuffle(candidate)
            span = chosen[-2:] + candidate
            legal = all(
                not (a.meter == b.meter == c.meter or a.accent_loop == b.accent_loop == c.accent_loop)
                for a, b, c in zip(span, span[1:], span[2:])
            )
            if legal:
                chosen.extend(candidate)
                break
        else:
            raise ValueError(f"No valid ordering for set {set_number} after {max_attempts} attempts")
    per_set = len(conditions)
    return [
        Trial(
            index + 1, index // per_set + 1, condition,
            rng.uniform(iti_min_s, iti_max_s) if index + 1 < len(chosen) else 0.0,
        )
        for index, condition in enumerate(chosen)
    ]


def peak_full_scale(audio: np.ndarray) -> float:
    return max(int(audio.max()), -int(audio.min())) / 32768


def validate_gain(gain: float, peak: float) -> None:
    if not math.isfinite(gain) or gain <= 0 or gain * peak > MAX_OUTPUT_V:
        raise ValueError(f"Gain must be positive and keep the AO0 waveform at or below {MAX_OUTPUT_V:g} V")


def waveform(audio: np.ndarray, gain: float) -> np.ndarray:
    validate_gain(gain, peak_full_scale(audio))
    return audio * (gain / 32768)
