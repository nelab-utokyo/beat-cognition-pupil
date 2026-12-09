from dataclasses import dataclass
from pathlib import Path
from random import Random
import wave

import numpy as np

RATE = 192_000
BEAT_SAMPLES = RATE // 2
BURST_SAMPLES = RATE * 150 // 1000
RAMP_SAMPLES = RATE * 5 // 1000
WAVE_SAMPLES = 12 * RATE
TRIAL_SAMPLES = 2 * WAVE_SAMPLES
SYNC_SECONDS = 1.5
SYNC_SAMPLES = int(SYNC_SECONDS * RATE)
SYNC_OFFSETS = (0.050, 0.187, 0.361, 0.599, 0.887, 1.151, 1.333)
SYNC_PULSE_SAMPLES = RATE * 2 // 1000
HABITUATION_SAMPLES = 300 * RATE
ORDERS = {"duple-first": ("duple", "triple"), "triple-first": ("triple", "duple")}
DEFAULT_SEED = 20261202
FILES = {
    "duple": "priming_duple.wav",
    "triple": "priming_triple.wav",
    "beat4": "test_beat4.wav",
    "beat5": "test_beat5.wav",
}


@dataclass(frozen=True)
class Trial:
    trial: int
    block: int
    meter: str
    accent: str
    start_sample: int
    wait_samples: int

    @property
    def target_offset_samples(self) -> int:
        return WAVE_SAMPLES + (15 if self.accent == "beat4" else 16) * BEAT_SAMPLES

    @property
    def congruent(self) -> bool:
        return (self.meter, self.accent) in {("duple", "beat5"), ("triple", "beat4")}

    @property
    def offset_sample(self) -> int:
        return self.start_sample + TRIAL_SAMPLES


@dataclass(frozen=True)
class Event:
    event: str
    sample: int
    trial: Trial | None = None
    beat: int | None = None
    beat_type: str = ""
    boundary: bool = False

    @property
    def required_samples(self) -> int:
        return self.sample if self.boundary else self.sample + 1


def schedule(order: str, seed: int) -> list[Trial]:
    rng = Random(seed)
    trials = []
    position = SYNC_SAMPLES + HABITUATION_SAMPLES
    for block, meter in enumerate(ORDERS[order], start=1):
        accents = ("beat4", "beat5") if rng.random() < 0.5 else ("beat5", "beat4")
        for index in range(12):
            if index == 11:
                wait = 420 * RATE if block == 1 else 0
            else:
                wait = rng.randint(15 * RATE, 25 * RATE)
            trial = Trial(len(trials) + 1, block, meter, accents[index % 2], position, wait)
            trials.append(trial)
            position = trial.offset_sample + wait
    return trials


def end_sample(trials: list[Trial]) -> int:
    return trials[-1].offset_sample


def timeline(trials: list[Trial]) -> list[Event]:
    events = [
        Event("sync_start", 0),
        Event("sync_end", SYNC_SAMPLES, boundary=True),
        Event("habituation_start", SYNC_SAMPLES),
        Event("habituation_end", trials[0].start_sample, boundary=True),
    ]
    for trial in trials:
        if trial.trial in (1, 13):
            events.append(Event("block_start", trial.start_sample, trial))
        events.append(Event("trial_start", trial.start_sample, trial))
        events.append(Event("test_start", trial.start_sample + WAVE_SAMPLES, trial))
        meter_beats = 2 if trial.meter == "duple" else 3
        for index in range(48):
            offset = index * BEAT_SAMPLES
            if index < 24:
                beat_type = "priming_strong" if index % meter_beats == 0 else "priming_weak"
            elif index == 24:
                beat_type = "test_initial_accent"
            elif offset == trial.target_offset_samples:
                beat_type = "test_target_accent"
            else:
                beat_type = "test_weak"
            events.append(Event("beat", trial.start_sample + offset, trial, index + 1, beat_type))
        events.append(Event("trial_end", trial.offset_sample, trial, boundary=True))
        if trial.trial in (12, 24):
            events.append(Event("block_end", trial.offset_sample, trial, boundary=True))
    events.append(Event("protocol_end", end_sample(trials), boundary=True))
    return sorted(events, key=lambda event: event.required_samples)


def load_wave(path: Path) -> np.ndarray:
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                raise ValueError(f"{path.name}: expected mono 16-bit PCM at 192000 Hz")
            if wav.getnframes() != WAVE_SAMPLES:
                raise ValueError(f"{path.name}: expected exactly 12 seconds")
            raw = wav.readframes(WAVE_SAMPLES)
    except (EOFError, wave.Error) as exc:
        raise ValueError(f"{path.name}: invalid PCM WAV") from exc
    if len(raw) != 2 * WAVE_SAMPLES:
        raise ValueError(f"{path.name}: truncated PCM data")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768
    bursts = audio.reshape(24, BEAT_SAMPLES)
    ramp = np.linspace(0, 1, RAMP_SAMPLES)
    bursts[:, :RAMP_SAMPLES] *= ramp
    bursts[:, BURST_SAMPLES - RAMP_SAMPLES:BURST_SAMPLES] *= ramp[::-1]
    return audio


def load_sounds(directory: Path) -> dict[str, np.ndarray]:
    return {name: load_wave(directory / file) for name, file in FILES.items()}


def sync_wave(peak: float) -> np.ndarray:
    data = np.zeros(SYNC_SAMPLES)
    for offset in SYNC_OFFSETS:
        start = round(offset * RATE)
        midpoint = start + SYNC_PULSE_SAMPLES // 2
        data[start:midpoint] = peak
        data[midpoint:start + SYNC_PULSE_SAMPLES] = -peak
    return data


def chunks(
    trials: list[Trial], sounds: dict[str, np.ndarray], sync_peak: float, chunk_size: int,
):
    silence = np.zeros(chunk_size)
    sync = sync_wave(sync_peak)
    segments = [(sync, len(sync)), (None, HABITUATION_SAMPLES)]
    for trial in trials:
        segments.extend([
            (sounds[trial.meter], WAVE_SAMPLES),
            (sounds[trial.accent], WAVE_SAMPLES),
            (None, trial.wait_samples),
        ])
    for audio, length in segments:
        for start in range(0, length, chunk_size):
            stop = min(start + chunk_size, length)
            yield silence[:stop - start] if audio is None else audio[start:stop]
