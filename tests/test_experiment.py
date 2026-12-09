import csv
import json
import tempfile
import unittest
import wave
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from kobayashi import protocol
from kobayashi.acquire import Settings, run_acquisition, stream_output

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = protocol.load_assets(ROOT / "audio")
        cls.settings = Settings.load(ROOT / "config.yaml")

    def test_schedule_covers_each_condition_and_checks_set_boundaries(self):
        for seed in range(32):
            trials = replace(self.settings, seed=seed).schedule(list(self.assets))
            self.assertEqual(len(trials), 36)
            for i in range(0, 36, 12):
                self.assertEqual(Counter(t.condition for t in trials[i:i + 12]), Counter(self.assets.keys()))
            for group in zip(trials, trials[1:], trials[2:]):
                self.assertGreater(len({t.condition.meter for t in group}), 1)
                self.assertGreater(len({t.condition.accent_loop for t in group}), 1)
            self.assertEqual(trials[-1].iti_s, 0)
            self.assertTrue(all(15 <= t.iti_s <= 20 for t in trials[:-1]))
            self.assertTrue(any(t.iti_s % 1 for t in trials[:-1]))
        trials = self.settings.schedule(list(self.assets))
        self.assertEqual(trials, self.settings.schedule(list(self.assets)))
        self.assertNotEqual(trials, replace(self.settings, seed=20261203).schedule(list(self.assets)))
        self.assertEqual(sum(t.condition.duration_s for t in trials), 972)

    def test_scheduler_reports_exhausted_attempts(self):
        with patch("kobayashi.protocol.Random.shuffle", autospec=True) as shuffle:
            with self.assertRaisesRegex(ValueError, "30000"):
                self.settings.schedule(list(self.assets))
            self.assertEqual(shuffle.call_count, 30_000)

    def test_nondefault_yaml_values_drive_repetitions_and_iti(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.yaml"
            data = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
            data["experiment"].update(repetitions_per_condition=1, iti_min_s=1.25, iti_max_s=1.5)
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            trials = Settings.load(path).schedule(list(self.assets))
        self.assertEqual(len(trials), 12)
        self.assertEqual(trials[-1].iti_s, 0)
        self.assertTrue(all(1.25 <= trial.iti_s <= 1.5 for trial in trials[:-1]))

    def test_attached_audio_and_target_lengths(self):
        self.assertEqual(len(self.assets), 12)
        for condition, audio in self.assets.items():
            self.assertEqual(len(audio), condition.duration_s * protocol.RATE)
            self.assertEqual(audio.dtype, np.dtype("<i2"))
            self.assertFalse(np.any(audio.reshape(-1, protocol.BEAT_SAMPLES)[:, 19200:]))
            self.assertEqual(condition.accent_sample, round(condition.accent_time_s * protocol.RATE))
            self.assertEqual(condition.duration_s - condition.accent_time_s, 7.5 if condition.accent_beat == 4 else 7)

    def test_wrong_wav_format_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                wav.writeframes(bytes(2))
            with self.assertRaisesRegex(ValueError, "192000 Hz"):
                protocol.load_wave(path, 24)

    def test_waveform_preserves_pcm_as_one_ao0_channel(self):
        audio = next(iter(self.assets.values()))
        output = protocol.waveform(audio, 0.5)
        self.assertEqual(output.shape, (len(audio),))
        np.testing.assert_array_equal(output[:1000], audio[:1000] * (0.5 / 32768))
        self.assertAlmostEqual(float(np.max(np.abs(output))), 0.3879241943)
        with self.assertRaisesRegex(ValueError, "8"):
            protocol.waveform(audio, 11.0)


class AcquisitionTests(unittest.TestCase):
    def test_yaml_configuration_drives_schedule(self):
        settings = Settings.load(ROOT / "config.yaml")
        self.assertEqual(settings.gain, 1.0)
        self.assertEqual(settings.seed, 20261202)
        self.assertEqual(settings.repetitions, 3)
        self.assertEqual(settings.light_sync_window_s, 120)
        self.assertEqual((settings.iti_min_s, settings.iti_max_s), (15, 20))

    def test_stream_prefills_and_preserves_one_channel(self):
        waveform = np.arange(6)
        blocks = []
        started = False
        written = generated = 0

        def write(block):
            nonlocal written, generated
            blocks.append(block)
            written += len(block)
            if started:
                generated = written
            return len(block)

        def start():
            nonlocal started, generated
            self.assertEqual(written, 4)
            started = True
            generated = written

        confirmed = []
        stream_output(
            waveform, chunk_size=2, buffer_size=4, write=write, start=start,
            generated=lambda: generated, done=lambda: generated == 6,
            check_camera=lambda: None, on_progress=confirmed.append,
        )
        np.testing.assert_array_equal(np.concatenate(blocks), waveform)
        self.assertEqual(confirmed[-1], 6)

    def test_failed_trial_preserves_configured_gain_and_error_logs(self):
        from scipy.io import loadmat

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = replace(Settings.load(ROOT / "config.yaml"), camera="video", microphone="mic")
            condition = protocol.Condition("duple", 2, 4, "test.wav", 16.5, 24)
            audio = np.ones(24 * protocol.RATE, dtype=np.int16)
            sent = []

            def playback(
                device, data, *, check_camera, before_start, on_start, on_progress,
            ):
                sent.append((data.shape, float(data[0])))
                before_start()
                on_start(150.0, 1_800_000_020_123_456_789)
                on_progress(500, 191938.58)
                raise RuntimeError("test output failure")

            with (
                patch.object(protocol, "load_assets", return_value={condition: audio}),
                patch.object(protocol, "schedule", return_value=[protocol.Trial(1, 1, condition, 0)]),
                patch("kobayashi.acquire.media.Camera") as factory,
                patch("kobayashi.acquire.play", side_effect=playback),
                patch("builtins.input", side_effect=AssertionError("Unexpected terminal input")),
                patch("kobayashi.acquire.wait_with_camera_check"),
                redirect_stdout(StringIO()),
            ):
                factory.return_value.command = ["ffmpeg", "test"]
                factory.return_value.video_epoch_ns = 1_800_000_000_000_000_000
                self.assertEqual(run_acquisition(root, settings, "RAT001"), 1)
                factory.return_value.close.assert_called_once()
            self.assertEqual(sent, [((24 * protocol.RATE,), 1.0 / 32768)])
            session, = (root / "results").iterdir()
            self.assertFalse((session / "marker_schedule.csv").exists())
            with (session / "events.csv").open(newline="", encoding="utf-8") as file:
                row, = csv.DictReader(file)
            self.assertEqual(row["status"], "error")
            self.assertEqual(row["samples_generated"], "500")
            self.assertEqual(row["host_start_unix_ns"], "1800000020123456789")
            self.assertIn("test output failure", row["error"])
            self.assertIn("log", loadmat(session / "events.mat"))
            self.assertIn("error", loadmat(session / "error.mat"))
            self.assertEqual(loadmat(session / "settings_and_schedule.mat", simplify_cells=True)["cfg"]["gainVPerFullScale"], 1.0)

    def test_habituation_precedes_first_trial_and_iti_accounts_for_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
            config["experiment"]["habituation_s"] = 12.5
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            settings = Settings.load(config_path)
            condition = protocol.Condition("duple", 2, 4, "test.wav", 16.5, 24)
            audio = np.ones(24 * protocol.RATE, dtype=np.int16)
            trials = [protocol.Trial(1, 1, condition, 15.25), protocol.Trial(2, 1, condition, 0)]
            clock = [100.0]
            waited = []
            starts = []

            def playback(device, data, *, check_camera, before_start, on_start, on_progress):
                clock[0] += 0.40
                before_start()
                starts.append(clock[0])
                on_start(clock[0], 1_800_000_000_000_000_000 + round(clock[0] * 1e9))
                clock[0] += 24
                on_progress(len(data), protocol.RATE)
                return clock[0]

            def wait(seconds, check_camera):
                waited.append(seconds)
                clock[0] += seconds + 0.02

            with (
                patch.object(protocol, "load_assets", return_value={condition: audio}),
                patch.object(protocol, "schedule", return_value=trials),
                patch("kobayashi.acquire.media.Camera") as factory,
                patch("kobayashi.acquire.media.verify_behavior_video"),
                patch("kobayashi.acquire.play", side_effect=playback),
                patch("kobayashi.acquire.wait_with_camera_check", side_effect=wait),
                patch("kobayashi.acquire.time.monotonic", side_effect=lambda: clock[0]),
                patch("kobayashi.acquire.time.time_ns", return_value=1_800_000_100_000_000_000),
                patch("builtins.input", side_effect=AssertionError("Unexpected terminal input")) as prompts,
                redirect_stdout(StringIO()) as output,
            ):
                factory.return_value.command = ["ffmpeg", "test"]
                factory.return_value.video_epoch_ns = 1_800_000_000_000_000_000
                self.assertEqual(run_acquisition(root, settings, "RAT001"), 0)
            session, = (root / "results").iterdir()
            with (session / "events.csv").open(newline="", encoding="utf-8") as file:
                first, last = csv.DictReader(file)
            self.assertEqual(len(waited), 2)
            self.assertAlmostEqual(waited[0], 12.5)
            self.assertAlmostEqual(starts[0], 112.92)
            self.assertAlmostEqual(waited[1], 14.85)
            self.assertAlmostEqual(float(first["iti_actual_s"]), 15.27)
            self.assertEqual(float(last["iti_actual_s"]), 0)
            metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["settings"]["habituation_s"], 12.5)
            self.assertEqual(metadata["habituation_start_unix_ns"], 1_800_000_100_000_000_000)
            self.assertEqual(metadata["behavior_video_epoch_ns"], 1_800_000_000_000_000_000)
            self.assertIn("Flash", output.getvalue())
            prompts.assert_not_called()


if __name__ == "__main__":
    unittest.main()
