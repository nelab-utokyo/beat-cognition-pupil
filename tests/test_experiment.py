import csv
import io
import json
import shutil
import tempfile
import unittest
import wave
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kobayashi import media, protocol
from kobayashi.acquire import EventLog, Settings, run_acquisition, stream_output
from kobayashi.align import align_session, audio_offset, flash_offset, load_frame_times, write_target_samples

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    def test_full_schedule_and_markers(self):
        trials = protocol.schedule("duple-first", 20261202)
        self.assertEqual(trials, protocol.schedule("duple-first", 20261202))
        self.assertNotEqual(trials, protocol.schedule("duple-first", 20261203))
        self.assertEqual(Counter((t.meter, t.accent) for t in trials), {
            ("duple", "beat4"): 6, ("duple", "beat5"): 6,
            ("triple", "beat4"): 6, ("triple", "beat5"): 6,
        })
        self.assertEqual([t.meter for t in trials], ["duple"] * 12 + ["triple"] * 12)
        self.assertEqual(protocol.schedule("triple-first", 20261202)[0].meter, "triple")
        for index, trial in enumerate(trials[:-1]):
            if index == 11:
                self.assertEqual(trial.wait_samples, 420 * protocol.RATE)
            else:
                self.assertNotEqual(trial.accent, trials[index + 1].accent)
                self.assertLessEqual(15 * protocol.RATE, trial.wait_samples)
                self.assertLessEqual(trial.wait_samples, 25 * protocol.RATE)
        self.assertEqual(trials[-1].wait_samples, 0)
        self.assertEqual(sum(t.congruent for t in trials), 12)
        experiment_seconds = protocol.end_sample(trials) / protocol.RATE - protocol.SYNC_SECONDS
        self.assertTrue(1626 <= experiment_seconds <= 1846)
        events = protocol.timeline(trials)
        beats = [event for event in events if event.event == "beat"]
        targets = [event for event in beats if event.beat_type == "test_target_accent"]
        self.assertEqual(len(beats), 1152)
        self.assertEqual(len(targets), 24)
        for trial, target in zip(trials, targets, strict=True):
            self.assertEqual(target.sample - trial.start_sample, trial.target_offset_samples)
            self.assertEqual(target.beat, 40 if trial.accent == "beat4" else 41)

    def test_attached_audio_and_invalid_wav(self):
        sounds = protocol.load_sounds(ROOT / "audio")
        self.assertEqual(len(sounds), 4)
        for waveform in sounds.values():
            self.assertEqual(waveform.shape, (12 * protocol.RATE,))
            self.assertEqual(waveform[0], 0)
            self.assertEqual(waveform[protocol.BURST_SAMPLES - 1], 0)
            self.assertAlmostEqual(np.max(np.abs(waveform)) * 0.5, 0.4, places=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                wav.writeframes(b"\x00\x00")
            with self.assertRaisesRegex(ValueError, "192000 Hz"):
                protocol.load_wave(path)

    def test_clocked_stream_contains_expected_audio_and_sample_count(self):
        trials = protocol.schedule("duple-first", 20261202)
        sounds = protocol.load_sounds(ROOT / "audio")
        chunk_size = 96_000
        targets = {trial.start_sample for trial in trials}
        sample = 0
        seen = 0
        for chunk in protocol.chunks(trials, sounds, 4.0, chunk_size):
            if sample in targets:
                trial = trials[seen]
                np.testing.assert_array_equal(chunk, sounds[trial.meter][:chunk_size])
                seen += 1
            sample += len(chunk)
        self.assertEqual(seen, 24)
        self.assertEqual(sample, protocol.end_sample(trials))


class AcquisitionTests(unittest.TestCase):
    def test_unplayed_events_arent_logged_on_interruption(self):
        trials = protocol.schedule("duple-first", 20261202)
        first = trials[0]
        target = first.start_sample + first.target_offset_samples
        buffer = io.StringIO()
        log = EventLog(buffer, protocol.timeline(trials))
        log.rate = 191938.58
        with redirect_stdout(io.StringIO()):
            log.publish(target, 200)
            log.publish(target, 200)
        events = list(csv.DictReader(io.StringIO(buffer.getvalue())))
        self.assertEqual(len([e for e in events if e["event"] == "trial_start"]), 1)
        self.assertFalse(any(e["beat_type"] == "test_target_accent" for e in events))
        self.assertFalse(any(e["event"] == "trial_end" for e in events))
        log.publish(target + 1, 200)
        target_row = list(csv.DictReader(io.StringIO(buffer.getvalue())))[-1]
        self.assertEqual(target_row["beat_type"], "test_target_accent")
        self.assertAlmostEqual(float(target_row["time_s"]), target / log.rate)

    def test_finite_stream_starts_after_prefill_and_reports_end(self):
        generated = 0
        written = 0
        started = False
        progress = []

        def write(chunk):
            nonlocal written, generated
            written += len(chunk)
            if started:
                generated = written
            return len(chunk)

        def start():
            nonlocal started, generated
            self.assertEqual(written, 4)
            started = True
            generated = written

        stream_output(
            [np.zeros(2)] * 3, total=6, buffer_size=4, write=write, start=start,
            generated=lambda: generated, done=lambda: generated == 6,
            check_camera=lambda: None, on_progress=lambda n, anchor: progress.append(n),
        )
        self.assertEqual(written, 6)
        self.assertEqual(progress[-1], 6)

    def test_cancel_closes_camera_and_finalizes_session_with_confirmed_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "audio", root / "audio")
            settings = Settings("test camera", "test mic", "Dev1/ao0", 0.5, 4.0)

            def interrupted_play(settings, trials, sounds, camera, log):
                log.publish(trials[0].start_sample + 1, 200)
                raise KeyboardInterrupt

            with (
                patch("kobayashi.acquire.media.tool"),
                patch("kobayashi.acquire.media.Camera") as camera_factory,
                patch("kobayashi.acquire.play", side_effect=interrupted_play),
                patch("builtins.input", return_value=""),
                redirect_stdout(io.StringIO()),
            ):
                camera_factory.return_value.command = ["ffmpeg-test"]
                code = run_acquisition(root, settings, "RAT001", "duple-first", 20261202)
            camera_factory.return_value.close.assert_called_once_with()
            self.assertEqual(code, 130)
            session, = (root / "output").iterdir()
            metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "stopped")
            self.assertEqual(metadata["output_samples_confirmed"], protocol.schedule("duple-first", 20261202)[0].start_sample + 1)
            with (session / "events.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[-1]["event"], "recording_stopped")
            self.assertFalse(any(row["event"] == "trial_end" for row in rows))


class AlignmentTests(unittest.TestCase):
    def test_picks_audio_pulse_train_and_preserves_audio_pts(self):
        rate = 48000
        waveform = np.zeros(rate * 5)
        start = 2.0
        for offset in protocol.SYNC_OFFSETS:
            i = round((start + offset) * rate)
            waveform[i : i + 96] = 0.8
        waveform[9000:9096] = 1
        self.assertAlmostEqual(audio_offset(waveform, rate, 0.125), 2.125, delta=0.004)
        with self.assertRaisesRegex(ValueError, "click"):
            audio_offset(np.zeros(rate), rate, 0.0)

    def test_light_sync_rejects_correspondence_with_missing_flashes(self):
        times = np.arange(0, 14, 0.02)
        light = np.zeros_like(times) + 16
        for on, off in [(2.0, 2.3), (3.0, 3.45), (4.6, 5.1)]:
            light[(times >= on) & (times < off)] = 130
        self.assertAlmostEqual(flash_offset(times, light, times - 0.32, light), 0.32)
        with self.assertRaisesRegex(ValueError, "flash"):
            flash_offset(times, light, times, light * 0)

    def test_frame_times_retain_original_indices_with_missing_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame_times.csv"
            path.write_text("frame_number,timestamp_s\n0,10.0\n2,10.1\n", encoding="utf-8")
            np.testing.assert_array_equal(load_frame_times(path, 3), [10.0, np.nan, 10.1])
            with self.assertRaisesRegex(ValueError, "frame"):
                load_frame_times(path, 2)
            path.write_text("frame_number,timestamp_s\n2,10.0\n3,10.1\n", encoding="utf-8")
            np.testing.assert_array_equal(load_frame_times(path, 4), [np.nan, np.nan, 10.0, 10.1])

    def test_pupil_values_are_joined_by_original_frame_and_invalid_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pupil_diameter.csv"
            path.write_text(
                "source_frame,pupil_diameter,pupil_diameter_valid\n"
                "1,0.8,true\n2,0.9,false\n", encoding="utf-8",
            )
            out = Path(directory) / "target_samples.csv"
            write_target_samples(
                out, path, np.array([320.9, 321.0, 321.1]), 0.0,
                [{"trial": "1", "meter": "triple", "accent": "beat4",
                  "congruent": "True", "sample": str(321 * protocol.RATE),
                  "stop_sample": round(321.25 * protocol.RATE), "trial_status": "incomplete"}],
            )
            with out.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[1]["pupil_diameter"], "0.8")
            self.assertAlmostEqual(float(rows[1]["time_from_target_s"]), 0)
            self.assertEqual(rows[2]["pupil_diameter"], "")

    def test_interrupted_trial_exports_only_frames_during_confirmed_daq_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pupil_diameter.csv"
            path.write_text("source_frame,pupil_diameter,pupil_diameter_valid\n0,0.8,true\n", encoding="utf-8")
            out = Path(directory) / "target_samples.csv"
            write_target_samples(
                out, path, np.array([321.0, 321.1, 321.2]), 0.0,
                [{"trial": "1", "meter": "triple", "accent": "beat4",
                  "congruent": "True", "sample": str(321 * protocol.RATE),
                  "stop_sample": round(321.15 * protocol.RATE), "trial_status": "incomplete"}],
            )
            with out.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["source_frame"] for row in rows], ["0", "1"])
            self.assertEqual([row["trial_status"] for row in rows], ["incomplete", "incomplete"])

    @unittest.skipUnless((ROOT / "tools/ffmpeg/ffmpeg.exe").exists(), "Local FFmpeg tools are not installed")
    def test_saved_videos_align_using_audio_pts_and_pupil_frame_times(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            pupil = directory / "pupil"
            pupil.mkdir()
            samples = np.zeros(48000 * 11, dtype="<i2")
            for offset in protocol.SYNC_OFFSETS:
                start = round((5 + offset) * 48000)
                samples[start:start + 48] = 16000
                samples[start + 48:start + 96] = -16000
            audio = directory / "sync.wav"
            with wave.open(str(audio), "wb") as file:
                file.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
                file.writeframes(samples.tobytes())

            def video(output, shift, with_audio=False):
                flashes = "+".join(
                    f"between(t,{start + shift},{stop + shift})"
                    for start, stop in [(2.0, 2.3), (3.0, 3.43), (4.4, 4.87)]
                )
                inputs = ["-itsoffset", "0.125", "-i", str(audio), "-c:a", "aac"] if with_audio else []
                media.run([
                    media.tool(ROOT, "ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=96x64:r=30:d=11", *inputs,
                    "-vf", f"drawbox=c=white:t=fill:enable='{flashes}'", "-c:v", "mjpeg", str(output),
                ])

            video(directory / "behavior.mkv", 0, True)
            video(pupil / "pupil.avi", -0.5)
            (pupil / "frame_times.csv").write_text(
                "frame_number,timestamp_s\n" + "".join(f"{i},{100 + i / 30:.9f}\n" for i in range(2, 330)),
                encoding="utf-8",
            )
            (pupil / "pupil_diameter.csv").write_text(
                "source_frame,pupil_diameter,pupil_diameter_valid\n229,0.8,true\n", encoding="utf-8",
            )
            (directory / "session.json").write_text(json.dumps({
                "session_id": "test", "status": "completed", "actual_sample_rate": protocol.RATE,
                "output_samples_confirmed": 7 * protocol.RATE,
            }), encoding="utf-8")
            (directory / "events.csv").write_text(
                "event,sample,trial,meter,accent,congruent,beat_type\n"
                "sync_end,288000,,,,,\nbeat,576000,1,triple,beat4,True,test_target_accent\n"
                "trial_end,1344000,1,triple,beat4,True,\n",
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                align_session(ROOT, directory)
            alignment = json.loads((directory / "alignment.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(alignment["daq_zero_on_behavior_s"], 5.125, delta=0.015)
            self.assertAlmostEqual(alignment["pupil_to_behavior_offset_s"], -99.5, delta=0.035)
            self.assertEqual(alignment["pupil_missing_frame_times"], 2)
            with (directory / "target_samples.csv").open(newline="", encoding="utf-8") as file:
                measured = next(row for row in csv.DictReader(file) if row["pupil_diameter"])
            self.assertAlmostEqual(float(measured["time_from_target_s"]), 0, delta=0.04)


if __name__ == "__main__":
    unittest.main()
