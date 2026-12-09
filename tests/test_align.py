import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kobayashi import align, media

ROOT = Path(__file__).resolve().parents[1]
EPOCH_NS = 1_796_000_000_000_000_000


def build_flash_values(times, flashes):
    values = np.full(len(times), 20)
    for start, stop in flashes:
        values[(times >= start) & (times < stop)] = 130
    return values


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class LightAlignmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.pupil = self.directory / "pupil"
        self.pupil.mkdir()
        self.behavior = self.directory / "behavior.mkv"
        self.pupil_video = self.pupil / "pupil.avi"
        self.metadata = {
            "session_id": "optical-test",
            "behavior_video": "behavior.mkv",
            "behavior_video_epoch_ns": EPOCH_NS,
            "habituation_start_unix_ns": EPOCH_NS + 135_000_000_000,
            "settings": {"habituation_s": 16, "light_sync_window_s": 8},
            "status": "completed",
        }
        (self.directory / "session.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        (self.directory / "schedule.csv").write_text(
            "trial,set,meter,accent_loop,accent_beat,filename,accent_time_s,duration_s,iti_s\n"
            "1,1,duple,2,4,duple.wav,16.5,24,0\n", encoding="utf-8",
        )
        self.rate = 190_000.0
        self.record_status("completed", 24 * 192_000)
        self.target_s = 151 + 16.5 * 192_000 / self.rate

    def record_status(self, status, samples, start_ns=EPOCH_NS + 151_000_000_000):
        (self.directory / "events.csv").write_text(
            "trial,status,samples_generated,actual_sample_rate,host_start_unix_ns\n"
            f"1,{status},{samples},{self.rate},{start_ns}\n", encoding="utf-8",
        )

    def pupil_times(self, timestamps, skip=()):
        (self.pupil / "frame_times.csv").write_text(
            "frame_number,timestamp_s\n" + "".join(
                f"{frame},{stamp:.9f}\n" for frame, stamp in enumerate(timestamps) if frame not in skip
            ),
            encoding="utf-8",
        )

    def test_requires_three_matching_light_flashes(self):
        times = np.arange(0, 12, 0.05)
        flashes = [(1, 1.5), (3, 3.4), (5.5, 6.2)]
        with self.assertRaisesRegex(ValueError, "matching.*light flashes"):
            align.flash_offset(
                times, build_flash_values(times, flashes),
                times + 10, build_flash_values(times, flashes[:2]),
            )

    def test_ambiguous_light_matches_fail(self):
        times = np.arange(0, 18, 0.05)
        flashes = [(1, 1.5), (3, 3.4), (5.5, 6.2)]
        later = [(start + 10, stop + 10) for start, stop in flashes]
        with self.assertRaisesRegex(ValueError, "Ambiguous light"):
            align.flash_offset(
                times, build_flash_values(times, flashes + later),
                times, build_flash_values(times, flashes),
            )

    def test_missing_camera_light_cannot_use_host_events_as_fallback(self):
        times = np.arange(0, 9, 0.1)
        flashes = [(1, 1.5), (3, 3.4), (5.5, 6.2)]
        self.pupil_times(100 + times)
        with (
            patch("kobayashi.align.media.probe", return_value={"streams": [{"nb_read_frames": str(len(times))}]}),
            patch("kobayashi.align.capture_luminance", side_effect=[
                (135 + times, np.full(len(times), 20)),
                (times, build_flash_values(times, flashes)),
            ]),
        ):
            with self.assertRaisesRegex(ValueError, "matching.*light flashes"):
                align.align_session(self.directory, self.directory)
        self.assertFalse((self.directory / "alignment.json").exists())

    def test_interrupted_trial_clips_at_actual_sample_count(self):
        self.record_status("error", int(16.6 * 192_000))
        flash_times = np.arange(0, 8, 0.1)
        flashes = [(1, 1.5), (3, 3.4), (5.5, 6.2)]
        flash_values = build_flash_values(flash_times, flashes)
        target_pupil_s = self.target_s - 35
        pupil_times = np.r_[100 + flash_times, target_pupil_s, target_pupil_s + 0.05, target_pupil_s + 0.2]
        self.pupil_times(pupil_times)
        with (
            patch("kobayashi.align.media.probe", return_value={"streams": [{"nb_read_frames": str(len(pupil_times))}]}),
            patch("kobayashi.align.capture_luminance", side_effect=[
                (135 + flash_times, flash_values), (flash_times, flash_values),
            ]),
            redirect_stdout(io.StringIO()),
        ):
            align.align_session(self.directory, self.directory)
        rows = read_csv(self.directory / "target_samples.csv")
        self.assertEqual([int(row["source_frame"]) for row in rows], [80, 81])
        self.assertEqual({row["trial_status"] for row in rows}, {"incomplete"})
        self.assertAlmostEqual(float(rows[0]["time_from_target_s"]), 0, places=6)

    def test_short_habituation_allows_a_longer_pupil_recording_lead(self):
        self.metadata["settings"].update(habituation_s=5, light_sync_window_s=120)
        (self.directory / "session.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        behavior_seconds = np.arange(0, 5, 0.1)
        pupil_seconds = np.arange(0, 52, 0.1)
        behavior_flashes = [(0.5, 0.9), (1.7, 2.1), (3.1, 3.6)]
        pupil_flashes = [(start + 11, stop + 11) for start, stop in behavior_flashes]
        self.pupil_times(100 + pupil_seconds)
        with (
            patch("kobayashi.align.media.probe", return_value={"streams": [{"nb_read_frames": str(len(pupil_seconds))}]}),
            patch("kobayashi.align.capture_luminance", side_effect=[
                (135 + behavior_seconds, build_flash_values(behavior_seconds, behavior_flashes)),
                (pupil_seconds, build_flash_values(pupil_seconds, pupil_flashes)),
            ]) as capture,
            redirect_stdout(io.StringIO()),
        ):
            align.align_session(self.directory, self.directory)
        self.assertEqual(capture.call_args_list[0].kwargs["window"], (135, 140))
        self.assertEqual(capture.call_args_list[1].kwargs["frame_limit"], len(pupil_seconds))
        result = json.loads((self.directory / "alignment.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(result["pupil_to_behavior_offset_s"], 24)

    def test_cancelled_before_habituation_reports_missing_clock(self):
        self.metadata.update(status="stopped", habituation_start_unix_ns=None)
        (self.directory / "session.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no recorded habituation start"):
            align.align_session(self.directory, self.directory)

    def test_sparse_frame_times_keep_the_original_index(self):
        times = np.array([101.2, 101.3, 101.4, 101.5])
        self.pupil_times(times, skip=(0, 1))
        np.testing.assert_array_equal(
            align.load_frame_times(self.pupil / "frame_times.csv", 4),
            [np.nan, np.nan, 101.4, 101.5],
        )

    @unittest.skipUnless(
        (ROOT / "tools" / "ffmpeg" / "ffmpeg.exe").exists()
        and (ROOT / "tools" / "ffmpeg" / "ffprobe.exe").exists(),
        "requires local FFmpeg tools",
    )
    def test_ffmpeg_late_habituation_flashes_preserve_nonzero_video_pts(self):
        flash_times = [(1, 1.4), (2.5, 3.1), (5, 5.4)]
        planned_flashes = [(start + 125, stop + 125) for start, stop in flash_times]

        def make_recording(path, flashes, duration, pts_offset=0):
            enable = "+".join(f"between(t,{a},{b})" for a, b in flashes)
            media.run([
                media.tool(ROOT, "ffmpeg"), "-v", "error",
                "-f", "lavfi", "-i", f"color=black:s=32x32:r=10:d={duration}",
                "-vf", f"drawbox=t=fill:c=white:enable='{enable}'", "-c:v", "ffv1",
                "-output_ts_offset", str(pts_offset), str(path),
            ])

        make_recording(self.behavior, flash_times + planned_flashes, 166, 10)
        make_recording(self.pupil_video, flash_times, 45)
        self.pupil_times(100 + np.arange(450) / 10, skip=(0, 1))
        (self.pupil / "pupil_diameter.csv").write_text(
            "source_frame,pupil_diameter,pupil_diameter_valid\n327,0.8,true\n328,0.9,false\n",
            encoding="utf-8",
        )

        with redirect_stdout(io.StringIO()):
            align.align_session(ROOT, self.directory)

        result = json.loads((self.directory / "alignment.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(result["pupil_to_behavior_offset_s"], 35, places=5)
        self.assertEqual(result["pupil_missing_frame_times"], 2)
        rows = {int(row["source_frame"]): row for row in read_csv(self.directory / "target_samples.csv")}
        self.assertEqual(rows[327]["pupil_diameter"], "0.8")
        self.assertEqual(rows[328]["pupil_diameter"], "")
        self.assertAlmostEqual(float(rows[327]["time_from_target_s"]), 167.7 - self.target_s, places=7)


if __name__ == "__main__":
    unittest.main()
