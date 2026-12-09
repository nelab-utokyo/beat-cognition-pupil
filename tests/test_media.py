import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from kobayashi import media


class PreviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.video = self.root / "behavior.mkv"
        self.video.write_bytes(b"test video")
        self.recorder = Mock()
        self.recorder.poll.return_value = None
        self.recorder.wait.return_value = 0
        self.viewer = Mock()
        self.viewer.poll.return_value = None

    def start(self, processes, *, enabled=True):
        with (
            patch.object(media, "tool", side_effect=lambda root, name: f"{name}.exe"),
            patch("socket.socket") as socket_factory,
            patch.object(media.subprocess, "Popen", side_effect=processes) as popen,
            patch.object(media.time, "monotonic", side_effect=[0, 0, 5]),
        ):
            socket_factory.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 43210)
            camera = media.Camera(self.root, self.video, "Camera", "Mic", monitor_enabled=enabled)
            camera.start()
        return camera, [call.args[0] for call in popen.call_args_list]

    def test_preview_and_recording_share_one_capture_process(self):
        camera, commands = self.start([self.viewer, self.recorder])
        viewer, recorder = commands
        self.assertEqual(viewer[0], "ffplay.exe")
        self.assertIn("Behavior Monitor", viewer)
        self.assertIn("-an", viewer)
        self.assertIn("udp://127.0.0.1:43210", viewer[-1])
        self.assertEqual(recorder.count("-i"), 1)
        self.assertIn(str(self.video), recorder)
        self.assertIn("udp://127.0.0.1:43210", recorder[-1])
        self.assertIn("-copyts", recorder)
        self.assertEqual(recorder[recorder.index("-use_wallclock_as_timestamps") + 1], "1")
        offset = int(recorder[recorder.index("-output_ts_offset") + 1])
        self.assertEqual(-offset * 1_000_000_000, camera.video_epoch_ns)
        camera.close()
        self.recorder.stdin.write.assert_called_once_with(b"q\n")
        self.viewer.terminate.assert_called_once()

    def test_closing_the_viewer_leaves_the_recorder_running(self):
        camera, _ = self.start([self.viewer, self.recorder])
        self.viewer.poll.return_value = 0
        camera.check()
        self.recorder.stdin.write.assert_not_called()
        camera.close()
        self.viewer.terminate.assert_not_called()

    def test_preview_launch_failure_still_starts_recording(self):
        with redirect_stderr(io.StringIO()) as stderr:
            camera, commands = self.start([OSError("viewer unavailable"), self.recorder])
        self.assertIn("viewer unavailable", stderr.getvalue())
        self.assertEqual(commands[-1][-1], str(self.video))
        camera.close()

    def test_disabled_preview_never_launches_a_viewer(self):
        camera, commands = self.start([self.recorder], enabled=False)
        self.assertEqual(commands, [camera.command])
        camera.close()


if __name__ == "__main__":
    unittest.main()
