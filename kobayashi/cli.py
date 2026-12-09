import argparse
from pathlib import Path
import subprocess
import sys

from . import media, protocol
from .acquire import Settings, run_acquisition
from .align import align_session

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(prog="kobayashi")
    commands = parser.add_subparsers(dest="command", required=True)

    acquire = commands.add_parser("acquire", help="Preview the schedule or acquire an experiment")
    acquire.add_argument("--rat-id", required=True)
    acquire.add_argument("--order", choices=protocol.ORDERS, required=True)
    acquire.add_argument("--seed", type=int, default=protocol.DEFAULT_SEED)
    acquire.add_argument("--run", action="store_true", help="Enable real video recording and DAQ output")

    commands.add_parser("devices", help="List DirectShow video and microphone names")

    align = commands.add_parser("align", help="Align an acquired session and its pupil video")
    align.add_argument("--session", required=True, help="Session ID under output/")
    align.add_argument("--pupil-diameter", type=Path, help="Pupil diameter CSV calculated offline")

    args = parser.parse_args()
    try:
        if args.command == "devices":
            print(media.devices(ROOT))
            return 0
        if args.command == "align":
            root = (ROOT / "output").resolve()
            directory = (root / args.session).resolve()
            if directory.parent != root or directory.name != args.session:
                parser.error("--session must be a single session ID under output/")
            align_session(ROOT, directory, args.pupil_diameter)
            return 0
        rat_id = args.rat_id.strip()
        if not rat_id:
            parser.error("--rat-id cannot be blank")
        if args.run:
            settings = Settings.load(ROOT / "config.toml")
            return run_acquisition(ROOT, settings, rat_id, args.order, args.seed)
        preview(rat_id, args.order, args.seed)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def preview(rat_id: str, order: str, seed: int) -> None:
    protocol.load_sounds(ROOT / "audio")
    trials = protocol.schedule(order, seed)
    print(f"Rat: {rat_id} | Order: {order} | Seed: {seed}")
    print("Trial  Block  Meter   Accent  Congruent  Start (s)*  Target (s)*  Rest after (s)")
    for trial in trials:
        start = (trial.start_sample - protocol.SYNC_SAMPLES) / protocol.RATE
        target = start + trial.target_offset_samples / protocol.RATE
        print(
            f"{trial.trial:5}  {trial.block:5}  {trial.meter:6}  {trial.accent:6}  "
            f"{str(trial.congruent):>9}  {start:10.3f}  {target:11.3f}  "
            f"{trial.wait_samples / protocol.RATE:14.3f}"
        )
    seconds = (protocol.end_sample(trials) - protocol.SYNC_SAMPLES) / protocol.RATE
    print("* Elapsed from the start of habituation. 1152 beat events.")
    print(f"Experiment: {seconds:.3f} s ({int(seconds // 60)} min {seconds % 60:.1f} s)")
    print("Camera startup and the 1.5 s sync signal precede habituation.")
