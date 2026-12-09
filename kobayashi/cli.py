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
    acquire.add_argument("--run", action="store_true", help="Enable real video recording and DAQ output")
    commands.add_parser("devices", help="List DirectShow video and microphone names")

    align = commands.add_parser("align", help="Align pupil frames using light flashes during habituation")
    align.add_argument("--session", required=True, help="Session ID under results/")
    align.add_argument("--pupil-diameter", type=Path, help="Pupil diameter CSV calculated offline")

    args = parser.parse_args()
    try:
        if args.command == "devices":
            print(media.devices(ROOT))
            return 0
        if args.command == "align":
            root = (ROOT / "results").resolve()
            directory = (root / args.session).resolve()
            if directory.parent != root or directory.name != args.session:
                parser.error("--session must be a single session ID under results/")
            align_session(ROOT, directory, args.pupil_diameter)
            return 0
        rat_id = args.rat_id.strip()
        if not rat_id:
            parser.error("--rat-id cannot be blank")
        settings = Settings.load(ROOT / "config.yaml")
        if args.run:
            return run_acquisition(ROOT, settings, rat_id)
        preview(rat_id, settings)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def preview(rat_id: str, settings: Settings) -> None:
    assets = protocol.load_assets(ROOT / "audio")
    maximum_peak = max(protocol.peak_full_scale(audio) for audio in assets.values())
    protocol.validate_gain(settings.gain, maximum_peak)
    trials = settings.schedule(list(assets))
    print(f"Rat: {rat_id} | Seed: {settings.seed} | Gain: {settings.gain:g} V/full-scale")
    print("Trial  Set  Meter   Loop  Beat  Target (s)*  WAV (s)  ITI (s)")
    for trial in trials:
        condition = trial.condition
        print(
            f"{trial.trial:5}  {trial.set_number:3}  {condition.meter:6}  "
            f"{condition.accent_loop:4}  {condition.accent_beat:4}  "
            f"{condition.accent_time_s:11.1f}  {condition.duration_s:7}  {trial.iti_s:7.3f}"
        )
    seconds = settings.habituation_s + sum(trial.condition.duration_s + trial.iti_s for trial in trials)
    print("* Target time is relative to the trial start.")
    print(f"Experiment: {seconds:.3f} s ({int(seconds // 60)} min {seconds % 60:.1f} s)")
    print(f"Habituation before the first trial: {settings.habituation_s:g} s.")
    print("The planned duration includes habituation, WAVs and ITIs.")
