"""Extract once, train on train pairs and render validation. Never evaluates test."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--suite", choices=["pair", "layers", "full"], default="pair")
    parser.add_argument("--record-only", action="store_true")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path)
    src.add_argument("--labels", type=Path)
    src.add_argument("--cache", type=Path)
    src.add_argument("--synthetic", action="store_true")
    parser.add_argument("--tar", type=Path)
    parser.add_argument("--scope", choices=["caller", "dialogue"])
    parser.add_argument("--wav-root", type=Path)
    parser.add_argument("--groups", type=Path)
    a = parser.parse_args()
    root = a.run_dir
    if root.exists():
        parser.error("Choose a new run directory")
    if (a.csv or a.labels) and not a.models:
        parser.error("Provide --models with local text/ and audio/ snapshots")
    if a.csv and not (a.tar and a.scope):
        parser.error("CSV needs --tar and --scope")
    if a.labels and not (a.wav_root and (a.groups or a.record_only)):
        parser.error("Raw labels need --wav-root and --groups or --record-only")

    def run(script, *args):
        subprocess.run([sys.executable, Path(__file__).with_name(script), *args], check=True,
                       env=dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"))

    group = ["--record-only"] if a.record_only else []
    cache = a.cache or root/"features.pt"
    if a.csv or a.labels:
        source = (["--csv", a.csv, "--tar", a.tar, "--scope", a.scope] if a.csv else
                  ["--labels", a.labels, "--wav-root", a.wav_root])
        if a.groups:
            source += ["--groups", a.groups]
        run("extract_layers.py", *source, *group, "--models", a.models,
            "--device", a.device, "--out", cache)
    source = ["--synthetic"] if a.synthetic else ["--data", cache]
    run("experiment.py", *source, *group, "--suite", a.suite,
        "--save-dir", root/"heads", "--out", root/"valid.json")
    run("report_calls.py", root/"valid.json", root/"valid.md")
    print("Validation report", root/"valid.md")


if __name__ == "__main__":
    main()
