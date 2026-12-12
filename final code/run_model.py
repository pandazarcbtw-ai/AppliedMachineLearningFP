"""Score vibration from the NodeMCU serial port or a saved CSV."""

import argparse
from collections import deque
from pathlib import Path
import sys

import numpy as np
import serial
from serial.tools import list_ports

import fanml
from read_serial import BAUD_RATE, parse_reading


class VibrationModel:
    def __init__(self, path):
        if not (path / "config.json").is_file():
            raise ValueError(f"No saved model in {path}. Train one with train.py first.")
        self.model, self.scaler, self.config, _, info = fanml.load_bundle(path)
        self.threshold = float(info["threshold"])
        if not np.isfinite(self.threshold):
            raise ValueError("The saved model threshold must be finite")

    def score(self, features):
        scores = fanml.ae_scores(self.model, self.scaler(features))
        if not np.isfinite(scores).all():
            raise ValueError("The model returned a non-finite score")
        return scores

    def print_result(self, end_sample, score, recent, required):
        high_count = sum(recent)
        if high_count >= required:
            label = "BAD"
        elif high_count:
            label = "PENDING"
        else:
            label = "GOOD"
        print(f"{end_sample / fanml.FS:8.3f} s  {label:4s}  score {score:.6f}", flush=True)
        return label


def score_csv(path, model, required, history_size):
    # The file name's condition label is irrelevant to the prediction.
    status = path.with_name(path.stem.removesuffix("_accel") + "_status.csv")
    run = fanml.load_run(path.stem, path, status if status.is_file() else None)
    cfg = model.config
    features, meta = fanml.featurize(run, cfg)
    if len(features) == 0:
        raise ValueError(f"No usable {cfg.window}-sample windows in {path.name}")
    scores = model.score(features)
    recent = deque(maxlen=history_size)
    bad = pending = 0
    previous_start, previous_seg = -cfg.hop, None
    for start, seg, score in zip(meta["start"], meta["seg"], scores):
        if seg != previous_seg or start - previous_start != cfg.hop:
            recent.clear()
        recent.append(score > model.threshold)
        label = model.print_result(start + cfg.window, score, recent, required)
        bad += label == "BAD"
        pending += label == "PENDING"
        previous_start, previous_seg = start, seg
    print(f"{path.name}: {len(scores) - bad - pending} GOOD, {pending} PENDING, "
          f"{bad} BAD out of {len(scores)} windows.")


def score_live(port, model, required, history_size):
    cfg = model.config
    if cfg.features != "vib":
        raise ValueError("Live serial requires a vibration-only model because firmware sends only X, Y, and Z")

    # Retain the overlap and score only after a full block, then once per hop.
    block = deque(maxlen=cfg.window)
    sample_count = 0
    next_window = cfg.window
    recent = deque(maxlen=history_size)
    with serial.Serial(port, BAUD_RATE, timeout=1) as connection:
        print(f"Listening on {port} at {BAUD_RATE} baud. Press Ctrl+C to stop.", flush=True)
        while True:
            line = connection.readline(256)
            if not line:
                # After a serial pause, wait for a fresh block of readings.
                block.clear()
                next_window = sample_count + cfg.window
                recent.clear()
                continue
            sample = parse_reading(line)
            if sample is None:
                continue
            block.append(sample)
            sample_count += 1
            if sample_count == next_window:
                readings = np.asarray(block, dtype=np.float64)[None, :, :]
                features = fanml.model_features(readings, np.array([np.nan]), cfg)
                score = model.score(features)[0]
                recent.append(score > model.threshold)
                model.print_result(sample_count, score, recent, required)
                next_window += cfg.hop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(fanml.DEFAULT_MODELS) / "ae",
                        help="directory containing model.pt, scaler.npz, and config.json")
    parser.add_argument("--consecutive-bad", type=int,
                        help="override the default 3-of-5 alarm with this many consecutive high scores")
    args = parser.parse_args()
    if args.consecutive_bad is not None and args.consecutive_bad < 1:
        parser.error("--consecutive-bad must be at least 1")
    required, history_size = (3, 5) if args.consecutive_bad is None else (args.consecutive_bad,) * 2
    try:
        print("1. Live serial from the NodeMCU\n2. Saved accelerometer CSV")
        mode = input("Choose 1 or 2: ").strip().lower()
        if mode in ("1", "live"):
            ports = list(list_ports.comports())
            for port in ports:
                print(f"  {port.device}  {port.description}")
            port_name = input("Enter the board's COM port: ").strip()
            if not port_name:
                raise ValueError("Enter a serial port such as COM5")
            model = VibrationModel(args.model)
            print(f"Using {args.model} (threshold {model.threshold:.6f})")
            print(f"Alarm rule: {required} of the last {history_size} windows above threshold")
            score_live(port_name, model, required, history_size)
        elif mode in ("2", "csv"):
            path = Path(input("Enter the CSV path: ").strip().strip('"')).expanduser()
            model = VibrationModel(args.model)
            print(f"Using {args.model} (threshold {model.threshold:.6f})")
            print(f"Alarm rule: {required} of the last {history_size} windows above threshold")
            score_csv(path, model, required, history_size)
        else:
            raise ValueError("Choose 1 for live serial or 2 for a CSV")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Scoring stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
