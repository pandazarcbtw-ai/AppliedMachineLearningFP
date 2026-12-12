"""Train numbered autoencoders and plot one-parameter-at-a-time sweeps."""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import fanml


BASELINE = (200, 320, 2)
HIDDEN_WIDTHS = {0: (), 1: (32,), 2: (32, 8), 3: (32, 16, 8),
                 4: (32, 24, 16, 8), 5: (32, 24, 16, 12, 8)}
SWEEPS = ("epoch_cap", "fft_samples", "encoder_layers")


def split_data(logs, window, validation_run):
    cfg = fanml.FeatCfg(window=window, hop=window // 2, n_bands=window // 10)
    features, meta, _ = fanml.build_dataset(logs, cfg, verbose=False)
    split = fanml.assign_splits(meta, None, validation_healthy=validation_run)
    if not all(np.any(split == name) for name in ("train", "val", "test", "fault")):
        raise ValueError("Need healthy train, validation and test windows plus labeled fault windows")
    scaler = fanml.Scaler().fit(features[split == "train"])
    return cfg, scaler, scaler(features), meta, split


def alarm_metrics(meta, scores, split, threshold, hop, alarm_rule):
    required, history_size = alarm_rule
    # Reset rolling votes at gaps, run boundaries, and duty or split changes.
    high = scores > threshold
    adjacent = np.r_[False, (np.diff(meta["start"]) == hop)]
    for labels in (meta["test_id"].to_numpy(), meta["seg"].to_numpy(), split):
        adjacent[1:] &= labels[1:] == labels[:-1]
    votes = pd.Series(high).groupby(np.cumsum(~adjacent)).rolling(history_size, min_periods=1).sum()
    alarms = votes.to_numpy() >= required
    alarm_starts = alarms & ~(np.r_[False, alarms[:-1]] & adjacent)
    healthy, fault = split == "test", split == "fault"
    segments = meta.loc[fault, ["test_id", "seg"]].assign(detected=alarms[fault])
    detected = segments.groupby(["test_id", "seg"])["detected"].any()
    return {
        "healthy_test_windows": int(healthy.sum()),
        "healthy_alarm_windows": int(alarms[healthy].sum()),
        "healthy_alarm_episodes": int(alarm_starts[healthy].sum()),
        "healthy_alarm_pct": 100 * alarms[healthy].mean(),
        "fault_alarm_pct": 100 * alarms[fault].mean(),
        "fault_windows": int(fault.sum()),
        "fault_alarm_windows": int(alarms[fault].sum()),
        "fault_missed_windows": int((fault & ~alarms).sum()),
        "fault_segments_missed": int((~detected).sum()),
        "accuracy_pct": 100 * np.mean(alarms[healthy | fault] == fault[healthy | fault]),
        "balanced_accuracy_pct": 50 * ((~alarms[healthy]).mean() + alarms[fault].mean()),
        "fault_segments_detected": int(detected.sum()),
        "fault_segments_total": len(detected),
        "fault_segments_detected_pct": 100 * detected.mean(),
    }


def plot_sweeps(results, output, *, held_out=False):
    labels = ("Epoch cap", "FFT window (samples)", "Encoder hidden layers")
    metrics = (("best_val_mse", "Validation MSE"),
               ("healthy_alarm_pct", "Healthy windows in alarm (%)"),
               ("fault_segments_detected_pct", "Fault segments detected (%)"))
    if held_out:
        metrics = (("balanced_accuracy_pct", "Balanced accuracy (%)"),
                   ("healthy_alarm_pct", "Healthy windows in alarm (%)"),
                   ("fault_alarm_pct", "Fault windows in alarm (%)"))
    prefix = "test_" if held_out else ""
    for parameter, label in zip(SWEEPS, labels):
        other_parameters = [p for p in SWEEPS if p != parameter]
        baseline = dict(zip(SWEEPS, BASELINE))
        include = np.logical_and.reduce([results[p] == baseline[p] for p in other_parameters])
        series = results.loc[include].sort_values(parameter)
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for ax, (metric, ylabel) in zip(axes, metrics):
            ax.plot(series[parameter], series[metric], "o-")
            ax.set_xticks(series[parameter])
            ax.set_xlabel(label)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
        fig.savefig(output / f"{prefix}{parameter}_sweep.png", dpi=180)
        plt.close(fig)


def evaluate_saved_models(output, test_logs, alarm_rule):
    settings = pd.read_csv(output / "sweep_results.csv")
    cache, rows = {}, []
    for setting in settings.itertuples(index=False):
        model, scaler, cfg, _, info = fanml.load_bundle(output / setting.model)
        key = tuple(vars(cfg).items())
        if key not in cache:
            features, meta, _ = fanml.build_dataset(test_logs, cfg, verbose=False)
            if meta.empty:
                raise ValueError(f"No usable test windows in {test_logs}")
            split = np.select([meta.condition == "healthy", meta.condition.isin(["unbalance", "blockage", "loose"])],
                              ["test", "fault"], default="drop")
            if not np.any(split == "test") or not np.any(split == "fault"):
                raise ValueError("Test data must include labeled healthy and fault recordings")
            cache[key] = features, meta, split
        features, meta, split = cache[key]
        scores = fanml.ae_scores(model, scaler(features))
        metrics = alarm_metrics(meta, scores, split, info["threshold"], cfg.hop, alarm_rule)
        row = {name: getattr(setting, name) for name in ("model", *SWEEPS)}
        rows.append({**row, "alarm_required": alarm_rule[0], "alarm_window": alarm_rule[1], **metrics})
        print(f"{setting.model}: balanced accuracy {metrics['balanced_accuracy_pct']:.2f}%, "
              f"false alarms {metrics['healthy_alarm_episodes']}, "
              f"missed fault segments {metrics['fault_segments_missed']}")
    results = pd.DataFrame(rows)
    results.to_csv(output / "test_sweep_results.csv", index=False)
    plot_sweeps(results, output, held_out=True)


def plot_convergence(results, output):
    epoch_sweep = results[(results.fft_samples == BASELINE[1]) & (results.encoder_layers == BASELINE[2])]
    longest = epoch_sweep.loc[epoch_sweep.epoch_cap.idxmax()]
    _, _, _, config, info = fanml.load_bundle(output / longest.model)
    history = info["history"]
    epochs = np.arange(1, len(history["val"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(epochs, history["train"], label="Training")
    ax.plot(epochs, history["val"], label="Validation")
    ax.axvline(longest.best_epoch, linestyle="--", color="gray",
               label=f"Lowest validation loss at epoch {longest.best_epoch}")
    ax.set(title=f"320 samples, two hidden layers · {len(epochs)} of {config.epochs} epochs run",
           xlabel="Epoch", ylabel="Reconstruction MSE")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(output / "convergence.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path(fanml.HERE) / "training data")
    parser.add_argument("--out", type=Path, default=Path(fanml.DEFAULT_MODELS) / "sweep")
    parser.add_argument("--validation-healthy", default="H02")
    parser.add_argument("--epochs", type=int, nargs="+", default=[25, 50, 100, 200])
    parser.add_argument("--windows", type=int, nargs="+", default=[240, 320, 400, 640])
    parser.add_argument("--layers", type=int, nargs="+", choices=HIDDEN_WIDTHS, default=[1, 2, 3])
    parser.add_argument("--test-logs", type=Path, help="Score each model on labeled recordings in this separate folder")
    parser.add_argument("--evaluate-only", action="store_true", help="Score models already saved in --out")
    parser.add_argument("--alarm", type=int, nargs=2, default=(2, 2), metavar=("REQUIRED", "WINDOWS"),
                        help="Alarm votes required within recent windows (default: 2 2)")
    args = parser.parse_args()
    if not 1 <= args.alarm[0] <= args.alarm[1]:
        parser.error("--alarm requires 1 <= REQUIRED <= WINDOWS")
    torch.set_num_threads(1)
    if args.evaluate_only:
        if args.test_logs is None:
            parser.error("--evaluate-only requires --test-logs")
        evaluate_saved_models(args.out, args.test_logs, args.alarm)
        return
    if args.test_logs is not None and args.test_logs.resolve() == args.logs.resolve():
        parser.error("Use separate training and test folders")
    if min(args.epochs) < 1:
        parser.error("Epoch caps must be positive")
    if any(not 10 <= n < fanml.FS or n % 10 for n in args.windows):
        parser.error("FFT windows must be divisible by 10 and shorter than one second")

    base_epochs, base_window, base_layers = BASELINE
    settings = dict.fromkeys([
        BASELINE,
        *((epochs, base_window, base_layers) for epochs in args.epochs),
        *((base_epochs, window, base_layers) for window in args.windows),
        *((base_epochs, base_window, layers) for layers in args.layers),
    ])
    cache, rows = {}, []
    try:
        for window in sorted({window for _, window, _ in settings}):
            cache[window] = split_data(args.logs, window, args.validation_healthy)
        args.out.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    for number, (epochs, window, depth) in enumerate(settings, 1):
        name = f"model_{number:02d}"
        cfg, scaler, Z, meta, split = cache[window]
        train, val = split == "train", split == "val"
        tc = fanml.TrainCfg(hidden=HIDDEN_WIDTHS[depth], epochs=epochs, patience=20, weight_decay=0.001)
        model, history = fanml.train_autoencoder(Z[train], Z[val], tc, verbose=False)
        scores = fanml.ae_scores(model, Z)
        threshold = float(np.percentile(scores[val], tc.q))
        row = dict(zip(SWEEPS, (epochs, window, depth)))
        row.update(model=name, hidden_widths="-".join(map(str, tc.hidden)),
                   features=Z.shape[1], hop_samples=cfg.hop, parameters=sum(p.numel() for p in model.parameters()),
                   best_epoch=int(np.argmin(history["val"])) + 1, epochs_run=len(history["val"]),
                   best_val_mse=min(history["val"]), threshold=threshold)
        row.update(alarm_required=args.alarm[0], alarm_window=args.alarm[1])
        row.update(alarm_metrics(meta, scores, split, threshold, cfg.hop, args.alarm))
        fanml.save_bundle(args.out / name, model, scaler, cfg, tc, threshold,
                          extra={"history": history, "validation_healthy": args.validation_healthy})
        rows.append(row)
        print(f"{name}: cap={epochs}, FFT={window}, hidden={tc.hidden}, "
              f"val MSE={row['best_val_mse']:.4f}", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(args.out / "sweep_results.csv", index=False)
    plot_sweeps(results, args.out)
    plot_convergence(results, args.out)
    print(f"Saved {len(results)} models, sweep_results.csv and individual sweep plots in {args.out}.")
    if args.test_logs is not None:
        evaluate_saved_models(args.out, args.test_logs, args.alarm)


if __name__ == "__main__":
    main()
