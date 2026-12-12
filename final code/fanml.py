from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from prepare_data import (
    BLOCK_SAMPLES, GROUPS_PER_AXIS, HOP_SAMPLES, SAMPLE_RATE_HZ,
    features_from_blocks, load_recording,
)

FS = SAMPLE_RATE_HZ
NOT_SPINNING = {40.0, 50.0, 60.0}
SETTLE_S = 10.0
CONDITIONS = {"H": "healthy", "U": "unbalance", "B": "blockage", "L": "loose", "R": "realtime"}

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOGS = os.path.join(HERE, "logs")
DEFAULT_FIGS = os.path.join(HERE, "figures")
DEFAULT_MODELS = os.path.join(HERE, "models")


@dataclass
class Run:
    test_id: str
    condition: str
    accel: np.ndarray
    status_idx: np.ndarray
    status_duty: np.ndarray
    status_pc_s: np.ndarray
    events: list = field(default_factory=list)
    name: str = ""


def _pc_seconds(s: str) -> float:
    h, m, rest = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def condition_of(test_id: str) -> str:
    return CONDITIONS.get(test_id[:1].upper(), "other")


def find_runs(logs_dir: str = DEFAULT_LOGS) -> dict[str, tuple[str, str | None]]:
    runs = {}
    for acc in sorted(glob.glob(os.path.join(logs_dir, "*.csv"))):
        name = os.path.splitext(os.path.basename(acc))[0]
        match = re.fullmatch(r"([HUBLR]\d+)(?:[_-].*)?", name, re.IGNORECASE)
        if not match or name.endswith("_status"):
            continue
        tid = match[1].upper()
        if tid in runs:
            raise ValueError(f"Duplicate run ID {tid}. Give each recording a unique ID.")
        st = os.path.join(logs_dir, name.removesuffix("_accel") + "_status.csv")
        runs[tid] = (acc, st if os.path.isfile(st) else None)
    return runs


def load_run(test_id: str, acc_path: str, st_path: str | None) -> Run:
    a = pd.read_csv(acc_path, comment="#", nrows=0)
    if "idx" not in a.columns:
        _, samples = load_recording(acc_path)
        accel = np.asarray(samples, dtype=np.float64).reshape(-1, 3)
    else:
        accel = load_indexed_accel(acc_path)
    if not len(accel) or not np.isfinite(accel).all():
        raise ValueError(f"{acc_path} must contain finite acceleration samples")

    idx, duty, pcs, events = [], [], [], []
    if st_path is not None:
        with open(st_path) as f:
            for line in f:
                line = line.strip()
                if re.match(r"# \d\d:\d\d:\d\d", line):
                    ts, _, message = line[2:].partition(" ")
                    events.append((_pc_seconds(ts), message))
                elif line and not line.startswith(("#", "pc_time")):
                    p = line.split(",")
                    try:
                        pc, sample, value = _pc_seconds(p[0]), int(p[2]), float(p[3])
                    except (ValueError, IndexError):
                        continue
                    pcs.append(pc)
                    idx.append(sample)
                    duty.append(value)
    idx, duty, pcs = np.asarray(idx, dtype=int), np.asarray(duty), np.asarray(pcs)
    resets = np.where(np.diff(idx) < -1000)[0]
    if len(resets):
        k = resets[-1] + 1
        idx, duty, pcs = idx[k:], duty[k:], pcs[k:]
    order = np.argsort(idx)
    name = os.path.splitext(os.path.basename(acc_path))[0].removesuffix("_accel")
    return Run(test_id, condition_of(test_id), accel,
               idx[order], duty[order], pcs[order], events, name=name)


def load_indexed_accel(acc_path):
    a = pd.read_csv(acc_path, comment="#")
    resets = np.where(np.diff(a["idx"].to_numpy()) < -1000)[0]
    if len(resets):
        a = a.iloc[resets[-1] + 1:]
    a = a.drop_duplicates("idx", keep="first")
    a = a.sort_values("idx")
    if a.empty or a["idx"].min() < 0:
        raise ValueError(f"{acc_path} must contain nonnegative sample indices")
    n = int(a["idx"].max()) + 1
    accel = np.full((n, 3), np.nan)
    accel[a["idx"].to_numpy()] = a[["ax_g", "ay_g", "az_g"]].to_numpy()
    if np.isnan(accel).any():
        accel = pd.DataFrame(accel).ffill().bfill().to_numpy()

    return accel


def segments(run: Run) -> list[tuple[int, int, float]]:
    segs = []
    n = len(run.accel)
    if len(run.status_idx) == 0:
        return [(0, n, np.nan)]
    start, d = 0, run.status_duty[0]
    for i, dd in zip(run.status_idx[1:], run.status_duty[1:]):
        if dd != d:
            segs.append((start, int(i), float(d)))
            start, d = int(i), dd
    segs.append((start, n, float(d)))
    return segs


def pc_to_sample(run: Run, pc_s: float) -> int:
    return int(np.interp(pc_s, run.status_pc_s, run.status_idx))


def fault_marker(run: Run) -> int | None:
    seen = set()
    for pc, text in run.events:
        m = re.match(r"CMD ([\d.]+) -> duty=([\d.]+)", text)
        if not m:
            continue
        d = float(m.group(2))
        if d in NOT_SPINNING:
            continue
        if d in seen:
            return pc_to_sample(run, pc)
        seen.add(d)
    return None


@dataclass
class FeatCfg:
    window: int = BLOCK_SAMPLES
    hop: int = HOP_SAMPLES
    n_bands: int = GROUPS_PER_AXIS
    features: str = "vib"
    include_stopped: bool = False


def window_starts(run: Run, cfg: FeatCfg):
    settle = int(SETTLE_S * FS)
    for k, (s, e, d) in enumerate(segments(run)):
        if (d in NOT_SPINNING) and not cfg.include_stopped:
            continue
        s0 = s + settle if np.isfinite(d) else s
        span = e - s0
        if span < cfg.window:
            continue
        for st in range(s0, e - cfg.window + 1, cfg.hop):
            yield st, d, k, (st - s0) / span, (st + cfg.window - s0) / span


def model_features(win, duty, cfg):
    X = features_from_blocks(win, cfg.n_bands)
    if cfg.features == "all":
        if not np.isfinite(duty).all():
            raise ValueError("Duty features require a status CSV for every recording")
        X = np.column_stack((X, (duty - 50.0) / 50.0)).astype(np.float32)
    return X


def featurize(run: Run, cfg: FeatCfg):
    rows = list(window_starts(run, cfg))
    if not rows:
        return np.zeros((0, feature_dim(cfg))), pd.DataFrame()
    starts = np.array([r[0] for r in rows])
    idx = starts[:, None] + np.arange(cfg.window)[None, :]
    win = run.accel[idx]
    duty = np.array([r[1] for r in rows])
    X = model_features(win, duty, cfg)
    centered = win - win.mean(axis=1, keepdims=True)
    rms = np.sqrt((centered ** 2).sum(axis=2).mean(axis=1))
    meta = pd.DataFrame({
        "test_id": run.test_id, "condition": run.condition, "duty": duty,
        "seg": [r[2] for r in rows], "frac0": [r[3] for r in rows], "frac1": [r[4] for r in rows],
        "start": starts, "t_s": starts / FS, "rms_g": rms,
    })
    return X.astype(np.float32), meta


def feature_dim(cfg: FeatCfg) -> int:
    return 3 * cfg.n_bands + (1 if cfg.features == "all" else 0)


def load_annotations(logs_dir: str) -> dict[str, tuple[float, float]]:
    path = os.path.join(logs_dir, "annotations.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {r.test_id: (float(r.valid_from_s), float(r.valid_to_s)) for r in df.itertuples()}


def build_dataset(logs_dir: str, cfg: FeatCfg, verbose=True):
    X_all, metas, runs = [], [], {}
    ann = load_annotations(logs_dir)
    for tid, (acc, st) in sorted(find_runs(logs_dir).items()):
        run = load_run(tid, acc, st)
        runs[tid] = run
        X, meta = featurize(run, cfg)
        if tid in ann and len(X):
            lo, hi = ann[tid]
            keep = ((meta["t_s"] >= lo) & (meta["t_s"] + cfg.window / FS <= hi)).to_numpy()
            X, meta = X[keep], meta[keep].reset_index(drop=True)
        if verbose:
            print(f"  {tid:5s} {run.condition:10s} {len(run.accel)/FS:7.1f} s  {len(X):5d} windows")
        if len(X):
            X_all.append(X); metas.append(meta)
    X = np.concatenate(X_all) if X_all else np.zeros((0, feature_dim(cfg)), np.float32)
    meta = pd.concat(metas, ignore_index=True) if metas else pd.DataFrame()
    return X, meta, runs


def assign_splits(meta: pd.DataFrame, test_healthy: str | None, train_frac=0.70, val_frac=0.15,
                  *, validation_healthy: str | None = None):
    if meta.empty:
        raise ValueError("No complete windows found. Check the logs directory and run IDs.")
    split = np.full(len(meta), "", dtype=object)
    healthy = meta["condition"] == "healthy"
    separate = test_healthy is not None
    if separate and not (healthy & (meta["test_id"] == test_healthy)).any():
        raise ValueError(f"Held-out healthy run {test_healthy} has no usable windows")
    if validation_healthy is not None:
        if validation_healthy == test_healthy:
            raise ValueError("Validation and test must use different recordings")
        if not (healthy & (meta["test_id"] == validation_healthy)).any():
            raise ValueError(f"Validation run {validation_healthy} has no usable healthy windows")
    if separate:
        tf, vf = 0.80, 0.20
    else:
        tf, vf = train_frac, val_frac
    b1, b2 = tf, tf + vf
    for i in np.where(healthy)[0]:
        f0, f1 = meta.at[i, "frac0"], meta.at[i, "frac1"]
        if separate and meta.at[i, "test_id"] == test_healthy:
            split[i] = "test"
        elif validation_healthy is not None:
            if meta.at[i, "test_id"] == validation_healthy:
                split[i] = "val"
            elif separate or f1 <= b2:
                split[i] = "train"
            elif f0 >= b2:
                split[i] = "test"
            else:
                split[i] = "drop"
        elif f1 <= b1:
            split[i] = "train"
        elif f0 >= b1 and f1 <= b2:
            split[i] = "val"
        elif f0 >= b2 and not separate:
            split[i] = "test"
        else:
            split[i] = "drop"
    split[(meta["condition"].isin(["unbalance", "blockage", "loose"])).to_numpy()] = "fault"
    split[(meta["condition"] == "realtime").to_numpy()] = "realtime"
    split[split == ""] = "drop"
    return split


class AutoEncoder(nn.Module):

    def __init__(self, d: int, hidden=(64, 16), latent=4):
        super().__init__()
        enc, dec, prev = [], [], d
        for h in hidden:
            enc += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        enc += [nn.Linear(prev, latent)]
        prev = latent
        for h in reversed(hidden):
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec += [nn.Linear(prev, d)]
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))


@dataclass
class TrainCfg:
    hidden: tuple = (64, 16)
    latent: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch: int = 64
    epochs: int = 400
    patience: int = 40
    seed: int = 0
    q: float = 99.0


class Scaler:
    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.std = np.maximum(X.std(axis=0), 1e-3)
        return self

    def __call__(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)


def train_autoencoder(Xtr, Xva, tcfg: TrainCfg, verbose=True):
    if not len(Xtr) or not len(Xva):
        raise ValueError("Training needs healthy train and validation windows. Check the held-out run ID.")
    torch.manual_seed(tcfg.seed); np.random.seed(tcfg.seed)
    model = AutoEncoder(Xtr.shape[1], tcfg.hidden, tcfg.latent)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    xtr, xva = torch.from_numpy(Xtr), torch.from_numpy(Xva)
    best, best_state, wait, hist = np.inf, None, 0, {"train": [], "val": []}
    for ep in range(tcfg.epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for b in range(0, len(xtr), tcfg.batch):
            xb = xtr[perm[b: b + tcfg.batch]]
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            vl = ((model(xva) - xva) ** 2).mean().item()
        hist["train"].append(tot / len(xtr)); hist["val"].append(vl)
        if vl < best - 1e-6:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if verbose and (ep % 25 == 0 or wait == 0 and ep < 5):
            print(f"  epoch {ep:4d}  train {hist['train'][-1]:.4f}  val {vl:.4f}")
        if wait >= tcfg.patience:
            if verbose:
                print(f"  early stop at epoch {ep} (best val {best:.4f})")
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def ae_scores(model, X):
    with torch.no_grad():
        x = torch.from_numpy(X)
        return ((model(x) - x) ** 2).mean(dim=1).numpy()


def save_bundle(path, model, scaler, fcfg: FeatCfg, tcfg: TrainCfg, threshold, extra=None):
    os.makedirs(path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(path, "model.pt"))
    np.savez(os.path.join(path, "scaler.npz"), mean=scaler.mean, std=scaler.std)
    info = {"preprocessing": "hann-log10-v1", "feat": asdict(fcfg), "train": {**asdict(tcfg), "hidden": list(tcfg.hidden)},
            "threshold": float(threshold), **(extra or {})}
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(info, f, indent=2)


def load_bundle(path):
    with open(os.path.join(path, "config.json")) as f:
        info = json.load(f)
    if info.get("preprocessing") != "hann-log10-v1":
        raise ValueError("This model bundle uses different preprocessing. Retrain it with this project.")
    fcfg = FeatCfg(**info["feat"])
    t = info["train"]; t["hidden"] = tuple(t["hidden"])
    tcfg = TrainCfg(**t)
    model = AutoEncoder(feature_dim(fcfg), tcfg.hidden, tcfg.latent)
    model.load_state_dict(torch.load(os.path.join(path, "model.pt"), map_location="cpu"))
    model.eval()
    s = np.load(os.path.join(path, "scaler.npz"))
    return model, Scaler(s["mean"], s["std"]), fcfg, tcfg, info
