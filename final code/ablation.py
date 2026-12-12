import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import fanml
from prepare_data import BLOCK_SAMPLES, GROUPS_PER_AXIS

BASE = dict(latent=4, window=BLOCK_SAMPLES, n_bands=GROUPS_PER_AXIS, features="vib", hidden=(64, 16))
VARIANTS = [
    ("Full model", {}),
    ("Latent $m=2$", {"latent": 2}),
    ("Latent $m=8$", {"latent": 8}),
    ("Latent $m=16$", {"latent": 16}),
    ("Window $N=240$ (0.30 s)", {"window": 240}),
    ("Window $N=640$ (0.80 s)", {"window": 640}),
    ("20 bands per axis", {"n_bands": 20}),
    ("50 bands per axis", {"n_bands": 50}),
    ("Wider hidden layers (128, 32)", {"hidden": (128, 32)}),
]


def evaluate_variant(cfg, logs, seeds, cache, test_healthy=None, epochs=400):
    key = (cfg["window"], cfg["n_bands"], cfg["features"])
    if key not in cache:
        fcfg = fanml.FeatCfg(window=cfg["window"], hop=cfg["window"] // 2,
                             n_bands=cfg["n_bands"], features=cfg["features"])
        X, meta, _ = fanml.build_dataset(logs, fcfg, verbose=False)
        cache[key] = (X, meta, fanml.assign_splits(meta, test_healthy))
    X, meta, split = cache[key]
    tr, va, te, fa = (split == s for s in ("train", "val", "test", "fault"))
    if not all(mask.any() for mask in (tr, va, te, fa)):
        raise ValueError("Ablation needs healthy train, validation and test windows plus a labeled fault run")
    scaler = fanml.Scaler().fit(X[tr]); Z = scaler(X)
    out = []
    for seed in seeds:
        tc = fanml.TrainCfg(hidden=cfg["hidden"], latent=cfg["latent"], seed=seed, epochs=epochs)
        model, hist = fanml.train_autoencoder(Z[tr], Z[va], tc, verbose=False)
        s = fanml.ae_scores(model, Z)
        thr = np.percentile(s[va], tc.q)
        sel = te | fa
        row = {"auc": roc_auc_score(fa[sel], s[sel]), "recall": (s[fa] > thr).mean(),
               "far": (s[te] > thr).mean(), "epochs": len(hist["val"])}
        for f in ("unbalance", "blockage", "loose"):
            m = fa & (meta["condition"] == f).to_numpy()
            row[f"auc_{f}"] = roc_auc_score(np.r_[np.zeros(te.sum()), np.ones(m.sum())],
                                            np.r_[s[te], s[m]]) if m.any() else np.nan
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=fanml.DEFAULT_LOGS)
    ap.add_argument("--figs", default=fanml.DEFAULT_FIGS)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--test-healthy", help="Healthy run ID to hold out in full")
    args = ap.parse_args()
    if args.seeds < 1 or args.epochs < 1:
        ap.error("--seeds and --epochs must be positive")
    cache, rows = {}, []
    for name, change in VARIANTS:
        cfg = {**BASE, **change}
        try:
            r = evaluate_variant(cfg, args.logs, range(args.seeds), cache,
                                 args.test_healthy, args.epochs)
        except ValueError as error:
            ap.error(str(error))
        row = {"variant": name}
        for c in r.columns:
            row[c] = r[c].mean(); row[c + "_std"] = r[c].std()
        rows.append(row)
        print(f"{name:35s} AUC {row['auc']:.4f}±{row['auc_std']:.4f}  recall {row['recall']:.3f}  "
              f"FAR {row['far']:.3f}±{row['far_std']:.3f}  blockage AUC {row['auc_blockage']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(args.figs, exist_ok=True)
    df.to_csv(os.path.join(args.figs, "ablation.csv"), index=False)
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Variant & AUC (all faults) & Recall & False-alarm rate \\", r"\midrule"]
    for r in df.itertuples():
        lines.append(f"{r.variant} & {r.auc:.4f} $\\pm$ {r.auc_std:.4f} & {r.recall:.3f} & "
                     f"{r.far:.3f} $\\pm$ {r.far_std:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(args.figs, "ablation_table.tex"), "w").write("\n".join(lines) + "\n")
    print("saved ablation.csv, ablation_table.tex")


if __name__ == "__main__":
    main()
