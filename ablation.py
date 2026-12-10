import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import fanml

BASE = dict(latent=4, window=512, n_bands=32, features="all", hidden=(64, 16))
VARIANTS = [
    ("Full model", {}),
    ("Vibration only (no duty input)", {"features": "vib"}),
    ("Latent $m=2$", {"latent": 2}),
    ("Latent $m=8$", {"latent": 8}),
    ("Latent $m=16$", {"latent": 16}),
    ("Window $N=256$ (0.32 s)", {"window": 256}),
    ("Window $N=1024$ (1.28 s)", {"window": 1024}),
    ("16 bands per axis", {"n_bands": 16}),
    ("64 bands per axis", {"n_bands": 64}),
    ("Wider hidden layers (128, 32)", {"hidden": (128, 32)}),
]


def evaluate_variant(cfg, logs, seeds, cache):
    key = (cfg["window"], cfg["n_bands"], cfg["features"])
    if key not in cache:
        fcfg = fanml.FeatCfg(window=cfg["window"], hop=cfg["window"] // 2,
                             n_bands=cfg["n_bands"], features=cfg["features"])
        X, meta, _ = fanml.build_dataset(logs, fcfg, verbose=False)
        cache[key] = (X, meta, fanml.assign_splits(meta, "H03"))
    X, meta, split = cache[key]
    tr, va, te, fa = (split == s for s in ("train", "val", "test", "fault"))
    scaler = fanml.Scaler().fit(X[tr]); Z = scaler(X)
    out = []
    for seed in seeds:
        tc = fanml.TrainCfg(hidden=cfg["hidden"], latent=cfg["latent"], seed=seed)
        model, hist = fanml.train_autoencoder(Z[tr], Z[va], tc, verbose=False)
        s = fanml.ae_scores(model, Z)
        thr = np.percentile(s[va], tc.q)
        sel = te | fa
        row = {"auc": roc_auc_score(fa[sel], s[sel]), "recall": (s[fa] > thr).mean(),
               "far": (s[te] > thr).mean(), "epochs": len(hist["val"])}
        for f in ("unbalance", "blockage", "loose"):
            m = fa & (meta["condition"] == f).to_numpy()
            row[f"auc_{f}"] = roc_auc_score(np.r_[np.zeros(te.sum()), np.ones(m.sum())],
                                            np.r_[s[te], s[m]])
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=fanml.DEFAULT_LOGS)
    ap.add_argument("--figs", default=fanml.DEFAULT_FIGS)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    cache, rows = {}, []
    for name, change in VARIANTS:
        cfg = {**BASE, **change}
        r = evaluate_variant(cfg, args.logs, range(args.seeds), cache)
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
