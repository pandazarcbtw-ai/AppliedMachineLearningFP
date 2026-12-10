import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fanml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=fanml.DEFAULT_LOGS)
    ap.add_argument("--out", default=os.path.join(fanml.DEFAULT_MODELS, "ae"))
    ap.add_argument("--figs", default=fanml.DEFAULT_FIGS)
    ap.add_argument("--test-healthy", default="H03")
    ap.add_argument("--latent", type=int, default=4)
    ap.add_argument("--hidden", default="64,16")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--features", default="all", choices=["all", "vib"])
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    fcfg = fanml.FeatCfg(window=args.window, hop=args.window // 2, features=args.features)
    tcfg = fanml.TrainCfg(hidden=tuple(int(h) for h in args.hidden.split(",")),
                          latent=args.latent, epochs=args.epochs, seed=args.seed)
    print("Loading runs ...")
    X, meta, _ = fanml.build_dataset(args.logs, fcfg)
    split = fanml.assign_splits(meta, args.test_healthy)
    tr, va = split == "train", split == "val"
    print(f"train {tr.sum()}  val {va.sum()}  healthy-test {(split == 'test').sum()}  "
          f"fault {(split == 'fault').sum()}  features {X.shape[1]}")

    scaler = fanml.Scaler().fit(X[tr])
    t0 = time.time()
    model, hist = fanml.train_autoencoder(scaler(X[tr]), scaler(X[va]), tcfg)
    secs = time.time() - t0
    val_scores = fanml.ae_scores(model, scaler(X[va]))
    thr = float(np.percentile(val_scores, tcfg.q))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"trained in {secs:.1f} s, {len(hist['val'])} epochs, {n_params} parameters, "
          f"threshold (p{tcfg.q:.0f} of val) = {thr:.4f}")

    fanml.save_bundle(args.out, model, scaler, fcfg, tcfg, thr, extra={
        "test_healthy": args.test_healthy, "epochs_run": len(hist["val"]),
        "train_seconds": secs, "n_params": n_params,
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "history": hist})

    os.makedirs(args.figs, exist_ok=True)
    if os.path.basename(os.path.normpath(args.out)) == "ae":
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.semilogy(hist["train"], label="train")
        ax.semilogy(hist["val"], label="validation")
        best = int(np.argmin(hist["val"]))
        ax.axvline(best, color="gray", ls="--", lw=0.8, label=f"best epoch ({best})")
        ax.set_xlabel("epoch"); ax.set_ylabel("MSE (standardized features)")
        ax.legend(frameon=False); fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(args.figs, f"train_curve.{ext}"), dpi=200)
        print("saved train_curve.pdf")


if __name__ == "__main__":
    main()
