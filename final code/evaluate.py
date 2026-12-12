import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve

import fanml
from prepare_data import spectra

FAULTS = ["unbalance", "blockage", "loose"]
FAULT_LABEL = {"unbalance": "Unbalance", "blockage": "Blockage", "loose": "Loose mount"}
METHODS = ["RMS-global", "RMS-duty", "IForest", "PCA", "AE"]
COLORS = {"healthy": "#2a7ab9", "unbalance": "#d95f02", "blockage": "#7570b3",
          "loose": "#1b9e77", "realtime": "#666666"}
DUTY_NAME = {20.0: "20% fwd (fast)", 30.0: "30% fwd", 70.0: "70% rev", 80.0: "80% rev (fast)"}


def savefig(fig, figs, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(figs, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def all_scores(X, meta, split, model, scaler, latent, seed=0):
    tr, va = split == "train", split == "val"
    Z = scaler(X)
    out = {"AE": fanml.ae_scores(model, Z)}
    pca = PCA(n_components=latent, random_state=seed).fit(Z[tr])
    out["PCA"] = ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).mean(axis=1)
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(Z[tr])
    out["IForest"] = -iso.score_samples(Z)
    rms = meta["rms_g"].to_numpy()
    out["RMS-global"] = rms.copy()
    duty = meta["duty"].to_numpy()
    if np.isfinite(duty).all() and np.isin(duty, duty[tr]).all():
        dev = np.zeros(len(rms))
        for d in np.unique(duty):
            m = duty == d
            ref = rms[m & tr]
            dev[m] = np.abs(rms[m] - ref.mean()) / (ref.std() + 1e-9)
        out["RMS-duty"] = dev
    thr = {k: float(np.percentile(v[va], 99)) for k, v in out.items()}
    return out, thr


def stream_scores(run, fcfg, model, scaler):
    n = len(run.accel)
    starts = np.arange(0, n - fcfg.window + 1, fcfg.hop)
    idx = starts[:, None] + np.arange(fcfg.window)[None, :]
    win = run.accel[idx]
    ends = starts + fcfg.window
    duty = np.full(len(starts), np.nan)
    if len(run.status_idx):
        duty = run.status_duty[np.clip(np.searchsorted(run.status_idx, ends - 1, side="right") - 1, 0, None)]
    X = fanml.model_features(win, duty, fcfg)
    s = fanml.ae_scores(model, scaler(X))
    return ends / fanml.FS, s, duty


def metrics(y, s, thr):
    pred = s > thr
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int((~pred & y).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    auc = roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
    return p, r, f1, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=fanml.DEFAULT_LOGS)
    ap.add_argument("--model", default=os.path.join(fanml.DEFAULT_MODELS, "ae"))
    ap.add_argument("--figs", default=fanml.DEFAULT_FIGS)
    ap.add_argument("--k", type=int, default=3, help="alarm when k of the last K windows flag")
    ap.add_argument("--K", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.figs, exist_ok=True)

    model, scaler, fcfg, tcfg, info = fanml.load_bundle(args.model)
    X, meta, runs = fanml.build_dataset(args.logs, fcfg)
    split = fanml.assign_splits(meta, info.get("test_healthy"),
                               validation_healthy=info.get("validation_healthy"))
    if not all(np.any(split == name) for name in ("train", "val", "test")):
        ap.error("Evaluation needs healthy train, validation and test windows")
    meta["split"] = split
    scores, thr = all_scores(X, meta, split, model, scaler, tcfg.latent, tcfg.seed)
    thr["AE"] = info["threshold"]
    methods = [name for name in METHODS if name in scores]
    for k, v in scores.items():
        meta[f"s_{k}"] = v
    meta.to_csv(os.path.join(args.figs, "window_scores.csv"), index=False)

    test = (split == "test")
    rows = []
    for f in FAULTS + ["all"]:
        fm = (split == "fault") & ((meta["condition"] == f) if f != "all" else True)
        sel = test | fm
        y = fm[sel].to_numpy() if hasattr(fm, "to_numpy") else fm[sel]
        for mth in methods:
            s = scores[mth][sel]
            p, r, f1, auc = metrics(np.asarray(y, bool), s, thr[mth])
            rows.append({"fault": f, "method": mth, "precision": p, "recall": r, "f1": f1,
                         "auc": auc, "n_fault": int(fm.sum()), "n_healthy": int(test.sum())})
    res = pd.DataFrame(rows)
    far = {m: float((scores[m][test] > thr[m]).mean()) for m in methods}
    res["false_alarm_rate"] = res["method"].map(far)
    res.to_csv(os.path.join(args.figs, "results.csv"), index=False)
    print(res.round(3).to_string(index=False))

    per_run = []
    for tid in sorted(meta["test_id"].unique()):
        m = (meta["test_id"] == tid).to_numpy() & np.isin(split, ["fault", "test"])
        if not m.any():
            continue
        per_run.append({"run": tid, "condition": meta.loc[m, "condition"].iloc[0],
                        **{mth: float((scores[mth][m] > thr[mth]).mean()) for mth in methods}})
    pr = pd.DataFrame(per_run)
    pr.to_csv(os.path.join(args.figs, "flag_rate_by_run.csv"), index=False)
    print("\nFraction of windows flagged per run:\n", pr.round(3).to_string(index=False))

    pdrows = []
    for f in FAULTS:
        for d in sorted(meta["duty"].dropna().unique()):
            m = ((split == "fault") & (meta["condition"] == f) & (meta["duty"] == d)).to_numpy()
            if m.sum() == 0:
                continue
            pdrows.append({"fault": f, "duty": d, "n": int(m.sum()),
                           **{mth: float((scores[mth][m] > thr[mth]).mean()) for mth in methods}})
    pdd = pd.DataFrame(pdrows)
    pdd.to_csv(os.path.join(args.figs, "recall_by_duty.csv"), index=False)
    print("\nRecall by fault and duty:\n", pdd.round(3).to_string(index=False))

    lines = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
             r"Fault & Method & Precision & Recall & F1 & AUC & FAR \\", r"\midrule"]
    for f in FAULTS + ["all"]:
        sub = res[res["fault"] == f]
        best_f1, best_auc = sub["f1"].max(), sub["auc"].max()
        name = FAULT_LABEL.get(f, "All faults")
        for i, mth in enumerate(methods):
            r = sub[sub["method"] == mth].iloc[0]
            f1 = f"\\textbf{{{r.f1:.3f}}}" if np.isclose(r.f1, best_f1) else f"{r.f1:.3f}"
            auc = f"\\textbf{{{r.auc:.3f}}}" if np.isclose(r.auc, best_auc) else f"{r.auc:.3f}"
            first = f"\\multirow{{{len(methods)}}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{first} & {mth} & {r.precision:.3f} & {r.recall:.3f} & {f1} & {auc} & "
                         f"{far[mth]:.3f} \\\\")
        lines.append(r"\midrule" if f != "all" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    open(os.path.join(args.figs, "results_table.tex"), "w").write("\n".join(lines) + "\n")

    drows = []
    for name, m in [("Healthy (train)", split == "train"), ("Healthy (val)", split == "val"),
                    ("Healthy (test)", split == "test")] + \
                   [(FAULT_LABEL[f], (split == "fault") & (meta["condition"] == f).to_numpy()) for f in FAULTS] + \
                   [("Real-time (R01)", split == "realtime")]:
        ids = sorted(meta.loc[m, "test_id"].unique())
        drows.append(f"{name} & {', '.join(ids)} & {m.sum() * fcfg.hop / fanml.FS / 60:.1f} & {int(m.sum())} \\\\")
    open(os.path.join(args.figs, "dataset_table.tex"), "w").write(
        "\\begin{tabular}{@{}llrr@{}}\n\\toprule\nSet & Runs & Minutes & Windows \\\\\n\\midrule\n"
        + "\n".join(drows) + "\n\\bottomrule\n\\end{tabular}\n")

    conds = ["healthy"] + FAULTS
    duties = sorted(meta["duty"].dropna().unique())
    if duties:
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        w = 0.2
        for i, c in enumerate(conds):
            vals = [meta.loc[(meta["condition"] == c) & (meta["duty"] == d), "rms_g"].mean() * 1000 for d in duties]
            ax.bar(np.arange(len(duties)) + (i - 1.5) * w, vals, w, label=FAULT_LABEL.get(c, "Healthy"),
                   color=COLORS[c])
        ax.set_xticks(range(len(duties))); ax.set_xticklabels([DUTY_NAME.get(d, f"{d:g}% duty") for d in duties])
        ax.set_ylabel("vibration RMS (mg)"); ax.set_yscale("log"); ax.legend(frameon=False, ncol=4, fontsize=8)
        savefig(fig, args.figs, "vib_by_duty")

        fig, axs = plt.subplots(2, 2, figsize=(7, 5), sharex=True, sharey=True)
        freqs = np.arange(1, fcfg.window // 2 + 1) * fanml.FS / fcfg.window
        for ax, d in zip(axs.flat, duties):
            for c in conds:
                ids = [t for t, r in runs.items() if r.condition == c]
                specs = []
                for t in ids:
                    mm = ((meta["test_id"] == t) & (meta["duty"] == d) &
                          np.isin(split, ["train", "val", "test", "fault"])).to_numpy()
                    if not mm.any():
                        continue
                    st = meta.loc[mm, "start"].to_numpy()[:200]
                    win = runs[t].accel[st[:, None] + np.arange(fcfg.window)[None, :]]
                    specs.append(np.sqrt((spectra(win) ** 2).sum(axis=2)).mean(axis=0))
                if specs:
                    ax.semilogy(freqs, np.mean(specs, axis=0) * 1000, lw=0.8,
                                color=COLORS[c], label=FAULT_LABEL.get(c, "Healthy"))
            ax.set_title(DUTY_NAME.get(d, f"{d:g}% duty"), fontsize=9)
        for ax in axs[1]:
            ax.set_xlabel("frequency (Hz)")
        for ax in axs[:, 0]:
            ax.set_ylabel("amplitude (mg)")
        axs[0, 0].legend(frameon=False, fontsize=7)
        fig.tight_layout(); savefig(fig, args.figs, "spectra")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    s = scores["AE"]
    lower = max(float(s.min()), 1e-12)
    upper = max(float(s.max()), lower * 1.01)
    bins = np.geomspace(lower, upper, 60)
    ax.hist(s[test], bins=bins, alpha=0.7, color=COLORS["healthy"], label="Healthy test", density=True)
    for f in FAULTS:
        m = ((split == "fault") & (meta["condition"] == f)).to_numpy()
        if not m.any():
            continue
        ax.hist(s[m], bins=bins, alpha=0.55, color=COLORS[f], label=FAULT_LABEL[f], density=True)
    ax.axvline(thr["AE"], color="k", ls="--", lw=1, label=r"threshold $\tau$")
    ax.set_xscale("log"); ax.set_xlabel("anomaly score (reconstruction MSE)"); ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=8); savefig(fig, args.figs, "score_hist")

    fm = (split == "fault")
    sel = test | fm
    if fm.any():
        fig, ax = plt.subplots(figsize=(4.2, 4))
        for mth in methods:
            fpr, tpr, _ = roc_curve(fm[sel], scores[mth][sel])
            a = res[(res.fault == "all") & (res.method == mth)].auc.iloc[0]
            ax.plot(fpr, tpr, lw=1.2, label=f"{mth} (AUC {a:.3f})")
        ax.plot([0, 1], [0, 1], color="gray", lw=0.6, ls=":")
        ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
        ax.legend(frameon=False, fontsize=7, loc="lower right"); savefig(fig, args.figs, "roc")

    import torch
    with torch.no_grad():
        Zl = model.encoder(torch.from_numpy(scaler(X))).numpy()
    if Zl.shape[1] == 1:
        L = np.column_stack((Zl[:, 0], np.zeros(len(Zl))))
    else:
        p2 = PCA(2).fit(Zl[split == "train"])
        L = p2.transform(Zl)
    fig, ax = plt.subplots(figsize=(5, 4))
    for c in conds:
        m = (meta["condition"] == c).to_numpy() & np.isin(split, ["train", "val", "test", "fault"])
        ax.scatter(L[m, 0], L[m, 1], s=3, alpha=0.4, color=COLORS[c], label=FAULT_LABEL.get(c, "Healthy"))
    ax.set_xlabel("latent PC 1"); ax.set_ylabel("latent PC 2")
    ax.legend(frameon=False, fontsize=8, markerscale=3); savefig(fig, args.figs, "latent")

    lat_rows = []
    for tid, run in runs.items():
        if run.condition != "realtime" or len(run.accel) < fcfg.window:
            continue
        onset = fanml.fault_marker(run)
        sc_t, sc_s, sc_d = stream_scores(run, fcfg, model, scaler)
        flags = sc_s > thr["AE"]
        alarm = np.array([flags[max(0, i - args.K + 1): i + 1].sum() >= args.k for i in range(len(flags))])
        t_on = onset / fanml.FS if onset is not None else np.nan
        running = ~np.isin(sc_d, list(fanml.NOT_SPINNING))
        steady_pre = running & (sc_t < t_on)
        segs = fanml.segments(run)
        for st, en, d in segs:
            steady_pre &= ~((sc_t >= st / fanml.FS) & (sc_t < st / fanml.FS + fanml.SETTLE_S))
        post = sc_t >= t_on
        first_flag = sc_t[post & flags][0] if (post & flags).any() else np.nan
        first_alarm = sc_t[post & alarm][0] if (post & alarm).any() else np.nan
        lat_rows.append({"run": tid, "fault_onset_s": round(t_on, 2), "first_flag_s": first_flag,
                         "first_alarm_s": first_alarm, "latency_flag_s": first_flag - t_on,
                         "latency_alarm_s": first_alarm - t_on,
                         "false_flags_steady_before": int(flags[steady_pre].sum()),
                         "steady_windows_before": int(steady_pre.sum()),
                         "false_alarms_steady_before": int(alarm[steady_pre].sum())})
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        for st, en, d in segs:
            if d in fanml.NOT_SPINNING:
                for a in (a1, a2):
                    a.axvspan(st / fanml.FS, en / fanml.FS, color="0.92", lw=0)
        a1.semilogy(sc_t, sc_s, ".", ms=3, color="k", label="window score")
        a1.axhline(thr["AE"], color="r", ls="--", lw=1, label=r"threshold $\tau$")
        if onset is not None:
            for a in (a1, a2):
                a.axvline(t_on, color=COLORS["unbalance"], lw=1)
            a1.text(t_on, a1.get_ylim()[1], " fault (restart)", va="top", fontsize=8, color=COLORS["unbalance"])
        if not np.isnan(first_alarm):
            a1.axvline(first_alarm, color="g", lw=1, ls=":", label=f"alarm ({args.k} of {args.K})")
        a1.set_ylabel("anomaly score"); a1.legend(frameon=False, fontsize=8, loc="upper left")
        a2.step(run.status_idx / fanml.FS, run.status_duty, where="post", color="gray")
        a2.set_ylabel("duty %"); a2.set_xlabel("time (s)  [grey = fan stopped]")
        fig.tight_layout(); savefig(fig, args.figs, "timeline" if tid == "R01" else f"timeline_{tid}")
    if lat_rows:
        lat = pd.DataFrame(lat_rows); lat.to_csv(os.path.join(args.figs, "latency.csv"), index=False)
        print("\nReal-time latency:\n", lat.round(2).to_string(index=False))

    json.dump({"thresholds": thr, "false_alarm_rate": far}, open(os.path.join(args.figs, "thresholds.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
