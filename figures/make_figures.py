"""Regenerate the data figures of the paper from the experimental table and `results/`.

  fig_degradation_samples.png  Fig. degradation  operators at levels 0.0 ... 1.0 (needs --benchmark)
  fig2_confidence_decay.png    Fig. 2            mean C(d) per condition, failure-rate fill, tau_soft
  fig3_zone_weather.png        Fig. 3            first-failure step by zone / weather; mean risk per cell
  fig4_consolidated.png        Fig. 4            fold AUCs, LOWO AUCs, RF importance
  fig5_calibration.png         Fig. 5            ROC + Youden point, PR + F1 point, J(threshold)

Inputs: --table (experiment_*.csv) and --results (01_main_runs.csv, 01_oof_seed42.csv,
03_lowo.csv, 06_importance.csv from experiments/). Usage:
  python figures/make_figures.py --table TABLE --results results --benchmark Master_Dataset --out figures/out
"""
import argparse
import glob
import os
import sys

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.degradation.operators import degrade, step_rng  # noqa: E402
from src.evaluation.thresholds import calibrate  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

CONDS, ZONES = ["Day", "Night", "Rain", "Fog"], ["Close", "Mid", "Long", "Far"]
COLORS = dict(Day="#E69F00", Night="#0072B2", Rain="#009E73", Fog="#7F7F7F")
TAU_SOFT = 0.30


def trajectories(df):
    return df.drop_duplicates(["image_name", "degradation_step"])   # published table holds Day/Rain twice


def fig_samples(bench, out):
    levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    fig, ax = plt.subplots(4, 6, figsize=(15, 8.5))
    for i, c in enumerate(CONDS):
        p = sorted(glob.glob(os.path.join(bench, c, "images", f"{c}_Close_*.jpg")))[0]
        img, name = cv2.imread(p), os.path.basename(p)
        for j, lv in enumerate(levels):
            d = degrade(img, c, lv, step_rng(name, int(round(lv / 0.01))))
            ax[i, j].imshow(cv2.cvtColor(d, cv2.COLOR_BGR2RGB)); ax[i, j].axis("off")
            if i == 0: ax[i, j].set_title(f"level {lv:.1f}")
        ax[i, 0].text(-0.08, 0.5, c, transform=ax[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{out}/fig_degradation_samples.png", dpi=200); plt.close(fig)


def fig2(df, out):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, c in zip(axes, CONDS):
        g = df[df.weather_type == c].groupby("degradation_level")
        conf, fail = g.confidence_max.mean(), g.failure_flag.mean()
        ax.fill_between(fail.index, 0, fail.values, color="red", alpha=0.15, label="failure rate")
        ax.plot(conf.index, conf.values, color=COLORS[c], lw=2, label="mean C(d)")
        ax.axhline(TAU_SOFT, ls="--", color="k", lw=1, label=r"$\tau_{soft}=0.30$")
        ax.set_title(c); ax.set_xlabel("degradation level d")
    axes[0].set_ylabel("confidence / failure rate"); axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/fig2_confidence_decay.png", dpi=200); plt.close(fig)


def fig3(df, oof, out):
    ff = (df[df.failure_flag == 1].groupby(["image_name", "weather_type", "distance_zone"])
          .degradation_step.min().reset_index())
    risk = oof.merge(df[["image_name", "degradation_step", "distance_zone"]].drop_duplicates(),
                     on=["image_name", "degradation_step"])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    z = ff.groupby("distance_zone").degradation_step.mean().reindex(ZONES)
    ax[0].bar(ZONES, z.values, color="#4C72B0"); ax[0].set_title("(a) mean first-failure step by zone")
    w = ff.groupby("weather_type").degradation_step.mean().reindex(CONDS)
    ax[1].bar(CONDS, w.values, color=[COLORS[c] for c in CONDS]); ax[1].set_title("(b) mean first-failure step by weather")
    m = risk.groupby(["weather_type", "distance_zone"]).oof_risk.mean().unstack().reindex(index=CONDS, columns=ZONES)
    im = ax[2].imshow(m.values, cmap="viridis")
    ax[2].set_xticks(range(4), ZONES); ax[2].set_yticks(range(4), CONDS)
    for i in range(4):
        for j in range(4):
            ax[2].text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", color="w")
    fig.colorbar(im, ax=ax[2]); ax[2].set_title("(c) mean risk score per cell")
    fig.tight_layout(); fig.savefig(f"{out}/fig3_zone_weather.png", dpi=200); plt.close(fig)


def fig4(res, out):
    runs, lowo = pd.read_csv(f"{res}/01_main_runs.csv"), pd.read_csv(f"{res}/03_lowo.csv")
    imp = pd.read_csv(f"{res}/06_importance.csv")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    r = runs[runs.seed == 42]
    ax[0].bar(r.fold.astype(str), r.auc, color="#4C72B0"); ax[0].axhline(r.auc.mean(), ls="--", color="k")
    ax[0].set_ylim(r.auc.min() - 0.02, r.auc.max() + 0.01); ax[0].set_title("5-fold AUC (seed 42)"); ax[0].set_xlabel("fold")
    ax[1].bar(lowo.held_out, lowo.auc, color=[COLORS[c] for c in lowo.held_out])
    ax[1].set_ylim(0.5, 1); ax[1].set_title("leave-one-weather-out AUC")
    ax[2].barh(imp.feature[::-1], imp.importance[::-1], color="#55A868"); ax[2].set_title("RF importance (MDI)")
    fig.tight_layout(); fig.savefig(f"{out}/fig4_consolidated.png", dpi=200); plt.close(fig)


def fig5(oof, out):
    y, s = oof.failure_flag.values, oof.oof_risk.values
    t = calibrate(y, s)
    fpr, tpr, thr = roc_curve(y, s); prec, rec, _ = precision_recall_curve(y, s)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "k:")
    ax[0].scatter(t["youden"]["fpr"], t["youden"]["tpr"], color="r", zorder=3,
                  label=f"Youden τ={t['youden']['threshold']:.3f}")
    ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend(); ax[0].set_title("ROC")
    ax[1].plot(rec, prec); ax[1].scatter(t["f1"]["recall"], t["f1"]["precision"], color="r", zorder=3,
                                          label=f"F1-opt τ={t['f1']['threshold']:.3f}")
    ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].legend(); ax[1].set_title("precision-recall")
    keep = np.isfinite(thr) & (thr <= 1)
    ax[2].plot(thr[keep], (tpr - fpr)[keep]); ax[2].axvline(t["youden"]["threshold"], ls="--", color="r")
    ax[2].set_xlabel("threshold"); ax[2].set_ylabel("Youden J"); ax[2].set_title("J(threshold)")
    fig.tight_layout(); fig.savefig(f"{out}/fig5_calibration.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True); ap.add_argument("--results", default="results")
    ap.add_argument("--benchmark"); ap.add_argument("--out", default="figures/out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = trajectories(pd.read_csv(a.table))
    oof = pd.read_csv(f"{a.results}/01_oof_seed42.csv").drop_duplicates(["image_name", "degradation_step"])
    if a.benchmark:
        fig_samples(a.benchmark, a.out)
    fig2(df, a.out); fig3(df, oof, a.out); fig4(a.results, a.out); fig5(oof, a.out)
    print("figures ->", a.out)


if __name__ == "__main__":
    main()
