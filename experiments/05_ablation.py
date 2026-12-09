"""Ablation (Table tab:ablation and the redundancy / composite analyses of Section VI).

(a) Eight feature-set configurations of Section V-I, RF, image-level GroupKFold(5), seed 42,
    mean +/- std (ddof = 0) over folds. Top-7 / Top-5 are taken from the RF importance ranking
    (src.evaluation.importance) on the same table.
(b) Redundancy: Proposed-16 without blur_score, and without sharpness (same protocol).
(c) Composite contribution on the 8,000-row subsample (--sample), 5 seeds x 5 folds = 25 paired
    runs, Proposed-16 vs Full Base-11, for RF and for LR; paired t-test and Wilcoxon.
"""
import numpy as np
import pandas as pd

from common import parser, save

from src.evaluation.cv import SEEDS, run_groupkfold
from src.evaluation.data import FEATURES, load_corpus
from src.evaluation.importance import mdi_importance, top_k
from src.evaluation.stats import paired
from src.features import BASE_FEATURES, add_composite_features
from src.models import make_lr, make_rf

BASE = list(BASE_FEATURES)


def configs(importance):
    return {
        "Proposed (16)": FEATURES,
        "Without Entropy": [f for f in FEATURES if f != "entropy"],
        "Full Base": BASE,
        "Top 7 Features": top_k(importance, 7),
        "Top 5 Features": top_k(importance, 5),
        "Physics-Based": ["contrast", "edge_density", "coherence", "sharpness", "fft_snr"],  # x2,x7,x10,x3,x11
        "Traditional IQA": ["blur_score", "noise_level", "contrast"],                     # x4,x5,x2
        "New Metrics Only": ["entropy", "coherence", "fft_snr"],                          # x9,x10,x11
    }


def seed42(df, feats):
    r, _ = run_groupkfold(df, feats, seed=42)
    return r.auc.mean(), r.auc.std(ddof=0)


def main():
    ap = parser(__doc__)
    ap.add_argument("--sample", default=None, help="sampled_with_baselines.csv for part (c)")
    a = ap.parse_args()
    df = load_corpus(a.table)

    imp = mdi_importance(df, FEATURES)
    rows = []
    for name, feats in configs(imp).items():
        m, s = seed42(df, feats)
        rows.append({"configuration": name, "n_features": len(feats), "auc": m, "std": s,
                     "features": ",".join(feats)})
    for drop in ("blur_score", "sharpness"):
        m, s = seed42(df, [f for f in FEATURES if f != drop])
        rows.append({"configuration": f"Proposed without {drop}", "n_features": 15, "auc": m, "std": s,
                     "features": f"FEATURES - {drop}"})
    t = pd.DataFrame(rows)
    print(t.drop(columns="features").round(4).to_string(index=False))
    print(f"corr(sharpness, blur_score) = {df.sharpness.corr(df.blur_score):.4f}")
    save(t, a.out, "05_ablation.csv")

    if a.sample:
        S = pd.read_csv(a.sample)
        if not set(FEATURES) <= set(S.columns):
            S = add_composite_features(S)
        out = []
        for model_name, make in (("RF", make_rf), ("LR", make_lr)):
            p16 = np.concatenate([run_groupkfold(S, FEATURES, s, make)[0].auc.values for s in SEEDS])
            b11 = np.concatenate([run_groupkfold(S, BASE, s, make)[0].auc.values for s in SEEDS])
            out.append({"model": model_name, **paired(p16, b11)})
        c = pd.DataFrame(out)
        print("\nProposed-16 vs Full Base-11 on the 8,000-row subsample (25 paired runs):\n",
              c.to_string(index=False))
        save(c, a.out, "05_composites_significance.csv")


if __name__ == "__main__":
    main()
