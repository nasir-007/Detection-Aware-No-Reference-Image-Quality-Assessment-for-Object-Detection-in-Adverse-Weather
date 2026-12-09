"""Cross-detector transfer (Table tab:cross_arch).

Step 1 (--relabel): run YOLOv8n, Faster R-CNN R50-FPN v2 and RT-DETR-l on the regenerated frames
  of the 8,000-row subsample and store each detector's max confidence and failure label.
Step 2: train the 16-feature RF on YOLOv11n labels only (image-level GroupKFold(5), seed 42) and
  score each test fold against
    * YOLOv11n labels (same-detector reference), and
    * each other detector's absolute label (conf_max < 0.30): fold-mean AUC +/- std (ddof = 0),
      only when the detector has >= 20 positives;
  plus label agreement and Cohen's kappa with YOLOv11n.
  Post-hoc, scale-free (reported next to, not instead of, the absolute labels):
    * quantile label = lowest-confidence rows at the YOLOv11n failure rate; pooled OOF AUC with
      image-level bootstrap 95% CI (300 resamples, seed 0) and fold mean +/- std;
    * Spearman correlation between predicted risk and the other detector's -conf_max.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from tqdm import tqdm

from common import parser, save

from src.baselines.regenerate import degraded_frame
from src.evaluation.bootstrap import image_bootstrap
from src.evaluation.cross_detector import DETECTORS, failure, quantile_label
from src.evaluation.cv import run_groupkfold
from src.evaluation.data import FEATURES, GROUP, LABEL
from src.features import add_composite_features

MIN_POS = 20


def relabel(S, benchmark):
    dets = {k: f() for k, f in DETECTORS.items()}
    conf = {k: [] for k in dets}
    for _, row in tqdm(S.iterrows(), total=len(S)):
        img = degraded_frame(benchmark, row)
        for k, d in dets.items():
            conf[k].append(np.nan if img is None else d.conf_max(img))
    for k in dets:
        S[f"{k}_confidence_max"] = conf[k]
    return S.dropna(subset=[f"{k}_confidence_max" for k in dets]).reset_index(drop=True)


def main():
    ap = parser(__doc__, table=False)
    ap.add_argument("--sample", required=True, help="sampled_with_baselines.csv")
    ap.add_argument("--benchmark", help="needed with --relabel")
    ap.add_argument("--relabel", action="store_true")
    a = ap.parse_args()
    lab = os.path.join(a.out, "10_sample_with_detector_labels.csv")
    if a.relabel:
        S = relabel(pd.read_csv(a.sample), a.benchmark)
        save(S, a.out, os.path.basename(lab))
    S = pd.read_csv(lab)
    if not set(FEATURES) <= set(S.columns):
        S = add_composite_features(S)

    folds, oof = run_groupkfold(S, FEATURES, seed=42)
    fold_id = np.zeros(len(S), int)
    from src.evaluation.cv import folds as split
    for k, _, te in split(S):
        fold_id[te] = k
    y11, g = S[LABEL].values, S[GROUP].values
    rate = y11.mean()
    rows = [{"detector": "yolov11n (training labels)", "failure_rate_%": 100 * rate,
             "auc_abs": folds.auc.mean(), "auc_abs_std": folds.auc.std(ddof=0)}]
    for k in DETECTORS:
        c = S[f"{k}_confidence_max"].values
        ya, yq = failure(c), quantile_label(c, rate)
        r = {"detector": k, "failure_rate_%": 100 * ya.mean(), "positives_abs": int(ya.sum()),
             "agreement_%": 100 * (ya == y11).mean(), "cohen_kappa": cohen_kappa_score(y11, ya)}
        if ya.sum() >= MIN_POS:
            fa = [roc_auc_score(ya[fold_id == f], oof[fold_id == f])
                  for f in range(5) if 0 < ya[fold_id == f].sum() < (fold_id == f).sum()]
            r.update(auc_abs=np.mean(fa), auc_abs_std=np.std(fa))
        r["auc_quantile_pooled"] = roc_auc_score(yq, oof)
        r["auc_quantile_ci"] = image_bootstrap(lambda ii: roc_auc_score(yq[ii], oof[ii]), g)
        fq = [roc_auc_score(yq[fold_id == f], oof[fold_id == f]) for f in range(5)]
        r.update(auc_quantile_fold_mean=np.mean(fq), auc_quantile_fold_std=np.std(fq))
        r["spearman_risk_vs_neg_conf"] = spearmanr(oof, -c).correlation
        r["spearman_ci"] = image_bootstrap(lambda ii: spearmanr(oof[ii], -c[ii]).correlation, g)
        rows.append(r)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))
    save(t, a.out, "10_cross_detector.csv")


if __name__ == "__main__":
    main()
