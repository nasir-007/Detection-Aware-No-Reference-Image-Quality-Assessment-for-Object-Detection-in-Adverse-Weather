"""tau_soft sensitivity (Section IV-D): relabel failure = no detection OR 0 < conf_max < tau for
tau in {0.20, 0.25, 0.30, 0.35, 0.40}; RF, image-level GroupKFold(5), seed 42, mean +/- std
(ddof = 0) of AUC and AP over folds."""
import pandas as pd

from common import parser, save

from src.evaluation.cv import run_groupkfold
from src.evaluation.data import FEATURES, LABEL, load_corpus

TAUS = (0.20, 0.25, 0.30, 0.35, 0.40)


def main():
    a = parser(__doc__).parse_args()
    df = load_corpus(a.table)
    rows = []
    for tau in TAUS:
        d = df.assign(**{LABEL: ((df.confidence_max == 0) | (df.confidence_max < tau)).astype(int)})
        r, _ = run_groupkfold(d, FEATURES, seed=42)
        rows.append({"tau_soft": tau, "failure_rate_%": 100 * d[LABEL].mean(),
                     "auc": r.auc.mean(), "auc_std": r.auc.std(ddof=0),
                     "ap": r.ap.mean(), "ap_std": r.ap.std(ddof=0)})
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    save(t, a.out, "12_tau_soft.csv")


if __name__ == "__main__":
    main()
