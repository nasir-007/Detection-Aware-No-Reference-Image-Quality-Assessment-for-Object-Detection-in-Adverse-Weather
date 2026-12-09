"""Threshold calibration (Table tab:thresholds) from seed-42 out-of-fold scores
(written by 01_main_results.py as 01_oof_seed42.csv)."""
import pandas as pd

from common import parser, save

from src.evaluation.thresholds import calibrate


def main():
    ap = parser(__doc__, table=False)
    ap.add_argument("--oof", default="results/01_oof_seed42.csv")
    a = ap.parse_args()
    d = pd.read_csv(a.oof)
    t = calibrate(d.failure_flag.values, d.oof_risk.values)
    for k, v in t.items():
        print(k, {kk: round(vv, 4) for kk, vv in v.items()})
    save(t, a.out, "06_thresholds.json")


if __name__ == "__main__":
    main()
