"""Pairwise Pearson correlation of the 16 features on the experimental table (Section VI,
Correlation and Redundancy Analysis); lists pairs with |r| > 0.7 and 0.5 < |r| <= 0.7."""
import numpy as np

from common import parser, save

from src.evaluation.data import FEATURES, load_corpus


def main():
    a = parser(__doc__).parse_args()
    C = load_corpus(a.table)[FEATURES].corr()
    save(C, a.out, "04_feature_correlation.csv")
    iu = np.triu_indices(len(FEATURES), 1)
    pairs = sorted(((C.values[i, j], FEATURES[i], FEATURES[j]) for i, j in zip(*iu)), key=lambda t: -abs(t[0]))
    for lo, hi, title in ((0.7, 1.01, "|r| > 0.7"), (0.5, 0.7, "0.5 < |r| <= 0.7")):
        print(title)
        for r, f1, f2 in pairs:
            if lo < abs(r) <= hi:
                print(f"  {f1:<16} {f2:<16} r = {r:+.4f}")


if __name__ == "__main__":
    main()
