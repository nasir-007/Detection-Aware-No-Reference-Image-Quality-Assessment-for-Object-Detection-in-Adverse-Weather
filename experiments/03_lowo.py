"""Leave-one-weather-out (Table tab:loo): RF seed 42, scaler fitted on the three training conditions."""
from common import parser, save

from src.evaluation.data import FEATURES, describe, load_corpus
from src.evaluation.lowo import run_lowo


def main():
    a = parser(__doc__).parse_args()
    df = load_corpus(a.table)
    print(describe(df))
    t = run_lowo(df, FEATURES, seed=42)
    print(t.round(4).to_string(index=False))
    print(f"Average AUC {t.auc.mean():.4f} | Average AP {t.ap.mean():.4f}")
    save(t, a.out, "03_lowo.csv")


if __name__ == "__main__":
    main()
