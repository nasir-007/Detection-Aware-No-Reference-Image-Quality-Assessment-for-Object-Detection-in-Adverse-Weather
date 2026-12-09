"""Feature importance (Table tab:importance): RF MDI, averaged over the seed-42 fold models."""
from common import parser, save

from src.evaluation.data import FEATURES, load_corpus
from src.evaluation.importance import mdi_importance


def main():
    a = parser(__doc__).parse_args()
    t = mdi_importance(load_corpus(a.table), FEATURES)
    print(t.round(3).to_string(index=False))
    save(t, a.out, "05_importance.csv")


if __name__ == "__main__":
    main()
