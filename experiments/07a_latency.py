"""Computational efficiency (Table tab:latency): CPU time per frame of feature extraction + RF.

Variants (time = features + composites + RF predict_proba, one frame, CPU, single thread):
  full_fft720   16 features on the 720p frame
  full_fft180   as above, but x11 (FFT-SNR) computed on a 180p copy   <- recommended configuration
  no_fft        15 features (x11 dropped)
  top7          the seven highest-importance features, RF 200/8
  top7_light    the same seven features with a smaller RF (--light-trees / --light-depth;
                the paper does not state these values, so they are left as parameters)
  down360/240/180  all 16 features on a downscaled frame; fidelity = Pearson r per feature
                against the 720p values (reported as min / median / max over features)
YOLOv11n CPU latency (conf 0.20, imgsz 640) is measured on the same frames for the speed-up.
AUC for no_fft / top7 / top7_light comes from GroupKFold on the experimental table; full_fft180
and the downscaled variants would need a corpus re-extraction, so no AUC is computed for them.
"""
import glob
import os
import time

import cv2
import numpy as np
import pandas as pd

from common import parser, save

from src.evaluation.cv import run_groupkfold
from src.evaluation.data import FEATURES, LABEL, load_corpus
from src.evaluation.importance import mdi_importance, top_k
from src.features import add_composite_features, compute_base_features
from src.features.base import fft_snr
from src.models import make_rf


def resize_h(img, h):
    return cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)


def feats(img, fft_h=None):
    f = compute_base_features(img)
    if fft_h is not None:
        f["fft_snr"] = round(fft_snr(cv2.cvtColor(resize_h(img, fft_h), cv2.COLOR_BGR2GRAY)), 4)
    return add_composite_features(pd.DataFrame([f]))


def timed(fn, frames, repeats):
    t = []
    for img in frames:
        fn(img)                                  # warm-up
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn(img)
        t.append((time.perf_counter() - t0) / repeats * 1000)
    return float(np.mean(t))


def main():
    ap = parser(__doc__)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--n-frames", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--light-trees", type=int, required=True)
    ap.add_argument("--light-depth", type=int, required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)

    df = load_corpus(a.table)
    top7 = top_k(mdi_importance(df, FEATURES), 7)
    no_fft = [f for f in FEATURES if f != "fft_snr"]
    X, y = df, df[LABEL].values

    def fit(cols, **kw):
        return make_rf(42, n_jobs=1, **kw).fit(X[cols].values, y), cols

    models = {"full": fit(FEATURES), "no_fft": fit(no_fft), "top7": fit(top7),
              "top7_light": fit(top7, n_estimators=a.light_trees, max_depth=a.light_depth)}

    paths = sorted(glob.glob(os.path.join(a.benchmark, "*", "images", "*.jpg")))
    rng = np.random.default_rng(0)
    frames = [resize_h(cv2.imread(p), 720) for p in rng.choice(paths, a.n_frames, replace=False)]

    def pipe(model_key, fft_h=None, down=None):
        m, cols = models[model_key]

        def run(img):
            im = resize_h(img, down) if down else img
            return m.predict_proba(feats(im, fft_h)[cols].values)[:, 1]
        return run

    variants = {"full_fft720": pipe("full"), "full_fft180": pipe("full", fft_h=180),
                "no_fft": pipe("no_fft"), "top7": pipe("top7"), "top7_light": pipe("top7_light"),
                "down360": pipe("full", down=360), "down240": pipe("full", down=240),
                "down180": pipe("full", down=180)}
    rows = [{"variant": k, "ms_per_frame": timed(fn, frames, a.repeats)} for k, fn in variants.items()]

    from ultralytics import YOLO
    yolo = YOLO("yolo11n.pt")
    rows.append({"variant": "yolo11n_cpu", "ms_per_frame": timed(
        lambda im: yolo.predict(im, conf=0.20, imgsz=640, device="cpu", verbose=False), frames, a.repeats)})
    t = pd.DataFrame(rows)
    t["speedup_vs_full"] = t.ms_per_frame.iloc[0] / t.ms_per_frame

    ref = pd.concat([feats(im) for im in frames], ignore_index=True)
    for h in (360, 240, 180):
        low = pd.concat([feats(resize_h(im, h)) for im in frames], ignore_index=True)
        r = pd.Series({f: np.corrcoef(ref[f], low[f])[0, 1] for f in FEATURES})
        t.loc[t.variant == f"down{h}", ["r_min", "r_median", "r_max"]] = [r.min(), r.median(), r.max()]

    for k, cols in (("no_fft", no_fft), ("top7", top7)):
        t.loc[t.variant == k, "auc"] = run_groupkfold(df, cols, 42)[0].auc.mean()
    light = lambda s: make_rf(s, n_estimators=a.light_trees, max_depth=a.light_depth)
    t.loc[t.variant == "top7_light", "auc"] = run_groupkfold(df, top7, 42, light)[0].auc.mean()
    t.loc[t.variant == "full_fft720", "auc"] = run_groupkfold(df, FEATURES, 42)[0].auc.mean()
    print(t.round(4).to_string(index=False))
    save(t, a.out, "07a_latency.csv")


if __name__ == "__main__":
    main()
