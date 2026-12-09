"""Exploratory check on naturally degraded IDD-AW frames (Section VI, IDD-AW).

1. Freeze the RF: fit MinMax + RF (200 / 8 / balanced / seed 42) on the whole experimental table;
   the Youden threshold comes from seed-42 image-level GroupKFold OOF scores on that table.
2. Sample 999 frames from IDD-AW train+val, conditions FOG / RAIN / LOWLIGHT (SNOW is outside the
   four trained conditions): equal quota per condition (333), frames spread evenly within
   sequences, seed 0.
3. Remove near-duplicates of training images: pHash (8x8 DCT of 32x32) or dHash (9x8) Hamming
   distance <= 6 to any training image or its mirror.
4. Label each frame with YOLOv11n (conf 0.20): failure = no detection or max confidence < 0.30.
5. One-shot evaluation, no retraining or re-thresholding: AUC of the frozen score, raw BRISQUE
   and raw NIQE (pyiqa), pooled and per condition; sequence-level bootstrap 95% CI
   (2,000 resamples, seed 0). AUC is not reported for a group with < 20 samples in a class;
   the sequence CI is not reported with < 10 sequences.
"""
import glob
import os

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

from common import parser, save

from src.evaluation.bootstrap import image_bootstrap
from src.evaluation.cv import run_groupkfold
from src.evaluation.data import FEATURES, LABEL, load_corpus
from src.features import add_composite_features, compute_base_features
from src.models import make_rf

COND_MAP = {"FOG": "Fog", "RAIN": "Rain", "LOWLIGHT": "LowLight"}
N_TOTAL, T_DUP, N_BOOT, MIN_CLASS, MIN_SEQ = 999, 6, 2000, 20, 10
IMG_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".PNG")


def freeze(df):
    _, oof = run_groupkfold(df, FEATURES, seed=42)
    fpr, tpr, thr = roc_curve(df[LABEL].values, oof)
    sc = MinMaxScaler().fit(df[FEATURES].values)
    rf = make_rf(42).fit(sc.transform(df[FEATURES].values), df[LABEL].values)
    return {"scaler": sc, "rf": rf, "threshold": float(thr[np.argmax(tpr - fpr)])}


def sample_frames(root):
    rows = []
    for split in ("train", "val"):
        for d, cond in COND_MAP.items():
            for seq_dir in sorted(glob.glob(f"{root}/{split}/{d}/rgb/*/")):
                seq = os.path.basename(os.path.normpath(seq_dir))
                rows += [dict(path=os.path.join(seq_dir, f), weather_type=cond, seq=f"{split}/{d}/{seq}", frame=f)
                         for f in sorted(os.listdir(seq_dir)) if f.endswith(IMG_EXT)]
    A, rng, picked = pd.DataFrame(rows), np.random.default_rng(0), []
    quota = N_TOTAL // len(COND_MAP)
    for _, g in A.groupby("weather_type"):
        seqs = list(g.seq.unique()); rng.shuffle(seqs); n_c = min(quota, len(g))
        for k in range(1, 1000):
            sel = pd.concat([fr.iloc[np.unique(np.linspace(0, len(fr) - 1, min(k, len(fr))).round().astype(int))]
                             for fr in (g[g.seq == s].sort_values("frame") for s in seqs)])
            if len(sel) >= n_c:
                break
        picked.append(sel.sample(n_c, random_state=0))
    return pd.concat(picked).reset_index(drop=True)


def hashes(path, flips):
    g = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    out = []
    for im in ([g, cv2.flip(g, 1)] if flips else [g]) if g is not None else []:
        d = cv2.dct(cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()
        t = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
        out.append((d > np.median(d[1:]), (t[:, 1:] > t[:, :-1]).ravel()))
    return out


def drop_near_duplicates(S, train_paths):
    tp, td = [], []
    for p in tqdm(train_paths, desc="hash train"):
        for a, b in hashes(p, True):
            tp.append(a); td.append(b)
    tp, td = np.array(tp), np.array(td)
    keep = []
    for p in tqdm(S.path, desc="hash natural"):
        h = hashes(p, False)
        keep.append(bool(h) and (tp != h[0][0]).sum(1).min() > T_DUP and (td != h[0][1]).sum(1).min() > T_DUP)
    return S[np.array(keep)].reset_index(drop=True)


def report(method, cond, y, s, seq):
    r = dict(method=method, condition=cond, n=len(y), n_sequences=len(set(seq)), n_fail=int(y.sum()))
    if y.sum() < MIN_CLASS or (1 - y).sum() < MIN_CLASS:
        return {**r, "note": f"AUC not reported: <{MIN_CLASS} in a class"}
    r["auc"] = roc_auc_score(y, s)
    if r["n_sequences"] >= MIN_SEQ:
        r["ci_seq"] = image_bootstrap(lambda ii: roc_auc_score(y[ii], s[ii]), seq, N_BOOT, 0)
    return r


def main():
    ap = parser(__doc__)
    ap.add_argument("--benchmark", required=True, help="training images (for the overlap audit)")
    ap.add_argument("--iddaw", required=True, help="IDD-AW root (folder holding train/ and val/)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M = freeze(load_corpus(a.table))
    joblib.dump(M, os.path.join(a.out, "11_frozen_rf.joblib"))
    S = drop_near_duplicates(sample_frames(a.iddaw),
                             sorted(glob.glob(os.path.join(a.benchmark, "*", "images", "*"))))
    print(f"{len(S)} frames from {S.seq.nunique()} sequences after near-duplicate removal")

    import pyiqa
    import torch
    from ultralytics import YOLO
    yolo = YOLO("yolo11n.pt")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mb, mn = pyiqa.create_metric("brisque", device=dev), pyiqa.create_metric("niqe", device=dev)
    rows = []
    for p in tqdm(S.path, desc="features"):
        img = cv2.imread(p)
        b = yolo(img, conf=0.20, verbose=False)[0].boxes
        rows.append({**compute_base_features(img), "confidence_max": float(b.conf.max()) if len(b) else 0.0,
                     "bbox_count": len(b), "BRISQUE": float(mb(p)), "NIQE": float(mn(p))})
    T = pd.concat([S, add_composite_features(pd.DataFrame(rows))], axis=1)
    T["y"] = ((T.bbox_count == 0) | (T.confidence_max < 0.30)).astype(int)
    T["DRS-RF (frozen)"] = M["rf"].predict_proba(M["scaler"].transform(T[FEATURES].values))[:, 1]
    save(T, a.out, "11_iddaw_frames.csv")

    out = []
    for m in ("DRS-RF (frozen)", "BRISQUE", "NIQE"):
        out.append(report(m, "ALL", T.y.values, T[m].values, T.seq.values))
        for c, g in T.groupby("weather_type"):
            out.append(report(m, c, g.y.values, g[m].values, g.seq.values))
    R = pd.DataFrame(out)
    print(f"frozen Youden threshold = {M['threshold']:.3f}")
    print(R.to_string(index=False))
    save(R, a.out, "11_iddaw_report.csv")


if __name__ == "__main__":
    main()
