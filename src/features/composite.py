"""Five physics-motivated composite features (paper Section IV-B, Eqs. vc-ds)."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6
COMPOSITE_FEATURES = ("visual_clarity", "noise_dominance", "edge_quality",
                      "brightness_dev", "detection_score")


def add_composite_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds z1..z5 to a frame holding the 11 base features."""
    out = df.copy()
    out["visual_clarity"] = (out.edge_density * out.contrast * np.log1p(out.sharpness)
                             / (out.blur_score + EPS))                       # z1
    out["noise_dominance"] = out.noise_level / (out.gradient + EPS)          # z2
    out["edge_quality"] = out.edge_density * out.coherence                   # z3
    out["brightness_dev"] = (out.brightness - 128).abs() / 128               # z4
    out["detection_score"] = (out.contrast * out.edge_density * out.coherence
                              / (out.noise_level + EPS))                     # z5
    return out
