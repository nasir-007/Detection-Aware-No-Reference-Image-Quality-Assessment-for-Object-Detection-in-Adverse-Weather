"""Pre-detector risk gating and safe-mode escalation (Algorithm alg:riskgate, Section VI).

Uses seed-42 out-of-fold scores (01_oof_seed42.csv).
Gate: a frame with risk >= tau is flagged and the detector is skipped. Reported per tau:
  share of frames skipped, and share of true failures flagged (recall).
Escalation: each image's trajectory is walked in step order; safe mode fires at the first step
where K consecutive frames have risk >= tau. For K in {3, 5, 10}: share of trajectories that
fire, lead = (first true failure step) - (firing step), median lead, and the share of firings
that precede the first failure.
"""
import numpy as np
import pandas as pd

from common import parser, save


def first_run(flags, k):
    c = 0
    for i, f in enumerate(flags):
        c = c + 1 if f else 0
        if c >= k:
            return i
    return None


def main():
    ap = parser(__doc__, table=False)
    ap.add_argument("--oof", default="results/01_oof_seed42.csv")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.30, 0.426])
    ap.add_argument("--escalation-tau", type=float, default=0.426)
    a = ap.parse_args()
    d = pd.read_csv(a.oof)
    y, r = d.failure_flag.values, d.oof_risk.values

    gate = pd.DataFrame([{"tau": t, "skipped_share": (r >= t).mean(),
                          "failures_flagged": ((r >= t) & (y == 1)).sum() / y.sum()} for t in a.taus])
    print(gate.round(4).to_string(index=False))
    save(gate, a.out, "07b_gate.csv")

    esc = []
    for k in (3, 5, 10):
        fired, leads = 0, []
        n_traj = 0
        for (_, _), g in d.groupby(["image_name", "weather_type"], sort=False):
            g = g.drop_duplicates("degradation_step").sort_values("degradation_step")
            n_traj += 1
            i = first_run(g.oof_risk.values >= a.escalation_tau, k)
            if i is None:
                continue
            fired += 1
            fail = np.flatnonzero(g.failure_flag.values == 1)
            if len(fail):
                leads.append(g.degradation_step.values[fail[0]] - g.degradation_step.values[i])
        leads = np.array(leads)
        esc.append({"K": k, "tau": a.escalation_tau, "fired_share": fired / n_traj,
                    "median_lead_steps": float(np.median(leads)) if len(leads) else np.nan,
                    "share_before_failure": float((leads > 0).mean()) if len(leads) else np.nan})
    esc = pd.DataFrame(esc)
    print(esc.round(4).to_string(index=False))
    save(esc, a.out, "07b_escalation.csv")


if __name__ == "__main__":
    main()
