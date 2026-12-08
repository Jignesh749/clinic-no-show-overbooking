"""Train on the first 15 months, test on the rest; simulate clinic sessions under three booking policies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import generate
from .model import FEATURES, choose_overbook, fairness_audit, fit, group_calibration_gap, metrics, prepare


def simulate_sessions(test: pd.DataFrame, p: np.ndarray, capacity: int, value_seen: float, overtime_cost: float,
                      n_sessions: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(test))
    y = test.no_show.to_numpy()
    rows = []
    for s in range(n_sessions):
        booked = rng.choice(idx, capacity + 6, replace=False)   # first `capacity` are the booked list, rest = waitlist
        base, wait = booked[:capacity], booked[capacity:]
        extras = {"no_overbooking": 0, "flat_plus_2": 2,
                  "model_based": choose_overbook(1 - p[base], 1 - p[wait], capacity, value_seen, overtime_cost)}
        for name, k in extras.items():
            group = np.concatenate([base, wait[:k]])
            shows = int((1 - y[group]).sum())
            seen, over = min(shows, capacity), max(shows - capacity, 0)
            rows.append({"policy": name, "extra_booked": k, "seen": seen, "idle_slots": capacity - seen, "overtime_patients": over,
                         "value": seen * value_seen - over * overtime_cost})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=60_000)
    ap.add_argument("--capacity", type=int, default=20, help="appointment slots per clinic session")
    ap.add_argument("--value-seen", type=float, default=120.0, help="value of a completed visit (OHIP billing / access)")
    ap.add_argument("--overtime-cost", type=float, default=200.0, help="cost of each patient beyond capacity (overtime, wait)")
    ap.add_argument("--sessions", type=int, default=3000)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    df = prepare(generate(a.n))
    cut = df.appointment_date.min() + pd.DateOffset(months=15)
    train, test = df[df.appointment_date < cut], df[df.appointment_date >= cut].reset_index(drop=True)

    raw = fit(train, calibrate=False)
    cal = fit(train, calibrate=True)
    p_raw = raw.predict_proba(test[FEATURES])[:, 1]
    p = cal.predict_proba(test[FEATURES])[:, 1]
    # simple rule many clinics use: flag anyone with a prior no-show
    rule = (test.prior_no_shows > 0).astype(float) * 0.5 + 0.1

    sims = simulate_sessions(test, p, a.capacity, a.value_seen, a.overtime_cost, a.sessions)
    pol = sims.groupby("policy").agg(avg_extra_booked=("extra_booked", "mean"), patients_seen=("seen", "mean"),
                                     idle_slots=("idle_slots", "mean"), overtime_patients=("overtime_patients", "mean"),
                                     value_per_session=("value", "mean")).round(2).loc[["no_overbooking", "flat_plus_2", "model_based"]]
    audit = fairness_audit(test, p)
    with_area = FEATURES + ["income_quintile"]
    p_area = fit(train, calibrate=False, features=with_area).predict_proba(test[with_area])[:, 1]
    report = {
        "test_appointments": len(test), "test_no_show_rate": round(float(test.no_show.mean()), 4),
        "model_uncalibrated": metrics(test.no_show, p_raw), "model_calibrated": metrics(test.no_show, p),
        "prior_no_show_rule": metrics(test.no_show, rule),
        "calibration_gap_by_income_quintile": {
            "without_area_income (deployed)": group_calibration_gap(test, p),
            "with_area_income": group_calibration_gap(test, p_area),
            "auc_with_area_income": round(float(metrics(test.no_show, p_area)["auc"]), 4)},
        "policies_per_session": pol.reset_index().to_dict(orient="records"),
        "extra_visits_per_1000_sessions_vs_none": round(float((pol.loc["model_based", "patients_seen"] - pol.loc["no_overbooking", "patients_seen"]) * 1000), 0),
    }
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    audit.to_csv(out / "fairness_audit.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    print("\nFairness audit (top 15% flagged):\n", audit.to_string(index=False))


if __name__ == "__main__":
    main()
