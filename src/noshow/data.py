"""Synthetic outpatient appointments for a multi-clinic Ontario health network."""
from __future__ import annotations

import numpy as np
import pandas as pd

CLINICS = ["Cardiology", "Dermatology", "Physiotherapy", "Family Medicine", "Diabetes Education"]


def generate(n: int = 60_000, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "patient_age": np.clip(rng.normal(48, 19, n), 1, 95).round(),
        "lead_time_days": rng.gamma(1.6, 12, n).round(),
        "prior_no_shows": rng.poisson(0.35, n),
        "prior_visits": rng.poisson(4, n),
        "clinic": rng.choice(CLINICS, n),
        "hour": rng.choice(range(8, 17), n),
        "weekday": rng.choice(range(5), n),
        "distance_km": np.round(rng.gamma(2, 6, n), 1),
        "sms_reminder": rng.binomial(1, 0.7, n),
        "new_patient": rng.binomial(1, 0.25, n),
        "income_quintile": rng.integers(1, 6, n),      # neighbourhood-level, from postal code (audit only)
        "winter": rng.binomial(1, 0.35, n),
    })
    logit = (-2.6 + 0.025 * df.lead_time_days + 0.75 * df.prior_no_shows - 0.04 * df.prior_visits
             - 0.012 * (df.patient_age - 45) + 0.02 * df.distance_km - 0.55 * df.sms_reminder + 0.35 * df.new_patient
             + 0.18 * (3 - df.income_quintile) + 0.25 * df.winter + 0.25 * (df.hour >= 15) + 0.15 * (df.weekday == 0)
             + df.clinic.map({"Cardiology": -0.3, "Dermatology": 0.2, "Physiotherapy": 0.3, "Family Medicine": 0.0, "Diabetes Education": 0.45}))
    df["no_show"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    df["appointment_date"] = pd.Timestamp("2025-01-06") + pd.to_timedelta(np.sort(rng.integers(0, 600, n)), unit="D")
    return df
