"""No-show model, calibration, fairness audit and overbooking policy."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

# income_quintile is deliberately NOT a model input: it is used only to audit outcomes
FEATURES = ["patient_age", "lead_time_days", "prior_no_shows", "prior_visits", "clinic_code", "hour", "weekday",
            "distance_km", "sms_reminder", "new_patient", "winter"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(clinic_code=df.clinic.astype("category").cat.codes)


def fit(train: pd.DataFrame, calibrate: bool = True, features: list[str] = FEATURES):
    base = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
                                          categorical_features=[features.index("clinic_code")], random_state=0)
    if not calibrate:
        return base.fit(train[features], train.no_show)
    return CalibratedClassifierCV(base, method="isotonic", cv=3).fit(train[features], train.no_show)


def group_calibration_gap(df: pd.DataFrame, p: np.ndarray, col: str = "income_quintile") -> dict:
    """Predicted minus observed no-show rate per group (negative = risk under-estimated)."""
    d = df.assign(p=p).groupby(col)
    return (d.p.mean() - d.no_show.mean()).round(3).to_dict()


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    return pd.DataFrame({"pred": p, "obs": y, "bin": q}).groupby("bin").agg(predicted=("pred", "mean"), observed=("obs", "mean"), n=("obs", "size"))


def ece(y, p, bins: int = 10) -> float:
    t = calibration_table(y, p, bins)
    if t.n.sum() == 0:  # constant scores cannot be split into quantile bins: treat them as one bin
        return float(abs(np.mean(p) - np.mean(y)))
    return float((t.n * (t.predicted - t.observed).abs()).sum() / t.n.sum())


def metrics(y, p) -> dict:
    return {"auc": round(roc_auc_score(y, p), 4), "brier": round(brier_score_loss(y, p), 4), "ece": round(ece(y, p), 4)}


def fairness_audit(df: pd.DataFrame, p: np.ndarray, flag_rate: float = 0.15) -> pd.DataFrame:
    """Who gets flagged as 'high risk' (e.g. for double-booking or a reminder call), and is the model
    equally accurate for each group? Flagging must not become a penalty, so the recommended action
    for flagged patients is extra support (call, transit info), not a worse appointment."""
    thr = np.quantile(p, 1 - flag_rate)
    d = df.assign(p=p, flagged=p >= thr, age_band=pd.cut(df.patient_age, [0, 17, 34, 64, 120], labels=["<18", "18-34", "35-64", "65+"]))
    rows = []
    for col in ["income_quintile", "age_band"]:
        for g, x in d.groupby(col, observed=True):
            rows.append({"attribute": col, "group": str(g), "n": len(x), "observed_no_show": x.no_show.mean(),
                         "mean_predicted": x.p.mean(), "flag_rate": x.flagged.mean(),
                         "tpr": x.loc[x.no_show == 1, "flagged"].mean(), "fpr": x.loc[x.no_show == 0, "flagged"].mean(),
                         "auc": roc_auc_score(x.no_show, x.p) if x.no_show.nunique() > 1 else np.nan})
    return pd.DataFrame(rows).round(3)


def monthly_calibration_monitor(df: pd.DataFrame, p: np.ndarray, date_col: str = "appointment_date",
                                group_col: str = "income_quintile", tol: float = 0.05, min_group: int = 200) -> pd.DataFrame:
    """The monthly check a deployed no-show model needs: overall calibration plus the predicted-minus-observed
    gap for each audit group. A month alerts when any group with at least `min_group` appointments is off by
    more than `tol` (5 points by default), the size of error that would change who gets a reminder call."""
    d = df.assign(p=p, month=df[date_col].dt.to_period("M").astype(str))
    rows = []
    for month, x in d.groupby("month"):
        g = x.groupby(group_col).agg(pred=("p", "mean"), obs=("no_show", "mean"), n=("p", "size"))
        g = g[g.n >= min_group]
        gap = (g.pred - g.obs)
        worst = gap.abs().idxmax() if len(gap) else None
        rows.append({"month": month, "n": len(x), "observed_no_show": round(float(x.no_show.mean()), 3),
                     "mean_predicted": round(float(x.p.mean()), 3), "ece": round(ece(x.no_show.to_numpy(), x.p.to_numpy()), 3),
                     "worst_group": worst, "worst_gap": round(float(gap[worst]), 3) if worst is not None else np.nan,
                     "alert": bool(worst is not None and abs(gap[worst]) > tol)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- overbooking
def show_distribution(p_show: np.ndarray) -> np.ndarray:
    """Exact Poisson-binomial distribution of the number of patients who show up."""
    dist = np.array([1.0])
    for p in p_show:
        dist = np.convolve(dist, [1 - p, p])
    return dist


def expected_value(p_show: np.ndarray, capacity: int, value_seen: float, overtime_cost: float) -> float:
    dist = show_distribution(p_show)
    k = np.arange(len(dist))
    return float((dist * (np.minimum(k, capacity) * value_seen - np.maximum(k - capacity, 0) * overtime_cost)).sum())


def overtime_probability(p_show: np.ndarray, capacity: int) -> float:
    """P(more patients show up than there are slots), from the exact Poisson-binomial distribution."""
    return float(show_distribution(p_show)[capacity + 1:].sum())


def choose_overbook(base_p_show: np.ndarray, waitlist_p_show: np.ndarray, capacity: int, value_seen: float,
                    overtime_cost: float, max_extra: int = 6, max_overtime_prob: float | None = None) -> int:
    """Add waitlist patients one at a time while the expected value of the session rises.

    With `max_overtime_prob` set, a booking level is only allowed if the chance that the session runs over
    capacity stays at or below that limit (a chance constraint). Clinics often care more about "how often does
    the clinic run late" than about the average, and this turns that into an explicit, auditable setting."""
    best_k, best_v = 0, expected_value(base_p_show, capacity, value_seen, overtime_cost)
    for k in range(1, max_extra + 1):
        p_show = np.concatenate([base_p_show, waitlist_p_show[:k]])
        if max_overtime_prob is not None and overtime_probability(p_show, capacity) > max_overtime_prob:
            break  # adding more patients only raises the overtime risk further
        v = expected_value(p_show, capacity, value_seen, overtime_cost)
        if v > best_v:
            best_k, best_v = k, v
    return best_k
