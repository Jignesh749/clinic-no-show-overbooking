import numpy as np
from scipy.stats import binom

from noshow.data import generate
from noshow.model import FEATURES, choose_overbook, ece, expected_value, fairness_audit, fit, prepare, show_distribution


def test_income_is_not_a_model_feature():
    assert "income_quintile" not in FEATURES


def test_poisson_binomial_matches_binomial_when_equal():
    d = show_distribution(np.full(10, 0.8))
    assert np.allclose(d, binom.pmf(np.arange(11), 10, 0.8))


def test_no_overbooking_when_everyone_shows():
    assert choose_overbook(np.ones(20), np.ones(6), 20, 120, 200) == 0


def test_overbook_more_when_no_shows_are_likely():
    low = choose_overbook(np.full(20, 0.95), np.full(6, 0.95), 20, 120, 200)
    high = choose_overbook(np.full(20, 0.7), np.full(6, 0.7), 20, 120, 200)
    assert high > low


def test_expected_value_penalises_overtime():
    assert expected_value(np.ones(22), 20, 120, 200) == 20 * 120 - 2 * 200


def test_model_is_calibrated_and_better_than_chance():
    df = prepare(generate(20_000))
    tr, te = df.iloc[:14_000], df.iloc[14_000:]
    p = fit(tr).predict_proba(te[FEATURES])[:, 1]
    assert ece(te.no_show.to_numpy(), p) < 0.03
    audit = fairness_audit(te, p)
    assert set(audit.attribute) == {"income_quintile", "age_band"}
    assert (audit.auc > 0.6).all()


def test_monthly_monitor_alerts_on_group_miscalibration():
    import pandas as pd

    from noshow.model import monthly_calibration_monitor
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({"appointment_date": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 59, n), unit="D"),
                       "income_quintile": rng.integers(1, 3, n)})
    true_p = np.where(df.income_quintile == 1, 0.30, 0.15)
    df["no_show"] = rng.binomial(1, true_p)
    good = monthly_calibration_monitor(df, true_p)
    assert list(good.month) == ["2026-01", "2026-02"] and not good.alert.any()
    biased = monthly_calibration_monitor(df, np.full(n, 0.22))   # one score for everyone: group 1 under-estimated
    assert biased.alert.all() and (biased.worst_gap.abs() > 0.05).all()


def test_paired_uplift_ci():
    import pandas as pd

    from noshow.cli import paired_uplift_ci
    sims = pd.DataFrame({"session": np.repeat(np.arange(500), 2), "policy": ["a", "b"] * 500,
                         "value": np.ravel([[10.0 + i % 3, 5.0] for i in range(500)])})
    r = paired_uplift_ci(sims, "a", "b")
    assert r["ci95"][0] <= r["mean"] <= r["ci95"][1] and r["mean"] > 5 and r["share_of_sessions_better"] == 1.0


def test_ece_handles_constant_scores():
    y = np.array([0, 0, 0, 1])
    assert abs(ece(y, np.full(4, 0.5)) - 0.25) < 1e-12


def test_overtime_probability_matches_binomial_tail():
    from noshow.model import overtime_probability
    assert abs(overtime_probability(np.full(22, 0.8), 20) - binom.sf(20, 22, 0.8)) < 1e-12
    assert overtime_probability(np.full(20, 1.0), 20) == 0.0


def test_overtime_cap_limits_risk_and_never_books_more_than_unconstrained():
    from noshow.model import overtime_probability
    rng = np.random.default_rng(1)
    for _ in range(50):
        base, wait = rng.uniform(0.6, 0.95, 20), rng.uniform(0.6, 0.95, 6)
        free = choose_overbook(base, wait, 20, 120, 200)
        for cap in (0.05, 0.1, 0.2):
            k = choose_overbook(base, wait, 20, 120, 200, max_overtime_prob=cap)
            assert k <= free
            assert k == 0 or overtime_probability(np.concatenate([base, wait[:k]]), 20) <= cap
