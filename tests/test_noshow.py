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
