# Changelog

## 2026-12-26
- Overbooking can now cap the risk of running over capacity (`choose_overbook(..., max_overtime_prob=...)`), using the exact Poisson-binomial tail. The simulation adds 10% and 20% capped policies and reports predicted vs observed overtime rates. They agree to within about a point (EV-only policy: 25.3% predicted, 24.6% observed). The 20% cap beats flat +2 by $19 per session ($16 to $22) and does worse than it in 8% of sessions, against 21% for the uncapped policy. Existing results are unchanged.

## 2026-12-19
- New monthly calibration monitor (`reports/monthly_calibration_monitor.csv`). It tracks overall ECE and the predicted-minus-observed gap per income quintile, and alerts above 5 points. On the test months overall ECE stays at or below 0.018, but the group check alerts in 4 of 5 months.
- Booking-policy comparison now reports paired-bootstrap 95% intervals: model-based beats flat +2 by $37 per session ($31 to $43), and does worse in 21% of sessions.
- `ece()` now handles constant scores (one bin) and no longer divides by zero.
- Results re-checked on scikit-learn 1.10, where CalibratedClassifierCV now prefers `predict_proba`. Headline numbers are unchanged.
- scikit-learn `FutureWarning`s now fail the tests. New CI job on the oldest supported versions (Python 3.10, scikit-learn 1.3.2, pandas 2.0.3).
