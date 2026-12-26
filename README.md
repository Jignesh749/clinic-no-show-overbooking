# Clinic No-Show Prediction, Overbooking & Fairness Audit

Predicts which outpatient appointments will be missed, uses the **probabilities** (not just a yes/no flag) to decide how many waitlist patients to book into each clinic session, and audits whether the model treats patient groups fairly.

## The problem

Missed appointments waste roughly one slot in six in outpatient clinics, while patients wait weeks for access. Clinics respond with blunt rules: "double-book anyone who missed before" or "always book two extra". Those rules either leave slots empty or cause overtime and long waits. A good policy needs a **calibrated** probability for every booked patient, an exact model of how many will actually show up, and evidence that the model doesn't quietly disadvantage vulnerable groups.

## Approach

| Part | Detail |
|---|---|
| Data | 60,000 synthetic appointments across five clinic types: lead time, prior no-shows/visits, age, distance, SMS reminder, new patient, time slot, season. Neighbourhood income quintile (from postal code) is kept **for auditing only** |
| Model | Gradient boosting with isotonic calibration, trained on the first 15 months and tested on the following ones (time-based split, no leakage) |
| Overbooking | For each session, compute the exact **Poisson-binomial** distribution of how many booked patients will show, using each patient's own probability. Add waitlist patients one at a time while expected value (visit value minus overtime cost) still rises |
| Fairness audit | Flag rate, true/false-positive rate, AUC and calibration by income quintile and age band |

## Results (14,582 test appointments, 17% no-show)

**Prediction**

| | AUC | Brier | Calibration error (ECE) |
|---|---|---|---|
| Rule: prior no-show | 0.587 | 0.174 | 0.078 |
| **Model** | **0.706** | **0.129** | **0.007** |

**Booking policy** (3,000 simulated 20-slot sessions; visit value $120, overtime cost $200 per patient over capacity)

| Policy | Extra booked | Patients seen | Idle slots | Overtime patients | Value / session |
|---|---|---|---|---|---|
| No overbooking | 0 | 16.64 | 3.36 | 0 | $1,997 |
| Flat +2 | 2 | 18.18 | 1.82 | 0.12 | $2,158 |
| **Model-based** | 3.2 (varies by session) | **18.90** | **1.10** | 0.37 | **$2,195** |

That's **2,260 more patients seen per 1,000 sessions** than not overbooking, with overtime held to about one extra patient every three sessions. The model books more extras when the session is full of high-risk appointments and fewer when it isn't.

**Is the gain real?** All three policies run on the same 3,000 sessions, so the per-session differences are paired and bootstrapped (95% interval):

| Comparison | Value / session | 95% CI | Sessions better / worse |
|---|---|---|---|
| Model-based vs no overbooking | +$197 | $189 to $205 | 86% / 13% |
| Model-based vs flat +2 | **+$37** | **$31 to $43** | 56% / 21% |

The edge over a flat +2 rule is small but clearly above zero. It is an average, though: in about one session in five the model's choice does worse than +2, usually because it booked an extra patient into a session where everyone turned up.

**Capping the risk of running late.** Maximising expected value lets a quarter of sessions run over capacity. Clinic managers usually think in "how often do we run late", so the policy now takes an optional chance constraint: add a waitlist patient only if the exact Poisson-binomial probability of more shows than slots stays at or below a cap.

| Policy | Extra booked | Patients seen | Sessions that run over: predicted | observed | Value / session | vs flat +2 (95% CI) | Sessions worse than +2 |
|---|---|---|---|---|---|---|---|
| Flat +2 | 2 | 18.18 | 9.6% | 9.8% | $2,158 | – | – |
| Model, overtime risk ≤ 10% | 1.6 | 17.92 | 5.4% | 6.3% | $2,135 | −$23 (−$26 to −$20) | 30% |
| **Model, overtime risk ≤ 20%** | 2.4 | 18.42 | 12.9% | 12.6% | $2,176 | **+$19 ($16 to $22)** | **8%** |
| Model, expected value only | 3.2 | 18.90 | 25.3% | 24.6% | $2,195 | +$37 ($31 to $43) | 21% |

Two things come out of this. First, the predicted overtime rates match what happens in simulation to within a point, which is the real test of the calibrated probabilities: the risk number can be trusted as a setting. Second, the 20% cap keeps about half of the model's gain over +2 while halving how often the clinic runs late and cutting the sessions where it does worse than +2 from 21% to 8%. The 10% cap runs late less often than +2 but sees fewer patients, so it only makes sense where overtime is much costlier than $200 a patient. Which cap to use is a clinic decision; the code makes it one explicit number.

**Fairness finding: "fairness through unawareness" isn't enough.** Leaving income out of the model doesn't make it fair. Because no-shows are genuinely higher in low-income areas (transport, shift work), the model **under-estimates risk in quintile 1** by 6.2 points and over-estimates it in quintile 5:

| Income quintile | 1 (lowest) | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Predicted − observed, model without area income (deployed) | **−0.062** | −0.012 | −0.002 | +0.027 | +0.041 |
| Predicted − observed, with area income | −0.020 | +0.008 | −0.003 | +0.007 | −0.002 |

Adding area income cuts the gap from 6.2 to 2.0 points (AUC 0.706 → 0.712). Whether to use it is a governance decision, not a modelling one. The safe pattern documented here: use the risk score to **offer support** (a reminder call, transit info, a time change), never to give someone a worse appointment, and monitor group calibration every month. Full table: `reports/fairness_audit.csv`.

**Monthly calibration monitor** (`reports/monthly_calibration_monitor.csv`). Each month it checks overall ECE and the predicted-minus-observed gap per income quintile, and alerts when any quintile with at least 200 appointments is off by more than 5 points:

| Month | Appointments | Overall ECE | Worst quintile | Gap | Alert |
|---|---|---|---|---|---|
| 2026-04 | 2,476 | 0.017 | 1 | −0.088 | **yes** |
| 2026-05 | 3,173 | 0.018 | 1 | −0.056 | **yes** |
| 2026-06 | 3,067 | 0.015 | 5 | +0.050 | no |
| 2026-07 | 3,113 | 0.016 | 5 | +0.068 | **yes** |
| 2026-08 | 2,753 | 0.017 | 1 | −0.086 | **yes** |

Overall calibration looks fine every month (ECE ≤ 0.018), so a dashboard that tracks only overall ECE would never flag anything. The per-group check alerts in 4 of 5 months. The group check is what catches the problem.

Note: the boosted model was already well calibrated before isotonic calibration (ECE 0.005). The calibration step is kept as a safeguard, and the check is what matters.

## Run it

```bash
pip install -e ".[dev]"
clinic-no-show-overbooking --capacity 20 --value-seen 120 --overtime-cost 200
pytest -q
```

## Tech

Python · scikit-learn (HistGradientBoosting, isotonic calibration) · exact Poisson-binomial convolution · chance-constrained overbooking · paired bootstrap · fairness metrics and monthly group-calibration monitoring · pytest · GitHub Actions
