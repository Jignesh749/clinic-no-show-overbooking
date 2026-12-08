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

**Fairness finding: "fairness through unawareness" isn't enough.** Leaving income out of the model doesn't make it fair. Because no-shows are genuinely higher in low-income areas (transport, shift work), the model **under-estimates risk in quintile 1** by 6.2 points and over-estimates it in quintile 5:

| Income quintile | 1 (lowest) | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Predicted − observed, model without area income (deployed) | **−0.062** | −0.012 | −0.002 | +0.027 | +0.041 |
| Predicted − observed, with area income | −0.020 | +0.008 | −0.003 | +0.007 | −0.002 |

Adding area income cuts the gap from 6.2 to 2.0 points (AUC 0.706 → 0.712). Whether to use it is a governance decision, not a modelling one. The safe pattern documented here: use the risk score to **offer support** (a reminder call, transit info, a time change), never to give someone a worse appointment, and monitor group calibration every month. Full table: `reports/fairness_audit.csv`.

Note: the boosted model was already well calibrated before isotonic calibration (ECE 0.005). The calibration step is kept as a safeguard, and the check is what matters.

## Run it

```bash
pip install -e ".[dev]"
clinic-no-show-overbooking --capacity 20 --value-seen 120 --overtime-cost 200
pytest -q
```

## Tech

Python · scikit-learn (HistGradientBoosting, isotonic calibration) · exact Poisson-binomial convolution · fairness metrics · pytest · GitHub Actions
