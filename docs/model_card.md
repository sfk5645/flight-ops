# Model cards

Flight Ops has two delay models. Both are LightGBM quantile models. Each one predicts a middle guess (P50) and a range (P10 to P90) that should contain the real answer about 80% of the time.

| | Pre-departure | In-flight |
|---|---|---|
| Registered name (MLflow on DagsHub) | `predep-delay` | `inflight-landing` |
| Champion | version 6 (since Dec 27, 2026) | version 4 (since Dec 27, 2026) |
| Predicts | Minutes late at arrival, 1 hour before scheduled departure | Minutes until a plane in the air lands |
| Covers | US domestic flights of the airlines that report to BTS | Every tracked plane flying to a US airport in BTS |
| Typical error (P50 MAE), test period | **22.1 min** (Aug–Oct 2026) | **6.5 min** (Dec 2–7, 2026; 3.1 in the last 15 min) |
| Typical error, live | not graded live (BTS publishes ~2 months late); live inputs cost +0.3 min (`docs/predep_skew.md`) | **6.5 min** over 8.3M live predictions, Dec 10–26 |
| Range contains the answer | 78.8% | 79.5% test, 79.4% live |

Test numbers are on periods the model never saw while training.

---

## Pre-departure: `predep-delay` v6

### What it does

Given a flight's carrier, route and scheduled times (entered by the user from their booking), it predicts the arrival delay in minutes (`arr_delay_min`; negative means early). The prediction moment is 1 hour before scheduled departure. Cancelled and diverted flights are excluded.

### Data

- **Labels:** BTS On-Time Performance (`ArrDelay`), the latest 24 published months (Nov 2024 to Oct 2026).
- **Split by month, never random:**

| Part | Months | Flights |
|---|---|---|
| Train | Jan 2025 – Apr 2026 | 9.08M |
| Validate (early stopping, range calibration) | May – Jul 2026 | 1.81M |
| Test (final score) | Aug – Oct 2026 | 1.78M |

  Training starts in Jan 2025 because the delay-history inputs need 3 published months behind them. Each new BTS month moves the whole split forward one month (`flows/monthly_refresh.py`).
- **Inputs (51), from `gold/training_set`:**

| Group | Examples |
|---|---|
| Flight | carrier, origin, destination, distance, scheduled hours, weekday, month, days to a federal holiday |
| Delay history | route, flight, carrier and airport-hour delays over the latest 1 and 3 published BTS months |
| Airport traffic | takeoffs at the origin and landings at the destination in the last 3 hours, vs normal for that hour |
| Today's lateness | how late takeoffs and landings are running today at both airports and for the carrier |
| Inbound plane | a guess of which flight brings the plane in, whether it has landed, and the turnaround buffer |
| Weather | latest METAR at both airports: flight category, thunderstorm, snow/ice, wind, gusts, change in 3 h |

- **Point-in-time correctness:** every input uses only what would have been known at the prediction moment. Delay history is lagged 3 months, because live BTS is about 3 months behind. A dbt test recomputes 300 sampled rows from scratch. The same test fails when the lag is deliberately broken, which shows it can catch a leak.

### How accurate it is (test months)

| Predictor | P50 error (min) | Within 5 min | Within 15 min | In range | Range width (min) | Pinball |
|---|---|---|---|---|---|---|
| Always 0 min late | 26.65 | | | | | |
| Route + hour history | 25.50 | | | | | |
| Champion before it (v5), same months | 22.09 | | | | | 7.91 |
| **LightGBM v6** | **22.05** | **26.1%** | **63.9%** | **78.8%** | **45.4** | **7.90** |

Errors depend a lot on the months tested: v4, tested on Jun–Aug 2026, scored 25.29 against baselines of 30.05 and 29.19. Compare models on the same months, as the gates do.

**Floor:** even knowing the *actual* departure delay gives an error of about 10 minutes, so a pre-departure error below ~10 is not reachable. Low 20s is a realistic goal.

### Live: training/serving skew

15 of the 51 inputs (traffic, today's lateness, the inbound plane) come from BTS in training but from our own tracking live. On Oct 29–31, 2026 (57,584 flights, a month both BTS and our tracking cover), the live versions cost **0.3 min** of P50 error (18.10 → 18.39) and no range coverage. Details: `docs/predep_skew.md`. The other 36 inputs are computed identically, row for row (`flows/check_predep_inputs.py`).

### Where it is weak

- **Very late flights.** Flights 60+ minutes late are about 10% of flights but about half of all error. The P50 is a median, so it stays cautious; the P90 is where those show up.
- **Inbound plane not seen.** When the guessed inbound plane hasn't been seen by prediction time (about 7% of flights), the error is about 49 min, against 66 for the baseline. That situation is itself a warning sign. Live, tracking has no inbound guess about twice as often as training (11% vs 5%).
- **Thunderstorms.** About 3% of flights, error about 48 min.
- **Evening flights.** Error rises through the day (19 min in the morning, 35 in the evening) as delays pile up.

(Slices measured on v4's test months; the pattern holds for later versions.)

### Common-sense rules

The model is forced to respect three directions (LightGBM monotone constraints on the P50):

| Rule | v6 test result (every sampled row) |
|---|---|
| A thunderstorm at the destination never makes a flight predicted earlier | 0 of 4,929 rows wrong; average +14.9 min |
| A thunderstorm at the origin never makes a flight predicted earlier | 0 of 4,935 rows wrong; average +24.0 min |
| An inbound plane 30 min later never makes a flight predicted earlier | 0 of 4,821 rows wrong; average +6.8 min |

Without these rules (v1), 7.7% of flights got earlier with a destination storm, and 8.7% got earlier with a later inbound plane (worst −24 min). The rules cost 0.06 min of P50 error.

**How they're enforced:** LightGBM can't constrain quantile objectives. So the P50 uses Huber loss (delta 10 min), which can be constrained. P10 and P90 stay quantile models, and each is pulled to the P50 if it crosses it, so the range never breaks the rule either.

---

## In-flight: `inflight-landing` v4

### What it does

Every tracked plane gets a prediction, every 15 minutes in training (every 5 minutes live): how many minutes until wheels-on. No schedule is needed. Adding the destination's usual taxi-in time and the user's scheduled arrival turns this into minutes late.

### Data

- **Positions:** adsb.lol daily history (Oct 22 – Nov 20, 2026) and our own OpenSky collection (Nov 21 on), one point per flight every 15 minutes.
- **Labels:** the landing time our tracking detects. Checked against BTS in `docs/landing_validation.md`: 98.7% of seen landings within 2 minutes.
- **Split by takeoff day, never random:**

| Part | Days | Moments |
|---|---|---|
| Train | Oct 22 – Nov 26 | 6.27M |
| Validate | Nov 27 – Dec 1 | 0.81M |
| Test | Dec 2 – 7 (all OpenSky, the live feed) | 0.97M |

- **Inputs (24):**

| Group | Inputs |
|---|---|
| Flight | carrier, origin, expected destination, destination local hour and weekday |
| Position | altitude, ground speed, vertical rate, distance to destination, heading away from it, distance ÷ speed |
| Progress | minutes flown, whether takeoff was seen, the route's usual air time (BTS, lagged 3 months) and flight count, its remaining part, how many flights land at the destination that hour |
| Destination weather | latest METAR at the expected destination (≥ 10 min old, as live): flight category and its change in 3 h, thunderstorm, snow/ice, wind, gusts, report age |

- **Destination is a guess.** A plane doesn't broadcast where it's going. The destination is the one this callsign most often flew to from this origin over the previous 7 days, using only flights that had already landed. The guess is right 95.5% of the time (98% for US airlines). Flights with no guess get no prediction.
- **Point-in-time correctness:** a dbt test recomputes 300 sampled rows (destination guess, route air time, minutes flown, weather report age). Deliberately breaking the BTS lag makes it fail on 209 of 300 rows.
- **Live parity:** the live input code reproduces the training rows for the same plane at the same moment: 15 of 17 position and progress inputs identical every time, minutes flown differing on 0.06% (`docs/inflight_parity.md`).

### How accurate it is

**Test days** (Dec 2–7):

| Predictor | P50 error (min) | Within 5 min | Within 15 min | In range | Range width (min) | Pinball |
|---|---|---|---|---|---|---|
| Route's usual air time − time flown | 29.4 | 29.8% | | 71.3% | | |
| Champion before it (v3) | 6.93 | 65.2% | | 75.7% | | 2.33 |
| **LightGBM v4** | **6.54** | **67.0%** | **90.6%** | **79.5%** | **12.4** | **2.18** |

**Live, side by side** (shadow mode, Dec 10–26, 8.3M predictions graded against real landings): v4 was better on every one of the 17 days.

| Model | P50 error | Within 5 min | In range | Pinball |
|---|---|---|---|---|
| v3 | 6.84 | 65.7% | 75.1% | 2.30 |
| **v4** | **6.47** | **67.5%** | **79.4%** | **2.13** |

**By minutes left to landing (live, v4 vs v3):**

| Minutes left | P50 error v4 (v3) | Within 5 min v4 | In range v4 (v3) |
|---|---|---|---|
| 0 – 15 | 2.56 (2.67) | 91.9% | 79.9% (77.5%) |
| 15 – 30 | 3.53 (3.63) | 84.2% | 80.3% (77.9%) |
| 30 – 60 | 4.21 (4.39) | 78.8% | 81.2% (78.2%) |
| 60 – 120 | 6.01 (6.38) | 64.1% | 79.1% (74.9%) |
| 120 – 240 | 10.92 (11.49) | 39.4% | 77.0% (70.8%) |
| 240 + | 21.19 (23.03) | 20.3% | 78.4% (64.2%) |

**Range calibration:** the raw range catches too few answers. It is widened using shifts measured on the validation days, separately for each band of predicted minutes left (15/30/60/120/240). One shift for everything would over-cover short horizons and under-cover long ones.

**Destination weather:** for planes heading into a thunderstorm, the error falls from 12.5 to 11.0 min, and the range catches the landing 73% of the time instead of 53%.

### Where it is weak

- **Wrong destination guess** (about 4% of live moments): error about 36 min, against 5.3 when the guess is right.
- **Long flights:** more than 4 hours out, the error is about 21 min live. Winds, routing and oceanic coverage gaps matter more than anything the model sees.
- **Holding and diversions** aren't inputs; the anomaly rules flag them separately.

### Common-sense rules

**A thunderstorm at the destination never makes a landing predicted earlier.** Without a rule, 4.1% of moments with a storm came out earlier (worst −9.4 min). A monotone Huber P50, as in the pre-departure model, cost too much here (6.54 → 7.26). Instead, for a row with a storm, the model also predicts as if there were none and keeps the later of the two (`QuantileModel.floors`). That enforces the rule exactly, with no cost elsewhere, and the gates check it on every sampled row.

The rule "further from the airport means landing later" was tested (v2) and dropped. It made the last 15 minutes worse (2.82 → 4.12 min), because planes often fly away from the runway while lining up to land. Snow has no rule: its effect was noise (47% of rows earlier, by 0.27 min on average).

### Tried and not used

Destination traffic (landings in the last hour vs normal, planes heading there) didn't help (P50 6.32 → 6.35). It stays in the training set for the airport-disruption anomaly rule.

---

## Promotion gates

A new version becomes a challenger only by passing `flows/evaluate_model.py`:

1. It reloads from the registry and reproduces its logged score (±0.01 min).
2. It beats both baselines.
3. Its range contains 75–85% of answers.
4. It beats the champion on pinball loss.
5. None of the 20 biggest airports or carriers is more than 2 min worse than with the champion.
6. Every common-sense rule holds on every sampled row.
7. Its inputs match what the live code sends (MLflow signature).
8. It scores 10,000 rows in under 60 seconds.

**History:**

| Model | Version | Outcome |
|---|---|---|
| Pre-departure | v3 | Failed rule 6: a later inbound plane made 9 of 4,847 flights earlier |
| Pre-departure | v4 | Champion Nov 23 – Dec 9 |
| Pre-departure | v5 | Champion Dec 9 – 27 (one more BTS month) |
| Pre-departure | v6 | Champion since Dec 27 (October's BTS month) |
| In-flight | v2 | Practice run of shadow mode; failed it as expected (last 15 min worse) |
| In-flight | v3 | Champion Nov 23 – Dec 27 |
| In-flight | v4 | Passed gates Dec 9 and 7 days of shadow mode; champion since Dec 27 |

## Retraining and rollback

- **Pre-departure:** monthly, when a new BTS month is published (`flows/monthly_refresh.py`, run on the laptop). It is graded on the newest 3 months, then released by hand.
- **In-flight:** weekly (`.github/workflows/retrain-inflight.yml`, Mondays) once the champion's test days are 14+ days old. A version that passes the gates becomes the challenger and runs in shadow mode for 7 days: scored live, graded against real landings, not shown. It can replace the champion only if it beats it there too (`flows/shadow_check.py`).
- **Release and rollback:** `flows/release.py --model M --version N` moves the `champion` alias (and remembers the previous one); `--rollback` moves it back.

## Monitoring

- **Live accuracy:** every evening, the day's in-flight predictions are graded against the landings tracking saw (`gold/inflight_live_scores`).
- **Drift:** every evening, the day's live in-flight inputs are compared with training (PSI per input, `gold/inflight_drift`). Dec 14–26: no non-weather input above 0.2; weather inputs crossed it on 1–3 stormy days, as weather does.
- **Freshness:** an hourly watchdog emails the owner if any pipeline output goes stale (`flows/watchdog.py`, runbooks in `docs/runbooks/`).

## Intended use and limits

- **Intended use:** a personal, educational tool. It shows an expected delay and a range, not a guarantee.
- **Not for:** operational or safety decisions, or anything commercial.
- **Coverage:** pre-departure covers only the 12 airlines BTS reports. In-flight covers only planes with ADS-B coverage that fly to US airports in BTS.
- **Privacy:** nothing published here identifies an aircraft. No callsigns, transponder codes or tail numbers appear in this repo's docs or in the public MLflow project.

## Data credits

- BTS On-Time Performance (US DOT)
- OpenSky Network (Schäfer et al., IPSN 2014), for research and education
- adsb.lol (ODbL)
- Iowa Environmental Mesonet (METAR archive)
- NOAA Aviation Weather Center (live METAR)
- OurAirports and OpenFlights
