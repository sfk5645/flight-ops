# Anomaly precision

The anomaly detector raises alarms about unusual flights and airports, worldwide, every 5 minutes. This page records how often those alarms were right when checked by hand, and what was changed because of it. This is Phase 6's pass test: reviewed precision reported.

**Precision** = of the alarms reviewed, the share that were real. It says nothing about anomalies the detector missed (recall). Nothing labels those for free.

Measured December 2026 in two review rounds:

- Round 1, Dec 8: alarms raised Dec 6–8.
- Round 2, Dec 10: alarms raised Dec 8–10, after round 1's fixes.

That's 63 verdicts in all.

## How alarms were reviewed

`flows/review_sample.py` draws up to 5 recent alarms of each kind into a local batch. The batch isn't published, because it contains aircraft identifiers. The local web app's `/review` page shows each one with the plane's path on a map.

Each alarm was judged against evidence gathered after it was raised:

- **Where the plane went next:** its later positions, and the next day's tracked flights. Did it land, return or reappear?
- **Weather** at the airports involved: METAR reports around the alarm time.
- **Traffic:** takeoffs and landings at the airport, compared with the same hour on ordinary days of the same weekday.
- **History:** where the same flight number usually goes, and whether the airport sees the same pattern every day.

**Who judged:** the owner judged the 10 diversions and returns in round 1. The other 53 verdicts were made by an AI assistant working from the evidence above, and each one's note records the reasoning. Alarms whose evidence was inconclusive were left unjudged (5 in all).

A verdict is saved through the API (`POST /anomalies/{event_id}/feedback`) and kept forever in `feedback/anomaly_labels/`. `GET /anomalies/precision` recomputes the table.

## Results

| Alarm | What it means | Round 1 | Round 2 | Both |
|---|---|---|---|---|
| Airport holding | 3+ airline planes circling near one airport | 4/5 | 3/5 | **7/10** |
| Diversion | Landed somewhere its flight number never goes, near its usual destination | 2/5 | 4/4 | **6/9** |
| Return | Landed back where it took off | 2/5 | 4/5 | **6/10** |
| Unusual track (model) | Isolation Forest: path unlike others on its route | 3/4 | 0/4 | **3/8** |
| Landed outside predicted range | Landing 30+ min outside the in-flight model's P10–P90 | 1/5 | 1/5 | **2/10** |
| Airport slowdown | Departures under 40% of normal for 3 hours | 0/5 | 0/5 | **0/10** |
| Signal lost | Vanished at cruise in a well-covered area | 0/1 | 0/1 | **0/2** |
| Emergency squawk | 7700/7600 in recent reports | 0/4 | (no longer an alarm) | **0/4** |

**Overall: 24 of 63 real (38%).** The samples are small (about 5 per kind per round), so one verdict moves a kind's precision by 10–20 points. Read these as "mostly right", "mixed" or "mostly wrong", not as exact rates.

### What the real alarms were

- **Holding:**
  - A thunderstorm at Kuala Lumpur. Two of the holding planes then diverted to Johor Bahru.
  - Congestion at São Paulo Congonhas and Oakland.
- **Diversions:**
  - Fog at Santa Rosa, California (¼ mile visibility): two planes went to Oakland and San Jose.
  - A Paris–Toulouse diversion.
  - Others that matched no schedule pattern.
- **Returns:** planes that climbed out and came back to their origin.
- **Unusual track:** aborted approaches followed by a landing at another airport.
- **Outside predicted range:** a flight held up by fog at Sacramento.

### Why the false alarms happened

| Alarm | Main cause of false alarms |
|---|---|
| Diversion / return | **Parked planes.** A plane at the gate sent one or two garbled altitude reports (7–23 km while standing still), so it looked like a short flight that "returned". |
| Airport holding | **Routine patterns.** Busan's evening arrivals turn 400–600° on every approach, every day. Guangzhou's was a normal approach. |
| Unusual track | **Flight schools and small planes** with airline-style callsigns, which fly odd shapes on purpose. All 4 were under 3,100 m. |
| Outside predicted range | **Local flights** (took off and landed at the same airport), **wrong destination guesses**, and **garbled positions** (two bad reports in a row put a plane in the South Atlantic). |
| Airport slowdown | **A wrong "normal"** inflated by Thanksgiving traffic, **quiet late evenings**, and a 3-day **gap in OpenSky's coverage** at Honolulu (zero takeoffs seen, while flights operated). |
| Emergency squawk | Every plane flew on normally. Emergency codes in OpenSky are mostly brief garbled signals. |
| Signal lost | Planes that landed out of coverage (e.g. in Sicily). |

**A correction:** round 1 first marked 5 airport slowdowns as real. They compared Southwest's evening takeoffs with the Monday after Thanksgiving. Against ordinary weekdays the numbers were normal (254 takeoffs vs 653 that Monday), so all 5 were changed to false in round 2.

## What changed

Every fix was back-tested on the stored alarms from Dec 1–9 before it went live.

**After round 1** (commits `6bf409a`, `c6f5be4`, Dec 8):

- Emergency squawks became an info record (kept, but not an alarm).
- A diversion or return needs:
  - at least 3 airborne reports;
  - a believable final descent;
  - a landing more than 15 km from the usual destination.
- Holding planes at airports within 100 km of each other count as one airport.
- Tracking drops a position that would need a speed over 600 m/s to reach from the reports before and after it.

**After round 2** (commit `bab2f87`, Dec 10):

| Fix | Back-test, Dec 1–9 |
|---|---|
| Diversion / return: the last airborne report must be moving at 30+ m/s | Removed 31 alarms, all parked planes |
| Airport slowdown: only between 08:00 and 21:00 local, and only if landings are still at 40%+ of normal (none seen means a coverage gap, not a slowdown) | 99 → 6 alarms |
| Unusual track: only flights that climbed above 3,500 m | 129 → 69; the 3 real ones kept |
| Outside predicted range: skip local flights, and predictions made from a position far off the route (origin → position → destination more than 2× the route + 300 km) | About 12/day → about 4/day |
| Airport holding: an airport with this alarm on 3+ of the previous 7 days is recorded as info | Starts working once a week of history exists (mid-December) |

**No alarm judged real was removed by any fix.**

Alarm volume:

| Stage | Alarms per day |
|---|---|
| First version (Nov 30–Dec 3) | ~650 |
| After the first false-alarm pass (Dec 4–6) | ~270 |
| Round 1 fixes | ~58 |
| Round 2 fixes, back-tested | ~25 |

## Limits

- **Small samples.** 63 verdicts across 8 kinds. Slowdown and signal lost have no real alarm yet, so the fixes may have made them quiet rather than right. More reviews will tell.
- **Precision only.** Missed anomalies aren't measured.
- **Most verdicts are not the owner's.** They were made from evidence with written reasons, and one mistake (the Thanksgiving comparison) was caught and corrected. A second reviewer would catch others.
- **OpenSky's data limits what's possible.** It has no position-accuracy fields, so GPS interference can't be detected. Garbled reports still slip through when two arrive in a row.

## Reproduce

```
uv run --env-file .env python -m flightops.flows.review_sample --since 2026-12-08T23:00   # local batch
uv run --env-file .env uvicorn flightops.api:app --port 8000                           # /review, /alarms
curl localhost:8000/anomalies/precision
```
