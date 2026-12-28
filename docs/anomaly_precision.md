# Anomaly precision

The anomaly detector raises alarms about unusual flights and airports, worldwide, every 5 minutes. This page records how often those alarms were right when checked by hand, and what was changed because of it. This is Phase 6's pass test: reviewed precision reported.

**Precision** = of the alarms reviewed, the share that were real. It says nothing about anomalies the detector missed (recall). Nothing labels those for free.

Measured December 2026 in four review rounds:

- Round 1, Dec 8: alarms raised Dec 6–8.
- Round 2, Dec 10: alarms raised Dec 8–10, after round 1's fixes.
- Round 3, Dec 13: alarms raised Dec 10–13, after round 2's fixes.
- Round 4, Dec 27: alarms raised Dec 24–27 (a Christmas Eve storm in the Northeast, Christmas Day, fog and snow elsewhere), after round 3's fixes. Six per kind instead of five.

That's 118 verdicts in all.

## How alarms were reviewed

`flows/review_sample.py` draws up to 5 recent alarms of each kind into a local batch. The batch isn't published, because it contains aircraft identifiers. The local web app's `/review` page shows each one with the plane's path on a map.

Each alarm was judged against evidence gathered after it was raised:

- **Where the plane went next:** its later positions, and the next day's tracked flights. Did it land, return or reappear?
- **Weather** at the airports involved: METAR reports around the alarm time.
- **Traffic:** takeoffs and landings at the airport, compared with the same hour on ordinary days of the same weekday.
- **History:** where the same flight number usually goes, and whether the airport sees the same pattern every day.

**Who judged:** the owner judged the 10 diversions and returns in round 1. The other 108 verdicts were made by an AI assistant working from the evidence above, and each one's note records the reasoning. Alarms whose evidence was inconclusive were left unjudged (9 in all). Weather outside the US comes from the Iowa Environmental Mesonet's worldwide METAR archive.

A verdict is saved through the API (`POST /anomalies/{event_id}/feedback`) and kept forever in `feedback/anomaly_labels/`. `GET /anomalies/precision` recomputes the table.

## Results

| Alarm | What it means | Round 1 | Round 2 | Round 3 | Round 4 | All |
|---|---|---|---|---|---|---|
| Airport holding | 3+ airline planes circling near one airport | 4/5 | 3/5 | 5/5 | 5/6 | **17/21** |
| Diversion | Landed somewhere its flight number never goes, near its usual destination | 2/5 | 4/4 | 4/5 | 3/5 | **13/19** |
| Return | Landed back where it took off | 2/5 | 4/5 | 3/5 | 5/6 | **14/21** |
| Landed outside predicted range | Landing 30+ min outside the in-flight model's P10–P90 | 1/5 | 1/5 | 3/4 | 3/3 | **8/17** |
| Unusual track (model) | Isolation Forest: path unlike others on its route | 3/4 | 0/4 | 2/5 | 4/5 | **9/18** |
| Airport slowdown | Departures under 40% of normal for 3 hours | 0/5 | 0/5 | (none raised) | 1/6 | **1/16** |
| Signal lost | Vanished at cruise in a well-covered area | 0/1 | 0/1 | (none raised) | (none raised) | **0/2** |
| Emergency squawk | 7700/7600 in recent reports | 0/4 | (no longer an alarm) | | | **0/4** |
| **All** | | **12/34 (35%)** | **12/29 (41%)** | **17/24 (71%)** | **21/31 (68%)** | **62/118** |

The rounds measure different versions of the rules, so the last column mixes them; rounds 3 and 4 are close to the current rules. Round 4 without the five Christmas Day slowdowns (now recorded as info, see below) is 21 of 26 (81%). The samples are small (about 5 per kind per round), so one verdict moves a kind's precision by 10–20 points. Read these as "mostly right", "mixed" or "mostly wrong", not as exact rates.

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
- **Outside predicted range:** flights held up by fog at Sacramento, a thunderstorm at Charlotte, and 40 minutes of low-level vectoring at Nashville.
- **Round 4** caught the Christmas Eve storm in the Northeast (holding at JFK, Newark and Baltimore, diversions to Philadelphia), snow at Sapporo, thunderstorms at the Sunshine Coast (a Sydney flight landed in Brisbane), heavy rain at Boston (a San Francisco flight landed at Newark), gusts of 46 kt at Halifax and snow at Kittilä (planes descended, climbed away and went elsewhere), and fog at San Jose (a real slowdown).
- **Round 3** also caught Newark's arrival delays on a Saturday evening (13 planes circling, and a San Diego–Newark flight landing in Philadelphia), snow at Missoula (a Seattle flight turned back), a flight that missed Queenstown and landed in Christchurch, and San Jose's low cloud (a 75-minute hold).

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
| Diversion (round 3) | **Weekly schedules.** A Southwest flight takes a different route every Saturday; last Saturday's trip was 11 minutes outside the 7-day window. |
| Return / unusual track (round 3) | **Stops out of coverage.** Bush planes in Alaska, a small Costa Rican airline, a charter jet and an air force flight landed somewhere the receivers can't see, and tracking merged the two legs into one odd-looking flight. |
| Airport slowdown (round 4) | **Holidays.** On Christmas Day Charlotte, Cincinnati, Indianapolis, Columbus and LaGuardia ran at 40–60% of a normal Friday all day, in clear weather. The schedule was thin by design. |
| Diversion (round 4) | **Routings changed for the day** (a regional flight number started its day on a different route; a small cargo operator's stops vary daily). |
| Unusual track (round 4) | **A stop the tracking missed:** a charter jet sat at Oakland for 1.5 hours without reporting it was on the ground, so two flights became one. |
| Holding (round 4) | **Heathrow's morning stack**, normal there but not frequent enough in our alarm history to count as routine. |
| Holding (round 3) | **Wrong airport name.** The alarms were real, but planes queueing for Newark circled nearer Philadelphia or Baltimore and were named after those. |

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

**After round 3** (Dec 13):

| Fix | Back-test |
|---|---|
| Diversion: "never went there" looks back 7 days plus 6 hours, so last week's same-weekday trip counts (returns excepted: two returns a week apart are still returns) | Dropped 5 of 174 diversion alarms (Dec 1–13), including the false one; none of the others had been judged |
| Holding: named after the airport the plane usually flies to, when that's within 200 km of where it circles | Saturday 23:15 UTC: one Newark alarm (13 planes) instead of Newark plus Philadelphia; Fort Pierce and Homestead holds become Miami, Tijuana becomes San Diego |

**After round 4** (Dec 27):

| Fix | Effect |
|---|---|
| Airport slowdown: on Thanksgiving, Christmas Day, New Year's Day and Independence Day (local date at the airport), recorded as info, since thin schedules are planned | The five Christmas Day false alarms; one slowdown on another day (San Jose fog) was real |
| Airport holding: an alarm continues an open one within 100 km, so a storm that moves the busiest airport from LaGuardia to Newark stays one event | Christmas Eve: one New York event instead of two |

Not fixed: stops out of coverage. From positions alone, a plane descending near an airport and climbing away looks the same whether it landed unseen or went around, and the go-arounds (Tallinn, Queenstown) were real alarms.

**No alarm judged real was removed by any fix.**

Alarm volume:

| Stage | Alarms per day |
|---|---|
| First version (Nov 30–Dec 3) | ~650 |
| After the first false-alarm pass (Dec 4–6) | ~270 |
| Round 1 fixes | ~58 |
| Round 2 fixes (measured Dec 10–12, calm days) | ~20 |
| Measured Dec 13–26 | ~45 on average: 20–35 on quiet days, 55–108 on storm days (108 on Christmas Eve) |

## Limits

- **Small samples.** 118 verdicts across 8 kinds. Signal lost has no real alarm yet, and slowdown only one, so their fixes may have made them quiet rather than right. More reviews will tell.
- **Precision only.** Missed anomalies aren't measured.
- **Most verdicts are not the owner's.** They were made from evidence with written reasons, and one mistake (the Thanksgiving comparison) was caught and corrected. A second reviewer would catch others.
- **Stops out of coverage** still make false returns and unusual tracks for small operators (see above).
- **OpenSky's data limits what's possible.** It has no position-accuracy fields, so GPS interference can't be detected. Garbled reports still slip through when two arrive in a row.

## Reproduce

```
uv run --env-file .env python -m flightops.flows.review_sample --since 2026-12-08T23:00   # local batch
uv run --env-file .env uvicorn flightops.api:app --port 8000                           # /review, /alarms
curl localhost:8000/anomalies/precision
```
