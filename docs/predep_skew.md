# Pre-departure skew: tracking inputs, live vs training

The pre-departure model learned from `gold/training_set`, where every input comes from BTS, the official record. Live, the flight lookup can't wait for BTS (it's two months behind). So 15 of its 51 inputs come from our own ADS-B tracking instead:

- **Traffic (6):** takeoffs at the origin and landings at the destination in the last 3 hours, their normal, and the ratio.
- **Today's lateness (6):** how late the origin's takeoffs, the destination's landings and the airline's flights are running compared with the same flights over the past week.
- **The inbound plane (3):** which flight probably brings the plane in, whether it has landed, and the minutes to spare.

If the two sources disagree, the model is fed numbers it never learned from. That's **training/serving skew**. The other 36 inputs (the flight itself, delay history, weather) are computed by the same code in both places and checked row for row by `flows/check_predep_inputs.py`: all identical.

Measured December 27, 2026, once BTS had published October 2026, a month we had also tracked.

## How it's tested

`flows/check_predep_tracking.py`:

1. **Take the training rows of days we also tracked.** The checked days are Oct 29–31, 2026: 57,584 flights. The tracking comes from the adsb.lol backfill (Oct 22–Nov 20), and each checked day needs the week before it tracked too.
2. **Rebuild their 15 tracking inputs with the live code** (`features/predep.py tracking_inputs`), at the same prediction moment: 1 hour before scheduled departure.
3. **Compare input by input.**
4. **Measure what the differences cost.** Score the same flights with the champion model twice, once with the training inputs and once with the live ones, every other input unchanged. Compare both with the real arrival delay.

```
uv run --env-file .env python -m flightops.flows.check_predep_tracking --start 2026-10-29 --end 2026-10-31
```

## Results

**What it costs (champion v5, same 57,584 flights):**

| Inputs | Typical error (P50) | Within 15 min | Range catches the answer |
|---|---|---|---|
| From BTS (as in training) | 18.10 min | 68.9% | 79.1% |
| From tracking (as live) | 18.39 min | 68.4% | 79.3% |

**Live inputs cost 0.3 minutes of error.** That's small next to what these inputs add: in Phase 4, traffic, today's lateness and the inbound plane together took the error from 28.6 to 26.7 minutes (on a 2M-flight sample).

**Input by input:**

| Input | Missing (training / live) | Correlation | Notes |
|---|---|---|---|
| Origin takeoffs, last 3 h | 0% / 0% | 0.99 | Live counts ~7% more (tracking also counts flights BTS files under another carrier) |
| Origin normal | 0% / 1.3% | 0.98 | |
| Origin ratio (now ÷ normal) | 5.7% / 8.3% | 0.41 | Usually near 1, so small count differences dominate |
| Destination landings, last 3 h | 0% / 0% | 0.99 | |
| Destination normal | 0% / 1.3% | 0.98 | |
| Destination ratio | 3.9% / 7.0% | 0.31 | Same as the origin ratio |
| Origin takeoff lateness | 12.1% / 13.2% | 0.97 | |
| Destination landing lateness | 10.9% / 12.4% | 0.97 | |
| Airline lateness | 0.9% / 0.9% | 0.94 | |
| Shares 15+ min late (3 inputs) | as above | 0.95–0.97 | |
| Inbound: days the guess held | 5.0% / 10.7% | 0.92 | Same value 81% of the time |
| Inbound: minutes to spare | 5.1% / 10.9% | 0.89 | |

**The inbound plane at the prediction moment:**

| Training says | Live agrees | Live has no guess |
|---|---|---|
| Landed | 88.9% | 5.4% |
| In the air | 87.2% | 7.1% |
| Not seen yet | 83.1% | 10.9% |

## Why they differ

- **Tracking misses some flights.** About 10% of BTS flights are out of receiver coverage (`docs/landing_validation.md`), mostly at small regional airports. A missed flight can't be a plane's inbound, so live has no guess twice as often (10.7% vs 5.0%).
- **Times come from different places.** Training uses BTS wheels-off and wheels-on (whole minutes, computed from gate times and taxi times). Live uses the takeoffs and landings tracking sees.
- **Different normals.** Training's normal is the lagged BTS months, while live uses the last 28 tracked days. That's why the ratios agree least.

## Caveats

- **The feed.** The check used adsb.lol positions, thinned to 5 minutes like our OpenSky snapshots. adsb.lol's positions are fresher (~27 s old vs ~112 s), so live skew on OpenSky may be a little larger.
- **The normal's days.** The live normal here came from the backfill's first 28 days (Oct 22–Nov 18), which includes days after the checked ones. Live, it only ever uses days before.
- **Only 3 days checked,** all ordinary late-October days.
