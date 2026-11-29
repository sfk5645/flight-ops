# In-flight parity: live inputs vs training

The in-flight model learned from rows built by dbt (`gold/inflight_training_set`) out of finished days of tracking. Live, every 5 minutes, `flightops/features/inflight.py` has to build the same inputs from only what has happened so far. If the two disagree, the model is quietly fed numbers it never learned from. That is **training/serving skew**, and the test score stops meaning anything.

This page records the check that they agree. Measured November 29, 2026.

## How it's tested

`flows/check_inflight_parity.py` replays the past as if the live code had run then:

1. **Build a fresh copy of the training set.** It's built after the replayed days, so every flight in them has landed and has training rows (dbt var `inflight_training_set_location`).
2. **For each replay time T, give the live code only what a live run at T would have.** That's the snapshots up to T, plus the `silver/tracked_flights` days the daily job had written by then.
3. **Compare the same plane at the same moment.** Live predicts from each plane's newest position; training has one moment every 15 minutes. Where both have the same position, every input must be identical.

Replay: Nov 28 20:30 to Nov 29 04:00 UTC, every 25 minutes (19 times), OpenSky feed.

To re-run (raw snapshots are kept only 3 days):

```
uv run --env-file .env dbt build --project-dir dbt --profiles-dir dbt \
    --select route_air_time_monthly inflight_training_set \
    --vars '{inflight_training_set_location: /tmp/truth}'
uv run --env-file .env python -m flightops.flows.check_inflight_parity \
    --truth /tmp/truth --start 2026-11-28T20:30 --end 2026-11-29T04:00
```

## Results

**Inputs:** 10,524 moments compared. 15 of the 17 inputs were identical every time.

| Input | Moments that differ | Largest difference |
|---|---|---|
| Destination, carrier, origin, local hour and weekday | 0 | – |
| Altitude, speed, climb rate, distance, heading, distance ÷ speed | 0 | – |
| Usual air time, its flight count, destination guess count, takeoff seen | 0 | – |
| Minutes flown | 6 (0.06%) | 5.1 min |
| Usual air time − minutes flown | 5 (0.05%) | 5.1 min |

The few differences are planes in their first minutes after takeoff. Live has seen only one or two positions of the climb, so the takeoff time estimate can shift once more positions arrive.

**Flights found:** of 27,875 training flights in the air at the replay times:

| | Flights | Share |
|---|---|---|
| Predicted live | 25,171 | 90.3% |
| Out of sight at that moment (no position in the last 20 min: coverage hole, oceans) | 2,645 | 9.5% |
| Visible but not predicted | 59 | 0.2% |

The planes out of sight have nothing to predict from. Training has no moments for them either, because training moments are only made where the plane was seen.

The 59 misses are edge cases that can only be known later:
- **Just took off:** the callsign isn't broadcast yet, or it differs from the one used for most of the flight, so there's no destination guess.
- **Ground glitch:** a single "on ground" report at the very end of the data looks like a landing. It's only recognised as a glitch when the next snapshot shows the plane still flying.

Both fix themselves within one or two runs.

## What keeps them the same

- **Shared code:** both use the same tracking code (`daily.track_flights`) and position rounding (`tracks.POINT_COLUMNS`).
- **Shared air-time table:** both read the same route air-time table (`gold/route_air_time_monthly`).
- **Same window:** the live snapshot window starts at the same point the daily job's does (12 hours before the first day not yet in `silver/tracked_flights`).
- **Duplicated rules:** the destination guess and input formulas are written twice, once in dbt and once in Python. This check is what keeps them honest, so re-run it after changing either.
