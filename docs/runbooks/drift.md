# Inputs drifted

The daily drift check compares a day of live in-flight inputs (sampled hourly) with the training
data: PSI under 0.1 stable, 0.1-0.2 watch, over 0.2 drifted. It's a warning, not a failure.

- **Weather inputs**: they swing with the day's weather; drift there is normal and expected.
- **Calendar inputs** aren't compared (a day has one weekday).
- **Position or progress inputs** (distance, speed, altitude, time flown) drifting is unusual:
  check whether tracking changed (a code release, OpenSky coverage) and whether live accuracy on
  the status page dropped the same day.
- **dest / origin / carrier**: a schedule change (new routes, an airline renaming callsigns) or a
  tracking problem in one region.

Live accuracy tells you whether it matters: if accuracy holds, note it and move on; if it drops,
the next retrain (`model-release.md`) learns the new pattern, or start one by hand from the
Actions tab (**retrain-inflight → Run workflow**) once no challenger is waiting.
