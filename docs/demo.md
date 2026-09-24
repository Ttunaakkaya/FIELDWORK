# Dashboard

The dashboard is a local page for replaying recorded comparisons and running short
new ones. Everything it shows is recorded simulation output. The guided showcases
use development seeds and illustrate mechanisms; the claims rest on the frozen
studies in the [technical note](../reports/technical_note/FIELDWORK_technical_note.pdf).

```powershell
.\scripts\bootstrap.ps1                                  # once
.\.venv\Scripts\python.exe scripts\make_showcases.py     # once, about 5 minutes
.\scripts\demo.ps1                                       # http://127.0.0.1:8765
```

The server binds to loopback only. It serves a showcase only if the file still
matches the SHA-256 recorded by `make_showcases.py`.

## Guided showcases

1. **The loop in nominal conditions.** B3's timed cells are drawn with their sampling
   times. Every 5 s B3 replans from the data that actually arrived and the robots'
   actual poses. Uncertainty falls where samples land; the error map does not fall
   evenly.
2. **A plan update after loss and drift.** B3 and P run side by side on the same
   world with the same lost measurements. A strip under the maps says which event
   made P re-check its plan and why it kept or replaced it. The plan panel separates
   P's forecast, the hold continuation to the mission end and the fixed target.
3. **The turn limit moves where samples land.** On the turn-constrained USV, plans
   are drawn as the arcs the boat can fly. Hollow circles show where P's controller
   rollout predicts each sample will land; dashed rings mark robots held on their
   loiter circles by the safety filter.
4. **A case where P does not help.** The seed is chosen by a stated rule: under
   measurement loss, among seeds 7, 19 and 31, the one where P's final RMSE exceeds
   B3's by the most. P and B3 end with the same RMSE, B2 is better, and P plans
   about 14 times longer.

## Controls

- **Side by side** replays B3 and P on one clock whenever a recording has both.
- **Robot dynamics:** holonomic robots with the velocity QP, the turn-constrained
  USV with the certified arc filter, or the older USV that turns on the spot (kept
  for old recordings; B3 and P are disabled for it).
- **Panels:** controller evidence (QP solves and residuals, or loiter holds and
  certified separation on the USV) and the sparse-GP dictionary for SOGP runs.
- **Failures** stay visible as INCOMPLETE with their real prefix and are never
  ranked.

A live run with B3 and P on the turn-constrained USV, 2 robots and 20 s finishes in
under a minute. `python -m attain_sampling record <comparison.json>` renders a
short video from any saved comparison.
