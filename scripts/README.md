# Scripts

Every script writes to a new output location and refuses to overwrite evidence.
Exact commands are in [docs/reproducing.md](../docs/reproducing.md).

Environment:

- `bootstrap.ps1`: installs Python 3.11 through uv, restores the locked environment
  and runs `doctor`.
- `check.ps1`: the same lint, format, type and test checks as CI.
- `demo.ps1`: starts the local dashboard on port 8765.

Single-USV replanning pilot:

- `run_replanning_pilot.py`: `freeze` a protocol (seeds, conditions, budgets, gate,
  source hashes), then `run` it serially with resumable episode checkpoints.
- `analyze_replanning_pilot.py`: the prospective gate, paired end-to-end effects,
  timing and grid checks from saved records.
- `audit_pilot_evidence.py`: rechecks saved records (clocks, admission, arc bounds,
  own-data GP reconstruction, hashes) without importing the planner.
- `calibrate_matched_field.py`: Monte Carlo check that spatial MSE matches posterior
  variance under the matched GP model.

M6/M7 held-out comparisons and the technical note:

- `run_m6.py`: runs a frozen protocol (`--milestone m6|m7|m7v2`); refuses a changed
  protocol and audits every run with `validate_m1.py` and `validate_m4.py`.
- `report_m6.py`: recomputes every metric and warning from the raw files and writes
  `analysis.json` and figures.
- `figures_m8.py`, `build_note.py`: the six note figures with a hash manifest, and
  the technical note HTML and PDF.
- `make_showcases.py`, `make_video.py`: the four dashboard showcases on development
  seeds and the presentation video.

Native benchmark model:

- `run_final_benchmark.py`: `develop` (target calibration on ordinary missions
  only), `freeze` and `run`.
- `verify_final_benchmark.py`: recomputes motion, receipts, the GP posterior and the
  chosen forecasts without importing the production code.
- `analyze_final_benchmark.py`: paired geometry-cluster inference, warning timing and
  sensitivity results.
- `build_final_demo.py`: a self-contained offline HTML replay of one preselected
  geometry.

Holonomic recovery:

- `run_recovery_study.py`, `verify_recovery_confirmation.py`,
  `analyze_recovery_confirmation.py`: run, verify and analyze a frozen recovery
  protocol.

ECC 2025 source profile:

- `validate_m5.py`: writes its qualitative criteria to disk, then runs four
  configurations over paired seeds with an independent recomputation of `J`.

The live ROS runner is in [`ros/`](../ros/).
