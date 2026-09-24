# Reproducing the studies

Everything runs on CPython 3.11 with the dependencies pinned in `uv.lock`, on the
CPU. Every script writes to a new output folder and refuses to overwrite existing
evidence. Commands below assume the repository root and `uv`; on Windows,
`.\.venv\Scripts\python.exe` works in place of `uv run python`.

```powershell
uv sync --locked --extra dev --extra oracle
uv run python -m attain_sampling doctor
```

The optional `oracle` extra provides scikit-learn as an independent GP test oracle.
`doctor` reports the licensed ECC 2025 PDF as missing unless you place your own copy
in `references/private/`; nothing else depends on it.

## Quality checks

```powershell
uv run ruff check .
uv run ruff format --check src tests
uv run mypy src
uv run pytest -q --cov=attain_sampling
```

These are the same checks CI runs on Ubuntu and Windows (`scripts/check.ps1` runs
them locally).

## Frozen protocols and source hashes

Each study freezes its protocol before any held-out run. Pilot and native
protocols also record SHA-256 hashes of the source files they were frozen with,
and the runners refuse to execute when those files differ. The protocols in
`results/` document the studies as they were run; the code has since received
comment and path edits, so running them again means freezing a new protocol with
the same recipe. Reanalysis of the saved raw records reproduces the reported
numbers exactly. The raw batches are not in the repository; they are available on
request. Measured computation time depends on the machine and its load, so a
fresh timed run can make different budget decisions.

## Single-USV replanning pilot

Report: [single_usv_pilot_2026-09-24.md](../reports/single_usv_pilot_2026-09-24.md).
Design: [pilot_design.md](pilot_design.md).

```powershell
uv run pytest tests/unit/test_replanning_pilot.py tests/unit/test_single_robot_mapping.py tests/unit/test_matched_field.py tests/unit/test_replanning_fields.py -q
uv run python scripts/run_replanning_pilot.py freeze --split development --protocol outputs/pilot/development.json
uv run python scripts/run_replanning_pilot.py run --protocol outputs/pilot/development.json --output outputs/pilot/development
uv run python scripts/analyze_replanning_pilot.py outputs/pilot/development --output outputs/pilot/development-analysis
uv run python scripts/run_replanning_pilot.py freeze --split confirmation --protocol outputs/pilot/confirmation.json
uv run python scripts/run_replanning_pilot.py run --protocol outputs/pilot/confirmation.json --output outputs/pilot/confirmation --fields
uv run python scripts/analyze_replanning_pilot.py outputs/pilot/confirmation --output outputs/pilot/confirmation-analysis
uv run python scripts/audit_pilot_evidence.py outputs/pilot/development outputs/pilot/confirmation --output outputs/pilot/audit.json
uv run python scripts/calibrate_matched_field.py --draws 2048 --output outputs/pilot/calibration
```

`--split smoke` gives a one-geometry engineering check. The seed recipes recreate
the same geometry splits, so a rerun is a reproduction, not new confirmation data.
Repeating a `run` command with the same protocol and output resumes completed
episodes. The runner sets one BLAS thread before NumPy is imported; keep primary
timing serial.

## M6/M7 held-out comparisons and the technical note

Report: [technical note](../reports/technical_note/FIELDWORK_technical_note.pdf).
The protocols are `configs/independent/m6_protocol.yaml`, `m7_protocol.yaml` and
`m7_protocol_v2.yaml`. Their LF SHA-256 hashes are pinned in `attain_sampling.eval`,
and the runner refuses any other version.

```powershell
uv run python scripts/run_m6.py                       # M6, holonomic, seeds 9001-9040
uv run python scripts/run_m6.py --milestone m7v2      # M7 v2, turn-constrained USV, seeds 9201-9240
uv run python scripts/report_m6.py outputs/m6-<date>/heldout/batch-<id>
```

`report_m6.py` recomputes every metric from the raw files and stops if any value
differs from the worker record. `--dev-seeds 7,19 --allow-unfrozen` is a smoke test
on development seeds only. The M7 v1 batch (`--milestone m7`) was produced before
the planner's containment check was corrected (decisions D056–D058); rerunning v1
with the current code does not reproduce it.

The figures and the note are built from the three held-out batches, which must
exist under `outputs/`:

```powershell
uv run python scripts/figures_m8.py       # reports/figures/m8/, with a hash manifest
uv run python scripts/build_note.py       # reports/technical_note/, PDF via local Chrome or Edge
uv run python scripts/make_showcases.py   # outputs/showcases/, four recorded demo missions
uv run python scripts/make_video.py       # outputs/m8/, presentation video
```

## Native benchmark model

Report: [final_report_2026-09-23.md](../reports/final_report_2026-09-23.md).
Frozen protocol and analysis: `results/native/`.

```powershell
uv run python scripts/run_final_benchmark.py develop --out outputs/native/development --horizon 1
uv run python scripts/run_final_benchmark.py freeze --out outputs/native/frozen --development outputs/native/development
uv run python scripts/run_final_benchmark.py run --protocol outputs/native/frozen/protocol.json --out outputs/native/run
uv run python scripts/verify_final_benchmark.py --protocol outputs/native/frozen/protocol.json --run outputs/native/run --out outputs/native/verification.json
uv run python scripts/analyze_final_benchmark.py --protocol outputs/native/frozen/protocol.json --run outputs/native/run --verification outputs/native/verification.json --out outputs/native/analysis.json
uv run python scripts/build_final_demo.py --protocol outputs/native/frozen/protocol.json --run outputs/native/run --verification outputs/native/verification.json --out outputs/native/replay.html
```

`develop` calibrates the target on ordinary adaptive missions only; recovery
outcomes are never used for the target or the baseline choice. The verifier
recomputes LOS steering, yaw-rate clipping, Euler motion, bounds, swept-segment
separation, clocks, holds, receipts, sample values, dense GP posteriors, map RMSE
and the chosen forecasts without importing the production code. It does not rerank
every discarded candidate. The analysis keeps geometry clusters paired, counts
failed missions as misses and scores warnings only against their own
nonintervening static-route stream. The replay is a single offline HTML page for
one preselected geometry.

## Holonomic recovery study

```powershell
uv run python scripts/run_recovery_study.py --protocol <protocol.json> --output outputs/recovery/run
uv run python scripts/verify_recovery_confirmation.py --protocol <protocol.json> --results outputs/recovery/run/results.json --output outputs/recovery/verification.json
uv run python scripts/analyze_recovery_confirmation.py --results outputs/recovery/run/results.json --verification outputs/recovery/verification.json --output outputs/recovery/analysis.json
```

The runner checks the protocol's source hashes, runs missions serially and keeps
partial batches after an interruption. The analysis requires a passed verification
bound to the exact results file. The frozen confirmation protocol is available on
request.

## Live ROS integration

The adapter in `ros/` runs the unmodified vehicle, pose converter, LOS and heading
controller nodes of the laboratory's
[Multi-USV Benchmark](https://github.com/htnk-lab/Multi-USV-Benchmark) in ROS 2
Humble containers. It owns `cmd_vel`, relays actual poses, plans in a separate
process while the ROS clock continues, and rejects stale or late plans. The
benchmark code is not redistributed; check out commit
`79e77cecf28a2ccfeebe5ce8eb3cd0c60c3c5b35` into
`ros/upstream/htnk-lab-Multi-USV-Benchmark-79e77ce`, then:

```powershell
docker build -f ros/Dockerfile -t fieldwork-ros-smoke:79e77ce ros
docker build -f ros/Dockerfile.control -t fieldwork-ros-control:79e77ce ros
.\ros\run_ros_recovery.ps1 -Out outputs\ros\nominal -Method native_recovery
```

`-Method native_adaptive` runs joint next-sample adaptation instead. Add
`-ExtraDelaySeconds 2.1 -StaleCommandStartTick 60 -StaleCommandTicks 6` for the
delayed-plan and stale-proposal check, or `-ProfileJson <file>` for another mission
profile. Each run saves the source snapshot, base and image metadata, node logs and
raw records. The base image is pinned by digest, but APT repositories are external,
so a rebuilt image is not guaranteed to be identical. These runs check integration;
they are not a performance comparison or a physical safety certificate.

## ECC 2025 source profile

```powershell
uv run python -m attain_sampling ecc-profile --seed 7 --start paper --scale theorem
uv run python scripts/validate_m5.py --seeds 7,19,31,43,59
```

`ecc-profile` runs the constraint-only controller (10) and the hierarchical
controller (17) with the cell planner (16) on the same field and writes both runs,
a summary with every project choice, and figures. `validate_m5.py` writes its
qualitative criteria to disk before running four configurations over paired seeds.
The paper's Table I values and my reading of each equation are in
[equation_map.md](equation_map.md).

## Output of a paired comparison

`simulate`, `benchmark` and the demo write one folder per comparison under
`outputs/mapping/`:

```text
comparison.json         all frames, motion, measurements and summaries
config.yaml             the resolved MappingConfig
metadata.json           versions, platform, command, seeds and source hashes
source_snapshot.zip     package sources plus pyproject.toml and uv.lock
artifact_manifest.json  SHA-256 of every base artifact
<method>/               robots, samples, controls, plans, GP updates and status per method
DONE                    written after serialization and read-back checks
```

`DONE` certifies serialization, not mission success: check each run's `status`.
Failed runs keep their actual partial trajectories, sensing prefix and rejection
details, and their metrics are not full-horizon scores. Measurement noise, dropouts
and disturbances are indexed by seed, robot and tick, so paired methods see the
same exogenous events regardless of planner call order.
