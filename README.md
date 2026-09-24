# FIELDWORK

FIELDWORK is a CPU simulator I built for environmental mapping with Gaussian
processes under a fixed mission deadline. Robots sample a synthetic field, update
an exact or sparse online GP, plan timed sampling locations with Bellman dynamic
programming and move under constrained controllers. Because robots keep moving
while they plan, the later studies charge measured planning time to the mission
clock.

The starting point is the hierarchy of Suenaga, Hanif, Uto and Hatanaka,
*Hierarchical Multi-Robot Data Sampling for Environmental State Estimation through
Online Gaussian Process*, ECC 2025, pp. 304–311
([doi:10.23919/ECC65951.2025.11187026](https://doi.org/10.23919/ECC65951.2025.11187026)).
I implemented its equations as a separate source profile for a qualitative
comparison. The paper does not publish seeds, ground-truth parameters or exact
starting positions, so the profile is not a numerical reproduction. The rest of
the simulator is my own design.

## Reports

| Date | Report | Question |
|---|---|---|
| 24 Sep 2026 | [Bounded single-USV replanning extension](reports/single_usv_pilot_2026-09-24.md) | Is there useful work for learning when each replan must fit a fixed release window? |
| 23 Sep 2026 | [Final experimental report](reports/final_report_2026-09-23.md) | Does warning-triggered recovery help on the lab benchmark's vehicle model? |
| 18 Sep 2026 | [Technical note (PDF)](reports/technical_note/FIELDWORK_technical_note.pdf) | Does tracking the gap between plan and execution help multi-robot GP mapping? |

## Latest result: single-USV replanning pilot

One forward-only USV with a 4.44 m turning radius runs 30-second missions. Every
10 seconds it requests a replan, and the result is released 1.5 seconds later,
including a 0.5-second admission check. Motion and sensing continue meanwhile.
Six candidate continuations are evaluated from a common predicted release state.
Eight development geometries preceded twelve fresh confirmation geometries; the
decision rule and the 0.01 effect threshold were fixed before either run.

- At the primary 0.75-second allowance, learning an evaluation order was not
  justified. Fixed cheap ordering missed a mean nominal improvement of only
  0.00016 (95% interval −0.00013 to 0.00046). No ranker was trained.
- At a secondary 0.25-second allowance, 0.022 (0.012 to 0.032) of nominal
  headroom remained. In development, those states were mid-mission requests where
  only the retained continuation finished evaluation in time.
- Against the adapted greedy comparator, cheap search lowered mean terminal
  variance by 0.073 (0.055 to 0.091). The reduction was largest without
  disturbances (0.136; 0.118 to 0.154) and inconclusive under combined drift and
  loss (0.024; −0.008 to 0.056). Seven of 48 condition pairs got worse.
  Matched-field RMSE favoured search; matched MSE and mismatched-field errors were
  inconclusive.
- Over 2,048 matched-field draws, the MSE-to-variance ratio was 0.986 (0.966 to
  1.007), consistent with the matched-model interpretation of posterior variance.

## Earlier results

- **Plan-execution tracking (technical note).** The execution-aware policy P was
  not measurably better than the periodic Bellman replanner B3 in field RMSE: the
  95% interval includes zero in all ten blocks (five scenarios on a holonomic and
  a turn-constrained vehicle). P planned 4.5–50 times longer, and the one-step
  adaptive greedy planner B2 was the strongest method overall. A first USV study
  appeared to favour P. The raw records traced this to a defect in the
  comparator's planner; I fixed it, repeated the study on new tasks, and the
  advantage disappeared.
- **Holonomic recovery.** A one-interval action search followed by the adaptive
  greedy policy met a fixed uncertainty target in 20 of 32 disturbed scenarios,
  against 13 of 32 for adaptive greedy alone (+21.9 points, 95% geometry-cluster
  interval +3.1 to +37.5, 16 clusters). Map RMSE did not improve (0.2094 against
  0.2090).
- **Native benchmark model.** On the pool geometry and ideal vehicle model of the
  laboratory's [Multi-USV Benchmark](https://github.com/htnk-lab/Multi-USV-Benchmark)
  (commit 79e77ce), recovery met the target in 38 of 64 disturbed missions,
  adaptation in 36 and fixed routes in 38. The +3.1-point difference (0.0 to
  +9.4) failed the predeclared +10-point criterion. Six live ROS checks
  established the integration, not a benefit.
- Two smaller studies were negative: a measurement-loss action pilot reached the
  target in none of its 16 loss cases for any method, and receipt-aware
  forecasting failed its error-reduction criterion.

## Methods

| Code | Method | In one line |
|---|---|---|
| B0 | Sweep | Fixed lawnmower coverage |
| B1 | Nominal greedy | Variance-reduction targets planned once, executed open loop |
| B2 | Adaptive greedy | One-step targets replanned every epoch from the actual posterior and positions |
| B3 | Periodic DP | Timed Bellman DP over 9 × 7 cells (motion primitives on the USV), replanned every epoch |
| P | Execution-aware | B3 plus controller rollout, plan retention, event triggers and an equal remaining budget |

The pilot adds a charged-clock adapter around the same USV, B2 and exact GP code.
Its candidates retain the active target, take the ordinary greedy target, or
follow one of four heading-relative turns until the next release. See the
[pilot design](docs/pilot_design.md).

## Quick start (Windows, PowerShell)

```powershell
.\scripts\bootstrap.ps1        # Python 3.11 environment from uv.lock
.\scripts\check.ps1            # Ruff, format check, strict mypy, tests with coverage
.\scripts\demo.ps1             # local dashboard at http://127.0.0.1:8765
```

With [uv](https://docs.astral.sh/uv/) on any platform:
`uv sync --locked --extra dev --extra oracle`, then `uv run pytest`.

```powershell
# Five methods on four holonomic robots with the velocity QP
uv run python -m attain_sampling simulate --methods sweep,greedy,adaptive,dp,p --controller qp --scenario combined --robots 4
# The turn-constrained USV
uv run python -m attain_sampling simulate --model usv_curvature --methods sweep,greedy,adaptive,dp,p --robots 4
# The ECC 2025 source profile
uv run python -m attain_sampling ecc-profile --seed 7
```

Every run writes a new folder under `outputs/`. Exit code 4 means at least one
mission failed; failed runs are saved with the prefix they actually executed.
[docs/reproducing.md](docs/reproducing.md) has the commands for every study, and
[docs/demo.md](docs/demo.md) describes the dashboard.

## Repository layout

| Path | Contents |
|---|---|
| `src/attain_sampling/gp/` | Exact GP and the bounded Csató–Opper sparse online GP |
| `src/attain_sampling/planning/` | Timed Bellman DP, motion-primitive DP, sampling clock, ECC cell MDP, benchmark planners |
| `src/attain_sampling/attainability/` | Policy P: remaining budget, controller rollout and plan management |
| `src/attain_sampling/control/` | Velocity QP, the ECC per-robot QP and rate constraint, benchmark command gate |
| `src/attain_sampling/sim/` | Mission execution, USV model, single-USV pilot, matched fields, recovery, ECC profile |
| `src/attain_sampling/eval/` | Frozen M6/M7 protocols and paired analysis |
| `src/attain_sampling/demo/` | Paired runner, evidence validation, local server and dashboard |
| `scripts/` | Study runners, verifiers, analyses, figures and the technical-note builder |
| `configs/independent/` | Frozen M6/M7 protocols, pinned by SHA-256 |
| `results/` | Frozen protocols and analysis outputs behind the pilot and native reports |
| `ros/` | Live ROS adapter and container recipes for the benchmark integration |
| `docs/` | Architecture, reproduction, pilot design, ECC equation map and decision log |

The [architecture guide](docs/architecture.md) explains where each responsibility
lives. Design decisions and their reasons are in the
[decision log](docs/decision_log.md), and my reading of the ECC 2025 paper is in
the [equation map](docs/equation_map.md).

## Limits

- Simulation only: kinematic vehicles, synthetic fields, no hydrodynamics or
  hardware. Safety checks are audits inside the model, not certificates.
- Lower posterior variance does not imply lower map error. Variance equals
  expected squared error only when the GP model matches the field.
- Demo and showcase runs use development seeds. Only the frozen studies carry
  claims.
- Wall-clock timings come from one desktop machine and depend on its load.

The licensed ECC 2025 PDF is not included; see [references/](references/).

The code is MIT licensed. Third-party material keeps its original rights.
