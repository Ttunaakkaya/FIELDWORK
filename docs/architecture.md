# Architecture

FIELDWORK is a CPU simulator plus the tools that turn its recorded evidence into
results. The independent simulator and the ECC 2025 source profile share numerical
building blocks (GP, controllers, clocks) but have separate scientific contracts:
the profile follows the paper, the simulator follows its own frozen protocols.

## Following one mission

1. `cli.py` parses arguments, checks the environment and chooses an exit code.
   `_cli_commands.py` runs the selected workflow; numerical imports wait until the
   thread limits are set.
2. `demo/runner.py` builds a scenario and runs the requested methods on it as a
   paired comparison. `MappingConfig` (`sim/mapping_config.py`) validates settings.
3. `sim/mapping.py` owns the live mission: the received belief, the physical clock,
   plan activation, motion, sensor receipts and the recorded evidence. Its
   interface is `read()`, `advance()` (one physical tick) and `finish()`.
4. Planners score candidate sampling routes from the current belief. Controllers
   accept or reject each physical transition. Only received samples update the
   belief.
5. `demo/_validation.py` checks the completed or failed record, and
   `demo/_artifacts.py` saves it with source hashes and a manifest.
6. The dashboard, figures, videos and evaluation modules only read recorded
   evidence. They never run a second simulation or turn a failed mission into a
   success.

```mermaid
flowchart TD
    CLI[CLI / local HTTP] --> Runner[Paired comparison runner]
    Runner --> Mission[Mission execution]
    Mission --> GP[Exact or sparse GP belief]
    Mission --> Policy[Timed planners and plan management]
    Policy --> GP
    Mission --> Motion[Physical motion and controller checks]
    Runner --> Validation[Evidence validation]
    Validation --> Artifacts[Artifact persistence]
    Artifacts --> Replay[Dashboard / figures / video]
    Artifacts --> Eval[Frozen evaluation protocols]
```

A rejected physical command never advances a robot. A failure after an accepted
transition keeps the reached state and the receipts. In `run_mapping`, planning is
synchronous: its wall time is recorded but not charged to the mission clock. The
recovery, native and pilot studies below do charge it.

## Where things live

| Area | Modules |
|---|---|
| Mission settings | `sim/mapping_config.py`: validated parameters, models, methods, starting geometry |
| Mission execution | `sim/mapping.py`: the only live state owner; planning and measurement order, forecasts, records |
| Physical motion | `sim/mapping_motion.py`: three motion models and control rejection; `control/qp.py`: velocity QP; `sim/usv.py`: certified curvature-limited USV |
| Belief | `gp/exact.py`, `gp/sogp.py` behind `gp/protocol.py` |
| Planning | `planning/timed_dp.py` (grid), `planning/primitive_dp.py` (USV primitives), `planning/_common.py`, `planning/clock.py` (sampling times) |
| Plan management (P) | `attainability/policy.py`: candidate evaluation and selection; `budget.py`: fixed mission resources; `rollout.py`: nominal controller rollout |
| Frozen evaluations | `eval/m6.py`, `m7.py`, `m7_v2.py` with shared `_protocol.py`, `_metrics.py`, `_statistics.py`, `_analysis.py` |
| ECC profile | `sim/ecc2025.py`, `control/ecc_qp.py`, `control/rate_constraint.py`, `planning/cell_mdp.py`, `sources/ecc2025.py` (source ledger) |
| Presentation | `demo/server.py` (loopback HTTP), `demo/render.py`, `demo/static/` |
| Infrastructure | `config.py`, `random.py` (indexed exogenous noise), `sim/scheduler.py` (integer clocks), `eval/artifacts.py` |

Modules starting with an underscore split an implementation behind an existing
interface; callers should keep importing the public module.

## Single-USV replanning pilot

`sim/replanning_pilot.py` wraps the existing exact GP, the B2 target selector and
the USV motion code. Worker computation is measured synchronously and replayed on
the physical clock while the incumbent keeps moving; the last control interval
before release is reserved for admission. Six candidates share one predicted
release state. `sim/matched_field.py` draws one private joint GP field on the union
of all paired receipt sites and evaluation grids, after the label-independent paths
are fixed, and `eval/replanning_fields.py` reconstructs each estimator from its own
observations only. The full contract is in [pilot_design.md](pilot_design.md).

## Holonomic recovery

`sim/recovery.py` (`RecoveryMission`) reuses mission execution and exposes the same
`read()`, `advance()` and `finish()`. `_recovery_forecast.py` scores bounded
continuations, `_recovery_monitor.py` explains the target margin from received
observations, and `_recovery_loss.py` handles the experimental loss-aware settings
using `planning/receipt_forecast.py`. Decisions become available on the physical
clock, including between ticks.

## Native benchmark model

These modules follow the pinned Multi-USV Benchmark (commit 79e77ce):

- `control/benchmark_gate.py`: a pure one-step command gate for the native Euler
  vehicle. It accepts the team's commands or stops the whole team for a hold, a
  boundary violation or a swept-segment separation violation.
- `control/benchmark_routes.py`: LOS line tracking with heading feedback, including
  the Float32 reference angle the ROS topic delivers.
- `integrations/benchmark.py`: received measurements on a fixed sensing clock, with
  atomic ExactGP updates and immutable receipt records.
- `integrations/benchmark_async.py`: request identity, freshness and atomic route
  activation for the live ROS adapter. It never advances a clock.
- `planning/benchmark_adaptive.py`: the ordinary comparator; 81 joint line
  assignments scored at the next sensing epoch.
- `planning/benchmark_recovery.py`: static-route forecasts and at most 17
  one-robot alternatives.
- `sim/benchmark_recovery.py`, `sim/benchmark_profile.py`: the serial mission with
  charged planning time, and the shared analytic field.

`ros/ros_recovery.py` uses the same modules inside ROS 2 Humble with a separate
planner process and a wall-paced clock. It owns `cmd_vel`, holds the team when
proposals are missing, stale or inconsistent with the current pose, and fails the
run on a missed command cutoff instead of extending the mission.

## Tests and scripts

Tests cover the GP, planner and controller interfaces, mission ticks, the CLI and
HTTP consumers, artifact bundles and each study's analysis. The verifiers in
`scripts/` recompute evidence without importing the production helpers; sharing
their equations would weaken their ability to catch defects.
