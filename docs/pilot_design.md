# Single-USV replanning pilot: design

This study uses only the 4.44 m curvature-limited USV from the M7 comparison. The
holonomic model and the native benchmark model are not involved, and the M6/M7 and
native results are unchanged. Results are in the
[evidence report](../reports/single_usv_pilot_2026-09-24.md).

## Execution contract

`sim/replanning_pilot.py` is a coordinator over the existing exact GP,
`mapping._select_targets` and `mapping_motion._advance`. It reuses the existing
guidance, exact arc integration and arc filter. `MappingConfig` and
`run_mapping` also support one robot. Pairwise separation is not applicable and
serializes as null; the existing multi-robot outputs retain their behavior.

The pilot uses 30-second missions, 0.5-second control intervals, sensing every
5 seconds (including one guaranteed initial observation), requests every 10 seconds,
and releases 1.5 seconds later. Sampling and the original deadline do not move.
Ordinary adaptation uses the B2 selector from the predicted delivery
state, with the usual deterministic first-maximum tie break. This is an explicitly
adapted B2 service schedule, not a claim to reproduce the uncharged B2 of M6/M7.
Targets stay active between releases. Rejected results leave the old target active;
future requests still attempt ordinary adaptation. This complete policy, not a
frozen route, defines each nominal continuation.

Six alternatives share the same delivery pose, heading, observation locations,
deadline and future sensing schedule: retain the active target, use the ordinary
greedy target, or use one of four heading-relative turning waypoints. A waypoint
intervention lasts until the next ordinary release; all future adaptation is the
same policy. Candidate zero is the retained active-target continuation, including
future adaptation. Every admitted intervention has evaluated nominal cost no larger
than candidate zero at the same validated state. Adaptive greedy itself is an
ordinary-policy comparator and does not claim this intervention acceptance property.

Forecasts assume nominal future motion and successful future receipts, conditioned
on already observed disturbed histories. Zero fantasy labels are valid only because
this exact GP has fixed kernel/noise and covariance-driven choices. Forecasts clone
the controller state and GP and do not call future disturbance/loss generators.
Short rollout reuse carries pending future ordinary decisions across the split.
The reuse arm orders by short rollouts and continues their saved states; it is
incremental prefix reuse, not a full IA-TIGRIS tree implementation.

Worker computation is measured synchronously, then replayed over the physical clock.
The two allowances are 0.25 and 0.75 seconds, each with the same 1.5-second release.
The last 0.5-second interval is reserved for admission. At its start, the interval's
current yaw innovation is observed and the incumbent control command is committed;
the full interval then executes that command while validation runs. Validation
compares the actual prior state/data and committed endpoint with the predicted
states, and copies the selected command. No sensing occurs inside that interval or
at release; profiles with release/sensing coincidence are explicitly unsupported.
No future command innovation is exposed to initial candidate evaluation.

All validation/copy work must finish in the reserved interval. A stale, incomplete,
late, infeasible, worker-overrun or admission-overrun result cannot activate.
Revalidation is deliberately rejection-only: there is no free full rerun.
An indivisible rollout may overrun; the complete elapsed cost is recorded, results
are rejected, and subsequent requests are skipped while the worker remains busy.
A conservative work-to-start estimate is not hard preemption. This is event-order
equivalence under the discrete scheduling assumptions, not a concurrent worker or
hard real-time guarantee. Future ordinary forecast decisions are assumed to fit
their slots; measured execution overruns violate that nominal assumption and reject.

The worker stage ledger partitions copy/delivery prediction, ordinary policy,
candidate generation, features/ordering, continuation rollouts and bookkeeping.
GP/controller/future-policy work inside a continuation is included in its rollout
cost, not added a second time. Admission is separate; setup is premission and
amortized. Sensor GP append work is separately timed at control boundaries and is
part of the sensor service slot, not an extra worker-delay replay. Simulation
physics, rendering, diagnostic exhaustive evaluation and private truth generation
are separate offline costs. There is no learned inference or offline training in
this study unless the prospective gate authorizes and actually executes them.

Yaw shocks occur on 15% of independently tick-indexed intervals, with strength
0.25 rad/s before curvature clipping; dropout probability is 0.25 after time zero.
Nominal, motion-only, loss-only and combined conditions are separate. Every method
uses the same per-geometry physical-time innovation and sensing-index keys. Strict
freshness makes some disturbed decisions unavailable; report this limitation.

## Prospective inference

The primary common-state gate requires useful available family improvement over
ordinary greedy and useful improvement still missed by the cheap/short-rollout/reuse
envelope at 0.75 seconds. This envelope is a privileged diagnostic, not deployable.
The practical threshold is 0.01 latent variance and precision half-width 0.005.
Average decisions and four conditions within geometry, then use a two-sided t95
interval across independent geometries. Development has eight geometries and, only
if inconclusive, one additional eight-geometry precision follow-up. Confirmation has
twelve fresh geometries. The exact gate, seeds and failure rules are in frozen
protocols under [`results/pilot/protocols/`](../results/pilot/protocols/) and copied
into each batch. Confirmation is not a tuning cycle. No earlier held-out cases are reused.

Matched fields are exact finite-dimensional GP draws on the union of all paired
receipt sites and the three evaluation grids. This construction is valid here
because routes ignore observed labels. One private field serves all arms and
conditions in a geometry; separate keyed observation noise is independent of truth.
Each posterior receives only that arm's observations. Saved latent coordinates,
values, noise and per-arm observations permit replay. Tiny negative numerical
eigenvalues are clipped with their effect recorded; no spatial interpolation or
independent per-visit latent draws are used. The primary 10x7 cell-centre grid is
checked against 20x14 and 40x28 grids. The fixed secondary target is 0.55, with
0.50/0.60 sensitivity; the target is never retuned after confirmation.

Under the matched model, posterior latent variance is conditional expected squared
error; averaged variance is expected spatial MSE, not an individual realization's
MSE or RMSE. Feature-and-wave truth is a separately labeled mismatch condition.
The primary formula is GPML Chapter 2, equations 2.23–2.24 and squared-error
decision theory: <https://gaussianprocess.org/gpml/chapters/RW2.pdf>.
IA-TIGRIS already uses future-state planning and search reuse; this study makes
no novelty claim for those ideas: <https://arxiv.org/html/2502.15961v3>.

## Reproduction

The commands are in [reproducing.md](reproducing.md#single-usv-replanning-pilot).
Frozen protocols check the exact source hashes they were frozen with, so a new
study starts with a new `freeze`. Wall-clock selection can vary across machines and
load; analysis of the saved records reproduces the reported numbers exactly. Keep
primary timing serial with one BLAS thread (the runner sets this before importing
NumPy).
