# Bounded single-USV replanning extension: evidence report

Tolga Tuna Akkaya · 24 September 2026

**Verdict: learning is not justified at the predeclared 0.75-second allowance.** The execution, forecasting and matched-field engineering is complete. I did not train a learned ranker, so this report contains no learned method and no positive learned result.

This report concerns a new one-robot, 30-second simulation with the 4.44 m curvature-limited USV from the earlier FIELDWORK studies. It makes no native-benchmark or hardware claim. The design and execution contract are in [docs/pilot_design.md](../docs/pilot_design.md).

## Prospective gate and completed samples

Practical effect: 0.01 mean latent variance (1% of unit prior variance); precision target: 95% interval half-width 0.005. Decisions and all four conditions are averaged within geometry before the Student-t interval. Field/noise/disturbance sharing remains within a geometry. Repeated decisions are not extra independent samples.

| Split | Independent geometries | Episodes | Available over ordinary greedy, mean [95% CI] | Missed by strong cheap envelope, mean [95% CI] | Decision |
|---|---:|---:|---|---|---|
| Development | 8 | 32 | 0.044381 [0.033124, 0.055638] | 0.000000 [0.000000, 0.000000] | negative |
| Fresh confirmation | 12 | 144 | 0.042460 [0.031656, 0.053264] | 0.000132 [-0.000158, 0.000422] | negative |

The oracle evaluates exactly the same six alternatives from a common predicted delivery state. Its computation is recorded offline. The strong envelope takes the best result of cheap information/travel ordering, short-rollout ordering and incremental prefix reuse at 0.75 s. That per-state envelope is privileged, not a deployed policy. The gate measures nominal opportunity on observed adaptive histories, not actual disturbed mission improvement.

Fixed-method checks guard against overinterpreting the privileged envelope. Development fixed-cheap regret was 0.000000 [0.000000, 0.000000]; fixed-reuse regret was 0.000000 [0.000000, 0.000000]. Fresh confirmation fixed-cheap regret is 0.000165 [-0.000128, 0.000457]; fixed-reuse regret is 0.000192 [-0.000116, 0.000500]. An all-zero interval describes zero observed variation in these states, not a universal bound on unseen missions.

The 0.25-second stress budget is a material limit to the conclusion: development envelope regret was 0.027609 [0.020490, 0.034727], and confirmation regret is 0.021592 [0.011612, 0.031571]. This secondary gap is not a positive learned result. In development, all positive-regret strong-method states were the 10-second requests, where only the retained continuation finished evaluation under the work-to-start guard. Better ordering alone was therefore not demonstrated to expose an affordable verified alternative. Learning or cheaper verification under tighter budgets remains an open question; the primary negative gate must not be generalized to every computation regime.

Failed episodes: development 0, confirmation 0. No failed case was excluded. The prespecified precision follow-up is used only when the development decision is unresolved; a conclusive negative gate does not trigger additional tuning or training.

## Computation and execution

![Common-state uncertainty and paired effects](figures/pilot/paid-computation-and-effects.png)

The figure separates common-state nominal costs from the end-to-end missions below. Its x axis is measured worker time, excluding the separately recorded admission task. Work allowances are 0.25/0.75 s; both use the same 1.5 s request-to-release slot, including a 0.5 s admission interval. Six candidates were selected for a bounded intervention family, not enlarged to favor learning.

| Online arm | Worker mean / p95 (s) | Admission mean (s) | Activations / requests | Worker overruns | Rejections |
|---|---|---:|---:|---:|---|
| adaptive | 0.055277 / 0.075378 | 0.000051 | 120 / 144 | 0 | {'stale_state_or_data': 16, 'stale_committed_command': 8} |
| cheap | 0.428876 / 0.697675 | 0.000062 | 112 / 144 | 0 | {'stale_state_or_data': 22, 'stale_committed_command': 10} |
| reuse | 0.436155 / 0.703957 | 0.000062 | 112 / 144 | 0 | {'stale_state_or_data': 22, 'stale_committed_command': 10} |

Mean stages per online decision; these partition worker elapsed and are not added twice:

| Arm | Copy/delivery | Ordinary policy | Generation | Features/order | Rollouts | Bookkeeping |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 0.002726 | 0.052495 | 0.000043 | 0.000003 | 0.000000 | 0.000009 |
| cheap | 0.002692 | 0.051902 | 0.000041 | 0.000293 | 0.373902 | 0.000045 |
| reuse | 0.002724 | 0.052392 | 0.000044 | 0.052150 | 0.328797 | 0.000048 |

GP/controller and future adaptive-policy computation inside rollouts is included in the rollout stage. Sensor GP append costs and setup are separate raw-ledger fields. Sensor callbacks occupy fixed control slots rather than adding a second delay. No learned feature/inference or training cost is hidden: no learner was run.

Execution replays measured synchronous work while incumbent motion and sensing continue. Admission uses the actual state/data and committed final-interval command. It rejects stale or late results without a full rerun. Whole-unit overruns are recorded and block later requests while busy; this is not hard preemption. Only a local common-state nominal no-worse comparison is supported. There is no monotonicity, actual-improvement or physical-safety theorem.

## End-to-end secondary comparison

Differences are candidate minus adaptive; negative favors the candidate. Intervals average paired conditions within each of the twelve geometries.

| Comparison | Terminal variance [95% CI] | Matched MSE [95% CI] | Matched RMSE [95% CI] | Mismatch MSE [95% CI] | Target gains / losses |
|---|---|---|---|---|---:|
| cheap_minus_adaptive | -0.072656 [-0.090646, -0.054667] | -0.162500 [-0.341868, 0.016868] | -0.099889 [-0.189269, -0.010509] | -0.044018 [-0.117890, 0.029855] | 14 / 2 (48 pairs) |
| reuse_minus_adaptive | -0.072048 [-0.090512, -0.053584] | -0.159096 [-0.340097, 0.021906] | -0.096915 [-0.188152, -0.005678] | -0.044175 [-0.118236, 0.029885] | 14 / 2 (48 pairs) |

The ordinary baseline is B2 adapted to the same paid service schedule. The earlier P, periodic DP and offline-route comparisons were not ported to this charged setting or compared with the old uncharged runs. No learned comparison or learner ablation is claimed.

## Matched truth, map error and grid checks

All paired arms/conditions in a geometry share one private joint GP draw at the union of receipt coordinates and query grids. Every repeated coordinate has the same latent value; sensor noise is indexed separately. Each estimator receives its own observations only. Values are generated after label-independent paths are fixed, never exposed to the planner. Feature-and-wave truth remains a separately labeled mismatch condition.

A separate calibration used 2,048 independent field and noise draws: spatial MSE/variance ratio 0.986301, 95% CI [0.966046, 1.006557]; nominal 95% pointwise coverage 0.951869 [0.949559, 0.954180]. Mean posterior variance was 0.376577 and mean spatial MSE 0.371419. These are Monte Carlo checks of the matched model, not identity with individual realized errors or RMSE. Exact repeated latent values and GP posterior formulas also passed numerical checks.

![Matched-field calibration](figures/pilot/calibration.png)

| Arm | Primary mean variance | 20x14 | 40x28 | Primary successes at .50 / .55 / .60 | Max posterior replay discrepancy |
|---|---:|---:|---:|---|---:|
| adaptive | 0.509357 | 0.511806 | 0.512410 | 21 / 27 / 37 of 48 | 0 |
| cheap | 0.436701 | 0.439483 | 0.440171 | 31 / 39 / 42 of 48 | 0 |
| reuse | 0.437309 | 0.440083 | 0.440769 | 31 / 39 / 42 of 48 | 0 |

Full per-grid error and threshold counts are in the analysis JSON; no threshold was retuned. Exactness is finite-dimensional at registered coordinates, up to documented numerical eigenvalue clipping and the estimator's fixed jitter. The GP interpretation follows [GPML Chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf).

## Cost accounting and final verification

| Arm | Worker + admission mean / p95 (s) | Setup per episode (s) | Sensor GP total per episode (s) |
|---|---|---:|---:|
| adaptive | 0.055328 / 0.075444 | 0.000152 | 0.000119 |
| cheap | 0.428938 / 0.697752 | 0.000213 | 0.000114 |
| reuse | 0.436217 / 0.704033 | 0.000194 | 0.000118 |

All online arms had zero worker overruns, sensor callback overruns and skipped requests in confirmation. Tests exercise overload paths; these episodes do not establish performance under sustained overload. The following diagnostic costs are offline profiling on ordinary-policy histories; their overruns are not additional executed mission overruns.

| Diagnostic arm / allowance | Worker mean / p95 (s) | Worker overruns | Finished evaluations within allowance |
|---|---|---:|---:|
| cheap/0.25 | 0.187867 / 0.269112 | 24 | 420 |
| cheap/0.75 | 0.436545 / 0.706572 | 0 | 756 |
| offline exhaustive | 0.577738 / 1.231381 | 0 | 864 |
| random/0.25 | 0.188607 / 0.269462 | 27 | 413 |
| random/0.75 | 0.431427 / 0.696343 | 0 | 755 |
| reuse/0.25 | 0.216610 / 0.315697 | 36 | 400 |
| reuse/0.75 | 0.438101 / 0.700664 | 0 | 749 |
| rollout/0.25 | 0.225872 / 0.314640 | 38 | 390 |
| rollout/0.75 | 0.446032 / 0.694921 | 0 | 723 |

| Completed batch | Episodes | Measured wall seconds | Use |
|---|---:|---:|---|
| smoke-v1 | 12 | 42.782 | engineering only |
| development-v1 | 32 | 387.899 | superseded correctness revision; no gate inference |
| development-v2 | 32 | 348.395 | primary development |
| confirmation-v1 | 144 | 606.222 | fresh frozen confirmation |

Confirmation private field setup and own-data error/grid reconstruction took 11.510 s total, including 10.684 s for field setup (0.074191 s amortized per episode). These offline costs and diagnostics are included in batch wall time, not added again. Calibration took 4.61 s. Training, learned-label generation and inference were not run (zero cost). Batch cost excludes implementation, audits and tests. Primary timings were serial with one BLAS thread; manifests record the environment.

Both simpler search arms lowered mean terminal variance, but each worsened variance in 7/48 paired condition episodes. Matched MSE and mismatch MSE/RMSE intervals include zero; matched RMSE intervals narrowly favor search. These secondary results use twelve independent worlds and do not establish a learned-method effect or universal map-error improvement.

Across 144 episodes, maximum absolute primary-to-40x28 variance difference was 0.005012; 20x14-to-40x28 was 0.000993. Adaptive successes change from 27 to 26 at .55 and 37 to 36 at .60 on dense grids; search-arm totals stay fixed. Threshold outcomes retain modest grid sensitivity. At primary thresholds .50/.55/.60, both arms gain/lose 10/0, 14/2 and 5/0 successes versus adaptive across 48 condition pairs, not 48 independent geometries.

When the batches were run, the full test suite (1406 tests) passed with coverage above the 80% requirement, together with Ruff and strict mypy. Eighteen comparisons against the code before this extension reproduced the earlier physical, GP and decision outputs; only timing fields differed.

Evidence audit (`scripts/audit_pilot_evidence.py`, which reads only saved records and never imports the planner): 100,036 comparisons, 0 failures across development and confirmation. All 10,560 motion intervals passed the modeled bounds/speed/curvature checks. Direct own-observation GP reconstruction, causal clocks, admission, frozen hashes, common latent values, noise indexing and split separation passed. This validates saved simulations, not physical safety or hardware behavior. [Audit record](../results/pilot/evidence-audit.json)

## Capability and claim matrix

| Category | Completed evidence | Boundary |
|---|---|---|
| Earlier FIELDWORK studies | M6/M7 comparisons, charged holonomic and native studies, ROS integration | No new efficacy or hardware claim |
| New engineering | Single-USV support; delayed adaptive continuations; bounded candidate evaluator; causal admission; indexed disturbances; prefix reuse | Discrete fixed-slot synchronous replay, conservative stale rejection |
| New validation | Timing/scientific tests; regression parity with earlier outputs; matched joint GP field; calibration; full project checks | Tests are not general theorems |
| New research evidence | Prospective development and fresh confirmation; verdict not justified at the predeclared 0.75-second allowance | Bounded six-candidate family, short missions, tested geometry distribution |
| Learner | Not implemented or trained | Conditional future work, not a completed capability |
| Later research | Broader search families, event-trigger learning, model transfer, two robots and hardware | Deferred; outside this bounded study |

## Review, limitations and verdict

Source and test reviews during development found and corrected six defects: hidden access to future losses, remaining-resource metadata, retained-continuation identity, reuse of pending ordinary decisions, worker/admission overlap and incomplete-batch analysis. Two more corrections followed development-v1, before any gate outcome was inspected: selected-result copying now happens inside the worker timer, and the greedy selector uses the actual time to the next sensing epoch after a delayed release. Development-v1 is kept and marked as superseded; development-v2 repeats the same split, gate, candidates, thresholds and analysis.

This extension provides an executable foundation and evidence for deciding whether learning has useful work to do. It does not supply a positive learned contribution. Strict stale rejection, sparse yaw shocks, fixed service windows, one field per confirmation geometry and short missions restrict generalization. The privileged cheap envelope is a conservative opportunity screen; a different search family or computation regime is a different future question, not a reason to retune this study.

Specific remaining questions: when larger justified families leave affordable headroom; whether bounded revalidation can preserve more useful disturbed decisions; whether gains survive longer missions and continuous disturbances; and whether later model transfer changes the result. Learning and its covariance/delivery-state ablations should remain conditional on fresh evidence.

## Evidence and reproduction

- [Pilot design and execution contract](../docs/pilot_design.md)
- [Reproduction commands](../docs/reproducing.md#single-usv-replanning-pilot)
- [Frozen protocols](../results/pilot/protocols/)
- [Development analysis](../results/pilot/development-analysis.json)
- [Confirmation analysis](../results/pilot/confirmation-analysis.json)
- [Calibration summary](../results/pilot/calibration-summary.json)
- [Evidence audit](../results/pilot/evidence-audit.json)

Each batch stores its frozen protocol, source hashes, seeds, environment, raw event and episode records, and private field realizations. The frozen protocols and analysis outputs are in `results/pilot/`; the raw batches (about 35 MB) are available on request.
