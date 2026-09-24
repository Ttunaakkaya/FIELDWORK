# Decision log

Each entry records a decision, the evidence behind it and what it changes. A later
entry supersedes an earlier one instead of changing its decision.

M1–M8 are the project milestones: M1 holonomic control, M2 timed planning, M3 sparse
online GP, M4 plan management (policy P), M5 ECC 2025 source alignment, M6 held-out
holonomic comparison, M7 USV transfer and M8 presentation. G-labels are the research
gates of the first project plan.

| Date | ID | Decision | Evidence | Gate effect |
|---|---|---|---|---|
| 2026-09-01 | D001 | Initialize a clean Git repository with Python 3.11 and `uv` | Reproducible, locked CPU environment | Infrastructure only |
| 2026-09-01 | D002 | Use one strict YAML + dataclass configuration system | Avoid dual Hydra/custom semantics | Infrastructure only |
| 2026-09-01 | D003 | Keep NumPy/SciPy/CVXPY/OSQP/Clarabel CPU-first | Workload and primary algorithms are CPU-oriented | Infrastructure only |
| 2026-09-01 | D004 | Lock all ECC method configs until full-text audit | Anchor equation/variance semantics unavailable | G0 remains open |
| 2026-09-01 | D005 | Make latent/predictive selection explicit in GP protocol | GPML Chapter 2 | Enables M1/M2 |
| 2026-09-01 | D006 | Use keyed observation innovations, not a shared stateful stream | Paired adaptive-controller fairness | Enables experiment pairing |
| 2026-09-01 | D007 | Base certificates on exact/frozen covariance rollout | Csató-Opper pruning score depends on `alpha` and labels | Narrows future G3/G5 claim |
| 2026-09-01 | D008 | Do not claim IVAR submodularity or `1-1/e` | Krause et al. Section 8 A-optimality counterexample | Narrows optimizer claim |
| 2026-09-01 | D009 | Report integrated and maximum latent variance separately | RSS 2026 closest-work audit | Improves metric coverage |
| 2026-09-01 | D010 | Define novelty as online executable-prefix reference plus disturbance accounting | Suryan 2020; Jakkala 2024/2026; constraint-control/CBF prior art | No `first` language |

| 2026-09-08 | D011 | Prioritize a working independent simulator and demo; defer broad literature review and new proofs | A working, inspectable system comes before new theory | G0 blocks ECC reproduction only |
| 2026-09-08 | D012 | Archive the earlier exact-GP diagnostic and planning notes byte-for-byte with a SHA-256 manifest | 23 files hashed; 11 diagnostic tests pass | Kept outside this repository |
| 2026-09-08 | D013 | Compare deterministic sweep, nominal open-loop information greedy and execution-feedback replanning | Project scope | Empirical method comparison, no novelty claim |
| 2026-09-08 | D014 | Adopt the M0–M8 milestone plan; preserve v0 and implement SOGP, MDP/DP, QP and budget management next | Revised project plan | Replaces the earlier scope and order; the ECC audit does not block independent development |
| 2026-09-08 | D015 | Archive superseded notes, drafts and builds before removal; retain hash packages, raw results and source ledgers | Verified external archive | Maintenance only; no new algorithm or superiority claim |
| 2026-09-08 | D016 | Mark the ECC-specific assumptions as such and leave the attainability-bound assumption unproven | Revised scope, not new mathematical evidence | No previously open assumption is proved by this change |
| 2026-09-09 | D017 | Implement M1 as a centralized holonomic tracking QP with conservative speed polygon, domain, CBF and whole-segment separation checks; retain default filter | M1 design, 54 completed development missions and raw-record audits | M1 implemented; no GP decay constraint, USV QP, ECC reproduction or physical safety claim |
| 2026-09-09 | D018 | Tighten OSQP relative tolerance to zero without relaxing the independent 1e-7 acceptance check; preserve rejected pilot and all partial runs | M1 validation, numerical rejection and partial-artifact tests | Solver success alone never authorizes motion; failure is not mission impossibility; M2 next |
| 2026-09-14 | D019 | Implement independent M2 periodic B3: finite-horizon frozen-reward Bellman candidates, rotating robot orders, exact joint GP selection and scheduled sampling targets | M2 design, exhaustive tiny Bellman tests and recorded closed-loop development cases | Not a full belief-MDP, source-audited ECC planner, controller rollout or global optimum; M3 SOGP next |
| 2026-09-14 | D020 | Keep one global sample clock and mission deadline; validate active incoming/outgoing plan links and real received-data provenance | Fractional-clock and stale-plan-ID regressions; partial planner/QP failure records; M2 results | No fabricated final sample, no reset budget, no stale execution-plan labels; M4 recovery remains pending |
| 2026-09-15 | D021 | Move the sampling-epoch enumeration into one shared clock module | A plan horizon and a mission budget must not disagree about which epochs exist | Enables M4; M2 behaviour unchanged |
| 2026-09-15 | D022 | Add a lookahead-free greedy candidate generator behind a DP settings flag | Separates the value of the Bellman horizon from the value of plan management | M2/B3 default unchanged; feeds M4 candidate set |
| 2026-09-15 | D023 | Score P candidates at nominal controller-rollout positions, not commanded cells | Execution-aware scoring is P's core idea; B3's geometric arrival is the ablation | Core M4 contribution; nominal only, not robust |
| 2026-09-15 | D024 | Extend every candidate to the deadline with an executable hold continuation | Equal remaining sensing budget is required for a fair mission-end comparison, and an executable plan makes the value an upper candidate | Mission-end value is never presented as an attainability floor |
| 2026-09-15 | D025 | Keep the plan in force unless beaten by `p_switch_margin` times current mean variance | Prevents plan oscillation between equivalent candidates; margin is recorded | Development setting, frozen before final evaluation |
| 2026-09-15 | D026 | Bound the rollout candidate set (`p_max_rollout_candidates`, default 6) | Measured pilot: rolling every candidate dominated decision cost; hold and retained plan are never dropped | Bounded search; skipped candidates recorded, no claim about them |
| 2026-09-15 | D027 | Trigger on control-correction magnitude, not the boolean intervention flag | The QP adjusts nearly every command, so the flag re-decided on numerical noise | Event triggers reflect real execution loss |
| 2026-09-15 | D028 | Allow a shortened horizon only for a retained plan, and audit it | A retained remainder legitimately runs out; any other short horizon would hide dropped epochs | Evidence contract tightened |
| 2026-09-15 | D029 | Close M5 on its documented explicit-gap branch; no ECC equation implemented | ECC 2025 (pp. 304-311) is IEEE-only and no open copy was found; the plan defines this fallback | Reproduction remains an explicit, itemised gap |
| 2026-09-15 | D030 | Move the nine source questions into a machine-checked ledger with per-topic unlock | Prose across three documents could drift; a blocked claim could be downgraded to a guess | `require_unlocked()` refuses every ECC claim whose topic is open |
| 2026-09-15 | D031 | A topic unlocks only from a page/equation citation, enforced by the dataclass | Prevents a remembered or adjacent-paper equation from unlocking a claim | Verified topics without evidence, and blocked topics with evidence, are rejected |
| 2026-09-15 | D032 | Assert ledger consistency with paper_audit.md, equation_map.md and the locked YAML | Documentation and code must not diverge about what is still open | Test failure if any of the four records drifts |
| 2026-09-15 | D033 | Obtain the ECC 2025 full text and audit all nine source topics | IEEE Xplore PDF via TUM subscription, SHA-256 recorded as S01; page/equation citations in [equation_map.md](equation_map.md) | Every topic verified; `reproduction_available` is true |
| 2026-09-15 | D034 | Record what the paper does not state as source gaps rather than inferring values | Seeds, ground-truth mixture parameters, initial positions, `alpha_ca`, `U` and the control period are absent from the text | Nine recorded project choices; figure reproduction is bounded to qualitative comparison |
| 2026-09-15 | D035 | Keep the `ecc2025` profile unimplemented until its acceptance tests exist | Auditing equations is not implementing them; no run may call itself a reproduction yet | Config stays `audited_implementation_pending` |
| 2026-09-15 | D036 | Correct the anchor citation's first author to Masaya Suenaga | Read from the paper's title page; the bib entry said "Kohei" | `references.bib` fixed from the source |
| 2026-09-15 | D037 | Implement `ξ_i1` from the derivation of (14)–(15), not from the printed (12) | Printed (12) omits the `[z*]_{N+1}` factor on the basis term and the `∩V_i` restriction; finite differences against `Ĩ_il` agree with the derivation to ~1e-10 and reject the printed grouping by a relative 1.1–9.5 | Recorded reading; Theorem 1's substance unaffected |
| 2026-09-15 | D038 | Add the paper's decay-rate row as `control/rate_constraint.py`, separate from the M1 tracking QP | M1 shipped without a GP performance constraint precisely because the inequality was unaudited; the source profile now has it while the independent profile stays unchanged | No independent result changes |
| 2026-09-16 | D039 | Solve the paper's per-robot QP with Clarabel, not OSQP | The paper uses CVXOPT, an interior-point method (p. 310); OSQP stopped at its iteration limit once `kappa = 15` nominal input met a near-zero `xi_i1` | Source profile only; the M1 controller keeps OSQP; every solution is re-checked on all original rows |
| 2026-09-16 | D040 | Normalise QP rows and drop barrier rows the speed disk cannot reach | A far neighbour gave coefficients ~1e2 against bounds ~1e4 and stalled Clarabel; captured as a regression test | Feasible set unchanged; a rejected solve is recorded as a failed run, never replaced |
| 2026-09-16 | D041 | Replan after every sample (text, Fig. 5) and test novelty at every step (SOGP [22]) | Algorithm 1 replans only on an empty route; p. 305 states the `beta < omega` discard only at capacity; ledger R02, R03 | Recorded readings; each run lists them in `project_choices` |
| 2026-09-16 | D042 | Run Theorem 1's scale `k(x,x) = 1` as primary and `k(x,x) = 4` as a figure-scale sensitivity; keep `gamma = 60` | Figs. 3 and 6 start near 3600 on 900 points; the ~57-per-epoch drop they show is not attainable at either scale; ledger R04, R05 | Two configurations per start; no parameter re-tuned to match a figure |
| 2026-09-16 | D043 | Keep the starting square `(0, 75)` as primary and add an edge start `(0, 58)` | From the square, eq. (12) moves a robot under (10) at 1e-6 to 1e-5 m/s, yet Fig. 2 shows all robots inside `F` by 320 s; figures place the other robots near the edge; ledger R06 | The paper's deadlock mechanism can only be exercised where E0 can move |
| 2026-09-16 | D044 | Declare eight qualitative criteria from the paper's own statements before the batch and report counts | Five paired seeds, four configurations; `criteria_declared.json` written before the first run; the first batch was stopped after five unread runs to fix the recorded start description and keep failed runs | No criterion, threshold or setting changes after results are seen |
| 2026-09-16 | D045 | Render figures for every paired run and show the pre-named seed 7 in the report | Showing a chosen seed after seeing all of them would be selection | `scripts/figures_m5.py` draws all pairs from recorded runs only |
| 2026-09-16 | D046 | Close M5 as an implemented source profile with a qualitative, partly negative comparison | Batch `11099e`: 40 runs, 0 failed; the paper's E1-over-E0 ranking holds only where E0 cannot enter `F` (A, C); from the edge (B, D) E0 ends with lower `J` and no pre-declared stall; paths are label-independent below `n_d,max`, so seeds vary only the field; M5 results | No criterion re-tuned; not a numerical reproduction; the negative results are kept |
| 2026-09-17 | D047 | Design M6 from a development-seed pilot: 4 robots, 90 s, 40 held-out tasks per block, SOGP capacity 32, fixed target 0.0474 | Pilot on seed 7 only: P costs ~17 s per mission and 400 jobs fit in minutes on 16 workers, so 40 tasks replace the plan's starting 20; SOGP-64 never fills (~53 samples) and matched exact GP exactly; target = median of B3's mission-end mean variance on development seeds 7, 19, 31 (combined, 4 robots), rule fixed before computing it | Held-out seeds 9001-9040 never used in development; smoke tests run only on development seeds (`--dev-seeds`) |
| 2026-09-17 | D048 | Freeze the M6 protocol `m6-heldout-v1` before any held-out run | `configs/independent/m6_protocol.yaml`, SHA-256 (LF) `b409016561c4116cb69a169205754ec46d047695cead9ca03f7a3449dcb80ee2`, pinned in `eval/m6.py`; M6 protocol | `run_m6.py` refuses a changed protocol; any later change turns results into development evidence and needs new tasks |
| 2026-09-17 | D049 | Close M6 with a negative primary result and narrow the P claim | Batch `609588`: 400 jobs, 0 failed runs; P − B3 field RMSE intervals include 0 in all five scenarios at 11-46 s more planning per mission; B2 beats B3 and P under dropout, drift and combined; rollout changed 3 of 40 tasks; warnings discriminate only in the last ~4-8 epochs; M6 results | No P superiority claim; the protocol is not re-run or re-tuned; follow-up hypotheses need new pre-declared studies |
| 2026-09-17 | D050 | Add the explicit M7 vehicle class `usv_curvature`: forward-only, curvature at most 1/R (R = 4.44 m), exact arcs, may stop, cannot turn on the spot | A USV result must name its vehicle class; the original `usv` turns on the spot, so a planner never faces a turning constraint; M7 design | The original `usv` and all holonomic results are unchanged |
| 2026-09-17 | D051 | Keep a private loiter circle for every robot as a filter invariant instead of relying on stopping | Development loop: with stopping as the fallback, robots were stopped in 57 % of robot-steps (forward-only vehicles facing each other can never move again); with loiter circles none stopped and the fleet flew 93-95 % of its maximum path | Starts are staggered so the invariant holds from the first step |
| 2026-09-17 | D052 | Replace the heading-bin cell DP with a motion-primitive Bellman tree for B3 and P on the USV | Development seeds only: the heading-bin B3 flew 170-310 m against ~700 m for B2, and rounded headings made every candidate fail its exact re-check for 8 epochs; with primitives B3 flew 534 m at mean variance 0.0329 on seed 7 nominal | B3 stays a strong comparator on this vehicle; the rejected design is recorded in M7 design |
| 2026-09-17 | D053 | Add a straight-line-planner block (M2 planner on inset cells) with and without P's rollout | The M6 open question: does the rollout matter where the controller cannot reach what the planner assumes? | Its B3 must be identical across the two variants, which the analysis checks |
| 2026-09-17 | D054 | Carry M6's target rule to the USV profile: target 0.156 | Median of B3's mission-end mean variance on development seeds 7, 19, 31, combined (0.1557); the development values were visible when the unchanged M6 rule was applied | Stated in the protocol; no other setting was tuned for the USV |
| 2026-09-17 | D055 | Freeze the M7 protocol `m7-usv-heldout-v1` before any held-out run | `configs/independent/m7_protocol.yaml`, SHA-256 (LF) `8a9a4d71120718a9ed7a05a368d1f65ab244f9751b6bfeab74a3c7810eba296d`, pinned in `eval/m7.py`; new seeds 9101-9140, M6's held-out seeds excluded | `run_m6.py --milestone m7` refuses a changed protocol |
| 2026-09-17 | D056 | Report the M7 v1 held-out result as run, and name the comparator defect it exposed | Batch `8b2fe1` (400 jobs, 0 failures): P beat B3 under drift (-0.035 RMSE) and combined disturbance (-0.035), but B3 flew 405-411 m there and was worse than sweep. Post-hoc diagnosis from the raw records: the primitive planner checked containment on sampled arc points with a margin of half a sub-interval (0.16-0.31 m), stricter than the controller's invariant; a robot whose only inside circle came within that margin of an edge kept only the stop, and a stopped robot never changes state, so it stayed stopped for the rest of the mission (41 % of B3's robot-epochs under drift) | v1 is not evidence that P beats a sound B3 on this vehicle; M7 results |
| 2026-09-17 | D057 | Correct the planner's containment check to exact arc bounds and declare a v2 confirmation on new tasks | The corrected check admits every arc the controller's invariant admits, so a robot with an inside circle can always continue along it (regression test). Development seeds only: B3 combined flew 620-656 m instead of ~405 m | v2 repeats v1 unchanged except the code fix, seeds 9201-9240 (M6 and v1 seeds excluded) and the target from the unchanged rule (0.0774); the straight-line block uses no primitives and is a replication |
| 2026-09-17 | D058 | Freeze the M7 v2 protocol `m7-usv-heldout-v2` before any v2 held-out run | `configs/independent/m7_protocol_v2.yaml`, SHA-256 (LF) `1cbb33f8542faeb8b81200e23cc155c98e1a793692d4b55ef72e4bd9cecd5f88`, pinned in `eval/m7_v2.py`; development smoke on seeds 7 and 19 only | `run_m6.py --milestone m7v2` refuses a changed protocol; v2 is the M7 answer for the corrected comparator, v1 stays reported |
| 2026-09-18 | D059 | Guided showcases are four recorded comparisons on development seeds, never held-out tasks | The demo has four demonstrations, and demo selection is kept separate from evidence. Seeds 7, 19 and 7 are fixed for the first three. The no-gain card uses a stated rule, the largest P − B3 RMSE under loss among seeds 7, 19 and 31, and lists all three values (seed 19: +0.0000; 7: −0.0098; 31: −0.0115) | Every card names the held-out result that carries its claim; card numbers are computed from the pinned recording (`scripts/make_showcases.py`) |
| 2026-09-18 | D060 | Extend the demo for M8 without new planning logic: turn-constrained USV, B3 | P side by side, plain-language decisions, and a fixed target against P's forecast | The viewer must see B3 and P on the same world, why a plan changed, and the target apart from the forecast, without technical log names on the main screen | Recorded decision codes map to sentences in one table, which a test keeps complete; USV plans are redrawn as their exact primitive arcs |
| 2026-09-18 | D061 | Build the note, figures and video only from frozen analyses, raw records and showcases, in English | Every claim must link directly to result records. Tables and numbers in the note are filled from `analysis.json` (`scripts/build_note.py`); the figures carry a hash manifest | The internal milestone reports were written in Turkish and are not part of this repository |
| 2026-09-18 | D062 | Correct the M6 report's description of B2's candidate set | While writing the note: B2 picks among eight full-reach directions from the actual position, not a continuous set; on the USV it also scores the controller-reached endpoint | Hypothesis wording only; no result changes |
| 2026-09-20 | D063 | Give the fixed mission target priority over D025's retention margin only when `best_mean <= target < retained_mean`; choose the already-evaluated best accepted candidate and record the target-crossing reason | A synthetic retention probe distinguishes selected-plan and candidate-best forecasts | Source-versioned contract correction, not empirical recovery or superiority; supersedes D025 only for this case. All other retention, tie-break and no-target behavior stays unchanged. `target_risk.margin/status` retain candidate-best semantics; the selected forecast remains separately recorded. Historical protocols and artifacts are unchanged. |

| 2026-09-21 | D064 | Withdraw D037's missing-factor allegation without changing the implemented derivative | Rereading the printed page: Eq. (12) puts the appended coefficient outside the bracket, multiplying both query and basis terms. The deliberately factor-deleted test expression is a negative control, not the paper's equation. | Supersedes only D037's factor attribution. Preserve the dated record and numerical evidence. The local-versus-global summation-set question and virtual-basis/SOGP-posterior distinction remain separate. |

Research-gate decisions below use separate entries with `PASS`, `CONDITIONAL PASS` or
`FAIL`, the configuration hash and links to evidence.

## D065 - Final native comparison, 23 September 2026

Preserve the infeasible 20-by-14-m fixture; use a prospectively declared source-pool task with a development-only
target and a bounded, selected ordinary comparator. Freeze static-line native
recovery as a separate policy comparison, not literal holonomic adaptive-tail
transfer. One primary contrast and all controls remain visible.

The 600-execution study passed integrity checks but **FAIL**ed its practical
improvement criterion: recovery 38/64, adaptation 36/64, fixed routes 38/64;
paired difference +3.125 points, 95% cluster interval [0, 9.375]. All true warnings
were initial; no hold-induced rescue was established. Dense-grid same-threshold
outcomes saturated. This is a completed negative/limited native result; do not
retune it or promote a secondary result. The earlier positive holonomic result
and negative loss studies remain unchanged.

Protocol SHA-256: `da88160d4f820118ba18e242132a5e7bd66a184568341677dc9415acf37a4c32`.
The frozen protocol records the hash of every source file it ran with.
Evidence: [final report](../reports/final_report_2026-09-23.md),
[protocol](../results/native/protocol.json) and
[reproduction commands](reproducing.md#native-benchmark-model).

## D066 - Single-USV replanning pilot, 24 September 2026

Test whether learning an evaluation order has useful work to do when each replan
must fit a fixed 1.5-second release slot on the curvature-limited USV. Six
candidates, 0.25/0.75-second work allowances, practical effect 0.01 mean latent
variance and precision half-width 0.005, all fixed before the development run.
Development-v1 was superseded by two implementation corrections made before any
gate outcome was inspected; development-v2 repeats it unchanged otherwise.

The gate was **negative** in development (8 geometries) and in fresh confirmation
(12 geometries): improvement still missed by cheap ordering at 0.75 s was 0.000132
[-0.000158, 0.000422]. No ranker is trained. The 0.25-second diagnostic retains
0.021592 [0.011612, 0.031571] of headroom, so the negative verdict does not extend
to tighter budgets. Do not retune this study; a different budget or candidate
family is a new frozen study.
Evidence: [report](../reports/single_usv_pilot_2026-09-24.md) and
[protocols and analyses](../results/pilot/).
