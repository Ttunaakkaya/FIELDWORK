# FIELDWORK final experimental report

Tolga Tuna Akkaya · 23 September 2026

The earlier frozen holonomic confirmation found 20/32 disturbed successes with recovery versus 13/32 for adaptive B2: +21.9 percentage points, 95% geometry-cluster interval +3.1 to +37.5. Those 32 paired scenarios represent 16 geometry clusters. The full 720-execution batch also contained controls, ablations and separate sensitivity blocks. Mean actual map RMSE was 0.2094 with recovery and 0.2090 with adaptation; the demonstrated benefit concerns the uncertainty target, not improved map accuracy.

Recovery met the target in 38/64 disturbed missions; adaptive planning met it in 36/64. The paired difference was +3.1 percentage points (95% geometry-cluster bootstrap interval +0.0 to +9.4; 32 independent geometry clusters).

Fixed routes met the target in 38/64 of these disturbed missions; that comparison is descriptive.

The predeclared practical target-attainment criterion did not pass. It required at least +10 percentage points and a 95% interval wholly above zero. The interval includes zero; added native success is not established.

The native method forecasts static directed-line continuations. It does not reproduce the holonomic method's ordinary-adaptive continuation. This is a native policy comparison and a static-route warning evaluation, not proof of literal algorithm transfer.

## Frozen native study

Target: 0.269458595. 600 executions; 32 fresh geometry clusters. Every execution passed the separate verifier (`scripts/verify_final_benchmark.py`), which recomputes motion, receipts and the GP posterior without importing the production code.

![Target successes by method](figures/native/native_success.png)

![Map error and planning cost](figures/native/native_error_cost.png)

| Method | Target hits | Mean variance | Map RMSE | Compute (s) |
|---|---:|---:|---:|---:|
| Fixed routes | 38/64 | 0.267 | 0.297 | 0.00 |
| Monitor only | 38/64 | 0.267 | 0.297 | 3.29 |
| Adaptive | 36/64 | 0.266 | 0.296 | 3.21 |
| Recovery | 38/64 | 0.266 | 0.297 | 3.02 |
| Ungated intervention | 38/64 | 0.266 | 0.297 | 2.79 |

On the nonintervening static-route monitoring stream: TP=26, FP=0, FN=0, TN=38. False alarms: 0/38 successful missions; missed failures: 0/26. 26 true warnings were already predicted at the initial request (median delivered lead 19.4 s). There were no emerging true warnings. This study therefore does not demonstrate detection of a developing failure. Warning availability is the delivered tick, not the request time. Successful recovery is never relabeled a false alarm. These classifications concern the monitored static continuation, not the adaptive baseline.

Terminal means use completed missions only: Fixed routes 64/64; Monitor only 64/64; Adaptive 64/64; Recovery 64/64; Ungated intervention 64/64.

The separate fixed-0.1-second diagnostic, using the first eight fresh geometries, gave recovery 10/16 target hits and adaptation 10/16. This diagnostic does not replace the measured-time primary comparison.

On the denser 45 x 17 grid, 600/600 completed executions meet the same numeric threshold (largest dense-grid mean 0.257291). The target criterion is tied to the original 23 x 9 grid; this saturated sensitivity check does not establish robustness to the spatial averaging rule.

Recovery and fixed routes had identical target-success labels across all 120 matched scenario/timing cases. Both primary gains over adaptation came from one geometry, h12, where recovery activated no route change: it avoided the adaptive route's harm rather than rescuing a fixed-route failure. Target labels also remained unchanged across nominal, early-hold and late-hold conditions within each method/geometry/timing case. No native rescue from the imposed holds was demonstrated.

## ROS execution

Recorded native ROS motion, received scalar values, posterior summaries, source/profile hashes and asynchronous route timing were checked by a separate verifier. All attempts are retained. Six predetermined development-case d00 checks each completed 200 control ticks and received 22 measurements. The delayed/stale diagnostic rejected five expired plans and exercised three freshness holds. Final receipt lag was at most 3.75 ms after the 20 s motion deadline; callbacks may drain afterward, so this is not a hard wall-time receipt deadline. Recovery activated no route changes in these already-feasible runtime cases; they establish integration, not recovery benefit.

## All declared scenario and timing results

### measured / nominal

| Method | Hits / missions | Mean variance | Actual RMSE | Compute / mission (s) |
|---|---:|---:|---:|---:|
| Fixed routes | 19/32 | 0.267848 | 0.297441 | 0.000 |
| Monitor only | 19/32 | 0.267848 | 0.297441 | 3.407 |
| Adaptive | 18/32 | 0.266741 | 0.294536 | 2.382 |
| Recovery | 19/32 | 0.266731 | 0.296842 | 2.893 |
| Ungated intervention | 19/32 | 0.266660 | 0.296922 | 2.705 |

### measured / early_hold

| Method | Hits / missions | Mean variance | Actual RMSE | Compute / mission (s) |
|---|---:|---:|---:|---:|
| Fixed routes | 19/32 | 0.267212 | 0.296603 | 0.000 |
| Monitor only | 19/32 | 0.267212 | 0.296603 | 3.063 |
| Adaptive | 18/32 | 0.266120 | 0.295247 | 3.063 |
| Recovery | 19/32 | 0.266118 | 0.296226 | 3.040 |
| Ungated intervention | 19/32 | 0.266030 | 0.296421 | 2.690 |

### measured / late_hold

| Method | Hits / missions | Mean variance | Actual RMSE | Compute / mission (s) |
|---|---:|---:|---:|---:|
| Fixed routes | 19/32 | 0.267597 | 0.297513 | 0.000 |
| Monitor only | 19/32 | 0.267597 | 0.297513 | 3.518 |
| Adaptive | 18/32 | 0.266436 | 0.296794 | 3.347 |
| Recovery | 19/32 | 0.266499 | 0.296909 | 3.008 |
| Ungated intervention | 19/32 | 0.266414 | 0.296706 | 2.884 |

### measured / primary_disturbed

| Method | Hits / missions | Mean variance | Actual RMSE | Compute / mission (s) |
|---|---:|---:|---:|---:|
| Fixed routes | 38/64 | 0.267405 | 0.297058 | 0.000 |
| Monitor only | 38/64 | 0.267405 | 0.297058 | 3.290 |
| Adaptive | 36/64 | 0.266278 | 0.296021 | 3.205 |
| Recovery | 38/64 | 0.266308 | 0.296567 | 3.024 |
| Ungated intervention | 38/64 | 0.266222 | 0.296563 | 2.787 |

### fixed_0.1 / nominal

| Method | Hits / missions | Mean variance | Actual RMSE | Compute / mission (s) |
|---|---:|---:|---:|---:|
| Fixed routes | 5/8 | 0.268518 | 0.325186 | 0.000 |
| Monitor only | 5/8 | 0.268518 | 0.325186 | 3.368 |
| Adaptive | 5/8 | 0.267912 | 0.318205 | 2.798 |
| Recovery | 5/8 | 0.267721 | 0.323009 | 3.497 |
| Ungated intervention | 5/8 | 0.267687 | 0.323022 | 2.608 |

### fixed_0.1 / early_hold

| Method | Hits / missions | Mean variance | Actual RMSE | Compute / mission (s) |
|---|---:|---:|---:|---:|
| Fixed routes | 5/8 | 0.267872 | 0.323986 | 0.000 |
| Monitor only | 5/8 | 0.267872 | 0.323986 | 2.819 |
| Adaptive | 5/8 | 0.267237 | 0.316305 | 2.403 |
| Recovery | 5/8 | 0.267074 | 0.320111 | 3.352 |
| Ungated intervention | 5/8 | 0.267043 | 0.320056 | 2.906 |

### fixed_0.1 / late_hold

| Method | Hits / missions | Mean variance | Actual RMSE | Compute / mission (s) |
|---|---:|---:|---:|---:|
| Fixed routes | 5/8 | 0.268219 | 0.319247 | 0.000 |
| Monitor only | 5/8 | 0.268219 | 0.319247 | 2.642 |
| Adaptive | 5/8 | 0.267456 | 0.311812 | 2.744 |
| Recovery | 5/8 | 0.267392 | 0.315774 | 2.665 |
| Ungated intervention | 5/8 | 0.267366 | 0.315103 | 3.058 |

### fixed_0.1 / primary_disturbed

| Method | Hits / missions | Mean variance | Actual RMSE | Compute / mission (s) |
|---|---:|---:|---:|---:|
| Fixed routes | 10/16 | 0.268046 | 0.321617 | 0.000 |
| Monitor only | 10/16 | 0.268046 | 0.321617 | 2.731 |
| Adaptive | 10/16 | 0.267347 | 0.314059 | 2.574 |
| Recovery | 10/16 | 0.267233 | 0.317942 | 3.008 |
| Ungated intervention | 10/16 | 0.267204 | 0.317579 | 2.982 |

## Limits

- Two ideal kinematic robots; no hydrodynamics or hardware guarantee
- Fixed ExactGP and synthetic fields; variance is not map error
- Native recovery forecasts static routes, not holonomic adaptive-tail transfer
- Measured desktop timing depends on background load
- No measurement loss in this motion study; earlier negative loss result preserved
- One primary contrast; all secondary intervals are descriptive and unadjusted.
- Geometry clusters are the independent units, not all method executions.
- Dense-grid values do not change the fixed primary target.
- Warning margins concern static-route continuation; warning quality cannot establish failure detection for the adaptive comparator.

The selected ordinary comparator is the best observed horizon within a bounded 81-line-pair family, not a demonstrated optimum among coverage planners. Initial layouts vary within two east/west lane families; fixed rays and boundary stops further limit generalization.

The measurement-loss pilot and receipt-forecast refinement remain negative results.

## Evidence

- Frozen protocol: [results/native/protocol.json](../results/native/protocol.json); SHA-256 `da88160d4f820118ba18e242132a5e7bd66a184568341677dc9415acf37a4c32`.
- Analysis: [results/native/analysis.json](../results/native/analysis.json); SHA-256 `4a37b9a57336a0f3bd614a4f3ebbe5b272f86bd39e54b1af2b0df9c868063292`.
- Commands: [docs/reproducing.md](../docs/reproducing.md#native-benchmark-model).
- Raw trajectories, the verification record, the ROS run records and the earlier holonomic confirmation evidence are available on request.

## References

- M. Suenaga, M. Hanif, K. Uto and T. Hatanaka. Hierarchical Multi-Robot Data Sampling for Environmental State Estimation through Online Gaussian Process. European Control Conference, 2025, pp. 304–311. [doi:10.23919/ECC65951.2025.11187026](https://doi.org/10.23919/ECC65951.2025.11187026)
- Hatanaka Laboratory. Multi-USV Benchmark, commit [79e77ce](https://github.com/htnk-lab/Multi-USV-Benchmark/tree/79e77cecf28a2ccfeebe5ce8eb3cd0c60c3c5b35): pool geometry, IdealAgent vehicle model, LOS and heading controllers.
- D. P. Bertsekas. Constrained Multiagent Rollout and Multidimensional Assignment with the Auction Algorithm. [arXiv:2002.07407](https://arxiv.org/abs/2002.07407), 2020.
- V. Suryan and P. Tokekar. Learning a Spatial Field in Minimum Time with a Team of Robots. [arXiv:1909.01895](https://arxiv.org/abs/1909.01895).
- K. Jakkala, S. Agarwal, J. O'Kane and S. Akella. Informative Path Planning with Guaranteed Estimation Uncertainty. [arXiv:2602.05198](https://arxiv.org/abs/2602.05198), 2026.
- X. Dai, A. Lederer, Z. Yang and S. Hirche. Can Learning Deteriorate Control? Analyzing Computational Delays in Gaussian Process-Based Event-Triggered Online Learning. [arXiv:2305.08169](https://arxiv.org/abs/2305.08169), 2023.
- C. E. Rasmussen and C. K. I. Williams. Gaussian Processes for Machine Learning, Chapter 2. MIT Press, 2006. [PDF](https://gaussianprocess.org/gpml/chapters/RW2.pdf)
