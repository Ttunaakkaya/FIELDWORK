# ECC 2025 paper audit

I audited the full text of Suenaga, Hanif, Uto and Hatanaka (ECC 2025) on
15 September 2026 and implemented the separate `ecc2025` source profile on
16 September. The profile supports a qualitative comparison, not a numerical
reproduction: the paper does not publish seeds, ground-truth mixture parameters or
exact starting positions. Page and equation citations for every answer are in the
[equation map](equation_map.md).

## Facts from the authors' public page

These were recorded before the full text was available and kept as provenance. They
never unlocked a paper-specific claim.

| Fact | Evidence class | Consequence in the code |
|---|---|---|
| Three robots | `AUTHOR_PAGE` | Stored as a verified public value |
| 120 m x 120 m workspace | `AUTHOR_PAGE` | Stored as a verified public value |
| Sampling every 10 s | `AUTHOR_PAGE` | The independent simulator samples every 5 s |
| 900 evaluation points (30 x 30) | `AUTHOR_PAGE` | Paper and report grids stay separately named |
| Central sparse online GP | `AUTHOR_PAGE` | The belief backend is not called fully distributed |
| Per-robot QP on a Voronoi share | `AUTHOR_PAGE` | The distributed controller is checked against a centralized oracle |
| Collision-avoidance barrier | `AUTHOR_PAGE` | Safety and performance constraints stay separate |
| Constraint-only controller deadlocks | `AUTHOR_PAGE` | Qualitative target E0 |
| Coarse MDP uses uncertainty and distance | `AUTHOR_PAGE` | The planner returns a timed sample plan, not only waypoints |
| Hierarchy reaches remote uncertain regions | `AUTHOR_PAGE` | Qualitative target E1 |
| Both methods eventually lose the requested rate | `AUTHOR_PAGE` | The failure mechanism is audited rather than assumed |

## Audit questions

These nine questions are mirrored by the machine-checked ledger
`attain_sampling.sources.ecc2025` (topics T01–T09). Tests keep the ledger, this list
and the equation map consistent, and a paper-specific claim is refused while its
topic is open. All nine are now answered from the full text.

1. **T01** — Does the objective use latent posterior variance, observation-predictive variance, or a
   different sparse-GP variance quantity?
2. **T02** — Is the field integral a normalized sum, unnormalized sum, maximum, or another form?
3. **T03** — Which Csató-Opper equations and basis admission/pruning score are used?
4. **T04** — Is dictionary pruning label-dependent, and in what order are simultaneous robot samples
   processed?
5. **T05** — What is the exact desired-decay inequality, sign convention, slack convention, and slack
   penalty?
6. **T06** — Which safety CBF and robot dynamics are used, and are workspace/input constraints present?
7. **T07** — How is the global objective partitioned and what information is centralized?
8. **T08** — What are the MDP states, actions, transition, reward, horizon, discount, cell construction,
   assignment, and replanning trigger?
9. **T09** — What are all numerical parameters, initial conditions, field definition, seeds, and figure
   snapshot times?

The sentence on the authors' page that sensor noise prevents the variance from
reaching zero is a reported interpretation. It was not enough on its own to classify
the variance mathematically; the full text (Theorem 1 and eq. (4)) settles T01.
