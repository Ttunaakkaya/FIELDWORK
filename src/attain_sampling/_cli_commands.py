"""Simulation command workflows, with numerical imports deferred until dispatch.

Argument parsing and error/exit-code policy stay in cli.py. These workflows own
running, saving, and presenting an explicitly selected experiment or recording.
"""

from __future__ import annotations

import argparse
import json

# The ECC source-profile configurations; see decisions D042-D043 in docs/decision_log.md.
ECC_STARTS = {"paper": (0.0, 75.0), "edge": (0.0, 58.0)}
ECC_SCALES = {"theorem": 1.0, "figure": 4.0}


def run_ecc_profile_command(args: argparse.Namespace) -> int:
    """Run one paired E0/E1 source-profile comparison and save it with its figures."""
    import gzip
    from datetime import UTC, datetime

    from attain_sampling.sim.ecc2025 import CONTROLLERS, EccProfileConfig, run_ecc_profile

    # Build both configurations first so invalid settings fail before anything is written.
    configs = {
        controller: EccProfileConfig(
            controller=controller,
            seed=args.seed,
            duration_s=args.duration,
            signal_variance=ECC_SCALES[args.scale],
            start_center=ECC_STARTS[args.start],
        )
        for controller in CONTROLLERS
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    destination = args.output / f"{stamp}-{args.scale}-{args.start}-s{args.seed}"
    destination.mkdir(parents=True, exist_ok=False)
    runs = {}
    for controller, config in configs.items():
        runs[controller] = run_ecc_profile(config)
        tag = "e0" if controller == "constraint_only" else "e1"
        with gzip.open(destination / f"{tag}.json.gz", "wt", encoding="utf-8") as stream:
            json.dump(runs[controller], stream, allow_nan=False)
    e0, e1 = runs["constraint_only"], runs["hierarchical"]
    summary = {
        "scope": "ECC 2025 source profile; qualitative comparison, not a numerical reproduction",
        "configuration": {
            "seed": args.seed,
            "start": args.start,
            "start_center": list(ECC_STARTS[args.start]),
            "scale": args.scale,
            "signal_variance": ECC_SCALES[args.scale],
            "duration_s": args.duration,
        },
        "E0": {"status": e0["status"], "failure": e0["failure"], **e0["summary"]},
        "E1": {"status": e1["status"], "failure": e1["failure"], **e1["summary"]},
        "project_choices": e1["project_choices"],
        "claim_limits": e1["claim_limits"],
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not args.no_figures:
        from attain_sampling.sim.ecc2025_figures import render_ecc_pair

        render_ecc_pair(e0, e1, destination / "figures", "pair")
    for label, run in (("E0 constraint-only (10)", e0), ("E1 hierarchical (17)", e1)):
        values = run["summary"]
        print(
            f"{label}: {run['status']} at {run['completed_time_s']:g} s, "
            f"J {values['J0']:.0f} -> {values['final_J']:.1f}, "
            f"MSE {values['initial_mse']:.0f} -> {values['final_mse']:.1f}"
        )
    print("Qualitative source-profile comparison; not a numerical reproduction of the paper.")
    print(f"Saved: {destination.resolve()}")
    return 0 if e0["status"] == e1["status"] == "completed" else 4


def run_independent_command(args: argparse.Namespace) -> int:
    if args.command == "demo":
        from attain_sampling.demo.server import serve

        serve(args.port, args.output)
        return 0
    if args.command in {"record", "export"}:
        from attain_sampling.demo.render import load_comparison, render_figures, render_video

        comparison = load_comparison(args.input)
        if args.command == "record":
            output = args.output or args.input.parent / "demo.mp4"
            render_video(comparison, output, seconds=args.seconds, fps=args.fps)
            print(f"Video: {output.resolve()}")
        else:
            output = args.output or args.input.parent / "figures"
            print(render_figures(comparison, output))
        return 0

    from attain_sampling.demo.runner import (
        benchmark,
        run_comparison,
        save_comparison,
        scenario_config,
    )

    config = scenario_config(
        args.scenario,
        robots=args.robots,
        seed=args.seed,
        duration_s=args.duration,
        model=args.model,
        gp_backend=args.gp_backend,
        sogp_max_basis=args.sogp_max_basis,
        sogp_novelty_tolerance=args.sogp_novelty_tolerance,
        controller=args.controller,
        qp_alpha=args.qp_alpha,
        qp_polygon_sides=args.qp_polygon_sides,
        qp_max_iter=args.qp_max_iter,
        qp_acceptance_tol=args.qp_acceptance_tol,
        dp_horizon_steps=args.dp_horizon_steps,
        dp_grid_shape=(args.dp_grid_nx, args.dp_grid_ny),
        dp_travel_weight=args.dp_travel_weight,
        p_controller_rollout=args.p_controller_rollout,
        p_retain_plan=args.p_retain_plan,
        p_event_triggers=args.p_event_triggers,
        p_deviation_trigger_m=args.p_deviation_trigger,
        p_intervention_trigger_mps=args.p_intervention_trigger,
        p_switch_margin=args.p_switch_margin,
        p_max_rollout_candidates=args.p_max_rollout_candidates,
        target_mean_variance=args.target_mean_variance,
    )
    methods = tuple(method.strip() for method in args.methods.split(","))
    if args.command == "benchmark":
        result = benchmark(
            config,
            seeds=[int(seed) for seed in args.seeds.split(",")],
            scenarios=args.scenarios.split(","),
            output_root=args.output,
            methods=methods,
        )
        print(f"Benchmark: {result['report_path']}")
        return 4 if result["failure_count"] else 0
    result = run_comparison(config, scenario=args.scenario, methods=methods)
    destination = save_comparison(result, args.output)
    print(
        json.dumps(
            {
                "mode": result["mode"],
                "status": result["status"],
                "failure_count": result["failure_count"],
                "selected_methods": result["selected_methods"],
                "runtime_s": result["runtime_s"],
                "output": str(destination),
                "mission_status": {
                    run["method"]: {"status": run["status"], "failure": run["failure"]}
                    for run in result["runs"]
                },
                "summary": {run["method"]: run["summary"] for run in result["runs"]},
            },
            indent=2,
        )
    )
    if not args.no_figures:
        from attain_sampling.demo.render import render_figures

        render_figures(result, destination / "figures")
    return 4 if result["failure_count"] else 0
