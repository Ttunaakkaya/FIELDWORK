"""Command-line interface and explicit research-gate guards."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import sys
from collections.abc import Sequence
from pathlib import Path

from attain_sampling._cli_commands import (
    ECC_SCALES,
    ECC_STARTS,
)
from attain_sampling._cli_commands import (
    run_ecc_profile_command as _ecc_profile_command,
)
from attain_sampling._cli_commands import (
    run_independent_command as _independent_command,
)
from attain_sampling.config import ConfigError, ProjectConfig, load_project_config
from attain_sampling.sources.ecc2025 import audit_status, blocked_topics, difference_report

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_ANCHOR_FILENAME = "suenaga_et_al_ecc2025.pdf"
REQUIRED_PACKAGES = {
    "clarabel": "clarabel",
    "cvxpy": "cvxpy",
    "imageio": "imageio",
    "imageio-ffmpeg": "imageio_ffmpeg",
    "matplotlib": "matplotlib",
    "networkx": "networkx",
    "numpy": "numpy",
    "osqp": "osqp",
    "pyarrow": "pyarrow",
    "pyyaml": "yaml",
    "scipy": "scipy",
    "seaborn": "seaborn",
    "shapely": "shapely",
    "zarr": "zarr",
}
DEFAULT_CONFIG_DATA = {
    "schema_version": 1,
    "name": "attainable-gp-sampling-smoke",
    "phase": "G0_source_lock",
    "master_seed": 20260901,
    "clocks": {
        "control_s": 0.2,
        "sampling_s": 10.0,
        "planning_s": 20.0,
        "logging_s": 10.0,
    },
    "paths": {
        "output_root": "outputs",
        "private_reference_root": "references/private",
    },
}


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in REQUIRED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "MISSING"
    return versions


def _environment_issues(versions: dict[str, str]) -> tuple[list[str], list[str]]:
    issues: list[str] = []
    if sys.version_info[:2] != (3, 11):
        issues.append(f"python_requires_3.11_found_{platform.python_version()}")

    for distribution, module in REQUIRED_PACKAGES.items():
        if versions.get(distribution) == "MISSING":
            issues.append(f"missing_distribution:{distribution}")
            continue
        try:
            importlib.import_module(module)
        except Exception as exc:  # pragma: no cover - depends on the local binary stack
            issues.append(f"import_failed:{module}:{type(exc).__name__}")

    installed_solvers: list[str] = []
    if "missing_distribution:cvxpy" not in issues and not any(
        issue.startswith("import_failed:cvxpy") for issue in issues
    ):
        cvxpy = importlib.import_module("cvxpy")
        installed_solvers = sorted(str(solver) for solver in cvxpy.installed_solvers())
        for required_solver in ("CLARABEL", "OSQP"):
            if required_solver not in installed_solvers:
                issues.append(f"missing_cvxpy_solver:{required_solver}")
    return issues, installed_solvers


def _paper_pdf_status(reference_root: Path) -> tuple[str, Path]:
    paper_path = reference_root / EXPECTED_ANCHOR_FILENAME
    if not paper_path.is_file():
        return "missing", paper_path
    try:
        size = paper_path.stat().st_size
        with paper_path.open("rb") as stream:
            header = stream.read(5)
            if size >= 4096:
                stream.seek(-4096, 2)
            else:
                stream.seek(0)
            trailer = stream.read()
    except OSError:
        return "invalid", paper_path
    if size < 1024 or header != b"%PDF-" or b"%%EOF" not in trailer:
        return "invalid", paper_path
    return "present_unreviewed", paper_path


def _find_repository_root(config_path: Path | None) -> Path:
    starts: list[Path] = []
    if config_path is not None:
        starts.append(config_path.resolve().parent)
    starts.extend((REPOSITORY_ROOT.resolve(), Path.cwd().resolve()))
    visited: set[Path] = set()
    for start in starts:
        for candidate in (start, *start.parents):
            if candidate in visited:
                continue
            visited.add(candidate)
            if (candidate / "pyproject.toml").is_file():
                return candidate
    return Path.cwd().resolve()


def _doctor(config_path: Path | None, *, strict_paper: bool, source_report: bool = False) -> int:
    try:
        config = (
            ProjectConfig.from_mapping(DEFAULT_CONFIG_DATA)
            if config_path is None
            else load_project_config(config_path)
        )
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    repository_root = _find_repository_root(config_path)
    reference_root = repository_root / config.paths.private_reference_root
    versions = _package_versions()
    environment_issues, installed_solvers = _environment_issues(versions)
    paper_status, paper_path = _paper_pdf_status(reference_root)
    if source_report:
        # The M5 deliverable while the anchor text is absent: a stated, itemised gap.
        print(json.dumps(difference_report(), indent=2, sort_keys=True))
        return 0 if paper_status != "invalid" else 2

    result = {
        "config": "built-in:development/smoke" if config_path is None else str(config_path),
        "repository_root": str(repository_root),
        "python": platform.python_version(),
        "environment": "ready" if not environment_issues else "incomplete",
        "environment_issues": environment_issues,
        "independent_application": "ready" if not environment_issues else "incomplete",
        "paper_gate_applies_to": "ECC reproduction only; independent demo is not gated",
        "cvxpy_solvers": installed_solvers,
        "gate": config.phase,
        "paper_full_text": paper_status,
        "paper_path": str(paper_path),
        "ecc2025_audit": audit_status(),
        "research_status": (
            "G0_blocked_on_full_text"
            if paper_status != "present_unreviewed"
            else "G0_audit_pending"
            if blocked_topics()
            else "ecc2025_source_audited"
        ),
        "package_versions": versions,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if environment_issues:
        return 2
    if strict_paper and paper_status != "present_unreviewed":
        return 3
    return 0


def _reserved_command(command: str) -> int:
    blocked = blocked_topics()
    detail = ", ".join(topic.topic_id for topic in blocked) if blocked else "none"
    print(
        f"'{command}' is reserved but locked: complete the documented research gates "
        f"first. ECC source topics still open: {detail}. "
        "Run 'doctor --source-report' for the itemised gap.",
        file=sys.stderr,
    )
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="attain-sampling")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="check environment and Gate 0 inputs")
    doctor.add_argument("--config", type=Path)
    doctor.add_argument("--strict-paper", action="store_true")
    doctor.add_argument("--source-report", action="store_true")

    validate = subparsers.add_parser("validate-config", help="validate infrastructure YAML")
    validate.add_argument("config", type=Path)

    demo = subparsers.add_parser("demo", help="start the independent local mapping dashboard")
    demo.add_argument("--port", type=int, default=8765)
    demo.add_argument("--output", type=Path, default=Path("outputs/mapping"))

    for name in ("simulate", "benchmark"):
        simulation = subparsers.add_parser(name, help=f"independent paired mapping {name}")
        simulation.add_argument(
            "--scenario", choices=("nominal", "dropout", "drift", "combined"), default="combined"
        )
        simulation.add_argument("--robots", type=int, choices=(2, 3, 4), default=3)
        simulation.add_argument("--seed", type=int, default=7)
        simulation.add_argument("--duration", type=float, default=90.0)
        simulation.add_argument(
            "--model", choices=("holonomic", "usv", "usv_curvature"), default="holonomic"
        )
        simulation.add_argument(
            "--gp-backend",
            choices=("exact", "sogp"),
            default="exact",
            help="exact reference (default), or M3 bounded sparse-online GP",
        )
        simulation.add_argument("--sogp-max-basis", type=int, default=64)
        simulation.add_argument("--sogp-novelty-tolerance", type=float, default=1e-6)
        simulation.add_argument(
            "--controller",
            choices=("filter", "qp"),
            default="filter",
            help="reference filter (default), or M1 holonomic tracking QP",
        )
        simulation.add_argument("--qp-alpha", type=float, default=1.0)
        simulation.add_argument("--qp-polygon-sides", type=int, default=16)
        simulation.add_argument("--qp-max-iter", type=int, default=10000)
        simulation.add_argument("--qp-acceptance-tol", type=float, default=1e-7)
        simulation.add_argument(
            "--methods",
            default="sweep,greedy,adaptive",
            help="comma-separated unique methods; opt in to M2 with sweep,greedy,adaptive,dp",
        )
        simulation.add_argument("--dp-horizon-steps", type=int, default=4)
        simulation.add_argument("--dp-grid-nx", type=int, default=9)
        simulation.add_argument("--dp-grid-ny", type=int, default=7)
        simulation.add_argument("--dp-travel-weight", type=float, default=0.01)
        # The three ablations of P are plain flags.
        simulation.add_argument("--p-no-rollout", dest="p_controller_rollout", action="store_false")
        simulation.add_argument("--p-no-retain", dest="p_retain_plan", action="store_false")
        simulation.add_argument("--p-periodic-only", dest="p_event_triggers", action="store_false")
        simulation.add_argument("--p-deviation-trigger", type=float, default=1.5)
        simulation.add_argument("--p-intervention-trigger", type=float, default=0.25)
        simulation.add_argument("--p-switch-margin", type=float, default=0.01)
        simulation.add_argument("--p-max-rollout-candidates", type=int, default=6)
        simulation.add_argument("--target-mean-variance", type=float, default=None)
        simulation.add_argument("--output", type=Path, default=Path("outputs/mapping"))
        if name == "benchmark":
            simulation.add_argument("--seeds", default="7,19,31")
            simulation.add_argument("--scenarios", default="nominal,dropout,drift,combined")
        else:
            simulation.add_argument("--no-figures", action="store_true")

    for name in ("record", "export"):
        export = subparsers.add_parser(name, help="render from saved independent comparison data")
        export.add_argument("input", type=Path, help="path to comparison.json")
        if name == "record":
            export.add_argument("--seconds", type=float, default=30.0)
            export.add_argument("--fps", type=int, default=12)
            export.add_argument("--output", type=Path)
        else:
            export.add_argument("--output", type=Path)

    ecc = subparsers.add_parser(
        "ecc-profile",
        help="ECC 2025 source profile: constraint-only vs hierarchical, qualitative only",
    )
    ecc.add_argument("--seed", type=int, default=7)
    ecc.add_argument(
        "--start",
        choices=tuple(ECC_STARTS),
        default="paper",
        help="paper: the starting square (0, 75); edge: (0, 58), a recorded sensitivity",
    )
    ecc.add_argument(
        "--scale",
        choices=tuple(ECC_SCALES),
        default="theorem",
        help="theorem: k(x,x) = 1 as in Theorem 1; figure: k(x,x) = 4 as Figs. 3 and 6 suggest",
    )
    ecc.add_argument("--duration", type=float, default=1000.0)
    ecc.add_argument("--output", type=Path, default=Path("outputs/ecc2025"))
    ecc.add_argument("--no-figures", action="store_true")

    for command in ("reproduce", "compare", "figures"):
        subparsers.add_parser(command, help=f"reserved {command} contract (currently locked)")
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in {"demo", "simulate", "benchmark", "record", "export"}:
        # Before numerical imports: keep the CPU workload predictable on laptops.
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(variable, "1")
        try:
            return _independent_command(args)
        except (ValueError, OSError) as exc:
            print(f"independent simulation error: {exc}", file=sys.stderr)
            return 2
    if args.command == "ecc-profile":
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(variable, "1")
        try:
            return _ecc_profile_command(args)
        except (ValueError, OSError) as exc:
            print(f"ecc profile error: {exc}", file=sys.stderr)
            return 2
    if args.command == "doctor":
        return _doctor(
            args.config, strict_paper=args.strict_paper, source_report=args.source_report
        )
    if args.command == "validate-config":
        try:
            config = load_project_config(args.config)
        except ConfigError as exc:
            print(f"configuration error: {exc}", file=sys.stderr)
            return 2
        print(f"valid schema v{config.schema_version}: {config.name} ({config.phase})")
        return 0
    return _reserved_command(str(args.command))


def main() -> None:
    raise SystemExit(run())
