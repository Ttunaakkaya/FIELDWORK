"""Evaluation, provenance, and immutable artefact helpers.

Use ``m6``, ``m7`` or ``m7_v2`` for a frozen study's public entry points. Shared
protocol resolution, run metrics, paired statistics and report assembly live in
the corresponding private modules; milestone-specific comparisons stay explicit.
"""

from attain_sampling.eval.artifacts import build_run_id, canonical_digest

__all__ = ["build_run_id", "canonical_digest"]
