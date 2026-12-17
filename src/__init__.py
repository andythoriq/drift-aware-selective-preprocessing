"""Protocol verification prototype for Drift-Aware Selective Preprocessing.

Note: This package provides lightweight reference implementations of the
anti-leakage preprocessing, causal windowing, and MLOps audit protocols for
synthetic verification during the Mini Proposal stage. Full benchmark runs on
TabReD are executed in the implementation phase using configs/experiment_config.yaml.
"""

from .audit import (
    audit_no_direct_pii,
    check_seed_determinism,
    evaluate_circuit_breaker,
    verify_weights_immutable,
)
from .preprocessing import SelectivePreprocessor
from .windowing import (
    build_cal_subwindows,
    build_tie_safe_tail,
    build_tie_safe_windows,
    chronological_val_subsplit,
    iter_window_pairs,
)

__all__ = [
    "SelectivePreprocessor",
    "chronological_val_subsplit",
    "build_tie_safe_windows",
    "build_tie_safe_tail",
    "build_cal_subwindows",
    "iter_window_pairs",
    "audit_no_direct_pii",
    "verify_weights_immutable",
    "check_seed_determinism",
    "evaluate_circuit_breaker",
]
