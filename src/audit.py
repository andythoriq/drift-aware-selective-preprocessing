"""Privacy, determinism, model-freeze, and operational MRM safety audit utilities."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

PII_COLUMN_PATTERN = re.compile(
    r"(?:^|_)(?:e_?mail|phone|mobile|telp|nik|ktp|ssn|passport|"
    r"full_?name|nama_?lengkap|home_?address|alamat_?rumah|"
    r"lat|lon|latitude|longitude|gps|coord|koordinat)(?:$|_)",
    re.IGNORECASE,
)


def _normalize_col_name(col: str) -> str:
    """Convert camelCase and hyphenated column names into snake_case for PII scanning."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(col))
    return s.replace("-", "_")


def audit_no_direct_pii(
    column_names: Iterable[str],
    sample_strings: Optional[Dict[str, Iterable[str]]] = None,
) -> Dict[str, Any]:
    """Verify dataset schema contains no direct PII columns (incl. camelCase & coordinates)."""
    flagged: List[str] = []
    for col in column_names:
        norm = _normalize_col_name(col)
        if PII_COLUMN_PATTERN.search(norm):
            flagged.append(f"col:{col}")

    email_rx = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    if sample_strings:
        for col, vals in sample_strings.items():
            for v in vals:
                if isinstance(v, str) and email_rx.search(v):
                    flagged.append(f"val:{col}")
                    break

    return {"passed": len(flagged) == 0, "flagged_columns": sorted(set(flagged))}


def verify_weights_immutable(before_bytes: bytes, after_bytes: bytes) -> bool:
    """Confirm serialized frozen model weights remain SHA-256 identical after evaluation."""
    h_before = hashlib.sha256(before_bytes).hexdigest()
    h_after = hashlib.sha256(after_bytes).hexdigest()
    return h_before == h_after


def check_seed_determinism(
    run_fn: Callable[[int], np.ndarray],
    seed: int = 0,
    tol: float = 1e-7,
) -> Tuple[bool, float]:
    """Run deterministic pipeline twice with identical seed and verify max abs diff < tol."""
    out1 = np.asarray(run_fn(seed), dtype=float)
    out2 = np.asarray(run_fn(seed), dtype=float)
    max_diff = float(np.max(np.abs(out1 - out2)))
    return max_diff < tol, max_diff


def evaluate_circuit_breaker(
    pred_static: np.ndarray,
    pred_adapted: np.ndarray,
    max_flip_rate: float = 0.15,
    is_classification: bool = True,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Operational MRM circuit-breaker (fail-closed on NaN/Inf) with fallback to Static."""
    p_s = np.asarray(pred_static, dtype=float)
    p_a = np.asarray(pred_adapted, dtype=float)
    if p_s.size == 0 or p_a.size == 0:
        raise ValueError("pred_static and pred_adapted must not be empty.")
    if p_s.shape != p_a.shape:
        raise ValueError("pred_static and pred_adapted must have identical shapes.")

    metric_name = "flip_rate" if is_classification else "normalized_mae"
    if not np.all(np.isfinite(p_s)) or not np.all(np.isfinite(p_a)):
        return {
            "triggered": True,
            "metric_name": metric_name,
            "shift_metric": float("inf"),
            "flip_rate": float("inf"),
            "action": "fallback_to_static",
            "reason": "non_finite_predictions",
        }

    if is_classification:
        cls_s = (p_s >= threshold).astype(int)
        cls_a = (p_a >= threshold).astype(int)
        shift_metric = float(np.mean(cls_s != cls_a))
    else:
        scale = float(np.std(p_s)) if float(np.std(p_s)) > 0 else 1.0
        shift_metric = float(np.mean(np.abs(p_a - p_s)) / scale)

    triggered = shift_metric > max_flip_rate
    return {
        "triggered": triggered,
        "metric_name": metric_name,
        "shift_metric": shift_metric,
        "flip_rate": shift_metric,
        "action": "fallback_to_static" if triggered else "keep_adapted",
    }
