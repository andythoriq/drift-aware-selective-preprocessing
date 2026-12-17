"""Privacy, determinism, model-freeze, and operational MRM safety audit utilities."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

PII_COLUMN_PATTERN = re.compile(
    r"(?:^|_)(?:e[-_]?mail|phone|mobile|telp|nik|ktp|ssn|passport|"
    r"full[-_]?name|nama[-_]?lengkap|home[-_]?address|alamat[-_]?rumah)(?:$|_)",
    re.IGNORECASE,
)


def audit_no_direct_pii(
    column_names: Iterable[str],
    sample_strings: Optional[Dict[str, Iterable[str]]] = None,
) -> Dict[str, Any]:
    """Verify dataset schema contains no obvious direct PII column names or emails."""
    flagged: List[str] = []
    for col in column_names:
        if PII_COLUMN_PATTERN.search(str(col)):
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
    """Operational MRM circuit-breaker triggering fallback to Static if outputs shift wildly."""
    p_s = np.asarray(pred_static, dtype=float)
    p_a = np.asarray(pred_adapted, dtype=float)
    if p_s.shape != p_a.shape:
        raise ValueError("pred_static and pred_adapted must have identical shapes.")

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
        "flip_rate": shift_metric,
        "action": "fallback_to_static" if triggered else "keep_adapted",
    }
