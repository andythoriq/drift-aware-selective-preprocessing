"""Chronological sub-splitting and tie-safe sequential windowing utilities."""

from __future__ import annotations

from typing import Iterator, List, Tuple

import numpy as np


def _validate_timestamps(timestamps: np.ndarray, name: str = "timestamps") -> np.ndarray:
    """Validate 1D timestamp array without NaN/NaT entries."""
    ts = np.asarray(timestamps)
    if ts.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional.")
    if ts.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if np.issubdtype(ts.dtype, np.number) and np.any(np.isnan(ts)):
        raise ValueError(f"{name} must not contain NaN values.")
    if np.issubdtype(ts.dtype, np.datetime64) and np.any(np.isnat(ts)):
        raise ValueError(f"{name} must not contain NaT values.")
    return ts


def chronological_val_subsplit(
    timestamps_val: np.ndarray,
    val_model_ratio: float = 0.60,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chronologically split D_val into val_model (default 60%) and val_cal (40%) tie-safely."""
    ts = _validate_timestamps(timestamps_val, "timestamps_val")
    n = len(ts)
    if n < 2:
        raise ValueError("timestamps_val must contain at least 2 observations.")
    if not (0.0 < val_model_ratio < 1.0):
        raise ValueError("val_model_ratio must lie strictly in (0, 1).")

    order = np.argsort(ts, kind="mergesort")
    sorted_ts = ts[order]
    uniq_ts, counts = np.unique(sorted_ts, return_counts=True)
    if len(uniq_ts) < 2:
        raise ValueError("timestamps_val must contain at least 2 distinct timestamps.")

    boundaries = np.cumsum(counts)[:-1]
    raw_cut = n * val_model_ratio
    cut = int(boundaries[int(np.argmin(np.abs(boundaries - raw_cut)))])
    idx_model = order[:cut]
    idx_cal = order[cut:]
    if sorted_ts[cut - 1] >= sorted_ts[cut]:
        raise AssertionError("Chronological tie-safe split invariant violated.")
    return idx_model, idx_cal


def build_tie_safe_windows(
    timestamps_test: np.ndarray,
    n_windows: int = 5,
) -> List[np.ndarray]:
    """Partition X_test chronologically into M equal-count tie-safe sequential windows."""
    ts = _validate_timestamps(timestamps_test, "timestamps_test")
    n = len(ts)
    if n_windows < 1 or n < n_windows:
        raise ValueError("Not enough test samples to construct requested windows.")
    if n_windows == 1:
        return [np.argsort(ts, kind="mergesort")]

    order = np.argsort(ts, kind="mergesort")
    sorted_ts = ts[order]
    uniq_ts, counts = np.unique(sorted_ts, return_counts=True)
    n_groups = len(uniq_ts)
    if n_groups < n_windows:
        raise ValueError(
            f"Need at least n_windows={n_windows} distinct timestamps, got {n_groups}."
        )

    boundaries = np.cumsum(counts)[:-1]
    cuts = [0]
    prev_b = -1
    for k in range(1, n_windows):
        remaining_windows = n_windows - k
        min_b = prev_b + 1
        max_b = n_groups - 1 - remaining_windows
        cand_b = np.arange(min_b, max_b + 1)
        cand_cuts = boundaries[cand_b]
        target = k * n / n_windows
        best_pos = int(np.argmin(np.abs(cand_cuts - target)))
        prev_b = int(cand_b[best_pos])
        cuts.append(int(boundaries[prev_b]))
    cuts.append(n)

    windows = [order[cuts[i] : cuts[i + 1]] for i in range(n_windows)]
    for i in range(n_windows - 1):
        if np.max(ts[windows[i]]) >= np.min(ts[windows[i + 1]]):
            raise AssertionError("Window boundary violated strict tie-safe temporal ordering.")
    return windows


def build_tie_safe_tail(
    timestamps: np.ndarray,
    target_len: int,
) -> np.ndarray:
    """Return chronological tail indices matched as closely as possible to target_len tie-safely."""
    ts = _validate_timestamps(timestamps, "timestamps")
    if target_len < 1:
        raise ValueError("target_len must be >= 1.")
    n = len(ts)
    order = np.argsort(ts, kind="mergesort")
    if target_len >= n:
        return order

    sorted_ts = ts[order]
    _, counts = np.unique(sorted_ts, return_counts=True)
    starts = np.concatenate((np.array([0], dtype=int), np.cumsum(counts)[:-1]))
    tail_lens = n - starts
    best_idx = int(np.argmin(np.abs(tail_lens - min(int(target_len), n))))
    start_cut = int(starts[best_idx])
    if start_cut > 0 and sorted_ts[start_cut - 1] >= sorted_ts[start_cut]:
        raise AssertionError("Tie-safe tail boundary invariant violated.")
    return order[start_cut:]


def build_cal_subwindows(
    timestamps_val_model: np.ndarray,
    timestamps_val_cal: np.ndarray,
    target_window_len: int,
    min_subwindows: int = 2,
) -> Tuple[np.ndarray, List[np.ndarray], int]:
    """Construct feasible tie-safe lagged calibration blocks (W_cal0, [V_1..V_K], s_cal).

    Ensures >= min_subwindows inside D_val_cal for any split ratio via deterministic
    fallback ``s_cal = min(target_window_len, floor(|D_val_cal| / min_subwindows))`` and
    sources the initial reference block ``W_cal0`` from the unlabeled tail of ``val_model``.
    """
    ts_model = _validate_timestamps(timestamps_val_model, "timestamps_val_model")
    ts_cal = _validate_timestamps(timestamps_val_cal, "timestamps_val_cal")
    if np.max(ts_model) >= np.min(ts_cal):
        raise ValueError("timestamps_val_model must strictly precede timestamps_val_cal.")
    if min_subwindows < 1 or target_window_len < 1:
        raise ValueError("min_subwindows and target_window_len must be >= 1.")

    n_cal = len(ts_cal)
    n_uniq_cal = len(np.unique(ts_cal))
    if n_uniq_cal < min_subwindows:
        raise ValueError(
            f"val_cal needs at least {min_subwindows} distinct timestamps, got {n_uniq_cal}."
        )

    s_cal = min(int(target_window_len), max(1, n_cal // int(min_subwindows)))
    n_sub = min(n_uniq_cal, max(int(min_subwindows), n_cal // max(1, s_cal)))
    cal_windows = build_tie_safe_windows(ts_cal, n_windows=n_sub)
    w_cal0 = build_tie_safe_tail(ts_model, target_len=s_cal)
    return w_cal0, cal_windows, s_cal


def iter_window_pairs(
    val_cal_tail: np.ndarray,
    test_windows: List[np.ndarray],
    regime: str = "lagged_causal",
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Yield (window_id, W_src, W_eval) pairs under lagged_causal or batch_tta regime."""
    if not test_windows:
        return
    if regime in ("lagged_causal", "lagged_causal_window"):
        prev = val_cal_tail
        for idx, w_eval in enumerate(test_windows, start=1):
            yield idx, prev, w_eval
            prev = w_eval
    elif regime == "batch_tta":
        for idx, w_eval in enumerate(test_windows, start=1):
            yield idx, w_eval, w_eval
    else:
        raise ValueError(
            f"Unsupported window regime={regime!r}; expected 'lagged_causal', "
            "'lagged_causal_window', or 'batch_tta'."
        )
