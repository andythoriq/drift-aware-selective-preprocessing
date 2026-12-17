"""Chronological sub-splitting and tie-safe sequential windowing utilities."""

from __future__ import annotations

from typing import Iterator, List, Tuple

import numpy as np


def _snap_cut_tie_safe(sorted_ts: np.ndarray, target_idx: int, min_idx: int, max_idx: int) -> int:
    """Adjust a split index so identical timestamps are never split across boundaries."""
    if target_idx <= min_idx:
        return min_idx
    if target_idx >= max_idx:
        return max_idx
    if sorted_ts[target_idx - 1] != sorted_ts[target_idx]:
        return target_idx

    # Search nearest boundary transition (move right first, else left)
    right = target_idx
    while right < max_idx and sorted_ts[right - 1] == sorted_ts[right]:
        right += 1
    left = target_idx
    while left > min_idx and sorted_ts[left - 1] == sorted_ts[left]:
        left -= 1

    if right < max_idx and (left <= min_idx or (right - target_idx) <= (target_idx - left)):
        return right
    if left > min_idx:
        return left
    raise ValueError("Cannot split timestamps tie-safely without collapsing a partition.")


def chronological_val_subsplit(
    timestamps_val: np.ndarray,
    val_model_ratio: float = 0.70,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chronologically split D_val into val_model (70%) and val_cal (30%) tie-safely."""
    ts = np.asarray(timestamps_val)
    n = len(ts)
    if n < 2:
        raise ValueError("timestamps_val must contain at least 2 observations.")
    if not (0.0 < val_model_ratio < 1.0):
        raise ValueError("val_model_ratio must lie strictly in (0, 1).")

    order = np.argsort(ts, kind="mergesort")
    sorted_ts = ts[order]
    raw_cut = int(round(n * val_model_ratio))
    cut = _snap_cut_tie_safe(sorted_ts, raw_cut, min_idx=1, max_idx=n - 1)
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
    ts = np.asarray(timestamps_test)
    n = len(ts)
    if n_windows < 1 or n < n_windows:
        raise ValueError("Not enough test samples to construct requested windows.")

    order = np.argsort(ts, kind="mergesort")
    sorted_ts = ts[order]
    cuts = [0]
    for k in range(1, n_windows):
        prev_cut = cuts[-1]
        remaining_windows = n_windows - k
        target = int(round(k * n / n_windows))
        min_idx = prev_cut + 1
        max_idx = n - remaining_windows
        cut = _snap_cut_tie_safe(sorted_ts, max(target, min_idx), min_idx=min_idx, max_idx=max_idx)
        cuts.append(cut)
    cuts.append(n)

    windows = [order[cuts[i] : cuts[i + 1]] for i in range(n_windows)]
    for i in range(n_windows - 1):
        if np.max(ts[windows[i]]) >= np.min(ts[windows[i + 1]]):
            raise AssertionError("Window boundary violated strict tie-safe temporal ordering.")
    return windows


def iter_window_pairs(
    val_cal_tail: np.ndarray,
    test_windows: List[np.ndarray],
    regime: str = "lagged_causal",
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Yield (window_id, W_src, W_eval) pairs under lagged_causal or batch_tta regime."""
    if not test_windows:
        return
    if regime == "lagged_causal":
        prev = val_cal_tail
        for idx, w_eval in enumerate(test_windows, start=1):
            yield idx, prev, w_eval
            prev = w_eval
    elif regime == "batch_tta":
        for idx, w_eval in enumerate(test_windows, start=1):
            yield idx, w_eval, w_eval
    else:
        raise ValueError(f"Unsupported window regime={regime!r}; expected 'lagged_causal' or 'batch_tta'.")
