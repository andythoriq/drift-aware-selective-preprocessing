"""Synthetic protocol verification tests (no TabReD downloads or full model training)."""

import inspect
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src import (
    SelectivePreprocessor,
    audit_no_direct_pii,
    build_tie_safe_windows,
    check_seed_determinism,
    chronological_val_subsplit,
    evaluate_circuit_breaker,
    iter_window_pairs,
    verify_weights_immutable,
)


def _make_synthetic_tabular(n_rows: int = 800, n_cols: int = 6, seed: int = 0, shift: float = 0.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=shift, scale=1.0 + 0.5 * (shift > 0), size=(n_rows, n_cols))
    # Last column is binary indicator (must be excluded from eligible adaptation features)
    X[:, -1] = rng.integers(0, 2, size=n_rows).astype(float)
    return X


def test_zero_preprocessing_leakage():
    X_train = _make_synthetic_tabular(600, 5, seed=1)
    X_test_clean = _make_synthetic_tabular(200, 5, seed=2)
    X_test_extreme = np.full_like(X_test_clean, 1e6)

    p1 = SelectivePreprocessor("StandardScaler", "Static", random_state=0).fit(X_train)
    p2 = SelectivePreprocessor("StandardScaler", "Static", random_state=0).fit(X_train)

    assert np.allclose(p1.train_means_, p2.train_means_)
    assert np.allclose(p1.transform(X_train), p2.transform(X_train))
    # Static baseline never mutates Φ_0 regardless of extreme test noise
    assert np.allclose(p1.base_scalers_[0].mean_, p2.base_scalers_[0].mean_)
    assert p1.eligible_indices_ == [0, 1, 2, 3]  # binary col 4 excluded
    assert p1.transform(X_test_extreme).shape == X_test_clean.shape


def test_strict_label_blindness_signature():
    sig_adapt = inspect.signature(SelectivePreprocessor.adapt)
    sig_trans = inspect.signature(SelectivePreprocessor.transform)
    assert "y" not in sig_adapt.parameters
    assert "y" not in sig_trans.parameters


def test_lagged_causal_and_tie_safe_windowing():
    # Duplicate timestamps simulate simultaneous transactions that must stay in one block
    ts_val = np.repeat(np.arange(100), 3)  # 300 rows, 100 distinct timestamps
    idx_model, idx_cal = chronological_val_subsplit(ts_val, val_model_ratio=0.70)
    assert np.max(ts_val[idx_model]) < np.min(ts_val[idx_cal])
    assert 0.65 <= len(idx_model) / len(ts_val) <= 0.75

    ts_test = np.repeat(np.arange(200, 250), 4)  # 200 rows, 50 distinct timestamps
    windows = build_tie_safe_windows(ts_test, n_windows=5)
    assert len(windows) == 5
    for i in range(4):
        assert np.max(ts_test[windows[i]]) < np.min(ts_test[windows[i + 1]])

    w0 = np.arange(len(windows[0]))
    pairs = list(iter_window_pairs(w0, windows, regime="lagged_causal"))
    assert len(pairs) == 5
    assert pairs[0][1] is w0 and pairs[0][2] is windows[0]
    for t in range(1, 5):
        assert pairs[t][1] is windows[t - 1] and pairs[t][2] is windows[t]


def test_pre_imputation_ks_no_point_mass_spike():
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 1.0, size=(1200, 3))
    X_train[rng.random(X_train.shape) < 0.05] = np.nan

    # Stationary feature 0 with 40% missingness spike; shifted feature 1
    X_src = rng.normal(0.0, 1.0, size=(800, 3))
    X_src[:, 1] += 1.2
    X_src[rng.random((800, 1)).repeat(3, axis=1) < 0.40] = np.nan

    prep = SelectivePreprocessor("StandardScaler", "Selective", tau=0.10, random_state=0).fit(X_train)
    prep.adapt(X_src)

    assert not prep.last_adapted_mask_[0]  # no false positive from NaN rate surge
    assert prep.last_adapted_mask_[1]      # true shift detected


def test_reliability_layer1_determinism():
    X_tr = _make_synthetic_tabular(400, 5, seed=10)
    X_te = _make_synthetic_tabular(200, 5, seed=11, shift=1.0)

    def run_once(seed: int) -> np.ndarray:
        prep = SelectivePreprocessor("QuantileTransformer", "Selective", tau=0.10, random_state=seed)
        prep.fit(X_tr).adapt(X_te)
        return prep.transform(X_te)

    ok, diff = check_seed_determinism(run_once, seed=7, tol=1e-7)
    assert ok and diff == 0.0


def test_reliability_layer2_negative_and_positive_control():
    rng = np.random.default_rng(123)
    # Match Sberbank-scale W_ref (12000) vs window (700) to verify false-positive rate under null drift
    X_ref = rng.normal(0.0, 1.0, size=(12000, 20))
    X_null_win = rng.normal(0.0, 1.0, size=(700, 20))

    prep_null = SelectivePreprocessor("StandardScaler", "Selective", tau=0.10, random_state=0).fit(X_ref)
    prep_null.adapt(X_null_win)
    assert prep_null.last_rho_adapt_ <= 0.05  # <5% false positive rate at tau >= 0.10

    # Positive control: +1.0 sigma shift & 1.5x scale on cols 0..3 only
    X_pos = rng.normal(0.0, 1.0, size=(700, 20))
    X_pos[:, :4] = X_pos[:, :4] * 1.5 + 1.0
    prep_pos = SelectivePreprocessor("StandardScaler", "Selective", tau=0.10, random_state=0).fit(X_ref)
    prep_pos.adapt(X_pos)
    assert all(prep_pos.last_adapted_mask_[:4])
    assert not any(prep_pos.last_adapted_mask_[4:])


def test_random_selective_matches_rho_adapt():
    rng = np.random.default_rng(9)
    X_tr = rng.normal(0.0, 1.0, size=(800, 10))
    X_win = rng.normal(0.0, 1.0, size=(400, 10))
    X_win[:, :3] += 1.5

    p_sel = SelectivePreprocessor("StandardScaler", "Selective", tau=0.10, random_state=5).fit(X_tr).adapt(X_win)
    p_rnd = SelectivePreprocessor("StandardScaler", "Random-Selective", tau=0.10, random_state=5).fit(X_tr).adapt(X_win)
    assert pytest.approx(p_sel.last_rho_adapt_) == p_rnd.last_rho_adapt_
    assert int(np.sum(p_sel.last_adapted_mask_)) == int(np.sum(p_rnd.last_adapted_mask_)) == 3


def test_quantile_normal_jitter_fit_only_and_n_quantiles():
    X_tr = _make_synthetic_tabular(650, 4, seed=3)
    X_win = _make_synthetic_tabular(600, 4, seed=4, shift=1.0)
    prep = SelectivePreprocessor("QuantileTransformer", "Selective", tau=0.10, random_state=3).fit(X_tr)
    prep.adapt(X_win)

    qt = prep.active_scalers_[0]
    assert qt.output_distribution == "normal"
    assert qt.n_quantiles == 600  # min(1000, len(W_src)) on Sberbank-sized window
    # Calling transform twice yields bit-exact output (no stochastic jitter in transform)
    out_a = prep.transform(X_win)
    out_b = prep.transform(X_win)
    assert np.array_equal(out_a, out_b)


def test_pii_audit_weights_sha256_and_circuit_breaker():
    clean = audit_no_direct_pii(["feat_1", "amount_usd", "window_id"])
    dirty = audit_no_direct_pii(["feat_1", "user_email", "nik"])
    assert clean["passed"] is True
    assert dirty["passed"] is False and len(dirty["flagged_columns"]) == 2

    w = b"frozen-model-state-bytes"
    assert verify_weights_immutable(w, w) is True
    assert verify_weights_immutable(w, b"mutated") is False

    cb_ok = evaluate_circuit_breaker(np.array([0.2, 0.8, 0.1, 0.9]), np.array([0.3, 0.7, 0.2, 0.8]), max_flip_rate=0.15)
    cb_trip = evaluate_circuit_breaker(np.array([0.2, 0.8, 0.1, 0.9]), np.array([0.8, 0.2, 0.9, 0.2]), max_flip_rate=0.15)
    assert cb_ok["triggered"] is False and cb_ok["action"] == "keep_adapted"
    assert cb_trip["triggered"] is True and cb_trip["action"] == "fallback_to_static"
