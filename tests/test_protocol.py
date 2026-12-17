"""Synthetic protocol verification tests (no TabReD downloads or full model training)."""

import inspect
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import yaml

from src import (
    SelectivePreprocessor,
    audit_no_direct_pii,
    build_cal_subwindows,
    build_tie_safe_tail,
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
    train_out_before = p1.transform(X_train).copy()

    # Expose Static preprocessor to extreme test inputs (must NOT alter any fitted state)
    p1.adapt(X_test_extreme)
    test_out = p1.transform(X_test_extreme)

    assert test_out.shape == X_test_clean.shape
    assert p1.eligible_indices_ == [0, 1, 2, 3]  # binary col 4 excluded
    assert np.allclose(p1.train_means_, p2.train_means_)
    assert np.allclose(p1.base_scalers_[0].mean_, p2.base_scalers_[0].mean_)
    assert np.allclose(p1.active_scalers_[0].mean_, p2.active_scalers_[0].mean_)
    assert np.array_equal(p1.transform(X_train), train_out_before)


def test_strict_label_blindness_signature():
    sig_adapt = inspect.signature(SelectivePreprocessor.adapt)
    sig_trans = inspect.signature(SelectivePreprocessor.transform)
    assert "y" not in sig_adapt.parameters
    assert "y" not in sig_trans.parameters


def test_lagged_causal_and_tie_safe_windowing():
    # Duplicate timestamps simulate simultaneous transactions that must stay in one block
    ts_val = np.repeat(np.arange(100), 3)  # 300 rows, 100 distinct timestamps
    idx_model, idx_cal = chronological_val_subsplit(ts_val, val_model_ratio=0.60)
    assert np.max(ts_val[idx_model]) < np.min(ts_val[idx_cal])
    assert 0.55 <= len(idx_model) / len(ts_val) <= 0.65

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
    assert qt.n_quantiles == 600  # min(1000, n_obs) on Sberbank-sized window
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


def test_static_and_full_adapt_zero_detect_time():
    X_tr = _make_synthetic_tabular(600, 6, seed=21)
    X_te = _make_synthetic_tabular(300, 6, seed=22, shift=1.5)

    p_stat = SelectivePreprocessor("StandardScaler", "Static", random_state=0).fit(X_tr).adapt(X_te)
    assert p_stat.last_profile_["t_detect_ms"] == 0.0
    assert p_stat.last_profile_["t_transform_ms"] == 0.0
    assert p_stat.last_profile_["t_total_ms"] == 0.0
    assert p_stat.last_rho_adapt_ == 0.0
    assert p_stat.f_update_windows_ == 0

    p_full = SelectivePreprocessor("StandardScaler", "Full-Adapt", random_state=0).fit(X_tr).adapt(X_te)
    assert p_full.last_profile_["t_detect_ms"] == 0.0
    assert p_full.last_rho_adapt_ == 1.0
    assert all(p_full.last_adapted_mask_[:5])
    assert p_full.f_update_windows_ == 1


def test_post_transform_neutral_zero_imputation_under_drift():
    rng = np.random.default_rng(77)
    X_tr = rng.normal(0.0, 1.0, size=(800, 4))
    X_te = rng.normal(3.0, 1.0, size=(400, 4))
    nan_rows = np.arange(0, 100)
    X_te[nan_rows, 0] = np.nan

    for scaler_name in ("StandardScaler", "QuantileTransformer"):
        prep = SelectivePreprocessor(scaler_name, "Selective", tau=0.10, random_state=0).fit(X_tr)
        prep.adapt(X_te)
        assert prep.last_adapted_mask_[0]
        X_out = prep.transform(X_te)
        # Missing values on shifted eligible columns MUST map to neutral 0.0 (not outlier -3.0)
        assert np.all(X_out[nan_rows, 0] == 0.0)
        assert np.all(np.isfinite(X_out))


def test_windowing_tie_edge_cases_and_val_cal_subwindows():
    # Counterexample 1: tie block spans past initial target_idx
    ts_tied = np.array([0, 0, 0, 0, 0, 1, 1, 2, 3, 4])
    wins = build_tie_safe_windows(ts_tied, n_windows=5)
    assert [ts_tied[w].tolist() for w in wins] == [[0, 0, 0, 0, 0], [1, 1], [2], [3], [4]]

    # Counterexample 2: valid split lands directly on min_idx
    idx_m, idx_c = chronological_val_subsplit(np.array([0, 1, 1, 1, 1, 1]), val_model_ratio=0.50)
    assert idx_m.tolist() == [0] and idx_c.tolist() == [1, 2, 3, 4, 5]

    with pytest.raises(ValueError):
        build_tie_safe_windows(np.array([0.0, np.nan, 1.0, 2.0]), n_windows=2)

    # Verify realistic Sberbank-scale 20K (60/20/20 & 70/15/15) with 60/40 val_model/val_cal
    for n_tr, n_val, n_te in [(12000, 4000, 4000), (14000, 3000, 3000)]:
        ts_val = np.arange(n_tr, n_tr + n_val)
        ts_test = np.arange(n_tr + n_val, n_tr + n_val + n_te)
        test_wins = build_tie_safe_windows(ts_test, n_windows=5)
        w1_len = len(test_wins[0])

        im, ic = chronological_val_subsplit(ts_val, val_model_ratio=0.60)
        w_cal0, cal_wins, s_cal = build_cal_subwindows(ts_val[im], ts_val[ic], target_window_len=w1_len)
        assert len(cal_wins) >= 2
        assert s_cal <= w1_len
        assert np.max(ts_val[im][w_cal0]) < np.min(ts_val[ic][cal_wins[0]])

        w0_tail = build_tie_safe_tail(ts_val[ic], target_len=w1_len)
        assert 1 <= len(w0_tail) <= len(ic)

    # batch_tta and lagged_causal_window alias support
    tta_pairs = list(iter_window_pairs(np.array([0]), wins, regime="batch_tta"))
    assert len(tta_pairs) == 5 and all(s is e for _, s, e in tta_pairs)
    alias_pairs = list(iter_window_pairs(np.array([0]), wins, regime="lagged_causal_window"))
    assert len(alias_pairs) == 5 and alias_pairs[0][1].tolist() == [0]


def test_normalized_ks_threshold_and_memory_profile():
    rng = np.random.default_rng(314)
    X_ref = rng.normal(0.0, 1.0, size=(5000, 12))
    X_win = rng.normal(0.0, 1.0, size=(700, 12))
    X_win[:, 0] += 1.0  # genuine drift on col 0

    prep = SelectivePreprocessor(
        "StandardScaler",
        "Selective",
        tau=1.36,
        random_state=0,
        use_normalized_ks=True,
        profile_memory=True,
    ).fit(X_ref)
    prep.adapt(X_win)

    assert prep.last_adapted_mask_[0]
    assert prep.last_rho_adapt_ < 0.25
    for key in (
        "psutil_rss_mb",
        "tracemalloc_python_mb",
        "w_ref_memory_mb",
        "w_ref_disk_footprint_mb",
    ):
        assert key in prep.last_profile_
    assert prep.last_profile_["w_ref_disk_footprint_mb"] > 0.0


def test_degenerate_window_column_and_multistep_rollback():
    rng = np.random.default_rng(55)
    X_tr = rng.normal(0.0, 1.0, size=(600, 4))

    # Step 1: col 0 is shifted & valid; col 1 has high shift (trigger KS) but zero variance in W_src
    X_w1 = rng.normal(0.0, 1.0, size=(300, 4))
    X_w1[:, 0] = X_w1[:, 0] * 1.4 + 1.5
    X_w1[:, 1] = 9.0  # degenerate constant in window -> cannot refit scaler

    prep = SelectivePreprocessor("StandardScaler", "Selective", tau=0.10, random_state=0).fit(X_tr)
    prep.adapt(X_w1)
    assert prep.last_triggered_mask_[0] and prep.last_triggered_mask_[1]
    assert prep.last_adapted_mask_[0] and not prep.last_adapted_mask_[1]
    assert prep.last_rho_adapt_ == pytest.approx(1.0 / 4.0)
    assert prep.active_scalers_[1] is prep.base_scalers_[1]

    # Step 2: stationary window rolls active scalers cleanly back to Φ_0
    X_w2 = rng.normal(0.0, 1.0, size=(300, 4))
    prep.adapt(X_w2)
    assert prep.last_rho_adapt_ == 0.0
    assert prep.active_scalers_[0] is prep.base_scalers_[0]
    assert prep.f_update_windows_ == 1


def test_circuit_breaker_regression_and_fail_closed_nan():
    # Regression mode returns normalized_mae
    p_s = np.array([10.0, 12.0, 14.0, 16.0])
    p_a_ok = np.array([10.1, 12.1, 13.9, 16.1])
    p_a_big = np.array([20.0, 22.0, 24.0, 26.0])

    reg_ok = evaluate_circuit_breaker(p_s, p_a_ok, max_flip_rate=0.15, is_classification=False)
    reg_trip = evaluate_circuit_breaker(p_s, p_a_big, max_flip_rate=0.15, is_classification=False)
    assert reg_ok["metric_name"] == "normalized_mae" and not reg_ok["triggered"]
    assert reg_trip["triggered"] and reg_trip["action"] == "fallback_to_static"

    # Fail-closed on NaN / Inf predictions
    nan_cb = evaluate_circuit_breaker(p_s, np.array([10.0, np.nan, 14.0, 16.0]), is_classification=False)
    assert nan_cb["triggered"] and nan_cb["action"] == "fallback_to_static"
    nan_cls = evaluate_circuit_breaker(np.array([0.1, 0.2]), np.array([0.1, np.nan]), is_classification=True)
    assert nan_cls["triggered"] and nan_cls["action"] == "fallback_to_static"

    with pytest.raises(ValueError):
        evaluate_circuit_breaker(np.array([]), np.array([]))

    # Extended PII checks: coordinates, camelCase, hyphenated, and sample_strings emails
    pii = audit_no_direct_pii(
        ["feat_a", "home_lat", "gpsLon", "userEmail", "customer-phone"],
        sample_strings={"notes": ["contact alice@example.com"]},
    )
    assert pii["passed"] is False
    assert set(pii["flagged_columns"]) == {
        "col:home_lat",
        "col:gpsLon",
        "col:userEmail",
        "col:customer-phone",
        "val:notes",
    }


def test_experiment_config_yaml_contract():
    cfg_path = pathlib.Path(__file__).resolve().parents[1] / "configs" / "experiment_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    val_proto = cfg["drift_adaptation"]["val_split_protocol"]
    assert val_proto["val_model_ratio"] == pytest.approx(0.60)
    assert val_proto["val_cal_ratio"] == pytest.approx(0.40)

    regime = cfg["drift_adaptation"]["primary_window_regime"]
    assert regime == "lagged_causal"
    pairs = list(iter_window_pairs(np.array([0]), [np.array([1, 2])], regime=regime))
    assert len(pairs) == 1

    norm_grid = cfg["drift_adaptation"]["ks_normalized_tau_grid"]
    assert len(norm_grid) >= 3 and all(v > 1.0 for v in norm_grid)

    stats = cfg["statistical_analysis"]
    assert stats["friedman_nemenyi_confirmatory"] is False
    assert stats["conditional_test_switching"] is False
    assert stats["bayesian_signed_rank"]["rope_relative_bounds"] == [-0.01, 0.01]
    assert stats["holm_families"]["rq1_global_primary_metric_m"] == 32
