"""Drift-aware selective preprocessing with strict pre-imputation KS and label blindness."""

from __future__ import annotations

import io
import math
import os
import time
import tracemalloc
from typing import Dict, List, Optional

import numpy as np
import psutil
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import QuantileTransformer, StandardScaler


class SelectivePreprocessor(BaseEstimator, TransformerMixin):
    """Univariate KS-gated selective scaler adaptation in front of frozen tabular models.

    Parameters
    ----------
    scaler_type : {"StandardScaler", "QuantileTransformer"}
        Base feature transformation family.
    strategy : {"Static", "Selective", "Full-Adapt", "Random-Selective"}
        Adaptation policy executed during ``adapt(X_src)``.
    tau : float
        Two-sample KS threshold (or sample-size normalized threshold when
        ``use_normalized_ks=True``).
    random_state : int
        Deterministic seed controlling ``QuantileTransformer`` and
        ``Random-Selective`` sampling.
    jitter_rel_std : float
        Relative Gaussian jitter scale (``jitter_rel_std * std_train``) applied
        strictly during ``QuantileTransformer.fit()``, never during ``transform()``.
    use_normalized_ks : bool
        If True, scales raw KS statistic by ``sqrt((n1 * n2) / (n1 + n2))`` for
        sample-size invariant threshold sensitivity analysis.
    profile_memory : bool
        If True, enables ``tracemalloc`` Python peak tracing during ``adapt()``.
        Keep False during latency benchmarking so allocator hooks do not distort timing.
    quantile_subsample : int
        Maximum samples passed to scikit-learn ``QuantileTransformer(subsample=...)``
        for deterministic behavior across scikit-learn versions.
    """

    VALID_SCALERS = {"StandardScaler", "QuantileTransformer"}
    VALID_STRATEGIES = {"Static", "Selective", "Full-Adapt", "Random-Selective"}

    def __init__(
        self,
        scaler_type: str = "StandardScaler",
        strategy: str = "Selective",
        tau: float = 0.10,
        random_state: int = 0,
        jitter_rel_std: float = 1e-3,
        use_normalized_ks: bool = False,
        profile_memory: bool = False,
        quantile_subsample: int = 100000,
    ) -> None:
        if scaler_type not in self.VALID_SCALERS:
            raise ValueError(f"Unsupported scaler_type={scaler_type!r}; expected {self.VALID_SCALERS}")
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unsupported strategy={strategy!r}; expected {self.VALID_STRATEGIES}")
        self.scaler_type = scaler_type
        self.strategy = strategy
        self.tau = tau
        self.random_state = random_state
        self.jitter_rel_std = jitter_rel_std
        self.use_normalized_ks = use_normalized_ks
        self.profile_memory = profile_memory
        self.quantile_subsample = quantile_subsample

    @staticmethod
    def _derive_seed(base_seed: int, step: int, col_idx: int) -> int:
        """Generate collision-free uint32 seed across >100 features and steps."""
        return int(np.random.SeedSequence([int(base_seed), int(step), int(col_idx)]).generate_state(1)[0])

    def _fit_single_scaler(
        self,
        obs_1d: np.ndarray,
        std_train: float,
        seed: int,
    ) -> StandardScaler | QuantileTransformer:
        """Fit a single-column scaler strictly on observed (non-NaN) values."""
        if self.scaler_type == "StandardScaler":
            scaler = StandardScaler()
            scaler.fit(obs_1d.reshape(-1, 1))
            return scaler

        n_obs = len(obs_1d)
        n_quantiles = min(1000, n_obs)
        rng = np.random.default_rng(seed)
        noise_scale = float(self.jitter_rel_std) * std_train if std_train > 0 else 0.0
        obs_fit = obs_1d + rng.normal(0.0, noise_scale, size=n_obs) if noise_scale > 0 else obs_1d
        qt = QuantileTransformer(
            n_quantiles=max(2, n_quantiles),
            output_distribution="normal",
            subsample=int(self.quantile_subsample),
            random_state=seed,
        )
        qt.fit(obs_fit.reshape(-1, 1))
        return qt

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SelectivePreprocessor":
        """Fit static train parameters, initial Φ_0, and cache eligible W_ref = X_train.

        Note: ``y`` is accepted solely for scikit-learn estimator compatibility
        and is completely ignored to uphold strict label blindness.
        """
        _ = y
        tau_val = float(self.tau)
        jitter_val = float(self.jitter_rel_std)
        if not math.isfinite(tau_val) or tau_val < 0.0:
            raise ValueError(f"tau must be finite and >= 0, got {self.tau!r}")
        if not math.isfinite(jitter_val) or jitter_val < 0.0:
            raise ValueError(f"jitter_rel_std must be finite and >= 0, got {self.jitter_rel_std!r}")

        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError("Input X must be 2-dimensional.")

        self.n_features_in_ = X_arr.shape[1]
        self.train_means_ = np.zeros(self.n_features_in_, dtype=float)
        self.train_stds_ = np.zeros(self.n_features_in_, dtype=float)
        self.eligible_indices_: List[int] = []
        self.base_scalers_: Dict[int, StandardScaler | QuantileTransformer] = {}
        self.ref_obs_sorted_: Dict[int, np.ndarray] = {}

        for j in range(self.n_features_in_):
            col = X_arr[:, j]
            obs = col[~np.isnan(col)]
            if len(obs) == 0:
                continue
            mean_j = float(np.mean(obs))
            std_j = float(np.std(obs))
            self.train_means_[j] = mean_j
            self.train_stds_[j] = std_j

            # Deterministic eligible rule: numeric non-binary (>2 unique) with nonzero variance
            n_unique = len(np.unique(obs))
            if len(obs) >= 2 and n_unique > 2 and std_j > 0.0:
                self.eligible_indices_.append(j)
                self.ref_obs_sorted_[j] = np.sort(obs)
                self.base_scalers_[j] = self._fit_single_scaler(
                    obs,
                    std_train=std_j,
                    seed=self._derive_seed(self.random_state, 0, j),
                )

        self.eligible_set_ = set(self.eligible_indices_)
        self.W_ref_ = (
            X_arr[:, self.eligible_indices_].copy()
            if self.eligible_indices_
            else np.empty((X_arr.shape[0], 0), dtype=float)
        )
        buf = io.BytesIO()
        np.save(buf, self.W_ref_, allow_pickle=False)
        self.w_ref_memory_mb_ = self.W_ref_.nbytes / (1024.0 * 1024.0)
        self.w_ref_disk_footprint_mb_ = len(buf.getvalue()) / (1024.0 * 1024.0)

        self.active_scalers_ = dict(self.base_scalers_)
        self.adapt_step_ = 0
        self.f_update_windows_ = 0
        self.f_update_feature_events_ = 0
        self.last_apply_ms_ = 0.0
        self.last_ks_stats_: Dict[int, float] = {}
        self.last_triggered_mask_ = np.zeros(self.n_features_in_, dtype=bool)
        self.last_adapted_mask_ = np.zeros(self.n_features_in_, dtype=bool)
        self.last_rho_adapt_ = 0.0
        self.last_profile_: Dict[str, float] = {}
        return self

    def adapt(self, X_src: np.ndarray) -> "SelectivePreprocessor":
        """Detect P(X_j) shift pre-imputation on X_src without target labels and update Φ_t."""
        if not hasattr(self, "ref_obs_sorted_"):
            raise RuntimeError("SelectivePreprocessor must be fit on X_train before adapt().")

        X_arr = np.asarray(X_src, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2D X_src with {self.n_features_in_} features.")

        self.adapt_step_ += 1
        proc = psutil.Process(os.getpid())
        rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)

        was_tracing = tracemalloc.is_tracing()
        if self.profile_memory:
            if not was_tracing:
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()

        ks_stats: Dict[int, float] = {}
        triggered: List[int] = []
        candidates: List[int] = []
        actually_adapted: List[int] = []
        new_active = dict(self.base_scalers_)

        if self.strategy == "Static":
            t_detect_ms = 0.0
            t_refit_ms = 0.0
            t_total_ms = 0.0
        elif self.strategy == "Full-Adapt":
            t_detect_ms = 0.0
            triggered = list(self.eligible_indices_)
            candidates = list(self.eligible_indices_)
            t_r0 = time.perf_counter()
            for j in candidates:
                src_col = X_arr[:, j]
                src_obs = src_col[~np.isnan(src_col)]
                if len(src_obs) >= 2 and float(np.std(src_obs)) > 0.0:
                    new_active[j] = self._fit_single_scaler(
                        src_obs,
                        std_train=self.train_stds_[j],
                        seed=self._derive_seed(self.random_state, self.adapt_step_, j),
                    )
                    actually_adapted.append(j)
            t_r1 = time.perf_counter()
            t_refit_ms = (t_r1 - t_r0) * 1000.0
            t_total_ms = t_refit_ms
        else:
            tau_val = float(self.tau)
            use_norm = bool(self.use_normalized_ks)
            t0 = time.perf_counter()
            for j in self.eligible_indices_:
                ref_obs = self.ref_obs_sorted_[j]
                src_col = X_arr[:, j]
                src_obs = src_col[~np.isnan(src_col)]
                if len(ref_obs) < 2 or len(src_obs) < 2:
                    ks_stats[j] = 0.0
                    continue
                stat = float(ks_2samp(ref_obs, src_obs, nan_policy="omit").statistic)
                if use_norm:
                    n_eff = (len(ref_obs) * len(src_obs)) / (len(ref_obs) + len(src_obs))
                    stat = stat * math.sqrt(n_eff)
                ks_stats[j] = stat
            t1 = time.perf_counter()

            triggered = [j for j in self.eligible_indices_ if ks_stats[j] > tau_val]
            if self.strategy == "Selective":
                candidates = triggered
            else:  # Random-Selective ablation matching exact drift-triggered feature count
                n_triggered = len(triggered)
                if n_triggered > 0:
                    rng = np.random.default_rng(self._derive_seed(self.random_state, self.adapt_step_, 999999))
                    chosen = rng.choice(self.eligible_indices_, size=n_triggered, replace=False)
                    candidates = sorted(int(idx) for idx in chosen)
                else:
                    candidates = []

            for j in candidates:
                src_col = X_arr[:, j]
                src_obs = src_col[~np.isnan(src_col)]
                if len(src_obs) >= 2 and float(np.std(src_obs)) > 0.0:
                    new_active[j] = self._fit_single_scaler(
                        src_obs,
                        std_train=self.train_stds_[j],
                        seed=self._derive_seed(self.random_state, self.adapt_step_, j),
                    )
                    actually_adapted.append(j)
            t2 = time.perf_counter()

            t_detect_ms = (t1 - t0) * 1000.0
            t_refit_ms = (t2 - t1) * 1000.0
            t_total_ms = (t2 - t0) * 1000.0

        tracemalloc_mb = 0.0
        if self.profile_memory:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc_mb = peak_bytes / (1024.0 * 1024.0)
            if not was_tracing:
                tracemalloc.stop()
        rss_after_mb = proc.memory_info().rss / (1024.0 * 1024.0)

        self.active_scalers_ = new_active
        self.last_ks_stats_ = ks_stats

        trig_mask = np.zeros(self.n_features_in_, dtype=bool)
        for j in triggered:
            trig_mask[j] = True
        self.last_triggered_mask_ = trig_mask

        adap_mask = np.zeros(self.n_features_in_, dtype=bool)
        for j in actually_adapted:
            adap_mask[j] = True
        self.last_adapted_mask_ = adap_mask

        n_elig = len(self.eligible_indices_)
        self.last_rho_adapt_ = (len(actually_adapted) / n_elig) if n_elig > 0 else 0.0
        if len(actually_adapted) > 0:
            self.f_update_windows_ += 1
            self.f_update_feature_events_ += len(actually_adapted)

        self.last_profile_ = {
            "t_detect_ms": t_detect_ms,
            "t_refit_ms": t_refit_ms,
            "t_transform_ms": t_refit_ms,
            "t_total_ms": t_total_ms,
            "psutil_rss_mb": rss_after_mb,
            "psutil_rss_delta_mb": rss_after_mb - rss_before_mb,
            "tracemalloc_python_mb": tracemalloc_mb,
            "w_ref_memory_mb": self.w_ref_memory_mb_,
            "w_ref_disk_footprint_mb": self.w_ref_disk_footprint_mb_,
        }
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform observed values under Φ_t, then impute eligible NaNs to neutral 0.0.

        Imputing missing values AFTER applying ``active_scalers_[j]`` avoids injecting
        drift-proportional outliers ``(mu_train - mu_t) / sigma_t`` while keeping the
        neutral center (0.0) frozen across StandardScaler and QuantileTransformer(normal).
        """
        if not hasattr(self, "active_scalers_"):
            raise RuntimeError("SelectivePreprocessor must be fit before transform().")

        X_out = np.array(X, dtype=float, copy=True)
        if X_out.ndim != 2 or X_out.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2D X with {self.n_features_in_} features.")

        t0 = time.perf_counter()
        for j in range(self.n_features_in_):
            col = X_out[:, j]
            nan_mask = np.isnan(col)
            if j in self.eligible_set_:
                obs_mask = ~nan_mask
                if np.any(obs_mask):
                    col[obs_mask] = self.active_scalers_[j].transform(col[obs_mask].reshape(-1, 1)).ravel()
                if np.any(nan_mask):
                    col[nan_mask] = 0.0
            else:
                if np.any(nan_mask):
                    col[nan_mask] = self.train_means_[j]
        self.last_apply_ms_ = (time.perf_counter() - t0) * 1000.0
        return X_out
