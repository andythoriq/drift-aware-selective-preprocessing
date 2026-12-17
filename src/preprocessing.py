"""Drift-aware selective preprocessing with strict pre-imputation KS and label blindness."""

from __future__ import annotations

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
    ) -> None:
        if scaler_type not in self.VALID_SCALERS:
            raise ValueError(f"Unsupported scaler_type={scaler_type!r}; expected {self.VALID_SCALERS}")
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unsupported strategy={strategy!r}; expected {self.VALID_STRATEGIES}")
        self.scaler_type = scaler_type
        self.strategy = strategy
        self.tau = float(tau)
        self.random_state = int(random_state)
        self.jitter_rel_std = float(jitter_rel_std)
        self.use_normalized_ks = bool(use_normalized_ks)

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
        noise_scale = self.jitter_rel_std * std_train if std_train > 0 else 0.0
        obs_fit = obs_1d + rng.normal(0.0, noise_scale, size=n_obs) if noise_scale > 0 else obs_1d
        qt = QuantileTransformer(
            n_quantiles=max(2, n_quantiles),
            output_distribution="normal",
            random_state=seed,
        )
        qt.fit(obs_fit.reshape(-1, 1))
        return qt

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SelectivePreprocessor":
        """Fit static train mean imputer, initial Φ_0, and store W_ref = X_train.

        Note: ``y`` is accepted solely for scikit-learn estimator compatibility
        and is completely ignored to uphold strict label blindness.
        """
        _ = y
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError("Input X must be 2-dimensional.")

        self.n_features_in_ = X_arr.shape[1]
        self.train_means_ = np.zeros(self.n_features_in_, dtype=float)
        self.train_stds_ = np.zeros(self.n_features_in_, dtype=float)
        self.eligible_indices_: List[int] = []
        self.base_scalers_: Dict[int, StandardScaler | QuantileTransformer] = {}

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
                self.base_scalers_[j] = self._fit_single_scaler(
                    obs, std_train=std_j, seed=self.random_state + j
                )

        # Keep W_ref pre-imputation copy to compute KS on observed values only
        self.W_ref_ = X_arr.copy()
        self.active_scalers_ = dict(self.base_scalers_)
        self.adapt_step_ = 0
        self.last_ks_stats_: Dict[int, float] = {}
        self.last_adapted_mask_ = np.zeros(self.n_features_in_, dtype=bool)
        self.last_rho_adapt_ = 0.0
        self.last_profile_: Dict[str, float] = {}
        return self

    def adapt(self, X_src: np.ndarray) -> "SelectivePreprocessor":
        """Detect P(X_j) shift pre-imputation on X_src without target labels and update Φ_t."""
        if not hasattr(self, "W_ref_"):
            raise RuntimeError("SelectivePreprocessor must be fit on X_train before adapt().")

        X_arr = np.asarray(X_src, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2D X_src with {self.n_features_in_} features.")

        self.adapt_step_ += 1
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        _, peak_before = tracemalloc.get_traced_memory()
        proc = psutil.Process(os.getpid())
        rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)

        t0 = time.perf_counter()
        ks_stats: Dict[int, float] = {}
        for j in self.eligible_indices_:
            ref_obs = self.W_ref_[:, j]
            ref_obs = ref_obs[~np.isnan(ref_obs)]
            src_obs = X_arr[:, j]
            src_obs = src_obs[~np.isnan(src_obs)]
            if len(ref_obs) < 2 or len(src_obs) < 2:
                ks_stats[j] = 0.0
                continue
            stat = float(ks_2samp(ref_obs, src_obs, nan_policy="omit").statistic)
            if self.use_normalized_ks:
                n_eff = (len(ref_obs) * len(src_obs)) / (len(ref_obs) + len(src_obs))
                stat = stat * math.sqrt(n_eff)
            ks_stats[j] = stat
        t1 = time.perf_counter()

        if self.strategy == "Static":
            selected: List[int] = []
        elif self.strategy == "Full-Adapt":
            selected = list(self.eligible_indices_)
        elif self.strategy == "Selective":
            selected = [j for j in self.eligible_indices_ if ks_stats[j] > self.tau]
        else:  # Random-Selective ablation matching exact drift-triggered feature count
            n_triggered = sum(1 for j in self.eligible_indices_ if ks_stats[j] > self.tau)
            if n_triggered > 0:
                rng = np.random.default_rng(self.random_state + 1000 * self.adapt_step_)
                chosen = rng.choice(self.eligible_indices_, size=n_triggered, replace=False)
                selected = sorted(int(idx) for idx in chosen)
            else:
                selected = []

        selected_set = set(selected)
        new_active = dict(self.base_scalers_)
        for j in selected:
            src_obs = X_arr[:, j]
            src_obs = src_obs[~np.isnan(src_obs)]
            if len(src_obs) >= 2 and float(np.std(src_obs)) > 0.0:
                new_active[j] = self._fit_single_scaler(
                    src_obs,
                    std_train=self.train_stds_[j],
                    seed=self.random_state + 100 * self.adapt_step_ + j,
                )
        t2 = time.perf_counter()

        _, peak_after = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        rss_after_mb = proc.memory_info().rss / (1024.0 * 1024.0)

        self.active_scalers_ = new_active
        self.last_ks_stats_ = ks_stats
        mask = np.zeros(self.n_features_in_, dtype=bool)
        for j in selected:
            mask[j] = True
        self.last_adapted_mask_ = mask
        n_elig = len(self.eligible_indices_)
        self.last_rho_adapt_ = (len(selected_set) / n_elig) if n_elig > 0 else 0.0
        self.last_profile_ = {
            "t_detect_ms": (t1 - t0) * 1000.0,
            "t_transform_ms": (t2 - t1) * 1000.0,
            "t_total_ms": (t2 - t0) * 1000.0,
            "tracemalloc_peak_mb": max(peak_before, peak_after) / (1024.0 * 1024.0),
            "psutil_rss_mb": rss_after_mb,
            "psutil_rss_delta_mb": rss_after_mb - rss_before_mb,
            "w_ref_memory_mb": self.W_ref_.nbytes / (1024.0 * 1024.0),
        }
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply frozen train-mean imputation followed by active Φ_t without test jitter."""
        if not hasattr(self, "active_scalers_"):
            raise RuntimeError("SelectivePreprocessor must be fit before transform().")

        X_out = np.array(X, dtype=float, copy=True)
        if X_out.ndim != 2 or X_out.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2D X with {self.n_features_in_} features.")

        # Apply frozen train-only mean imputation before scaling
        for j in range(self.n_features_in_):
            nan_mask = np.isnan(X_out[:, j])
            if np.any(nan_mask):
                X_out[nan_mask, j] = self.train_means_[j]

        # Transform eligible columns using active Φ_t (never adding jitter)
        for j in self.eligible_indices_:
            X_out[:, j] = self.active_scalers_[j].transform(X_out[:, [j]]).ravel()

        return X_out
