"""Stateful Model Context Protocol (MCP) Statistical Guardrail Server.

Provides stateful hypothesis tracking, real-time noise gate calculation,
and Winner's Curse de-biasing for autonomous LLM data science, AutoML,
and Text-to-SQL / EDA agents.
"""

import argparse
from dataclasses import dataclass, field
import functools
import json
import os
import re
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd

from .metrics import (
    fast_entropy_from_marginals,
    fast_mutual_info_from_contingency,
    rig,
    anova_rig_from_group_stats,
)
from .threshold import (
    FeatureNoiseThreshold,
    estimate_effective_tests,
    estimate_effective_tests_from_correlation,
)
from .debias import FeatureDebiaser


@dataclass
class SessionState:
    """Stateful record of hypothesis testing for an agent session."""
    session_id: str
    target_name: Optional[str] = None
    cumulative_hypotheses_M: int = 0
    cumulative_effective_M: float = 0.0
    redundancy_ratio: float = 1.0
    mean_abs_correlation: float = 0.0
    evaluated_features_store: Dict[str, np.ndarray] = field(default_factory=dict)
    schema_corr_matrix: Optional[pd.DataFrame] = None
    evaluated_sql_queries: List[Tuple[str, Tuple[str, ...]]] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)
    initial_tau_sig: Optional[float] = None
    initial_tau_evt: Optional[float] = None
    lifetime_tests: int = 0  # every test ever charged to this session; reset_session_budget does not clear it


ALPHA_MAX = 0.05


def _lifetime_budget(session: "SessionState", m_eff: float) -> Tuple[int, float]:
    """Agent-boundary budget: every test ever charged to the session. Tests before a reset count as independent."""
    lifetime = int(session.lifetime_tests)
    pre_reset = max(0, lifetime - session.cumulative_hypotheses_M)
    return lifetime, float(min(lifetime, m_eff + pre_reset))


def _locked(method):
    """Runs a ledger method under the ledger's re-entrant lock so concurrent callers cannot lose M increments."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class NoiseGateSessionLedger:
    """Stateful ledger tracking hypothesis testing volume and statistical gates.

    Designed to guard against multiple-testing bias (the Winner's Curse) when
    autonomous agents explore slices, feature transformations, or EDA patterns.
    Supports both raw hypothesis tracking (M_raw) and Frobenius eigenvalue
    collinearity-adjusted effective hypothesis tracking (M_eff <= M_raw).
    """

    def __init__(self):
        self._sessions: Dict[str, SessionState] = {}
        self._lock = threading.RLock()

    @_locked
    def get_or_create_session(
        self,
        session_id: str = "default",
        target_name: Optional[str] = None
    ) -> SessionState:
        """Retrieves or initializes a session ledger."""
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(
                session_id=session_id,
                target_name=target_name,
                cumulative_hypotheses_M=0
            )
        elif target_name is not None and self._sessions[session_id].target_name is None:
            self._sessions[session_id].target_name = target_name
        return self._sessions[session_id]

    def _log_session_vectors(
        self,
        session: SessionState,
        candidate_df: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        feature_values: Optional[Sequence[float]] = None,
        feature_name: Optional[str] = None,
    ) -> None:
        """Logs evaluated candidate feature vectors into the session store for M_eff calculation."""
        target_len = None
        if session.evaluated_features_store:
            first_vec = next(iter(session.evaluated_features_store.values()))
            target_len = len(first_vec)

        def _store_vec(name: str, vec: np.ndarray):
            nonlocal target_len
            arr = np.asarray(vec, dtype=float).ravel()
            if target_len is None:
                target_len = len(arr)
            elif len(arr) != target_len:
                padded = np.zeros(target_len, dtype=float)
                n_copy = min(len(arr), target_len)
                padded[:n_copy] = arr[:n_copy]
                arr = padded
            key = name
            if key in session.evaluated_features_store:
                key = f"{name}_m{session.cumulative_hypotheses_M}_{len(session.evaluated_features_store)}"
            session.evaluated_features_store[key] = arr

        if feature_values is not None:
            fname = feature_name or f"feat_{len(session.evaluated_features_store)}"
            _store_vec(fname, np.asarray(feature_values, dtype=float))

        if candidate_df is not None:
            if isinstance(candidate_df, pd.DataFrame):
                for col in candidate_df.columns:
                    col_series = candidate_df[col]
                    if not pd.api.types.is_numeric_dtype(col_series):
                        if pd.api.types.is_bool_dtype(col_series) or set(col_series.dropna().unique()).issubset({0, 1, 0.0, 1.0}):
                            _store_vec(str(col), col_series.astype(float).to_numpy())
                        else:
                            top_c = col_series.mode().iloc[0] if not col_series.empty else col_series.iloc[0]
                            _store_vec(str(col), (col_series == top_c).astype(float).to_numpy())
                    else:
                        _store_vec(str(col), col_series.to_numpy(dtype=float))
            else:
                mat = np.asarray(candidate_df, dtype=float)
                if mat.ndim == 1:
                    mat = mat[:, None]
                for idx in range(mat.shape[1]):
                    _store_vec(f"cand_{idx}", mat[:, idx])

    @_locked
    def register_schema_correlation(
        self,
        schema_corr: Union[pd.DataFrame, Dict[str, Dict[str, float]]],
        session_id: str = "default",
        target_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Registers a cached D x D schema association matrix (R_schema) for zero-row-scan SQL M_eff."""
        session = self.get_or_create_session(session_id=session_id, target_name=target_name)
        if isinstance(schema_corr, pd.DataFrame):
            corr_df = schema_corr.copy()
        else:
            corr_df = pd.DataFrame(schema_corr, dtype=float)
        session.schema_corr_matrix = corr_df
        return {
            "session_id": session_id,
            "status": "SCHEMA_REGISTERED",
            "dimensions": list(corr_df.columns),
            "n_dimensions": int(len(corr_df.columns)),
        }

    def _log_sql_query_signature(
        self,
        session: SessionState,
        query_dimensions: Optional[Sequence[str]] = None,
        stratum_key: Optional[str] = None,
    ) -> None:
        """Logs a SQL GROUP BY / slice query signature (stratum_key, query_dimensions) for R_schema M_eff."""
        if query_dimensions is None or session.schema_corr_matrix is None:
            return
        valid_dims = tuple(sorted(set(str(d) for d in query_dimensions if str(d) in session.schema_corr_matrix.index)))
        if not valid_dims:
            return
        norm_stratum = re.sub(r"\s+", " ", (stratum_key or "ALL").strip()).upper()
        if not norm_stratum:
            norm_stratum = "ALL"
        session.evaluated_sql_queries.append((norm_stratum, valid_dims))

    def _compute_schema_query_corr_matrix(self, session: SessionState) -> Optional[np.ndarray]:
        """Builds the Q x Q query correlation matrix from R_schema and stratum overlap in O(Q^2) time."""
        if session.schema_corr_matrix is None or len(session.evaluated_sql_queries) < 2:
            return None
        r_schema = session.schema_corr_matrix
        cols = list(r_schema.index)
        col_idx = {c: idx for idx, c in enumerate(cols)}
        r_mat = r_schema.to_numpy(dtype=float, copy=False)

        q_count = len(session.evaluated_sql_queries)
        w = np.zeros((q_count, len(cols)), dtype=float)
        strata: List[str] = []
        for q_i, (st_key, dims) in enumerate(session.evaluated_sql_queries):
            strata.append(st_key)
            for d in dims:
                if d in col_idx:
                    w[q_i, col_idx[d]] = 1.0

        gram = w @ r_mat @ w.T
        diag = np.clip(np.diag(gram), 1e-12, None)
        denom = np.sqrt(np.outer(diag, diag))
        sim = np.clip(gram / denom, 0.0, 1.0)

        # Apply filter-stratum overlap factor so disjoint WHERE slices get zero collinearity discount
        for i in range(q_count):
            si = strata[i]
            for j in range(i + 1, q_count):
                sj = strata[j]
                if si == sj:
                    factor = 1.0
                elif si == "ALL" or sj == "ALL":
                    factor = 0.35
                else:
                    factor = 0.0
                val = sim[i, j] * factor
                sim[i, j] = val
                sim[j, i] = val
        np.fill_diagonal(sim, 1.0)
        return sim

    @_locked
    def _update_session_effective_m(
        self,
        session: SessionState,
        explicit_effective_m: Optional[float] = None,
        count_unlogged_as_independent: bool = False,
        discount_correlation: bool = True,
    ) -> Tuple[float, float, float]:
        """Computes or updates session M_eff, redundancy_ratio, and mean_abs_correlation.

        count_unlogged_as_independent (agent boundary): tests with no logged vector or query signature
        count as independent, so M_eff = min(M_raw, logged M_eff + unlogged tests).
        """
        m_raw = max(1, session.cumulative_hypotheses_M)
        if not discount_correlation:
            # Agent boundary default: no correlation discount, M_eff = M_raw
            session.cumulative_effective_M = float(m_raw)
            session.redundancy_ratio = 1.0
            session.mean_abs_correlation = 0.0
            return float(m_raw), 1.0, 0.0
        if explicit_effective_m is not None:
            m_eff = float(np.clip(explicit_effective_m, 1.0, float(m_raw)))
            red_ratio = float(m_eff / m_raw)
            session.cumulative_effective_M = m_eff
            session.redundancy_ratio = red_ratio
            return m_eff, red_ratio, session.mean_abs_correlation

        n_logged = len(session.evaluated_features_store)
        if n_logged >= 2:
            should_recompute = (n_logged <= 20) or (n_logged % 50 == 0) or (session.redundancy_ratio == 1.0)
            if should_recompute:
                mat = np.column_stack(list(session.evaluated_features_store.values()))
                eff_stats = estimate_effective_tests(mat)
                logged_m_eff = float(eff_stats["M_eff"])
                red_ratio = float(eff_stats["redundancy_ratio"])
                mean_corr = float(eff_stats["mean_abs_correlation"])
                session.mean_abs_correlation = mean_corr
            else:
                red_ratio = session.redundancy_ratio
                logged_m_eff = red_ratio * n_logged
                mean_corr = session.mean_abs_correlation

            if count_unlogged_as_independent:
                m_eff = float(min(m_raw, max(1.0, logged_m_eff) + max(0, m_raw - n_logged)))
            elif n_logged == m_raw and should_recompute:
                m_eff = logged_m_eff
            else:
                m_eff = float(np.clip(red_ratio * m_raw, 1.0, float(m_raw)))
            session.cumulative_effective_M = m_eff
            session.redundancy_ratio = float(m_eff / m_raw)
            return m_eff, session.redundancy_ratio, mean_corr

        # Zero-row-scan SQL / Semantic Layer mode via pre-registered R_schema
        q_corr = self._compute_schema_query_corr_matrix(session)
        if q_corr is not None:
            eff_stats = estimate_effective_tests_from_correlation(q_corr)
            logged_m_eff = float(eff_stats["M_eff"])
            red_ratio = float(eff_stats["redundancy_ratio"])
            mean_corr = float(eff_stats["mean_abs_correlation"])
            n_q = len(session.evaluated_sql_queries)
            if count_unlogged_as_independent:
                m_eff = float(min(m_raw, max(1.0, logged_m_eff) + max(0, m_raw - n_q)))
            elif n_q == m_raw:
                m_eff = logged_m_eff
            else:
                m_eff = float(np.clip(red_ratio * m_raw, 1.0, float(m_raw)))
            session.cumulative_effective_M = m_eff
            session.redundancy_ratio = float(m_eff / m_raw)
            session.mean_abs_correlation = mean_corr
            return m_eff, session.redundancy_ratio, mean_corr

        m_eff = float(m_raw)
        session.cumulative_effective_M = m_eff
        session.redundancy_ratio = 1.0
        session.mean_abs_correlation = 0.0
        return m_eff, 1.0, 0.0

    @_locked
    def charge_unevaluated_tests(self, session_id: str = "default", n: int = 1) -> None:
        """Charges tests whose result is withheld, so a refusal after execution costs one test like any other query."""
        session = self.get_or_create_session(session_id=session_id)
        session.cumulative_hypotheses_M += n
        session.lifetime_tests += n
        session.cumulative_effective_M = float(session.cumulative_hypotheses_M)
        session.redundancy_ratio = 1.0

    @_locked
    def reset_session_budget(self, session_id: str = "default", clear_schema: bool = False) -> Dict[str, Any]:
        """Resets the search budget and test counter for a session."""
        if session_id in self._sessions:
            self._sessions[session_id].cumulative_hypotheses_M = 0
            self._sessions[session_id].cumulative_effective_M = 0.0
            self._sessions[session_id].redundancy_ratio = 1.0
            self._sessions[session_id].mean_abs_correlation = 0.0
            self._sessions[session_id].evaluated_features_store.clear()
            self._sessions[session_id].evaluated_sql_queries.clear()
            if clear_schema:
                self._sessions[session_id].schema_corr_matrix = None
            self._sessions[session_id].history.clear()
            self._sessions[session_id].initial_tau_sig = None
            self._sessions[session_id].initial_tau_evt = None

        return {
            "session_id": session_id,
            "status": "RESET",
            "cumulative_hypotheses_M": 0,
            "cumulative_effective_M": 0.0,
            "message": f"Search budget and test counter reset for session '{session_id}'."
        }

    @_locked
    def get_search_budget_status(
        self,
        session_id: str = "default",
        nrows: Optional[int] = None,
        minority_frac: Optional[float] = None,
        alpha: float = 0.05,
        budget_from_lifetime: bool = False,
    ) -> Dict[str, Any]:
        """Inspects current hypothesis budget, noise ceiling, and gate inflation."""
        session = self.get_or_create_session(session_id=session_id)
        m = max(1, session.cumulative_hypotheses_M)
        m_eff = session.cumulative_effective_M if session.cumulative_effective_M >= 1.0 else float(m)

        res = {
            "session_id": session_id,
            "target_name": session.target_name,
            "cumulative_hypotheses_M": session.cumulative_hypotheses_M,
            "cumulative_effective_M": float(session.cumulative_effective_M),
            "redundancy_ratio": float(session.redundancy_ratio),
            "mean_abs_correlation": float(session.mean_abs_correlation),
        }
        if budget_from_lifetime:
            lifetime, lifetime_eff = _lifetime_budget(session, m_eff)
            m, m_eff = max(1, lifetime), max(1.0, lifetime_eff)
            res["cumulative_hypotheses_M"] = lifetime
            res["cumulative_effective_M"] = lifetime_eff

        if nrows is not None and minority_frac is not None:
            p = float(minority_frac)
            n = int(nrows)
            estimator = FeatureNoiseThreshold(nrows=n, target_distribution=p)
            current_tau_sig_raw = estimator.analytical_threshold(n_features_evaluated=m, alpha=alpha)
            current_tau_evt_raw = estimator.evt_expected_max(n_features_evaluated=m)
            current_tau_sig = estimator.analytical_threshold(effective_features_evaluated=m_eff, alpha=alpha)
            current_tau_evt = estimator.evt_expected_max(effective_features_evaluated=m_eff)

            base_tau_sig = estimator.analytical_threshold(n_features_evaluated=1, alpha=alpha)

            inflation_sig = current_tau_sig / base_tau_sig if base_tau_sig > 0 else 1.0

            res.update({
                "current_noise_floor_evt": float(current_tau_evt),
                "current_significance_gate": float(current_tau_sig),
                "current_raw_noise_floor_evt": float(current_tau_evt_raw),
                "current_raw_significance_gate": float(current_tau_sig_raw),
                "base_single_test_gate": float(base_tau_sig),
                "gate_inflation_factor": float(inflation_sig),
                "gate_penalty_increase": float(current_tau_sig - base_tau_sig),
                "stopping_recommendation": (
                    "STOP_HIGH_PENALTY: Significance gate has increased substantially. "
                    "Further search without holdout validation carries high risk of false discoveries."
                    if inflation_sig > 3.0 and m_eff >= 1000
                    else "CONTINUE: Search budget remains viable."
                )
            })

        return res

    @_locked
    def evaluate_feature_or_slice(
        self,
        observed_rig: Optional[float] = None,
        nrows: Optional[int] = None,
        minority_frac: Optional[Union[float, Sequence[float], np.ndarray, pd.Series]] = None,
        target_distribution: Optional[Union[float, Sequence[float], np.ndarray, pd.Series]] = None,
        feature_support: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        contingency_counts: Optional[Union[Dict[str, int], Sequence[int], Sequence[Sequence[int]], np.ndarray]] = None,
        hypotheses_in_batch: int = 1,
        alpha: float = 0.05,
        session_id: str = "default",
        feature_name: Optional[str] = None,
        slice_description: Optional[str] = None,
        n_classes: int = 2,
        n_feature_categories: int = 2,
        df: Optional[int] = None,
        effective_M: Optional[float] = None,
        feature_values: Optional[Sequence[float]] = None,
        candidate_df: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        group_counts: Optional[Sequence[Union[int, float]]] = None,
        group_means: Optional[Sequence[float]] = None,
        group_stds: Optional[Sequence[float]] = None,
        query_dimensions: Optional[Sequence[str]] = None,
        stratum_key: Optional[str] = None,
        count_unlogged_as_independent: bool = False,
        discount_correlation: bool = True,
        budget_from_lifetime: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates whether an observed RIG, R x C slice, or continuous SQL group aggregation clears statistical noise gates.

        Parameters
        ----------
        observed_rig : float, optional
            Observed Relative Information Gain on training split.
        nrows : int, optional
            Total sample size (N). Defaults to the contingency_counts or group_counts total. Library callers may pass a
            different N (e.g. rows before missing values were dropped); the agent layer (GuardedSessionLedger) refuses one.
        minority_frac : float or sequence, optional
            Minority class proportion (p) or class distribution (backward compatible).
        target_distribution : float or sequence, optional
            Full target class probability distribution or raw class counts.
        feature_support : float or sequence, optional
            Fraction of rows where feature or slice predicate is true (or marginal distribution).
        contingency_counts : sequence, dict, or 2D array, optional
            [n00, n01, n10, n11] counts, dict, or R x C 2D contingency matrix.
            If provided, automatically computes observed_rig, nrows, target_distribution,
            and feature_support.
        hypotheses_in_batch : int, default 1
            Number of candidate hypotheses evaluated in this step.
        alpha : float, default 0.05
            Family-wise significance level.
        session_id : str, default 'default'
            Identifier for session state tracking.
        feature_name : str, optional
            Name or expression of the candidate feature.
        slice_description : str, optional
            Predicate defining the segment or slice.
        n_classes : int, default 2
            Number of distinct target classes (C).
        n_feature_categories : int, default 2
            Number of distinct categories in the candidate feature (R).
        df : int, optional
            Explicit degrees of freedom k = (R-1)*(C-1).
        effective_M : float, optional
            Explicit effective number of independent hypotheses (M_eff <= M_raw).
        feature_values : sequence of float, optional
            Evaluated feature vector to log in the session store for Frobenius M_eff calculation.
        candidate_df : pd.DataFrame or np.ndarray, optional
            Batch matrix of evaluated candidate features for Frobenius M_eff calculation.
        group_counts : sequence of int or float, optional
            SQL COUNT(*) per group for continuous metric ANOVA evaluation.
        group_means : sequence of float, optional
            SQL AVG(y) per group for continuous metric ANOVA evaluation.
        group_stds : sequence of float, optional
            SQL STDDEV_SAMP(y) per group. Required with group_counts and group_means.
        """
        small_cell_warning = False
        e11 = None
        anova_details = None

        # 0. Parse continuous SQL group statistics if provided
        if group_counts is not None and group_means is not None:
            if group_stds is None:
                raise ValueError("group_stds (sample standard deviations) are required for continuous group aggregation.")
            anova_res = anova_rig_from_group_stats(counts=group_counts, means=group_means, stds=group_stds)
            anova_details = anova_res
            if observed_rig is None:
                observed_rig = anova_res["observed_rig"]
            if nrows is None:
                nrows = anova_res["total_nrows"]
            if n_feature_categories == 2:
                n_feature_categories = len(group_counts)
            if df is None:
                df = anova_res["df_between"]
            if target_distribution is None and minority_frac is None:
                minority_frac = 0.5
            if anova_res["min_cell_count"] < 20:
                small_cell_warning = True
            e11 = float(anova_res["min_cell_count"])

        session = self.get_or_create_session(session_id=session_id)

        # 1. Parse contingency counts if provided
        if contingency_counts is not None:
            if isinstance(contingency_counts, dict):
                n00 = contingency_counts.get("n00", contingency_counts.get("00", 0))
                n01 = contingency_counts.get("n01", contingency_counts.get("01", 0))
                n10 = contingency_counts.get("n10", contingency_counts.get("10", 0))
                n11 = contingency_counts.get("n11", contingency_counts.get("11", 0))
                mat = np.array([[n00, n01], [n10, n11]], dtype=np.int64)
            else:
                arr = np.asarray(contingency_counts, dtype=np.int64)
                if arr.ndim == 1:
                    if len(arr) == 4:
                        mat = arr.reshape(2, 2)
                    else:
                        raise ValueError(f"1D contingency_counts must have length 4, got {len(arr)}.")
                elif arr.ndim == 2:
                    mat = arr
                else:
                    raise ValueError(f"contingency_counts must be 1D (length 4) or 2D (R x C), got ndim={arr.ndim}.")

            total_n = int(mat.sum())
            if total_n <= 0:
                raise ValueError("Total contingency counts must be positive.")

            r_rows, c_cols = mat.shape
            n_classes = c_cols
            n_feature_categories = r_rows

            p_y = mat.sum(axis=0) / total_n
            p_x = mat.sum(axis=1) / total_n

            derived_minority = float(p_y.min())
            derived_support = float(p_x[1]) if r_rows == 2 else p_x.tolist()

            h_y = fast_entropy_from_marginals(p_y)
            mi = fast_mutual_info_from_contingency(mat)
            calc_rig = (mi / h_y) if h_y > 1e-12 else 0.0

            if observed_rig is None:
                observed_rig = float(calc_rig)
            if nrows is None:
                nrows = total_n
            if target_distribution is None:
                target_distribution = p_y
            if minority_frac is None:
                minority_frac = float(derived_minority)
            if feature_support is None:
                feature_support = derived_support

            # Cochran's rule check on 2D table
            E = total_n * (p_x[:, None] @ p_y[None, :])
            min_e = float(E.min())
            frac_lt_5 = float((E < 5.0).mean())
            small_cell_warning = (min_e < 1.0) or (frac_lt_5 > 0.20)
            e11 = min_e

        dist = target_distribution if target_distribution is not None else minority_frac
        if nrows is None or dist is None or observed_rig is None:
            raise ValueError(
                "Either contingency_counts or all of (observed_rig, nrows, minority_frac/target_distribution) must be supplied."
            )

        n = int(nrows)
        r = float(np.clip(observed_rig, 0.0, 1.0))

        # 2. Update session hypothesis budget and Frobenius M_eff
        batch_size = max(1, int(hypotheses_in_batch))
        session.cumulative_hypotheses_M += batch_size
        session.lifetime_tests += batch_size
        m = session.cumulative_hypotheses_M

        if feature_values is not None or candidate_df is not None:
            self._log_session_vectors(
                session=session,
                candidate_df=candidate_df,
                feature_values=feature_values,
                feature_name=feature_name,
            )
        if query_dimensions is not None:
            self._log_sql_query_signature(
                session=session,
                query_dimensions=query_dimensions,
                stratum_key=stratum_key or slice_description,
            )
        m_eff, red_ratio, mean_corr = self._update_session_effective_m(
            session=session,
            explicit_effective_m=effective_M,
            count_unlogged_as_independent=count_unlogged_as_independent,
            discount_correlation=discount_correlation,
        )
        if budget_from_lifetime:
            m, m_eff = _lifetime_budget(session, m_eff)

        # 3. Calculate analytical noise gates (both raw M and collinearity-adjusted M_eff)
        estimator = FeatureNoiseThreshold(
            nrows=n,
            target_distribution=dist,
            n_classes=n_classes,
            n_feature_categories=n_feature_categories,
            df=df
        )
        tau_sig_raw = estimator.analytical_threshold(n_features_evaluated=m, alpha=alpha)
        tau_evt_raw = estimator.evt_expected_max(n_features_evaluated=m)
        tau_sig = estimator.analytical_threshold(effective_features_evaluated=m_eff, alpha=alpha)
        tau_evt = estimator.evt_expected_max(effective_features_evaluated=m_eff)
        k_df = estimator.df

        # 4. Small-cell condition check (Cochran's rule for non-contingency calls)
        if contingency_counts is None and feature_support is not None:
            if isinstance(feature_support, (int, float)) and isinstance(dist, (int, float)):
                sup = float(feature_support)
                p_val = float(dist)
                e11 = float(n * p_val * sup)
                if e11 < 5.0:
                    small_cell_warning = True
            else:
                s_arr = np.asarray(feature_support, dtype=float)
                if s_arr.size == 1:
                    s_arr = np.array([1.0 - float(s_arr.ravel()[0]), float(s_arr.ravel()[0])])
                else:
                    s_arr = s_arr / s_arr.sum()
                d_arr = np.asarray(dist, dtype=float)
                if d_arr.size == 1:
                    d_arr = np.array([1.0 - float(d_arr.ravel()[0]), float(d_arr.ravel()[0])])
                else:
                    d_arr = d_arr / d_arr.sum()
                E = n * (s_arr[:, None] @ d_arr[None, :])
                min_e = float(E.min())
                frac_lt_5 = float((E < 5.0).mean())
                small_cell_warning = (min_e < 1.0) or (frac_lt_5 > 0.20)
                e11 = min_e

        # 5. Formulate verdict and agent directive
        m_label = f"effective M={m_eff:.1f} (raw M={m})" if abs(m_eff - m) > 1e-3 else f"cumulative M={m}"
        if r >= tau_sig:
            verdict = "VERIFIED_SIGNAL"
            agent_directive = (
                f"PROCEED: Feature/slice observed RIG ({r:.5f}) clears the multiple-testing "
                f"significance gate (tau={tau_sig:.5f}, df={k_df}) at {m_label} tests and alpha={alpha}. "
                "Statistically confirmed to be genuine signal beyond random search noise."
            )
        elif r >= tau_evt:
            verdict = "BORDERLINE_WARNING"
            agent_directive = (
                f"BORDERLINE: Feature/slice observed RIG ({r:.5f}) exceeds expected maximum noise (tau_evt={tau_evt:.5f}, df={k_df}), "
                f"but fails the strict Bonferroni significance gate (tau={tau_sig:.5f}) for {m_label} tests. "
                "High risk of selection bias / Winner's Curse. Do NOT deploy without out-of-fold cross-validation or holdout verification."
            )
        else:
            verdict = "REJECT_SPURIOUS_NOISE"
            agent_directive = (
                f"DISCARD: Feature/slice observed RIG ({r:.5f}) is below the expected noise ceiling (tau_evt={tau_evt:.5f}, df={k_df}) "
                f"for {m_label} evaluated tests. Consistent with pure random sampling variance. "
                "Do NOT promote, report, or select this feature/slice."
            )

        if small_cell_warning:
            agent_directive += (
                f" [WARNING: Expected co-occurrence E11 / Cochran's small-cell condition triggered (min expected cell count = {e11:.2f} < 5 or sparse cells > 20%). "
                "Sparse cell counts make asymptotic Chi-squared anti-conservative; "
                "run PermutationObject to verify with exact Monte-Carlo resamples.]"
            )

        result = {
            "verdict": verdict,
            "observed_rig": r,
            "evt_expected_noise_max": float(tau_evt),
            "bonferroni_significance_gate": float(tau_sig),
            "evt_expected_noise_max_raw": float(tau_evt_raw),
            "bonferroni_significance_gate_raw": float(tau_sig_raw),
            "cumulative_session_tests_M": int(m),
            "cumulative_effective_tests_M_eff": float(m_eff),
            "redundancy_ratio": float(red_ratio),
            "mean_abs_correlation": float(mean_corr),
            "batch_tests_added": int(batch_size),
            "degrees_of_freedom_k": int(k_df),
            "n_classes": int(estimator.cardinality_y),
            "n_feature_categories": int(estimator.cardinality_x),
            "small_cell_warning": small_cell_warning,
            "expected_minority_cooccurrence_E11": e11,
            "feature_name": feature_name,
            "slice_description": slice_description,
            "agent_directive": agent_directive,
            "session_id": session_id,
            "anova_details": anova_details,
        }

        if contingency_counts is not None:
            result["minority_class_fraction_p"] = derived_minority

        session.history.append(result)
        return result

    def evaluate_continuous_group_aggregation(
        self,
        group_counts: Sequence[Union[int, float]],
        group_means: Sequence[float],
        group_stds: Optional[Sequence[float]] = None,
        hypotheses_in_batch: int = 1,
        alpha: float = 0.05,
        session_id: str = "default",
        feature_name: Optional[str] = None,
        slice_description: Optional[str] = None,
        effective_M: Optional[float] = None,
        query_dimensions: Optional[Sequence[str]] = None,
        stratum_key: Optional[str] = None,
        count_unlogged_as_independent: bool = False,
        discount_correlation: bool = True,
        budget_from_lifetime: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates whether an observed continuous group aggregation (e.g., from SQL GROUP BY)
        statistically clears dynamic multi-testing noise gates.

        Uses the exact Gaussian/ANOVA information identity:
            SS_between = sum(n_r * (mean_r - grand_mean)^2)
            SS_within  = sum((n_r - 1) * std_r^2)
            eta^2 = SS_between / SS_total
            I(X; Y) = -0.5 * log2(1 - eta^2)
            Deviance = -N * ln(1 - eta^2) ~ Chi2_{R-1}

        Parameters
        ----------
        group_counts : Sequence of int or float
            SQL COUNT(*) per group.
        group_means : Sequence of float
            SQL AVG(y) per group.
        group_stds : Sequence of float
            Required SQL STDDEV_SAMP(y) per group.
        hypotheses_in_batch : int, default 1
            Hypotheses evaluated in this step.
        alpha : float, default 0.05
            Significance level.
        session_id : str, default 'default'
            Session tracking identifier.
        feature_name : str, optional
            Group column or expression.
        slice_description : str, optional
            SQL WHERE filter or slice predicate.
        effective_M : float, optional
            Optional collinearity-adjusted effective tests M_eff.
        query_dimensions : Sequence of str, optional
            Grouped column name(s) for zero-row-scan R_schema correlation tracking.
        stratum_key : str, optional
            Parent WHERE slice stratum key (e.g. 'grade=7') for stratum-aware query correlation.
        """
        return self.evaluate_feature_or_slice(
            group_counts=group_counts,
            group_means=group_means,
            group_stds=group_stds,
            hypotheses_in_batch=hypotheses_in_batch,
            alpha=alpha,
            session_id=session_id,
            feature_name=feature_name,
            slice_description=slice_description,
            effective_M=effective_M,
            query_dimensions=query_dimensions,
            stratum_key=stratum_key,
            count_unlogged_as_independent=count_unlogged_as_independent,
            discount_correlation=discount_correlation,
            budget_from_lifetime=budget_from_lifetime,
        )

    @_locked
    def audit_dataframe(
        self,
        df_train: pd.DataFrame,
        target_col: str,
        candidate_cols: Sequence[str],
        df_val: Optional[pd.DataFrame] = None,
        n_bootstraps: int = 100,
        alpha: float = 0.05,
        session_id: str = "default",
        seed: Optional[int] = 42,
        discount_correlation: bool = True,
        budget_from_lifetime: bool = False,
    ) -> Dict[str, Any]:
        """Audits a candidate feature pool against selection bias and stability tiers.

        budget_from_lifetime (agent boundary): gate on every test charged to the session, including tests before a reset.
        """
        # Validate before any state change: a failure after the M increment would charge tests for nothing
        if target_col not in df_train.columns:
            raise ValueError(f"target_col {target_col!r} not found in df_train.")
        candidate_cols = [c for c in candidate_cols if c in df_train.columns and c != target_col]
        if not candidate_cols:
            raise ValueError("No valid candidate feature columns found in df_train.")
        if df_val is not None:
            if target_col not in df_val.columns:
                raise ValueError(f"target_col {target_col!r} not found in df_val.")
            missing = [c for c in candidate_cols if c not in df_val.columns]
            if missing:
                raise ValueError(f"candidate columns missing from df_val: {missing}")

        session = self.get_or_create_session(session_id=session_id, target_name=target_col)

        # 1. Update hypothesis count and compute Frobenius M_eff across logged candidate features
        session.cumulative_hypotheses_M += len(candidate_cols)
        session.lifetime_tests += len(candidate_cols)
        m = session.cumulative_hypotheses_M
        self._log_session_vectors(session=session, candidate_df=df_train[candidate_cols])
        m_eff, red_ratio, mean_corr = self._update_session_effective_m(
            session=session, discount_correlation=discount_correlation
        )
        if budget_from_lifetime:
            m, m_eff = _lifetime_budget(session, m_eff)

        n = len(df_train)
        target_series = df_train[target_col]
        val_counts = target_series.value_counts(normalize=True)
        minority_p = float(val_counts.min()) if len(val_counts) > 1 else 0.5
        n_classes = len(val_counts)
        target_dist = val_counts.values

        estimator = FeatureNoiseThreshold(
            nrows=n,
            target_distribution=target_dist if n_classes > 2 else minority_p,
            n_classes=n_classes
        )
        raw_tau_sig = estimator.analytical_threshold(n_features_evaluated=m, alpha=alpha)
        raw_tau_evt = estimator.evt_expected_max(n_features_evaluated=m)
        current_tau_sig = estimator.analytical_threshold(effective_features_evaluated=m_eff, alpha=alpha)
        current_tau_evt = estimator.evt_expected_max(effective_features_evaluated=m_eff)

        # Feature-specific degrees of freedom and noise thresholds
        feature_df_k = {}
        feature_bonferroni = {}
        feature_evt = {}
        for feat in candidate_cols:
            col_s = df_train[feat]
            raw_nunique = int(col_s.nunique())
            # Guard against continuous float columns exploding degrees of freedom
            if pd.api.types.is_float_dtype(col_s) and raw_nunique > 20:
                binned = pd.qcut(col_s, q=10, labels=False, duplicates="drop")
                r_j = max(2, int(binned.nunique()))
            else:
                r_j = max(2, raw_nunique)
            k_j = (r_j - 1) * (n_classes - 1)
            f_est = FeatureNoiseThreshold(
                nrows=n,
                target_distribution=target_dist if n_classes > 2 else minority_p,
                n_classes=n_classes,
                n_feature_categories=r_j,
                df=k_j
            )
            feature_df_k[feat] = k_j
            feature_bonferroni[feat] = float(f_est.analytical_threshold(effective_features_evaluated=m_eff, alpha=alpha))
            feature_evt[feat] = float(f_est.evt_expected_max(effective_features_evaluated=m_eff))

        # 2. Bias estimation bounded by feature-specific EVT noise ceiling. Without a holdout the EVT ceiling is the
        # only estimate: an out-of-fold difference for a model-free metric has expectation zero (see FeatureDebiaser.compute_oof_metric).
        feature_biases = {}
        if df_val is not None:
            df_bias = FeatureDebiaser.compute_holdout_bias(
                df_train=df_train,
                df_eval=df_val,
                target=target_col,
                feature_cols=candidate_cols,
                eval_label="val"
            )
            for _, row in df_bias.iterrows():
                f = row["feature"]
                feature_biases[f] = float(max(row["val_bias"], feature_evt.get(f, current_tau_evt)))
        else:
            feature_biases = dict(feature_evt)

        estimated_optimism_bias = float(np.median(list(feature_biases.values())))

        # 3. Bootstrap stability classification
        df_stab = FeatureDebiaser.bootstrap_stability_analysis(
            df=df_train,
            target=target_col,
            feature_cols=candidate_cols,
            estimated_bias=feature_biases,
            n_bootstraps=n_bootstraps,
            seed=seed
        )

        df_stab["df_k"] = df_stab["feature"].map(feature_df_k)
        df_stab["bonferroni_gate"] = df_stab["feature"].map(feature_bonferroni)
        df_stab["evt_noise_ceiling"] = df_stab["feature"].map(feature_evt)

        promoted_2_sigma = df_stab[df_stab["is_2_sigma"]]["feature"].tolist()
        marginal_1_sigma = df_stab[df_stab["is_1_sigma"] & ~df_stab["is_2_sigma"]]["feature"].tolist()
        rejected_noise = df_stab[~df_stab["is_1_sigma"]]["feature"].tolist()

        audit_summary = {
            "session_id": session_id,
            "target_col": target_col,
            "sample_size_N": n,
            "minority_fraction": minority_p,
            "n_classes": n_classes,
            "target_distribution": target_dist.tolist() if hasattr(target_dist, "tolist") else list(target_dist),
            "features_audited_in_batch": len(candidate_cols),
            "cumulative_session_tests_M": m,
            "cumulative_effective_tests_M_eff": float(m_eff),
            "redundancy_ratio": float(red_ratio),
            "mean_abs_correlation": float(mean_corr),
            "current_bonferroni_gate": float(current_tau_sig),
            "current_evt_noise_floor": float(current_tau_evt),
            "raw_bonferroni_gate": float(raw_tau_sig),
            "raw_evt_noise_floor": float(raw_tau_evt),
            "estimated_optimism_bias": estimated_optimism_bias,
            "promoted_2_sigma_features": promoted_2_sigma,
            "marginal_1_sigma_features": marginal_1_sigma,
            "rejected_noise_features": rejected_noise,
            "stability_table": df_stab.to_dict(orient="records"),
            "audit_table": df_stab.to_dict(orient="records"),
            "agent_directive": (
                f"AUDIT COMPLETE: Promoted {len(promoted_2_sigma)} / {len(candidate_cols)} candidate features "
                f"clearing 2-Sigma stability after subtracting optimism bias ({estimated_optimism_bias:.5f}) "
                f"at effective M={m_eff:.1f} (raw M={m}, redundancy ratio={red_ratio:.2f}). "
                f"Discard {len(rejected_noise)} features identified as statistical noise."
            )
        }

        return audit_summary

    def audit_dataframe_candidates(
        self,
        train_csv_or_parquet_path: str,
        target_col: str,
        candidate_cols: Sequence[str],
        val_csv_or_parquet_path: Optional[str] = None,
        n_bootstraps: int = 100,
        alpha: float = 0.05,
        session_id: str = "default",
        discount_correlation: bool = True,
    ) -> Dict[str, Any]:
        """Audits candidate features from CSV or Parquet files."""
        # Load train
        if train_csv_or_parquet_path.endswith(".parquet"):
            df_train = pd.read_parquet(train_csv_or_parquet_path)
        else:
            df_train = pd.read_csv(train_csv_or_parquet_path)

        # Load val if provided
        df_val = None
        if val_csv_or_parquet_path is not None:
            if val_csv_or_parquet_path.endswith(".parquet"):
                df_val = pd.read_parquet(val_csv_or_parquet_path)
            else:
                df_val = pd.read_csv(val_csv_or_parquet_path)

        return self.audit_dataframe(
            df_train=df_train,
            target_col=target_col,
            candidate_cols=candidate_cols,
            df_val=df_val,
            n_bootstraps=n_bootstraps,
            alpha=alpha,
            session_id=session_id,
            discount_correlation=discount_correlation,
        )


# Numeric agent inputs that must be finite before any ledger state changes.
_FINITE_INPUTS = (
    "observed_rig", "minority_frac", "feature_support", "group_counts", "group_means", "group_stds",
)
# Caps on agent numbers, checked before the charge. MAX_GROUP_VALUE is only a sanity bound: overflow of the
# ANOVA sums is checked separately by _check_group_sums
MAX_HYPOTHESES_PER_CALL = 10 ** 6
MAX_COUNT = 10 ** 15
MAX_BOOTSTRAPS = 10 ** 4
MAX_GROUP_VALUE = 1e150


def _check_alpha(alpha: float) -> float:
    """Operator-set family-wise alpha must satisfy 0 < alpha <= ALPHA_MAX."""
    value = float(alpha)
    if not 0.0 < value <= ALPHA_MAX:
        raise ValueError(f"alpha must satisfy 0 < alpha <= {ALPHA_MAX}, got {alpha}.")
    return value


# Parameters each agent-facing operation accepts; anything else is refused before the ledger changes state.
AGENT_PARAMS: Dict[str, frozenset] = {
    "evaluate_feature_or_slice": frozenset({
        "observed_rig", "nrows", "minority_frac", "feature_support", "contingency_counts",
        "hypotheses_in_batch", "feature_name", "slice_description", "group_counts", "group_means", "group_stds",
        "session_id",
    }),
    "evaluate_continuous_group_aggregation": frozenset({
        "group_counts", "group_means", "group_stds", "hypotheses_in_batch",
        "feature_name", "slice_description", "session_id",
    }),
    "get_search_budget_status": frozenset({"nrows", "minority_frac", "session_id"}),
    "audit_dataframe_candidates": frozenset({
        "train_csv_or_parquet_path", "target_col", "candidate_cols", "n_bootstraps", "session_id",
    }),
    "reset_session_budget": frozenset({"session_id"}),
}


def _whole(name: str, value: Any, low: int, high: int) -> None:
    """Refuses anything but an integer in [low, high]: booleans, floats (even 50.0), and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}.")


def _contingency_table(contingency: Any) -> np.ndarray:
    """The table the ledger would build from contingency_counts. Checked here so a bad table is refused before the charge."""
    if isinstance(contingency, dict):
        cells = [contingency.get(k, contingency.get(k[1:], 0)) for k in ("n00", "n01", "n10", "n11")]
        table = np.asarray(cells, dtype=float).reshape(2, 2)
    else:
        table = np.asarray(contingency, dtype=float)
        if table.ndim == 1 and table.size == 4:
            table = table.reshape(2, 2)
    if table.ndim != 2 or min(table.shape) < 2:
        raise ValueError("contingency_counts must form a table with at least two rows and two columns.")
    if not np.all(np.isfinite(table)) or np.any(table < 0) or np.any(table != np.floor(table)) or np.any(table > MAX_COUNT):
        raise ValueError("contingency_counts must hold non-negative whole counts, at most 10**15 each.")
    if np.any(table.sum(axis=1) == 0) or np.any(table.sum(axis=0) == 0):
        raise ValueError("contingency_counts must have no empty row or column.")
    return table


def _check_group_sums(counts: Any, means: Any, stds: Any) -> None:
    """The ANOVA sums must stay finite. An overflow makes eta^2 NaN, and a NaN observed_rig reads as a verdict
    (VERIFIED_SIGNAL), so it is refused here, before the ledger charges the test."""
    c = np.asarray(counts, dtype=float)
    m = np.asarray(means, dtype=float)
    s = np.asarray(stds, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        grand = np.sum(c * m) / np.sum(c)
        between = np.sum(c * (m - grand) ** 2)
        within = np.sum(np.maximum(c - 1.0, 0.0) * s ** 2)
        sums = [np.sum(c * m), between, within, between + within]
    # F can still overflow when the sums are finite: huge between-group spread over a tiny within-group one
    if not np.all(np.isfinite(sums)) or not np.isfinite(anova_rig_from_group_stats(c, m, s)["f_statistic"]):
        raise ValueError("group statistics are too large to evaluate: the ANOVA calculation overflows.")


def _validate_agent_inputs(kwargs: Dict[str, Any]) -> None:
    """Refuses bad agent inputs before any ledger state changes, so nothing can be charged and then fail."""
    # JSON numbers only: a numeric string such as "0.2" passes float() here but fails in the ledger after the charge
    for name in (*_FINITE_INPUTS, "contingency_counts"):
        value = kwargs.get(name)
        if value is None:
            continue
        cells = list(value.values()) if isinstance(value, dict) else value
        if np.asarray(cells, dtype=object).size and any(
            isinstance(v, (str, bytes, bool, np.bool_)) for v in np.asarray(cells, dtype=object).ravel()
        ):
            raise TypeError(f"{name} must contain numbers, not strings or booleans.")
    if kwargs.get("group_counts") is not None:
        # The group statistics fix the observed RIG; an agent may not supply one alongside them
        for name in ("observed_rig", "minority_frac"):
            if kwargs.get(name) is not None:
                raise ValueError(f"{name} cannot be supplied with group_counts: the server derives it from the groups.")
    for name in _FINITE_INPUTS:
        if kwargs.get(name) is not None and not np.all(np.isfinite(np.asarray(kwargs[name], dtype=float))):
            raise ValueError(f"{name} must contain only finite numbers.")
    for name in ("observed_rig", "minority_frac", "nrows"):
        if kwargs.get(name) is not None and np.ndim(kwargs[name]) != 0:
            raise ValueError(f"{name} must be a single number.")
    for name in ("feature_name", "slice_description"):
        if kwargs.get(name) is not None and not isinstance(kwargs[name], str):
            raise TypeError(f"{name} must be a string.")
    if kwargs.get("hypotheses_in_batch") is not None:
        _whole("hypotheses_in_batch", kwargs["hypotheses_in_batch"], 1, MAX_HYPOTHESES_PER_CALL)
    if kwargs.get("nrows") is not None:
        _whole("nrows", kwargs["nrows"], 1, MAX_COUNT)
    # Tolerates float noise only: an out-of-range rig is refused, not clipped and charged
    if kwargs.get("observed_rig") is not None and not -1e-9 <= float(kwargs["observed_rig"]) <= 1.0 + 1e-9:
        raise ValueError("observed_rig must lie in [0, 1].")
    if kwargs.get("minority_frac") is not None and not 0.0 < float(kwargs["minority_frac"]) < 1.0:
        raise ValueError("minority_frac must lie strictly between 0 and 1.")
    if kwargs.get("feature_support") is not None:
        support = np.asarray(kwargs["feature_support"], dtype=float)
        if support.ndim > 1:
            raise ValueError("feature_support must be a number or a one-dimensional sequence.")
        if np.any((support < 0.0) | (support > 1.0)):
            raise ValueError("feature_support must lie in [0, 1].")
        if support.ndim > 0 and (support.size == 0 or support.sum() <= 0):
            raise ValueError("feature_support must hold a positive total.")
    if kwargs.get("group_counts") is not None:
        counts = np.asarray(kwargs["group_counts"], dtype=float)
        if counts.size < 2 or np.any(counts < 1) or np.any(counts > MAX_COUNT) or np.any(counts != np.floor(counts)):
            raise ValueError("group_counts must hold at least two whole counts, each from 1 to 10**15.")
        for name in ("group_means", "group_stds"):
            if kwargs.get(name) is not None and len(kwargs[name]) != counts.size:
                raise ValueError(f"{name} must have one entry per group.")
            if kwargs.get(name) is not None and np.any(np.abs(np.asarray(kwargs[name], dtype=float)) > MAX_GROUP_VALUE):
                raise ValueError(f"{name} must lie within +/-1e150.")
        if kwargs.get("group_stds") is not None and np.any(np.asarray(kwargs["group_stds"], dtype=float) < 0):
            raise ValueError("group_stds must be non-negative.")
        if kwargs.get("nrows") is not None and int(kwargs["nrows"]) != sum(int(c) for c in counts):
            raise ValueError("nrows must equal sum(group_counts), or be omitted.")
        if kwargs.get("group_means") is not None and kwargs.get("group_stds") is not None:
            _check_group_sums(counts, kwargs["group_means"], kwargs["group_stds"])
    if kwargs.get("contingency_counts") is not None:
        table = _contingency_table(kwargs["contingency_counts"])
        # The table fixes the observed RIG, N, and the marginals; an agent may not supply them alongside it
        for name in ("observed_rig", "minority_frac", "target_distribution", "feature_support"):
            if kwargs.get(name) is not None:
                raise ValueError(f"{name} is derived from contingency_counts and cannot be supplied with it.")
        if kwargs.get("group_counts") is not None:
            raise ValueError("contingency_counts and group_counts cannot be supplied together.")
        total = sum(int(c) for c in table.ravel())
        if kwargs.get("nrows") is not None and int(kwargs["nrows"]) != total:
            raise ValueError(f"nrows must equal the contingency_counts total ({total}), or be omitted.")


class GuardedSessionLedger:
    """Agent-facing policy layer over a NoiseGateSessionLedger.

    Fixed by the operator at server start: alpha, the one session the agent is bound to, whether budget reset is
    offered, and the data root for file audits. Agents cannot supply alpha or effective_M, switch sessions, pass
    parameters outside AGENT_PARAMS, or read files outside the data root. Every test counts in full (M_eff = M_raw):
    agents cannot turn a correlation discount on. The gate counts every test ever charged to the session, including
    tests before a reset. A grouped query (GROUP BY over K groups) is charged as one omnibus test of the K-group table;
    its verdict covers only that the groups differ, and a claim about one group is gated only if that group is tested on its own.

    Scope: this is a tool boundary, not a process sandbox. Code in the same Python process can reach the ledger
    directly (for example through `guard.ledger`). Budgets live in memory: a restart resets them.
    """

    def __init__(
        self,
        ledger: Optional[NoiseGateSessionLedger] = None,
        alpha: float = ALPHA_MAX,
        session_id: str = "default",
        allow_reset: bool = False,
        data_root: Optional[str] = None,
    ):
        self.ledger = ledger if ledger is not None else GLOBAL_LEDGER
        self.alpha = _check_alpha(alpha)
        self.session_id = str(session_id)
        self.allow_reset = bool(allow_reset)
        self.data_root = os.path.realpath(data_root) if data_root else None

    def _check_session(self, session_id: Optional[str]) -> str:
        if session_id not in (None, self.session_id):
            raise PermissionError(
                f"session_id {session_id!r} is not permitted; this server is bound to session {self.session_id!r}."
            )
        return self.session_id

    def _agent_kwargs(self, operation: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Refuses agent-set alpha/effective_M and unexpected or invalid inputs before the ledger changes state."""
        if kwargs.pop("alpha", None) not in (None, self.alpha):
            raise PermissionError(f"alpha is fixed by the operator at {self.alpha}; agents cannot change it.")
        if kwargs.pop("effective_M", None) is not None:
            raise PermissionError("effective_M is computed by the server from logged tests; agents cannot supply it.")
        unexpected = sorted(set(kwargs) - AGENT_PARAMS[operation])
        if unexpected:
            raise TypeError(f"{operation}() does not accept {unexpected}.")
        _validate_agent_inputs(kwargs)
        support = kwargs.get("feature_support")
        if isinstance(support, (list, tuple, np.ndarray)) and len(support) == 1:
            kwargs["feature_support"] = float(support[0])  # same meaning; the ledger rejects one-element arrays
        return kwargs

    def _resolve_data_path(self, path: str) -> str:
        if self.data_root is None:
            raise PermissionError("File audits are disabled; the operator must start the server with --data-root.")
        text = str(path)
        if re.match(r"^[A-Za-z][A-Za-z0-9+.\-]+:", text):  # URLs and schemes such as https:, s3:, file:
            raise PermissionError(f"URLs and schemes are not permitted: {text!r}.")
        resolved = os.path.realpath(os.path.join(self.data_root, text))
        try:
            inside = os.path.commonpath([resolved, self.data_root]) == self.data_root
        except ValueError:  # different drive
            inside = False
        if not inside:
            raise PermissionError(f"Path {text!r} is outside the operator data root.")
        return resolved

    def evaluate_feature_or_slice(self, session_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        kwargs = self._agent_kwargs("evaluate_feature_or_slice", kwargs)
        sid = self._check_session(session_id)
        return self.ledger.evaluate_feature_or_slice(
            session_id=sid, alpha=self.alpha, discount_correlation=False, budget_from_lifetime=True, **kwargs
        )

    def evaluate_continuous_group_aggregation(self, session_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        kwargs = self._agent_kwargs("evaluate_continuous_group_aggregation", kwargs)
        sid = self._check_session(session_id)
        return self.ledger.evaluate_continuous_group_aggregation(
            session_id=sid, alpha=self.alpha, discount_correlation=False, budget_from_lifetime=True, **kwargs
        )

    def audit_dataframe_candidates(
        self,
        train_csv_or_parquet_path: str,
        target_col: str,
        candidate_cols: Sequence[str],
        n_bootstraps: int = 100,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Audits candidates from a file under the data root; no validation/holdout path is accepted from agents.
        The inputs are checked here, before the ledger charges the batch."""
        sid = self._check_session(session_id)
        _whole("n_bootstraps", n_bootstraps, 2, MAX_BOOTSTRAPS)
        path = self._resolve_data_path(train_csv_or_parquet_path)
        df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
        if len(df) < 1:
            raise ValueError("the file has no rows to audit.")
        if not isinstance(target_col, str) or not isinstance(candidate_cols, (list, tuple)) or not all(
            isinstance(c, str) for c in candidate_cols
        ):
            raise TypeError("target_col must be a string and candidate_cols a list of strings.")
        if len(set(candidate_cols)) != len(candidate_cols):
            raise ValueError("candidate_cols must not repeat a column.")
        if target_col in df.columns and df[target_col].isna().any():
            raise ValueError("target column must hold no missing values.")
        if target_col in df.columns and df[target_col].nunique() < 2:
            raise ValueError("target column must take at least two values.")
        return self.ledger.audit_dataframe(
            df_train=df, target_col=target_col, candidate_cols=list(candidate_cols), n_bootstraps=n_bootstraps,
            alpha=self.alpha, session_id=sid, discount_correlation=False, budget_from_lifetime=True,
        )

    def get_search_budget_status(self, session_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        kwargs = self._agent_kwargs("get_search_budget_status", kwargs)
        sid = self._check_session(session_id)
        return self.ledger.get_search_budget_status(session_id=sid, alpha=self.alpha, budget_from_lifetime=True, **kwargs)

    def reset_session_budget(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        if not self.allow_reset:
            raise PermissionError("Budget reset is disabled for agents; the operator must start the server with --allow-reset.")
        sid = self._check_session(session_id)
        result = self.ledger.reset_session_budget(session_id=sid)
        # The gate still counts every test charged to the session (see _lifetime_budget), so report that count
        lifetime = self.ledger.get_or_create_session(session_id=sid).lifetime_tests
        result.update(
            cumulative_hypotheses_M=lifetime,
            cumulative_effective_M=float(lifetime),
            lifetime_tests=lifetime,
            message=f"Counter reset for session '{sid}'. The lifetime count of {lifetime} tests still sets the gate.",
        )
        return result


# Global singleton ledger instance
GLOBAL_LEDGER = NoiseGateSessionLedger()


# Optional FastMCP Server wrapper
try:
    from mcp.server.fastmcp import FastMCP
    HAS_MCP = True
except ImportError:
    FastMCP = None
    HAS_MCP = False


def create_mcp_server(
    ledger: Optional[NoiseGateSessionLedger] = None,
    guard: Optional[GuardedSessionLedger] = None,
):
    """Factory function creating an MCP FastMCP server instance if mcp is installed.

    Agent-facing tools go through ``guard`` (default: GuardedSessionLedger over ``ledger``), so
    alpha, the session and file access are operator-controlled. reset_session_budget and
    audit_dataframe_candidates are only registered when the operator enables them.
    """
    if not HAS_MCP:
        return None

    active_guard = guard if guard is not None else GuardedSessionLedger(ledger)

    class _AdvertisedArgsFastMCP(FastMCP):
        """FastMCP silently drops arguments a tool does not advertise, so the call would run and be charged without them.
        They are refused here instead, before the tool runs."""

        async def call_tool(self, name: str, arguments: Dict[str, Any]):
            for tool in await self.list_tools():
                if tool.name == name:
                    unexpected = sorted(set(arguments) - set(tool.inputSchema.get("properties", {})))
                    if unexpected:
                        raise TypeError(f"{name}() does not accept {unexpected}.")
            return await super().call_tool(name, arguments)

    mcp_app = _AdvertisedArgsFastMCP(
        "SignalGuard",
        instructions=(
            "Stateful statistical guardrail server preventing automated p-hacking, "
            "the Winner's Curse, and spurious feature/slice selection in autonomous data science agents."
        )
    )

    @mcp_app.tool()
    def evaluate_feature_or_slice(
        observed_rig: Optional[float] = None,
        nrows: Optional[int] = None,
        minority_frac: Optional[float] = None,
        feature_support: Optional[float] = None,
        contingency_counts: Optional[List[int]] = None,
        hypotheses_in_batch: int = 1,
        session_id: Optional[str] = None,
        feature_name: Optional[str] = None,
        slice_description: Optional[str] = None,
        group_counts: Optional[List[float]] = None,
        group_means: Optional[List[float]] = None,
        group_stds: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Evaluates whether an observed RIG, 2x2 slice, or continuous group aggregation clears statistical noise gates.

        Send one of: contingency_counts (flat [n00, n01, n10, n11]); group_counts with group_means and group_stds; or
        observed_rig with nrows and minority_frac. With contingency_counts or group_counts the server derives the RIG,
        N and class balance: omit observed_rig and minority_frac (they are refused), and omit nrows or send their total.
        Send numbers as JSON numbers, not strings.
        """
        return active_guard.evaluate_feature_or_slice(
            session_id=session_id,
            observed_rig=observed_rig,
            nrows=nrows,
            minority_frac=minority_frac,
            feature_support=feature_support,
            contingency_counts=contingency_counts,
            hypotheses_in_batch=hypotheses_in_batch,
            feature_name=feature_name,
            slice_description=slice_description,
            group_counts=group_counts,
            group_means=group_means,
            group_stds=group_stds,
        )

    @mcp_app.tool()
    def evaluate_continuous_group_aggregation(
        group_counts: List[float],
        group_means: List[float],
        group_stds: List[float],
        hypotheses_in_batch: int = 1,
        session_id: Optional[str] = None,
        feature_name: Optional[str] = None,
        slice_description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluates whether an observed continuous group aggregation (e.g., from SQL GROUP BY) clears statistical noise gates."""
        return active_guard.evaluate_continuous_group_aggregation(
            group_counts=group_counts,
            group_means=group_means,
            group_stds=group_stds,
            hypotheses_in_batch=hypotheses_in_batch,
            session_id=session_id,
            feature_name=feature_name,
            slice_description=slice_description,
        )

    @mcp_app.tool()
    def get_search_budget_status(
        session_id: Optional[str] = None,
        nrows: Optional[int] = None,
        minority_frac: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Returns current hypothesis testing volume, noise floors, and gate inflation."""
        return active_guard.get_search_budget_status(
            session_id=session_id,
            nrows=nrows,
            minority_frac=minority_frac,
        )

    if active_guard.data_root is not None:
        @mcp_app.tool()
        def audit_dataframe_candidates(
            train_csv_or_parquet_path: str,
            target_col: str,
            candidate_cols: List[str],
            n_bootstraps: int = 100,
            session_id: Optional[str] = None,
        ) -> Dict[str, Any]:
            """Audits candidate features from a CSV or Parquet file under the operator data root against selection bias."""
            return active_guard.audit_dataframe_candidates(
                train_csv_or_parquet_path=train_csv_or_parquet_path,
                target_col=target_col,
                candidate_cols=candidate_cols,
                n_bootstraps=n_bootstraps,
                session_id=session_id,
            )

    if active_guard.allow_reset:
        @mcp_app.tool()
        def reset_session_budget(session_id: Optional[str] = None) -> Dict[str, Any]:
            """Resets the search budget and test counter for a session."""
            return active_guard.reset_session_budget(session_id=session_id)

    return mcp_app


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for running the SignalGuard MCP server or checking status."""
    parser = argparse.ArgumentParser(
        description="SignalGuard: Stateful Model Context Protocol (MCP) statistical guardrail server."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print JSON status diagnostic and exit 0 without running the MCP stdio loop.",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default="default",
        help="Session the agent is bound to. Other IDs are refused.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA_MAX,
        help="Family-wise alpha for this server, fixed for all agent calls (0 < alpha <= 0.05; default 0.05).",
    )
    parser.add_argument(
        "--allow-reset",
        action="store_true",
        help="Expose reset_session_budget to agents. Off by default.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Directory agents may audit files from. Without it audit_dataframe_candidates is not offered; URLs are refused.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        _check_alpha(args.alpha)
    except ValueError as exc:
        parser.error(str(exc))

    # 1. Handle --check diagnostic
    if args.check:
        payload = {
            "status": "ok",
            "package": "signalguard",
            "version": "2.0.0",
            "has_mcp_sdk": bool(HAS_MCP),
            "alpha": float(args.alpha),
            "session_id": args.session_id,
            "allow_reset": bool(args.allow_reset),
            "data_root": os.path.realpath(args.data_root) if args.data_root else None,
        }
        print(json.dumps(payload, indent=2))
        return 0

    # 2. Run stdio FastMCP server
    if not HAS_MCP:
        sys.stderr.write(
            "Error: The 'mcp' package is required to run the MCP server.\n"
            "Install it via: pip install \"signalguard[mcp]\" or pip install mcp\n"
        )
        return 1

    guard = GuardedSessionLedger(
        GLOBAL_LEDGER,
        alpha=args.alpha,
        session_id=args.session_id,
        allow_reset=args.allow_reset,
        data_root=args.data_root,
    )
    server = create_mcp_server(ledger=GLOBAL_LEDGER, guard=guard)
    server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Aliases for brand consistency
SignalGuardSessionLedger = NoiseGateSessionLedger
SignalGateSessionLedger = NoiseGateSessionLedger
