"""Driver-level execution interception and statistical governance.

Closes the single-turn Python / DuckDB / SQLite code-interpreter loop blindspot
where an autonomous data science agent loops over candidate slices or features
inside a single Python cell and only promotes the empirical winner.

Provides:
- GovernedSQLConnection: Thread-safe interception for SQLite and DuckDB connections.
- GovernedDataFrameSandbox: Thread-safe interception for Pandas DataFrame slice exploration.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .mcp_server import NoiseGateSessionLedger
from .metrics import anova_rig_from_group_stats
from .threshold import (
    FeatureNoiseThreshold,
    compute_schema_correlation_matrix,
)

# Regex detecting mutating DDL / DML keywords to enforce read-only execution
MUTATING_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|ATTACH|DETACH|PRAGMA|TRUNCATE|REPLACE)\b",
    re.IGNORECASE,
)
WHERE_PATTERN = re.compile(
    r"WHERE\s+(.*?)(?:\s+GROUP\s+BY|\s+ORDER\s+BY|\s+LIMIT|\s*$)",
    re.IGNORECASE | re.DOTALL,
)
GROUP_BY_PATTERN = re.compile(r"GROUP\s+BY\s+([^\s,;]+)", re.IGNORECASE)


class GovernedSQLConnection:
    """Thread-safe SQL driver interception for SQLite and DuckDB.

    Intercepts every query executed inside code-interpreter loops, enforces
    read-only safety, parses group contrast statistics, dynamically tracks
    hypothesis testing budget (M_raw) and Frobenius eigenvalue collinearity (M_eff),
    and validates discoveries against multi-testing noise gates.
    """

    def __init__(
        self,
        conn: Any = None,
        target_col: str = "target",
        target_type: str = "binary",
        alpha: float = 0.05,
        min_cell_count: int = 40,
        session_id: str = "governed_sql",
        ledger: Optional[NoiseGateSessionLedger] = None,
        schema_df: Optional[pd.DataFrame] = None,
        dimensions: Optional[List[str]] = None,
        block_writes: bool = True,
        tables: Optional[Dict[str, pd.DataFrame]] = None,
    ):
        self.target_col = target_col
        self.target_type = target_type.lower()
        if self.target_type not in ("binary", "continuous"):
            raise ValueError(f"target_type must be 'binary' or 'continuous', got {target_type}")

        self.alpha = float(alpha)
        self.min_cell_count = int(min_cell_count)
        self.session_id = session_id
        self.block_writes = bool(block_writes)
        self.dimensions = list(dimensions) if dimensions is not None else None
        self.lock = threading.RLock()
        self.audit_log: List[Dict[str, Any]] = []

        # Handle tables dictionary passed as conn or tables argument
        if isinstance(conn, dict) and tables is None:
            tables = conn
            conn = None

        if tables is not None:
            # Build thread-safe in-memory SQLite connection from table dict
            self.conn = sqlite3.connect(":memory:", check_same_thread=False)
            for tbl_name, tbl_df in tables.items():
                tbl_df.to_sql(tbl_name, self.conn, index=False, if_exists="replace")
            if schema_df is None:
                # Prefer table containing target_col, or first table
                schema_df = next(
                    (tbl for tbl in tables.values() if target_col in tbl.columns),
                    next(iter(tables.values())),
                )
        elif conn is not None:
            self.conn = conn
        else:
            raise ValueError("Either a database connection or a dictionary of tables must be provided.")

        self.ledger = ledger if ledger is not None else NoiseGateSessionLedger()

        # Compute target distribution baseline for analytical thresholds
        self.target_dist: float = 0.5
        if schema_df is not None and self.target_col in schema_df.columns:
            s_target = schema_df[self.target_col].dropna()
            if self.target_type == "binary":
                p1 = float(s_target.mean())
                self.target_dist = min(p1, 1.0 - p1) if (0.0 < p1 < 1.0) else 0.5
            else:
                self.target_dist = 0.5
        else:
            self.target_dist = 0.5 if self.target_type == "continuous" else 0.20

        # Pre-register schema association matrix R_schema for zero-row-scan M_eff
        if schema_df is not None:
            cols_to_use = self.dimensions
            if cols_to_use is None:
                cols_to_use = [c for c in schema_df.columns if c != self.target_col]
            else:
                cols_to_use = [c for c in cols_to_use if c in schema_df.columns]

            if cols_to_use:
                r_schema = compute_schema_correlation_matrix(schema_df, columns=cols_to_use)
                self.ledger.register_schema_correlation(
                    r_schema, session_id=self.session_id, target_name=self.target_col
                )
                if self.dimensions is None:
                    self.dimensions = cols_to_use

    def _execute_raw_sql(self, sql: str) -> pd.DataFrame:
        """Executes SQL against duckdb or sqlite3 connection, returning pd.DataFrame."""
        # SQLite connection fast-path
        if isinstance(self.conn, sqlite3.Connection):
            if not hasattr(self, "_cursor") or self._cursor is None:
                self._cursor = self.conn.cursor()
            cursor = self._cursor
            cursor.execute(sql)
            if cursor.description is None:
                return pd.DataFrame()
            cols = [d[0] for d in cursor.description]
            return pd.DataFrame(cursor.fetchall(), columns=cols)
        # DuckDB connection duck-typing
        if hasattr(self.conn, "execute"):
            try:
                res = self.conn.execute(sql)
                if hasattr(res, "df"):
                    return res.df()
                if hasattr(res, "fetchdf"):
                    return res.fetchdf()
            except Exception:
                # Fall back to pd.read_sql_query
                pass
        return pd.read_sql_query(sql, self.conn)

    def query_df(self, sql: str) -> pd.DataFrame:
        """Executes SQL query, intercepts group contrast statistics, and evaluates noise gates."""
        if self.block_writes and MUTATING_SQL_PATTERN.search(sql):
            raise PermissionError(
                f"Mutating SQL statement blocked by GovernedSQLConnection: {sql.strip()}"
            )

        with self.lock:
            df = self._execute_raw_sql(sql)
            audit_entry = self._audit_query_df(sql, df)
            df.attrs["signalguard_audit"] = audit_entry
            return df

    def execute_df(self, sql: str) -> pd.DataFrame:
        """Alias for query_df."""
        return self.query_df(sql)

    def sql_df(self, sql: str) -> pd.DataFrame:
        """Alias for query_df."""
        return self.query_df(sql)

    def query(self, sql: str) -> pd.DataFrame:
        """Alias for query_df."""
        return self.query_df(sql)

    def execute_audited(self, sql: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Executes SQL query and returns both DataFrame and the SignalGuard audit record."""
        df = self.query_df(sql)
        audit_entry = df.attrs.get("signalguard_audit", {})
        return df, audit_entry

    def audit_last_query(self) -> Optional[Dict[str, Any]]:
        """Returns the audit entry for the most recent executed query."""
        with self.lock:
            return self.audit_log[-1] if self.audit_log else None

    def _audit_query_df(self, sql: str, df: pd.DataFrame) -> Dict[str, Any]:
        """Evaluates DataFrame against session ledger if group statistics are present."""
        m_step = len(self.audit_log) + 1

        # Check row count
        if len(df) < 2:
            entry = {
                "turn": m_step,
                "query": sql,
                "n_groups": len(df),
                "sample_size": len(df),
                "verdict": "NOT_EVALUATED",
                "reason": "Insufficient groups (< 2 rows) for contrast evaluation.",
                "online_verdict": "NOT_EVALUATED",
                "session_final_verdict": "NOT_EVALUATED",
                "observed_rig": 0.0,
                "degrees_of_freedom": 0,
                "df": 0,
            }
            self.audit_log.append(entry)
            return entry

        # Identify group summary columns
        col_map = {c.lower(): c for c in df.columns}
        nk_col = next((col_map[k] for k in ("n_k", "n", "count", "cnt", "group_count", "sample_size") if k in col_map), None)
        sumy_col = next((col_map[k] for k in ("sum_y", "positives", "target_sum", "successes") if k in col_map), None)
        meany_col = next((col_map[k] for k in ("mean_y", "mean", "avg", "target_mean", "avg_y") if k in col_map), None)
        meany2_col = next((col_map[k] for k in ("mean_y2", "avg_y2") if k in col_map), None)
        stdy_col = next((col_map[k] for k in ("std_y", "std", "stddev", "stdev") if k in col_map), None)

        missing_summary = None
        if nk_col is None or (sumy_col is None and meany_col is None):
            missing_summary = "Query result does not contain group summary statistics (n_k, sum_y / mean_y)."
        elif self.target_type == "continuous" and (meany_col is None or (stdy_col is None and meany2_col is None)):
            missing_summary = "Continuous groups require a mean and either a sample standard deviation (std_y) or mean square (mean_y2)."

        if missing_summary is not None:
            entry = {
                "turn": m_step,
                "query": sql,
                "n_groups": len(df),
                "sample_size": len(df),
                "verdict": "NOT_EVALUATED",
                "reason": missing_summary,
                "online_verdict": "NOT_EVALUATED",
                "session_final_verdict": "NOT_EVALUATED",
                "observed_rig": 0.0,
                "degrees_of_freedom": 0,
                "df": 0,
            }
            self.audit_log.append(entry)
            return entry

        # Extract counts and metrics
        n_k = df[nk_col].values.astype(float)
        n_total = int(np.sum(n_k))
        min_nk = float(np.min(n_k)) if len(n_k) > 0 else 0.0
        small_cell = bool((min_nk < self.min_cell_count) or (n_total < self.min_cell_count))

        # Parse WHERE stratum and query dimensions
        where_match = WHERE_PATTERN.search(sql)
        where_stratum = where_match.group(1).strip() if where_match else "ALL"

        query_dims: List[str] = []
        session = self.ledger.get_or_create_session(session_id=self.session_id)
        avail_dims = self.dimensions
        if avail_dims is None and session.schema_corr_matrix is not None:
            avail_dims = list(session.schema_corr_matrix.columns)
        if avail_dims:
            query_dims = [d for d in avail_dims if d in sql]

        if not query_dims:
            grp_match = GROUP_BY_PATTERN.search(sql)
            grp_col = grp_match.group(1).strip("`\"'") if grp_match else None
            if grp_col and grp_col.lower() not in ("contrast_group", "grp", "target_slice", "slice", "1"):
                query_dims = [grp_col]

        # Smooth effective M tracking (recomputing Gram matrix periodically like ledger vectors)
        should_recompute = (m_step <= 5) or (m_step % 10 == 0) or (session.redundancy_ratio == 1.0)
        eff_m_param = None if should_recompute else float(np.clip(session.redundancy_ratio * m_step, 1.0, float(m_step)))

        # Evaluate against ledger
        if self.target_type == "continuous":
            mean_y = df[meany_col].values.astype(float)
            if stdy_col is not None:
                std_y = df[stdy_col].values.astype(float)
            else:
                mean_y2 = df[meany2_col].values.astype(float)
                pop_var = np.maximum(0.0, mean_y2 - mean_y ** 2)
                samp_var = np.where(n_k > 1.0, pop_var * (n_k / np.maximum(1.0, n_k - 1.0)), 0.0)
                std_y = np.sqrt(samp_var)

            gate_res = self.ledger.evaluate_continuous_group_aggregation(
                group_counts=n_k,
                group_means=mean_y,
                group_stds=std_y,
                alpha=self.alpha,
                session_id=self.session_id,
                feature_name=f"turn_{m_step}",
                query_dimensions=query_dims if query_dims else None,
                stratum_key=where_stratum,
                effective_M=eff_m_param,
            )
        elif sumy_col is not None:
            sum_y = df[sumy_col].values.astype(float)
            sum_no_y = np.maximum(0.0, n_k - sum_y)
            table_counts = np.vstack([sum_no_y, sum_y])  # 2 x K
            gate_res = self.ledger.evaluate_feature_or_slice(
                contingency_counts=table_counts.T,  # K x 2
                alpha=self.alpha,
                session_id=self.session_id,
                feature_name=f"turn_{m_step}",
                query_dimensions=query_dims if query_dims else None,
                stratum_key=where_stratum,
                effective_M=eff_m_param,
            )
        else:
            # Binary target with mean rate
            mean_rate = df[meany_col].values.astype(float)
            sum_y = np.round(n_k * mean_rate)
            sum_no_y = np.maximum(0.0, n_k - sum_y)
            table_counts = np.vstack([sum_no_y, sum_y])
            gate_res = self.ledger.evaluate_feature_or_slice(
                contingency_counts=table_counts.T,
                alpha=self.alpha,
                session_id=self.session_id,
                feature_name=f"turn_{m_step}",
                query_dimensions=query_dims if query_dims else None,
                stratum_key=where_stratum,
                effective_M=eff_m_param,
            )

        online_verdict = gate_res["verdict"]
        if small_cell:
            online_verdict = "REJECT_SMALL_SAMPLE"

        entry = {
            "turn": m_step,
            "query": sql,
            "n_groups": len(df),
            "sample_size": n_total,
            "nrows": n_total,
            "min_cell_count": min_nk,
            "small_cell": small_cell,
            "degrees_of_freedom": int(gate_res.get("degrees_of_freedom_k", len(df) - 1)),
            "df": int(gate_res.get("degrees_of_freedom_k", len(df) - 1)),
            "observed_rig": float(gate_res.get("observed_rig", 0.0)),
            "online_verdict": online_verdict,
            "verdict": online_verdict,
            "session_final_verdict": online_verdict,  # Updated retrospectively
            "bonferroni_significance_gate": float(gate_res.get("bonferroni_significance_gate", 0.0)),
            "evt_expected_noise_max": float(gate_res.get("evt_expected_noise_max", 0.0)),
            "M_raw": int(gate_res.get("cumulative_session_tests_M", m_step)),
            "M_eff": float(gate_res.get("cumulative_effective_tests_M_eff", float(m_step))),
            "redundancy_ratio": float(gate_res.get("redundancy_ratio", 1.0)),
            "query_dimensions": query_dims,
            "where_stratum": where_stratum,
            "target_distribution": float(gate_res.get("minority_class_fraction_p", self.target_dist)) if self.target_type == "binary" else 0.5,
            "agent_directive": gate_res.get("agent_directive", ""),
        }
        self.audit_log.append(entry)
        return entry

    def get_verified_discoveries(
        self, retrospective_session_consistent: bool = True
    ) -> List[Dict[str, Any]]:
        """Returns all audit log entries qualifying as VERIFIED_SIGNAL.

        When retrospective_session_consistent=True (default), each query is re-verified
        against the final accumulated session effective tests M_eff (tau_sig_final)
        preventing early-turn winners from sneaking through when subsequent queries run.
        """
        with self.lock:
            session = self.ledger.get_or_create_session(session_id=self.session_id)
            self.ledger._update_session_effective_m(session)
            m_final = max(1, session.cumulative_hypotheses_M)
            m_eff_final = session.cumulative_effective_M if session.cumulative_effective_M >= 1.0 else float(m_final)

            verified: List[Dict[str, Any]] = []
            for entry in self.audit_log:
                if entry.get("verdict") == "NOT_EVALUATED":
                    continue

                nrows = int(entry.get("nrows", entry.get("sample_size", 1000)))
                k_df = int(entry.get("degrees_of_freedom", entry.get("df", 1)))
                obs_rig = float(entry.get("observed_rig", 0.0))
                small_cell = bool(entry.get("small_cell", False))
                dist = entry.get("target_distribution", self.target_dist)

                estimator = FeatureNoiseThreshold(
                    nrows=nrows,
                    target_distribution=dist,
                    df=k_df,
                )
                tau_sig_final = float(estimator.analytical_threshold(
                    effective_features_evaluated=m_eff_final, alpha=self.alpha
                ))
                tau_evt_final = float(estimator.evt_expected_max(
                    effective_features_evaluated=m_eff_final
                ))

                if small_cell:
                    final_verdict = "REJECT_SMALL_SAMPLE"
                elif obs_rig >= tau_sig_final:
                    final_verdict = "VERIFIED_SIGNAL"
                elif obs_rig >= tau_evt_final:
                    final_verdict = "BORDERLINE_WARNING"
                else:
                    final_verdict = "REJECT_SPURIOUS_NOISE"

                entry["session_final_verdict"] = final_verdict
                entry["tau_sig_final"] = tau_sig_final
                entry["tau_evt_final"] = tau_evt_final
                entry["final_M_raw"] = m_final
                entry["final_M_eff"] = m_eff_final

                qualified = (final_verdict == "VERIFIED_SIGNAL") if retrospective_session_consistent else (entry.get("online_verdict") == "VERIFIED_SIGNAL")
                if qualified:
                    verified.append(entry)

            return verified

    def get_budget_status(self) -> Dict[str, Any]:
        """Returns the current hypothesis testing budget status and discovery counts."""
        with self.lock:
            session = self.ledger.get_or_create_session(session_id=self.session_id)
            m_raw = session.cumulative_hypotheses_M
            m_eff = session.cumulative_effective_M if session.cumulative_effective_M >= 1.0 else float(max(1, m_raw))
            n_online = sum(1 for e in self.audit_log if e.get("online_verdict") == "VERIFIED_SIGNAL")
            n_session = len(self.get_verified_discoveries(retrospective_session_consistent=True))

            return {
                "M_raw": int(m_raw),
                "M_eff": float(m_eff),
                "n_online_verified": int(n_online),
                "n_session_verified": int(n_session),
                "redundancy_ratio": float(session.redundancy_ratio),
                "mean_abs_correlation": float(session.mean_abs_correlation),
            }


class GovernedDataFrameSandbox:
    """Thread-safe slice and feature exploration sandbox for Pandas DataFrames.

    Wraps a DataFrame, pre-registers its schema correlation structure, intercepts
    slice evaluations, enforces Cochran small-cell guards, and tracks M_eff across
    autonomous exploratory loops.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str,
        target_type: str = "binary",
        dimensions: Optional[List[str]] = None,
        alpha: float = 0.05,
        min_cell_count: int = 40,
        session_id: str = "governed_df",
        ledger: Optional[NoiseGateSessionLedger] = None,
    ):
        if target_col not in df.columns:
            raise ValueError(f"target_col '{target_col}' not found in DataFrame columns.")

        self.df = df
        self.target_col = target_col
        self.target_type = target_type.lower()
        if self.target_type not in ("binary", "continuous"):
            raise ValueError(f"target_type must be 'binary' or 'continuous', got {target_type}")

        self.alpha = float(alpha)
        self.min_cell_count = int(min_cell_count)
        self.session_id = session_id
        self.lock = threading.RLock()
        self.audit_log: List[Dict[str, Any]] = []

        self.ledger = ledger if ledger is not None else NoiseGateSessionLedger()

        # Compute target distribution baseline
        s_target = self.df[self.target_col].dropna()
        if self.target_type == "binary":
            p1 = float(s_target.mean())
            self.target_dist = min(p1, 1.0 - p1) if (0.0 < p1 < 1.0) else 0.5
        else:
            self.target_dist = 0.5

        # Register schema correlation matrix
        cols_to_use = dimensions
        if cols_to_use is None:
            cols_to_use = [c for c in df.columns if c != self.target_col]
        else:
            cols_to_use = [c for c in cols_to_use if c in df.columns]

        self.dimensions = cols_to_use
        if cols_to_use:
            r_schema = compute_schema_correlation_matrix(self.df, columns=cols_to_use)
            self.ledger.register_schema_correlation(
                r_schema, session_id=self.session_id, target_name=self.target_col
            )

    def test_slice(
        self,
        mask: Union[pd.Series, np.ndarray],
        slice_name: str,
        dimensions_used: Optional[List[str]] = None,
        stratum_mask: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Evaluates a 2-group contrast (mask vs ~mask) against multi-testing noise gates.

        Parameters
        ----------
        mask : pd.Series or np.ndarray
            Boolean mask where True denotes membership in the candidate slice.
        slice_name : str
            Descriptive label or predicate for the candidate slice.
        dimensions_used : Optional[List[str]]
            Schema dimensions referenced by this slice for M_eff schema association.
        stratum_mask : Optional[pd.Series or np.ndarray]
            Optional outer baseline stratum mask (e.g. A/B experiment variant).
        """
        with self.lock:
            mask_arr = np.asarray(mask, dtype=bool)
            if stratum_mask is not None:
                strat_arr = np.asarray(stratum_mask, dtype=bool)
                active_mask = strat_arr
                mask_sub = mask_arr[active_mask]
                y_sub = self.df[self.target_col].values[active_mask]
                stratum_key = "STRATUM"
            else:
                mask_sub = mask_arr
                y_sub = self.df[self.target_col].values
                stratum_key = "ALL"

            n_slice = int(np.sum(mask_sub))
            n_rest = int(len(mask_sub) - n_slice)
            n_total = int(len(mask_sub))
            min_cell = min(n_slice, n_rest)
            small_cell = bool(min_cell < self.min_cell_count)

            # Determine dimensions used
            dims_used = dimensions_used
            if dims_used is None and self.dimensions:
                dims_used = [d for d in self.dimensions if re.search(rf"\b{re.escape(d)}\b", slice_name, re.IGNORECASE)]
                if not dims_used:
                    dims_used = None

            m_step = len(self.audit_log) + 1

            if self.target_type == "binary":
                sum_slice = float(np.sum(y_sub[mask_sub])) if n_slice > 0 else 0.0
                sum_rest = float(np.sum(y_sub[~mask_sub])) if n_rest > 0 else 0.0
                cont_table = np.array([
                    [max(0.0, n_rest - sum_rest), sum_rest],
                    [max(0.0, n_slice - sum_slice), sum_slice],
                ], dtype=np.int64)

                gate_res = self.ledger.evaluate_feature_or_slice(
                    contingency_counts=cont_table,
                    alpha=self.alpha,
                    session_id=self.session_id,
                    feature_name=slice_name,
                    slice_description=slice_name,
                    query_dimensions=dims_used,
                    stratum_key=stratum_key,
                )
            else:
                # Continuous target
                y_slice = y_sub[mask_sub]
                y_rest = y_sub[~mask_sub]
                mean_slice = float(np.mean(y_slice)) if n_slice > 0 else 0.0
                mean_rest = float(np.mean(y_rest)) if n_rest > 0 else 0.0
                std_slice = float(np.std(y_slice, ddof=1)) if n_slice > 1 else 0.0
                std_rest = float(np.std(y_rest, ddof=1)) if n_rest > 1 else 0.0

                gate_res = self.ledger.evaluate_continuous_group_aggregation(
                    group_counts=[n_rest, n_slice],
                    group_means=[mean_rest, mean_slice],
                    group_stds=[std_rest, std_slice],
                    alpha=self.alpha,
                    session_id=self.session_id,
                    feature_name=slice_name,
                    slice_description=slice_name,
                    query_dimensions=dims_used,
                    stratum_key=stratum_key,
                )

            online_verdict = gate_res["verdict"]
            if small_cell:
                online_verdict = "REJECT_SMALL_SAMPLE"

            telemetry = {
                "turn": m_step,
                "slice_name": slice_name,
                "n_slice": n_slice,
                "n_rest": n_rest,
                "n_total": n_total,
                "sample_size": n_total,
                "nrows": n_total,
                "min_cell": min_cell,
                "min_cell_count": min_cell,
                "small_cell": small_cell,
                "observed_rig": float(gate_res.get("observed_rig", 0.0)),
                "online_verdict": online_verdict,
                "verdict": online_verdict,
                "session_final_verdict": online_verdict,
                "bonferroni_significance_gate": float(gate_res.get("bonferroni_significance_gate", 0.0)),
                "evt_expected_noise_max": float(gate_res.get("evt_expected_noise_max", 0.0)),
                "M_raw": int(gate_res.get("cumulative_session_tests_M", m_step)),
                "M_eff": float(gate_res.get("cumulative_effective_tests_M_eff", float(m_step))),
                "redundancy_ratio": float(gate_res.get("redundancy_ratio", 1.0)),
                "degrees_of_freedom": int(gate_res.get("degrees_of_freedom_k", 1)),
                "df": int(gate_res.get("degrees_of_freedom_k", 1)),
                "target_distribution": float(gate_res.get("minority_class_fraction_p", self.target_dist)) if self.target_type == "binary" else 0.5,
                "dimensions_used": dims_used,
                "agent_directive": gate_res.get("agent_directive", ""),
            }
            self.audit_log.append(telemetry)
            return telemetry

    def audit_last_query(self) -> Optional[Dict[str, Any]]:
        """Returns the audit entry for the most recent evaluated slice."""
        with self.lock:
            return self.audit_log[-1] if self.audit_log else None

    def evaluate_slice(
        self,
        mask: Union[pd.Series, np.ndarray],
        slice_name: str,
        dimensions_used: Optional[List[str]] = None,
        stratum_mask: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Alias for test_slice."""
        return self.test_slice(
            mask=mask,
            slice_name=slice_name,
            dimensions_used=dimensions_used,
            stratum_mask=stratum_mask,
        )

    def get_verified_discoveries(
        self, require_final_gate: bool = True
    ) -> List[Dict[str, Any]]:
        """Returns all slice discoveries passing verification.

        Parameters
        ----------
        require_final_gate : bool, default True
            If True, re-verifies all candidate slices against the final session M_eff.
        """
        with self.lock:
            session = self.ledger.get_or_create_session(session_id=self.session_id)
            self.ledger._update_session_effective_m(session)
            m_final = max(1, session.cumulative_hypotheses_M)
            m_eff_final = session.cumulative_effective_M if session.cumulative_effective_M >= 1.0 else float(m_final)

            verified: List[Dict[str, Any]] = []
            for entry in self.audit_log:
                nrows = int(entry.get("nrows", entry.get("n_total", 1000)))
                k_df = int(entry.get("degrees_of_freedom", entry.get("df", 1)))
                obs_rig = float(entry.get("observed_rig", 0.0))
                small_cell = bool(entry.get("small_cell", False))
                dist = entry.get("target_distribution", self.target_dist)

                estimator = FeatureNoiseThreshold(
                    nrows=nrows,
                    target_distribution=dist,
                    df=k_df,
                )
                tau_sig_final = float(estimator.analytical_threshold(
                    effective_features_evaluated=m_eff_final, alpha=self.alpha
                ))
                tau_evt_final = float(estimator.evt_expected_max(
                    effective_features_evaluated=m_eff_final
                ))

                if small_cell:
                    final_verdict = "REJECT_SMALL_SAMPLE"
                elif obs_rig >= tau_sig_final:
                    final_verdict = "VERIFIED_SIGNAL"
                elif obs_rig >= tau_evt_final:
                    final_verdict = "BORDERLINE_WARNING"
                else:
                    final_verdict = "REJECT_SPURIOUS_NOISE"

                entry["session_final_verdict"] = final_verdict
                entry["tau_sig_final"] = tau_sig_final
                entry["tau_evt_final"] = tau_evt_final
                entry["final_M_raw"] = m_final
                entry["final_M_eff"] = m_eff_final

                qualified = (final_verdict == "VERIFIED_SIGNAL") if require_final_gate else (entry.get("online_verdict") == "VERIFIED_SIGNAL")
                if qualified:
                    verified.append(entry)

            return verified

    def get_budget_status(self) -> Dict[str, Any]:
        """Returns the current hypothesis testing budget status and discovery counts."""
        with self.lock:
            session = self.ledger.get_or_create_session(session_id=self.session_id)
            m_raw = session.cumulative_hypotheses_M
            m_eff = session.cumulative_effective_M if session.cumulative_effective_M >= 1.0 else float(max(1, m_raw))
            n_online = sum(1 for e in self.audit_log if e.get("online_verdict") == "VERIFIED_SIGNAL")
            n_session = len(self.get_verified_discoveries(require_final_gate=True))

            return {
                "M_raw": int(m_raw),
                "M_eff": float(m_eff),
                "n_online_verified": int(n_online),
                "n_session_verified": int(n_session),
                "redundancy_ratio": float(session.redundancy_ratio),
                "mean_abs_correlation": float(session.mean_abs_correlation),
            }
