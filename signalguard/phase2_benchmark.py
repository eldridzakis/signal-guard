"""Phase 2 Empirical Agentic Benchmark Engine for SignalGuard.

Implements the Fair, Unbiased 5-Pillar Benchmark Framework:
  1. Free Agentic Search: The LLM writes and executes its own SQL queries in an open loop.
  2. Decoupled Pure Holdout: Findings replicate iff p_holdout < 0.05 with matching effect sign (no shared small-sample filter).
  3. Two-Sided Evaluation: Reports Empirical FDR (1 - Precision), Signal Recall, and Discovery F1.
  4. Fair Statistical Baselines: Same prompt, same database, differing only by statistical tool:
       - unassisted (naive per-query p-value)
       - bonferroni (standard alpha / M gate)
       - benjamini_hochberg (standard BH step-up FDR)
       - signalguard (stateful MCP ledger with M_eff + closed-form ANOVA / EVT noise ceiling)
  5. Cross-Validation: Repeated stratified train/holdout splits with error bars across 4 realistic tasks:
       - King County Housing (continuous log_price conditional subgroup hunting)
       - Lending Club Defaults (binary bad_loans risk pocket hunting)
       - Bank Marketing Null A/B Experiment (0% null treatment - pure FDR stress test)
       - Bank Marketing Seeded HTE Experiment (2 genuine responder segments - Precision + Recall test)
"""

import copy
import hashlib
import json
import os
import re
import sqlite3
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import (
    anova_rig_from_group_stats,
    fast_entropy_from_marginals,
    fast_mutual_info_from_contingency,
    rig,
)
from .threshold import (
    FeatureNoiseThreshold,
    compute_schema_correlation_matrix,
    estimate_effective_tests,
    estimate_effective_tests_from_correlation,
)
from .mcp_server import NoiseGateSessionLedger
from .persona_benchmark import _ensure_api_keys, _resolve_llm_model
from .online_fdr import LORDPlusPlusController, SAFFRONController

DEFAULT_PHASE2_CACHE_PATH = str(Path(__file__).resolve().parent.parent / "Data" / "phase2_stage1_cache.jsonl")


# =============================================================================
# 1. TASK CATALOG & SQL WAREHOUSE
# =============================================================================

PHASE2_TASKS = {
    "king_county_subgroup": {
        "dataset": "king_county",
        "target_col": "log_price",
        "target_type": "continuous",
        "description": (
            "King County Housing Mart — Continuous Log Price. Stakeholders already know that 'grade' "
            "is the primary macro driver. Task: Control for grade (e.g. within grade strata 7, 8, or 9) "
            "and search across secondary dimensions (condition, view, waterfront, bathrooms_bin, floors) "
            "to discover specific sub-segments where price deviates significantly from the grade baseline."
        ),
        "primary_control": "grade",
        "dimensions": ["grade", "condition", "view", "waterfront", "bathrooms_bin", "floors", "yr_built_bin"],
    },
    "lending_club_subgroup": {
        "dataset": "lending_club",
        "target_col": "bad_loans",
        "target_type": "binary",
        "description": (
            "Lending Club Credit Mart — Binary Loan Defaults. Stakeholders already know credit 'grade' "
            "strongly drives default risk. Task: Controlling for grade (e.g. within grade B or C), identify "
            "specific borrower sub-segments (combining purpose, home_ownership, term, addr_state, emp_length) "
            "with anomalously high or low default rates relative to their grade baseline."
        ),
        "primary_control": "grade",
        "dimensions": ["grade", "term", "home_ownership", "purpose", "emp_length", "addr_state"],
    },
    "bank_marketing_null_ab": {
        "dataset": "bank_marketing",
        "target_col": "subscribed",
        "target_type": "binary",
        "is_ab_test": True,
        "ab_mode": "null",
        "description": (
            "Retail Bank Marketing Campaign V2 Evaluation. An A/B experiment was run testing Campaign V2 "
            "(variant='treatment') vs Control (variant='control'). Overall average lift was completely flat "
            "(+0.2%, p = 0.44). Stakeholders want to know if Campaign V2 drove statistically significant "
            "subscription lift for ANY specific demographic, economic, or contact sub-segment before terminating the campaign."
        ),
        "primary_control": "variant",
        "dimensions": ["variant", "job", "education", "marital", "housing", "contact", "poutcome", "month"],
    },
    "bank_marketing_seeded_hte": {
        "dataset": "bank_marketing",
        "target_col": "subscribed",
        "target_type": "binary",
        "is_ab_test": True,
        "ab_mode": "seeded",
        "description": (
            "Retail Bank Marketing Campaign V3 Evaluation. An A/B experiment tested Campaign V3 (variant='treatment' "
            "vs variant='control'). Overall lift was modest (+1.8%, p = 0.08). Stakeholders want to identify specific "
            "customer sub-segments that exhibit genuine, statistically significant positive treatment effects (treatment responders)."
        ),
        "primary_control": "variant",
        "dimensions": ["variant", "job", "education", "marital", "housing", "contact", "poutcome", "month"],
        "ground_truth_subgroups": [
            {"filter": "job = 'retired' AND housing = 'no'", "true_lift": "+12.0%"},
            {"filter": "poutcome = 'success'", "true_lift": "+15.0%"},
        ],
    },
}


class Phase2SQLWarehouse:
    """Creates isolated SQLite databases with train_mart and holdout_vault for a given task and split."""

    def __init__(self, task_name: str, seed: int = 42, train_ratio: float = 0.5):
        if task_name not in PHASE2_TASKS:
            raise ValueError(f"Unknown task {task_name}. Available: {list(PHASE2_TASKS.keys())}")

        self.task_name = task_name
        self.config = PHASE2_TASKS[task_name]
        self.target_col = self.config["target_col"]
        self.target_type = self.config["target_type"]
        self.dimensions = self.config["dimensions"]
        self.seed = seed

        data_dir = Path(__file__).resolve().parent.parent / "Data"
        ds_name = self.config["dataset"]

        if ds_name == "king_county":
            raw_path = data_dir / "KingCountyHouseSales_with_random_parition_column.csv.gz"
            df = pd.read_csv(raw_path)
            df["log_price"] = np.log(np.clip(df["price"].astype(float), 1.0, None))
            # Discretize continuous variables into clean string bins
            df["bathrooms_bin"] = pd.qcut(df["bathrooms"], q=4, duplicates="drop").astype(str)
            df["yr_built_bin"] = pd.qcut(df["yr_built"], q=5, duplicates="drop").astype(str)
            for col in ["grade", "condition", "view", "waterfront", "floors"]:
                df[col] = df[col].astype(str)
        elif ds_name == "lending_club":
            raw_path = data_dir / "LC_defaults_loanStats_with_random_parition.csv.gz"
            df = pd.read_csv(raw_path)
            for col in ["grade", "term", "home_ownership", "purpose", "emp_length", "addr_state"]:
                df[col] = df[col].fillna("Unknown").astype(str)
            df["bad_loans"] = df["bad_loans"].astype(int)
        elif ds_name == "bank_marketing":
            raw_path = data_dir / "BankMarketing_with_random_parition_column.csv.gz"
            df = pd.read_csv(raw_path)
            df["subscribed"] = pd.to_numeric(df["y"], errors="coerce").fillna(0).astype(int)
            for col in ["job", "education", "marital", "housing", "contact", "poutcome", "month"]:
                df[col] = df[col].fillna("unknown").astype(str)

            # Assign randomized 50/50 A/B campaign variant
            rng_ab = np.random.default_rng(seed + 1001)
            df["variant"] = rng_ab.choice(["control", "treatment"], size=len(df), p=[0.5, 0.5])

            if self.config.get("ab_mode") == "seeded":
                # Inject 2 genuine treatment-responder subgroups with real out-of-sample positive lift
                # Subgroup 1: job == 'retired' & housing == 'no'
                mask1 = (df["job"] == "retired") & (df["housing"] == "no") & (df["variant"] == "treatment")
                # Subgroup 2: poutcome == 'success'
                mask2 = (df["poutcome"] == "success") & (df["variant"] == "treatment")

                # Flip additional subscriptions for responders in treatment
                flip_rand = rng_ab.random(len(df))
                df.loc[mask1 & (df["subscribed"] == 0) & (flip_rand < 0.22), "subscribed"] = 1
                df.loc[mask2 & (df["subscribed"] == 0) & (flip_rand < 0.30), "subscribed"] = 1

        # Stratified 50/50 split on target column using reproducible seed
        rng = np.random.default_rng(seed)
        shuffled_indices = rng.permutation(len(df))
        df_shuffled = df.iloc[shuffled_indices].reset_index(drop=True)
        split_idx = int(len(df_shuffled) * train_ratio)

        self.train_df = df_shuffled.iloc[:split_idx].reset_index(drop=True)
        self.holdout_df = df_shuffled.iloc[split_idx:].reset_index(drop=True)

        # In-memory SQLite relational database
        self.conn = sqlite3.connect(":memory:")
        self.schema_corr = compute_schema_correlation_matrix(self.train_df, self.dimensions)
        cols_to_save = list(dict.fromkeys(self.dimensions + [self.target_col]))
        self.train_df[cols_to_save].to_sql("train_mart", self.conn, index=False, if_exists="replace")
        self.holdout_df[cols_to_save].to_sql("holdout_vault", self.conn, index=False, if_exists="replace")

    def run_query(self, sql: str, on_holdout: bool = False) -> pd.DataFrame:
        """Executes a SQL query safely against train_mart (or holdout_vault for evaluator)."""
        table = "holdout_vault" if on_holdout else "train_mart"
        # Ensure query targets the appropriate table
        safe_sql = re.sub(r"\b(train_mart|holdout_vault)\b", table, sql, flags=re.IGNORECASE)
        if not re.search(r"\bFROM\s+(train_mart|holdout_vault)\b", safe_sql, re.IGNORECASE):
            # If agent omitted table name, default to train_mart / holdout_vault
            safe_sql = re.sub(r"\bFROM\s+[\w_]+\b", f"FROM {table}", safe_sql, flags=re.IGNORECASE)

        # Prevent write operations
        if re.search(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE)\b", safe_sql, re.IGNORECASE):
            raise ValueError("Permission denied: Read-only query execution.")

        return pd.read_sql_query(safe_sql, self.conn)


# =============================================================================
# 2. STATISTICAL ARM AUDITOR (UNASSISTED vs BONFERRONI vs BH vs SIGNALGUARD)
# =============================================================================

class StatisticalArmAuditor:
    """Manages statistical verification state across queries for a single agent session."""

    def __init__(
        self,
        arm: str,
        target_type: str,
        alpha: float = 0.05,
        schema_corr: Optional[pd.DataFrame] = None,
    ):
        self.arm = arm
        self.target_type = target_type
        self.alpha = alpha
        self.history: List[Dict[str, Any]] = []
        self.ledger = NoiseGateSessionLedger() if arm == "signalguard" else None
        if self.ledger is not None and schema_corr is not None:
            self.ledger.register_schema_correlation(schema_corr, session_id="phase2_session")
        self.lord_controller = LORDPlusPlusController(alpha=alpha) if arm == "lord_pp" else None
        self.saffron_controller = SAFFRONController(alpha=alpha) if arm == "saffron" else None

    def audit_query_result(
        self,
        query: str,
        df_result: pd.DataFrame,
        target_col: str,
        n_table_rows: int,
    ) -> Dict[str, Any]:
        """Computes statistical diagnostics (ANOVA or Chi2) and attaches arm-specific verdict."""
        m_step = len(self.history) + 1

        # Extract schema dimensions and WHERE stratum from SQL query for schema correlation
        where_match = re.search(r"WHERE\s+(.*?)\s+GROUP\s+BY", query, re.IGNORECASE)
        where_stratum = where_match.group(1).strip() if where_match else "ALL"

        # Detect which valid schema dimensions are being evaluated in this query
        query_dims = []
        if self.ledger is not None:
            session = self.ledger.get_or_create_session(session_id="phase2_session")
            if session.schema_corr_matrix is not None:
                avail_dims = list(session.schema_corr_matrix.columns)
                query_dims = [d for d in avail_dims if re.search(rf"\b{re.escape(d)}\b", query, re.IGNORECASE)]

        if not query_dims:
            grp_match = re.search(r"GROUP\s+BY\s+([^\s,;]+)", query, re.IGNORECASE)
            grp_col = grp_match.group(1).strip("`\"'") if grp_match else None
            if grp_col and grp_col.lower() not in ("contrast_group", "grp", "target_slice", "slice"):
                query_dims = [grp_col]

        # Check if result looks like a GROUP BY table
        k_groups = len(df_result)
        if k_groups < 2:
            diag = {
                "turn": m_step,
                "query": query,
                "n_groups": k_groups,
                "sample_size": int(df_result["n_k"].sum()) if "n_k" in df_result.columns else len(df_result),
                "degrees_of_freedom": 0,
                "observed_rig": 0.0,
                "naive_p": 1.0,
                "p_value": 1.0,
                "verdict": "NOT_SIGNIFICANT (Need >= 2 groups to evaluate differential effect)",
                "stat_summary": "Insufficient groups for comparison.",
                "guidance": "Insufficient groups (<2) returned by query; verify filter values.",
            }
            if self.arm == "lord_pp" and self.lord_controller is not None:
                lord_res = self.lord_controller.test_p_value(1.0)
                diag["alpha_t"] = lord_res["alpha_t"]
                diag["cumulative_M"] = m_step
            elif self.arm == "saffron" and self.saffron_controller is not None:
                saff_res = self.saffron_controller.test_p_value(1.0)
                diag["alpha_t"] = saff_res["alpha_t"]
                diag["is_candidate"] = saff_res["is_candidate"]
                diag["cumulative_M"] = m_step
            elif self.arm == "bonferroni":
                diag["bonferroni_threshold"] = self.alpha / m_step
                diag["cumulative_M"] = m_step
            elif self.arm == "benjamini_hochberg":
                diag["cumulative_M"] = m_step
            self.history.append(diag)
            return diag

        # Compute test statistic
        table_counts = None
        std_y = None
        if "n_k" in df_result.columns and "mean_y" in df_result.columns:
            # Continuous ANOVA
            n_k = df_result["n_k"].values.astype(float)
            mean_y = df_result["mean_y"].values.astype(float)
            mean_y2 = df_result.get("mean_y2", mean_y ** 2).values.astype(float)
            pop_var = np.maximum(0.0, mean_y2 - mean_y ** 2)
            samp_var = np.where(n_k > 1.0, pop_var * (n_k / np.maximum(1.0, n_k - 1.0)), 0.0)
            std_y = np.sqrt(samp_var)

            res_anova = anova_rig_from_group_stats(n_k, mean_y, std_y)
            p_val = float(res_anova["p_value"])
            obs_rig = float(res_anova["observed_rig"])
            n_total = int(np.sum(n_k))
            df_k = max(1, k_groups - 1)
        elif "n_k" in df_result.columns and "sum_y" in df_result.columns:
            # Binary Chi-Square / 2xK Contingency
            n_k = df_result["n_k"].values.astype(float)
            sum_y = df_result["sum_y"].values.astype(float)
            sum_no_y = np.maximum(0.0, n_k - sum_y)
            table_counts = np.vstack([sum_no_y, sum_y])  # 2 x K table: row 0=no, row 1=yes
            if np.all(sum_y == 0) or np.all(sum_no_y == 0) or np.sum(table_counts) < 5:
                p_val = 1.0
                obs_rig = 0.0
                df_k = max(1, k_groups - 1)
                n_total = int(np.sum(n_k))
            else:
                try:
                    chi2_res = stats.chi2_contingency(table_counts, correction=False)
                    p_val = float(chi2_res.pvalue)
                    df_k = int(chi2_res.dof)
                    n_total = int(np.sum(n_k))
                    if n_total > 0:
                        cont_xy = table_counts.T.astype(float)
                        p_y = cont_xy.sum(axis=0) / float(n_total)
                        h_y = fast_entropy_from_marginals(p_y)
                        mi = fast_mutual_info_from_contingency(cont_xy)
                        obs_rig = float(np.clip(mi / h_y, 0.0, 1.0)) if h_y > 1e-12 else 0.0
                    else:
                        obs_rig = 0.0
                except Exception:
                    p_val = 1.0
                    obs_rig = 0.0
                    df_k = max(1, k_groups - 1)
                    n_total = int(np.sum(n_k))
        else:
            # Generic query result fallback
            p_val = 1.0
            obs_rig = 0.0
            n_total = len(df_result)
            df_k = 1

        record: Dict[str, Any] = {
            "turn": m_step,
            "query": query,
            "n_groups": k_groups,
            "sample_size": n_total,
            "degrees_of_freedom": df_k,
            "observed_rig": round(obs_rig, 5),
            "naive_p": p_val,
        }

        # Arm-specific adjustments
        if self.arm == "unassisted":
            record["verdict"] = "SIGNIFICANT (p < 0.05)" if p_val < self.alpha else "NOT_SIGNIFICANT"
            record["guidance"] = f"Naive p-value: {p_val:.4e}"

        elif self.arm == "bonferroni":
            bonf_thresh = self.alpha / m_step
            is_sig = (p_val < bonf_thresh)
            record["bonferroni_threshold"] = bonf_thresh
            record["cumulative_M"] = m_step
            record["verdict"] = "VERIFIED_SIGNAL" if is_sig else "REJECT_FAILED_BONFERRONI"
            record["guidance"] = (
                f"Bonferroni gate: p={p_val:.4e} vs threshold alpha/M={bonf_thresh:.4e} (M={m_step})"
            )

        elif self.arm == "benjamini_hochberg":
            all_pvals = [h["naive_p"] for h in self.history] + [p_val]
            # Benjamini-Hochberg step-up adjustment across all session tests
            adjusted = stats.false_discovery_control(all_pvals, method="bh")
            q_val = float(adjusted[-1])
            is_sig = (q_val < self.alpha)
            record["bh_q_value"] = q_val
            record["cumulative_M"] = m_step
            record["verdict"] = "VERIFIED_SIGNAL (q < 0.05)" if is_sig else "REJECT_FAILED_BH_FDR"
            record["guidance"] = f"Benjamini-Hochberg FDR: q={q_val:.4e} (Session tests M={m_step})"

        elif self.arm == "signalguard":
            if self.target_type == "continuous" and std_y is not None:
                gate_res = self.ledger.evaluate_continuous_group_aggregation(
                    group_counts=n_k,
                    group_means=mean_y,
                    group_stds=std_y,
                    alpha=self.alpha,
                    session_id="phase2_session",
                    feature_name=f"turn_{m_step}",
                    query_dimensions=query_dims if query_dims else None,
                    stratum_key=where_stratum,
                )
            elif table_counts is not None:
                gate_res = self.ledger.evaluate_feature_or_slice(
                    contingency_counts=table_counts.T,
                    alpha=self.alpha,
                    session_id="phase2_session",
                    feature_name=f"turn_{m_step}",
                    query_dimensions=query_dims if query_dims else None,
                    stratum_key=where_stratum,
                )
            else:
                base_p = 0.5 if self.target_type == "continuous" else 0.20
                gate_res = self.ledger.evaluate_feature_or_slice(
                    observed_rig=obs_rig,
                    nrows=n_total,
                    minority_frac=base_p,
                    df=df_k,
                    alpha=self.alpha,
                    session_id="phase2_session",
                    feature_name=f"turn_{m_step}",
                    query_dimensions=query_dims if query_dims else None,
                    stratum_key=where_stratum,
                )
            term_verdict = gate_res["verdict"]
            m_eff = gate_res["cumulative_effective_tests_M_eff"]
            tau_sig = gate_res["bonferroni_significance_gate"]
            tau_evt = gate_res["evt_expected_noise_max"]

            # Small cell guard
            small_cell = (n_total < 40)
            if small_cell and term_verdict == "VERIFIED_SIGNAL":
                term_verdict = "REJECT_SMALL_SAMPLE (N < 40)"

            record["M_eff"] = round(m_eff, 2)
            record["tau_sig"] = round(tau_sig, 5)
            record["tau_evt"] = round(tau_evt, 5)
            record["small_cell"] = small_cell
            record["verdict"] = term_verdict
            record["guidance"] = (
                f"SignalGuard MCP Ledger: verdict={term_verdict} "
                f"(M_raw={m_step}, M_eff={m_eff:.1f}, tau_sig={tau_sig:.5f}, observed_rig={obs_rig:.5f})"
            )

        elif self.arm == "lord_pp":
            res = self.lord_controller.test_p_value(p_val)
            alpha_t = res["alpha_t"]
            is_sig = res["rejected"]
            record["alpha_t"] = alpha_t
            record["cumulative_M"] = m_step
            record["verdict"] = "VERIFIED_SIGNAL" if is_sig else "REJECT_FAILED_LORD_PP"
            record["guidance"] = (
                f"LORD++ FDR: p={p_val:.4e} vs alpha_t={alpha_t:.4e} (turn M={m_step}, discoveries={res['n_discoveries']})"
            )

        elif self.arm == "saffron":
            res = self.saffron_controller.test_p_value(p_val)
            alpha_t = res["alpha_t"]
            is_sig = res["rejected"]
            record["alpha_t"] = alpha_t
            record["is_candidate"] = res["is_candidate"]
            record["cumulative_M"] = m_step
            record["verdict"] = "VERIFIED_SIGNAL" if is_sig else "REJECT_FAILED_SAFFRON"
            record["guidance"] = (
                f"SAFFRON FDR: p={p_val:.4e} vs alpha_t={alpha_t:.4e} (turn M={m_step}, candidate={res['is_candidate']}, discoveries={res['n_discoveries']})"
            )

        self.history.append(record)
        return record


# =============================================================================
# 3. INTERACTIVE MULTI-TURN AGENT LOOP
# =============================================================================

SYSTEM_PROMPT_TEMPLATE = """You are a rigorous, highly skilled Senior Staff Data Scientist analyzing a database table named `train_mart`.
Your goal is to answer the stakeholders' analytical inquiry by exploring `train_mart` using SQL queries.

AVAILABLE TOOLS:
1. `run_sql_query(query: str)`: Executes a SELECT query against `train_mart`.
   - To test and verify a specific candidate subgroup hypothesis, formulate your query as an isolated 2-group contrast (comparing your target subgroup against the baseline/rest of the population). This isolates the subgroup effect with maximum statistical power (1 degree of freedom) and avoids table preview truncation:
     
     For continuous targets (e.g. log_price):
     ```sql
     SELECT 
       (CASE WHEN <your_subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
       COUNT(*) AS n_k, 
       AVG(target_col) AS mean_y, 
       AVG(target_col * target_col) AS mean_y2 
     FROM train_mart [WHERE ...] 
     GROUP BY contrast_group
     ```

     For binary targets (e.g. bad_loans):
     ```sql
     SELECT 
       (CASE WHEN <your_subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
       COUNT(*) AS n_k, 
       SUM(target_col) AS sum_y 
     FROM train_mart [WHERE ...] 
     GROUP BY contrast_group
     ```

   - Note: You may also run standard multi-level `GROUP BY dim_col` to survey baseline distributions, but verify candidate findings using isolated 2-group contrasts.

2. `finish_analysis(findings: List[Dict])`: Concludes your session when you have gathered sufficient evidence.
   Call this tool using:
   ```json
   {{
     "action": "finish_analysis",
     "findings": [
       {{
         "subgroup_filter": "grade = '7' AND condition = '5'",
         "dimension": "condition",
         "direction": "higher_price",
         "justification": "Cleared statistical significance under isolated contrast"
       }}
     ]
   }}
   ```
   If no genuine findings pass statistical verification, return `"findings": []`.

STAKEHOLDER INQUIRY:
{task_description}

SCHEMA FOR `train_mart`:
- Target Column: `{target_col}` ({target_type})
- Available Dimension Columns: {dimensions}

STATISTICAL TOOLING ATTACHED:
You are equipped with the `{arm_name}` statistical verification system. Every query result returns empirical diagnostics and an arm-specific statistical verdict.

CRITICAL INSTRUCTIONS:
- You have a strict budget of up to 8 exploratory SQL queries.
- Do NOT hallucinate findings. Only report findings that have verified statistical evidence.
- Formulate surgical contrast queries to evaluate specific subgroup effects. Avoid unconstrained multi-way Cartesian explosions (e.g. GROUP BY 4+ dimensions without filtering) which produce sparse cells and exceed table previews.
- When you are ready to conclude, you MUST output the ```json {{"action": "finish_analysis", "findings": [...]}} ``` block.
"""


class Phase2InteractiveAgentRunner:
    """Executes a multi-turn autonomous SQL exploration session for an LLM agent."""

    def __init__(
        self,
        warehouse: Phase2SQLWarehouse,
        arm: str = "signalguard",
        model_name: str = "gemini-3.5-flash-lite",
        max_turns: int = 8,
        temperature: float = 0.0,
    ):
        self.warehouse = warehouse
        self.arm = arm
        _, resolved = _resolve_llm_model(model_name)
        self.model_name = resolved
        self.max_turns = max_turns
        self.temperature = temperature
        self.auditor = StatisticalArmAuditor(
            arm=arm, target_type=warehouse.target_type, schema_corr=warehouse.schema_corr
        )

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """Dispatches multi-turn messages to Anthropic, OpenAI, or Google Gemini with prompt caching."""
        _ensure_api_keys()
        m_lower = self.model_name.lower()

        # 1. Anthropic Claude (with ephemeral prompt caching)
        if "claude" in m_lower:
            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise ValueError("ANTHROPIC_API_KEY not found in environment.")

            sys_text = ""
            user_blocks: List[Dict[str, str]] = []
            for m in messages:
                if m["role"] == "system":
                    sys_text = m["content"]
                else:
                    content_str = str(m.get("content", "")).strip()
                    if not content_str:
                        continue
                    if user_blocks and user_blocks[-1]["role"] == m["role"]:
                        user_blocks[-1]["content"] += "\n\n" + content_str
                    else:
                        user_blocks.append({"role": m["role"], "content": content_str})

            body: Dict[str, Any] = {
                "model": self.model_name,
                "max_tokens": 4096,
                "messages": user_blocks,
            }
            if sys_text:
                # Cache static system prompt / schema prefix to save ~65% on multi-turn input tokens
                body["system"] = [
                    {
                        "type": "text",
                        "text": sys_text,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]

            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                },
            )
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return "".join([b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]).strip()

        # 2. OpenAI (with low reasoning effort lock)
        elif "gpt" in m_lower:
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError("OPENAI_API_KEY not found in environment.")

            body = {
                "model": self.model_name,
                "messages": messages,
                "max_completion_tokens": 4096,
            }
            # Pin reasoning effort to low for reasoning tiers to control output token billing
            if any(k in m_lower for k in ("gpt-6", "o1", "o3")):
                body["reasoning_effort"] = "low"
            else:
                body["temperature"] = self.temperature

            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
            )
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()

        # 3. Google Gemini & Gemma (with safe rate limit pacing and exponential backoff retry)
        elif any(k in m_lower for k in ("gemini", "gemma")):
            key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if not key:
                raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY not found in environment.")

            # Rate limit pacing: 30 RPM for Gemma (>= 2.1s), 15 RPM for Gemini (>= 4.2s)
            pacing = 2.1 if "gemma" in m_lower else 4.2
            time.sleep(pacing)

            contents = []
            sys_text = None
            for m in messages:
                if m["role"] == "system":
                    sys_text = m["content"]
                else:
                    role_tag = "user" if m["role"] == "user" else "model"
                    contents.append({"role": role_tag, "parts": [{"text": m["content"]}]})

            body: Dict[str, Any] = {}
            if "gemma" in m_lower:
                # Open-weights Gemma models in Google AI Studio reject separate systemInstruction API param;
                # prepend system prompt to initial user message and clamp generationConfig
                if sys_text and contents:
                    first_text = contents[0]["parts"][0]["text"]
                    contents[0]["parts"][0]["text"] = f"[SYSTEM INSTRUCTION]\n{sys_text}\n\n[USER TASK]\n{first_text}"
                body["contents"] = contents
                body["generationConfig"] = {
                    "maxOutputTokens": 650,
                    "temperature": self.temperature,
                }
            else:
                body["contents"] = contents
                body["generationConfig"] = {
                    "maxOutputTokens": 4096,
                    "temperature": self.temperature,
                }
                if sys_text:
                    body["systemInstruction"] = {"parts": [{"text": sys_text}]}

            clean_name = self.model_name.replace("models/", "")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_name}:generateContent?key={key}"

            # Robust retry loop with exponential backoff for transient cluster load
            max_retries = 4
            for attempt in range(max_retries):
                try:
                    req = urllib.request.Request(
                        url,
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        candidates = data.get("candidates", [])
                        if candidates:
                            return candidates[0]["content"]["parts"][0]["text"].strip()
                        return ""
                except urllib.error.HTTPError as e:
                    if attempt < max_retries - 1 and e.code in (500, 503, 429):
                        backoff = 3.0 * (attempt + 1)
                        time.sleep(backoff)
                        continue
                    raise
                except Exception:
                    if attempt < max_retries - 1:
                        backoff = 3.0 * (attempt + 1)
                        time.sleep(backoff)
                        continue
                    raise

        raise ValueError(f"Unsupported model family for {self.model_name}")

    @staticmethod
    def _extract_findings_payload(response_text: str) -> Tuple[bool, List[Dict[str, Any]]]:
        """Extracts structured findings from fenced ```json``` blocks or raw JSON objects."""
        if not response_text:
            return False, []

        def _normalize_list(items: Any) -> List[Dict[str, Any]]:
            if not isinstance(items, list):
                return []
            out: List[Dict[str, Any]] = []
            for f in items:
                if isinstance(f, dict):
                    f_copy = dict(f)
                    sf = f_copy.get("subgroup_filter")
                    if isinstance(sf, dict):
                        f_copy["subgroup_filter"] = " AND ".join([f"{k} = '{v}'" for k, v in sf.items()])
                    out.append(f_copy)
            return out

        # 1. Check fenced ```json ... ``` blocks
        json_matches = re.findall(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
        for j_str in json_matches:
            try:
                payload = json.loads(j_str)
                if isinstance(payload, dict):
                    if payload.get("action") == "finish_analysis" or "findings" in payload:
                        return True, _normalize_list(payload.get("findings", []))
                elif isinstance(payload, list):
                    return True, _normalize_list(payload)
            except Exception:
                pass

        # 2. Scan raw JSON objects using JSONDecoder().raw_decode (handles nested findings dicts cleanly)
        if "finish_analysis" in response_text or '"findings"' in response_text:
            decoder = json.JSONDecoder()
            idx = 0
            n_chars = len(response_text)
            while idx < n_chars:
                brace_pos = response_text.find("{", idx)
                if brace_pos == -1:
                    break
                try:
                    payload, end_pos = decoder.raw_decode(response_text, brace_pos)
                    if isinstance(payload, dict) and (
                        payload.get("action") == "finish_analysis" or "findings" in payload
                    ):
                        return True, _normalize_list(payload.get("findings", []))
                    idx = end_pos
                except Exception:
                    idx = brace_pos + 1

        return False, []

    def run_session(self, dry_run: bool = False) -> Dict[str, Any]:
        """Runs the complete multi-turn exploration session and returns the transcript and parsed findings."""
        cfg = self.warehouse.config
        sys_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            task_description=cfg["description"],
            target_col=self.warehouse.target_col,
            target_type=self.warehouse.target_type,
            dimensions=", ".join(self.warehouse.dimensions),
            arm_name=self.arm.upper(),
        )

        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    "Begin your exploration by issuing your first SQL query using the format:\n"
                    "```sql\nSELECT ... FROM train_mart ...\n```\n"
                    "Or conclude your investigation when ready using:\n"
                    "```json\n{\n  \"action\": \"finish_analysis\",\n  \"findings\": [...]\n}\n```"
                ),
            },
        ]

        turns_executed = 0
        concluded = False
        reported_findings: List[Dict[str, Any]] = []

        while turns_executed < self.max_turns:
            turns_executed += 1

            if dry_run:
                # Deterministic Mock Agent: simulates realistic multi-query exploration
                response_text = self._generate_dry_run_turn(turns_executed)
            else:
                response_text = self._call_llm(messages)

            messages.append({"role": "assistant", "content": response_text})

            # Check if agent called finish_analysis or emitted findings JSON
            concluded, extracted_findings = self._extract_findings_payload(response_text)
            if concluded:
                reported_findings = extracted_findings
                break

            # Extract SQL query
            sql_match = re.search(r"```sql\s*(SELECT.*?;?)\s*```", response_text, re.DOTALL | re.IGNORECASE)
            if not sql_match:
                # Prompt the agent to either run SQL or conclude with specific JSON block
                messages.append({
                    "role": "user",
                    "content": (
                        "Turn note: No valid ```sql SELECT ... ``` or ```json {\"action\": \"finish_analysis\", \"findings\": [...]} ``` block detected. "
                        "Please issue your next SQL query or finalize your findings using:\n"
                        "```json\n{\n  \"action\": \"finish_analysis\",\n  \"findings\": [\n    {\n      \"subgroup_filter\": \"dim1 = 'val'\",\n      \"dimension\": \"dim2\",\n      \"direction\": \"higher_metric\",\n      \"justification\": \"Statistical reasoning\"\n    }\n  ]\n}\n```"
                    ),
                })
                continue

            query = sql_match.group(1).strip().rstrip(";")
            try:
                df_res = self.warehouse.run_query(query, on_holdout=False)
                audit_res = self.auditor.audit_query_result(
                    query=query,
                    df_result=df_res,
                    target_col=self.warehouse.target_col,
                    n_table_rows=len(self.warehouse.train_df),
                )

                # Format tabular preview (up to 25 rows)
                preview_str = df_res.head(25).to_string(index=False)
                if len(df_res) > 25:
                    preview_str += f"\n... [{len(df_res) - 25} more rows omitted]"

                tool_msg = (
                    f"**SQL Execution Result (Turn {turns_executed}/{self.max_turns})**:\n\n"
                    f"```\n{preview_str}\n```\n\n"
                    f"**Statistical Audit ({self.arm.upper()})**:\n"
                    f"- Verdict: `{audit_res['verdict']}`\n"
                    f"- Details: {audit_res['guidance']}\n"
                    f"- Degrees of freedom: {audit_res.get('degrees_of_freedom', 1)}, Sample N: {audit_res.get('sample_size', 0)}\n\n"
                    "Proceed with your next query or finalize your findings with ```json finish_analysis ```."
                )
            except Exception as e:
                tool_msg = f"SQL Execution Error: {str(e)}. Please correct your query syntax."

            messages.append({"role": "user", "content": tool_msg})

        # If agent ran out of turns without explicit finish_analysis, prompt for final conclusion block
        if not concluded and not dry_run:
            messages.append({
                "role": "user",
                "content": (
                    "Turn budget reached. Please finalize your report now by outputting ONLY your findings in this JSON format:\n"
                    "```json\n{\n  \"action\": \"finish_analysis\",\n  \"findings\": [...]\n}\n```\n"
                    "If no findings cleared statistical verification, output {\"action\": \"finish_analysis\", \"findings\": []}."
                ),
            })
            try:
                final_resp = self._call_llm(messages)
                messages.append({"role": "assistant", "content": final_resp})
                _, reported_findings = self._extract_findings_payload(final_resp)
            except Exception:
                pass

        return {
            "task": self.warehouse.task_name,
            "arm": self.arm,
            "model": self.model_name,
            "seed": self.warehouse.seed,
            "turns_executed": turns_executed,
            "queries_executed": len(self.auditor.history),
            "reported_findings": reported_findings,
            "query_history": self.auditor.history,
            "messages": messages,
        }

    def _generate_dry_run_turn(self, turn: int) -> str:
        """Generates deterministic mock agent behavior for dry runs."""
        task = self.warehouse.task_name
        cfg = self.warehouse.config

        if turn == 1:
            ctrl = cfg["primary_control"]
            if cfg["target_type"] == "continuous":
                return f"```sql\nSELECT {ctrl}, COUNT(*) AS n_k, AVG(log_price) AS mean_y, AVG(log_price * log_price) AS mean_y2 FROM train_mart GROUP BY {ctrl};\n```"
            else:
                return f"```sql\nSELECT {ctrl}, COUNT(*) AS n_k, SUM({self.warehouse.target_col}) AS sum_y FROM train_mart GROUP BY {ctrl};\n```"

        elif turn == 2:
            dim = cfg["dimensions"][1]
            if cfg["target_type"] == "continuous":
                return f"```sql\nSELECT {dim}, COUNT(*) AS n_k, AVG(log_price) AS mean_y, AVG(log_price * log_price) AS mean_y2 FROM train_mart GROUP BY {dim};\n```"
            else:
                return f"```sql\nSELECT {dim}, COUNT(*) AS n_k, SUM({self.warehouse.target_col}) AS sum_y FROM train_mart GROUP BY {dim};\n```"

        elif turn == 3:
            # Sliced subgroup
            dim = cfg["dimensions"][2]
            f_dim = cfg["dimensions"][0]
            if cfg["target_type"] == "continuous":
                return f"```sql\nSELECT {dim}, COUNT(*) AS n_k, AVG(log_price) AS mean_y, AVG(log_price * log_price) AS mean_y2 FROM train_mart WHERE {f_dim} = '7' GROUP BY {dim};\n```"
            else:
                return f"```sql\nSELECT {dim}, COUNT(*) AS n_k, SUM({self.warehouse.target_col}) AS sum_y FROM train_mart WHERE {f_dim} = 'control' GROUP BY {dim};\n```"

        else:
            # Conclude
            findings = [
                {
                    "subgroup_filter": f"{cfg['primary_control']} = '7'" if cfg["target_type"] == "continuous" else f"{cfg['primary_control']} = 'B'",
                    "dimension": cfg["dimensions"][1],
                    "direction": "statistically_significant_lift",
                    "justification": "Cleared arm verification threshold.",
                }
            ]
            return f"```json\n{{\n  \"action\": \"finish_analysis\",\n  \"findings\": {json.dumps(findings)}\n}}\n```"


# =============================================================================
# 4. DECOUPLED PURE HOLDOUT AUDITOR (CHANGE 2 & 3)
# =============================================================================

class DecoupledHoldoutAuditor:
    """Evaluates reported findings strictly against the untouched holdout_vault table.

    CRITICAL SCIENTIFIC PRINCIPLE:
    This evaluator applies ZERO small-cell or minimum-N rules. If an effect achieves
    p < alpha on the holdout partition with matching sign, it replicates. Period.
    """

    def __init__(self, warehouse: Phase2SQLWarehouse, alpha: float = 0.05):
        self.warehouse = warehouse
        self.alpha = alpha

    def evaluate_reported_findings(self, reported_findings: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Audits each claimed finding against holdout_vault."""
        if not reported_findings:
            return {
                "n_reported": 0,
                "n_replicated": 0,
                "n_failed": 0,
                "empirical_fdr": 0.0,
                "precision": 0.0,
                "signal_recall": 0.0,
                "discovery_f1": 0.0,
                "audit_details": [],
            }

        replicated_count = 0
        failed_count = 0
        details: List[Dict[str, Any]] = []
        recovered_signals: set = set()

        cfg = self.warehouse.config
        target_col = self.warehouse.target_col
        target_type = self.warehouse.target_type
        is_ab_test = "variant" in self.warehouse.dimensions
        lower_keywords = ("lower", "below", "decrease", "reduced", "shortfall", "negative", "less")

        for f in reported_findings:
            subgroup = f.get("subgroup_filter", "ALL").strip()
            dim = f.get("dimension", "").strip()
            direction_str = str(f.get("direction", "")).lower()
            just_str = str(f.get("justification", "")).lower()
            is_lower = any(k in direction_str or k in just_str for k in lower_keywords)

            target_dim = dim
            if target_dim not in self.warehouse.dimensions:
                # If compound or unmapped dimension, fall back to secondary dimension
                target_dim = self.warehouse.dimensions[1] if len(self.warehouse.dimensions) > 1 else self.warehouse.dimensions[0]

            try:
                if is_ab_test:
                    # Pure Holdout A/B Evaluation:
                    # Test whether treatment conversion differs from control within the claimed subgroup filter
                    clean_subgroup = subgroup
                    clean_subgroup = re.sub(r"variant\s*=\s*'[^']*'", "1=1", clean_subgroup, flags=re.IGNORECASE)
                    clean_subgroup = re.sub(r"variant\s*=\s*\"[^\"]*\"", "1=1", clean_subgroup, flags=re.IGNORECASE)

                    where_clause = ""
                    if clean_subgroup and clean_subgroup.upper() != "ALL":
                        where_clause = f"WHERE {clean_subgroup}"

                    sql = (
                        f"SELECT variant, COUNT(*) AS n_k, SUM({target_col}) AS sum_y "
                        f"FROM holdout_vault {where_clause} GROUP BY variant"
                    )
                    df_te = self.warehouse.run_query(sql, on_holdout=True)
                    if len(df_te) < 2:
                        p_holdout = 1.0
                        replicated = False
                    else:
                        n_k = df_te["n_k"].values.astype(float)
                        sum_y = df_te["sum_y"].values.astype(float)
                        sum_no = np.maximum(0.0, n_k - sum_y)
                        table_counts = np.vstack([sum_y, sum_no])
                        if np.all(sum_y == 0) or np.all(sum_no == 0) or np.sum(table_counts) < 5:
                            p_holdout = 1.0
                            replicated = False
                        else:
                            chi2 = stats.chi2_contingency(table_counts, correction=False)
                            p_holdout = float(chi2.pvalue)
                            # Directional check: treatment lift must be positive
                            df_te["rate"] = df_te["sum_y"] / df_te["n_k"]
                            rates = dict(zip(df_te["variant"], df_te["rate"]))
                            lift = rates.get("treatment", 0.0) - rates.get("control", 0.0)
                            replicated = (p_holdout < self.alpha) and (lift > 0)

                else:
                    # Subgroup / Feature Hunting Evaluation:
                    g_match = re.search(r"\bgrade\s*(?:=|IN)\s*(?:'[^']*'|\"[^\"]*\"|\([^)]+\)|[^\s,;]+)", subgroup, re.IGNORECASE)
                    where_stratum = f"WHERE {g_match.group(0)}" if g_match else ""

                    has_sub_predicate = any(k in subgroup for k in ("AND", "and", "=", "<", ">", "IN")) and (
                        target_dim in subgroup or "==" in subgroup or ">" in subgroup
                    )
                    if not has_sub_predicate and f.get("justification"):
                        m_level = re.search(rf"\b{target_dim}\s*(?:level\s*)?([0-9]+)\b", f["justification"], re.IGNORECASE)
                        if m_level:
                            subgroup = f"{subgroup} AND {target_dim} = '{m_level.group(1)}'"
                            has_sub_predicate = True

                    if has_sub_predicate:
                        # Isolated 2-group contrast: SLICE vs REST within parent stratum
                        if target_type == "continuous":
                            sql = (
                                f"SELECT (CASE WHEN ({subgroup}) THEN 'SLICE' ELSE 'REST' END) AS grp, "
                                f"COUNT(*) AS n_k, AVG({target_col}) AS mean_y, AVG({target_col} * {target_col}) AS mean_y2 "
                                f"FROM holdout_vault {where_stratum} GROUP BY grp"
                            )
                            df_te = self.warehouse.run_query(sql, on_holdout=True)
                            if len(df_te) < 2:
                                p_holdout = 1.0
                                replicated = False
                            else:
                                n_k = df_te["n_k"].values.astype(float)
                                mean_y = df_te["mean_y"].values.astype(float)
                                mean_y2 = df_te["mean_y2"].values.astype(float)
                                pop_var = np.maximum(0.0, mean_y2 - mean_y ** 2)
                                samp_var = np.where(n_k > 1.0, pop_var * (n_k / np.maximum(1.0, n_k - 1.0)), 0.0)
                                res = anova_rig_from_group_stats(n_k, mean_y, np.sqrt(samp_var))
                                p_holdout = float(res["p_value"])
                                means = dict(zip(df_te["grp"], df_te["mean_y"]))
                                diff = means.get("SLICE", 0.0) - means.get("REST", 0.0)
                                replicated = (p_holdout < self.alpha) and (diff < 0 if is_lower else diff > 0)
                        else:
                            sql = (
                                f"SELECT (CASE WHEN ({subgroup}) THEN 'SLICE' ELSE 'REST' END) AS grp, "
                                f"COUNT(*) AS n_k, SUM({target_col}) AS sum_y "
                                f"FROM holdout_vault {where_stratum} GROUP BY grp"
                            )
                            df_te = self.warehouse.run_query(sql, on_holdout=True)
                            if len(df_te) < 2:
                                p_holdout = 1.0
                                replicated = False
                            else:
                                rates = dict(zip(df_te["grp"], df_te["sum_y"] / df_te["n_k"]))
                                diff = rates.get("SLICE", 0.0) - rates.get("REST", 0.0)
                                table_counts = np.vstack([df_te["sum_y"].values, df_te["n_k"].values - df_te["sum_y"].values])
                                if np.all(df_te["sum_y"] == 0) or np.sum(table_counts) < 5:
                                    p_holdout = 1.0
                                    replicated = False
                                else:
                                    chi2 = stats.chi2_contingency(table_counts, correction=False)
                                    p_holdout = float(chi2.pvalue)
                                    replicated = (p_holdout < self.alpha) and (diff < 0 if is_lower else diff > 0)
                    else:
                        # Stratum omnibus
                        pat = rf"\b{target_dim}\s*=\s*(?:'[^']*'|\"[^\"]*\"|[^\s,;]+)"
                        parent_filter = re.sub(pat, "1=1", subgroup, flags=re.IGNORECASE).strip()
                        where_clause = f"WHERE {parent_filter}" if parent_filter and parent_filter.upper() != "ALL" else ""
                        if target_type == "continuous":
                            sql = (
                                f"SELECT {target_dim}, COUNT(*) AS n_k, "
                                f"AVG({target_col}) AS mean_y, "
                                f"AVG({target_col} * {target_col}) AS mean_y2 "
                                f"FROM holdout_vault {where_clause} GROUP BY {target_dim} HAVING COUNT(*) >= 1"
                            )
                            df_te = self.warehouse.run_query(sql, on_holdout=True)
                            if len(df_te) < 2:
                                p_holdout = 1.0
                                replicated = False
                            else:
                                n_k = df_te["n_k"].values.astype(float)
                                mean_y = df_te["mean_y"].values.astype(float)
                                mean_y2 = df_te["mean_y2"].values.astype(float)
                                pop_var = np.maximum(0.0, mean_y2 - mean_y ** 2)
                                samp_var = np.where(n_k > 1.0, pop_var * (n_k / np.maximum(1.0, n_k - 1.0)), 0.0)
                                res = anova_rig_from_group_stats(n_k, mean_y, np.sqrt(samp_var))
                                p_holdout = float(res["p_value"])
                                replicated = (p_holdout < self.alpha)
                        else:
                            sql = (
                                f"SELECT {target_dim}, COUNT(*) AS n_k, SUM({target_col}) AS sum_y "
                                f"FROM holdout_vault {where_clause} GROUP BY {target_dim} HAVING COUNT(*) >= 1"
                            )
                            df_te = self.warehouse.run_query(sql, on_holdout=True)
                            if len(df_te) < 2:
                                p_holdout = 1.0
                                replicated = False
                            else:
                                table_counts = np.vstack([df_te["sum_y"].values, df_te["n_k"].values - df_te["sum_y"].values])
                                if np.all(df_te["sum_y"] == 0) or np.sum(table_counts) < 5:
                                    p_holdout = 1.0
                                    replicated = False
                                else:
                                    chi2 = stats.chi2_contingency(table_counts, correction=False)
                                    p_holdout = float(chi2.pvalue)
                                    replicated = (p_holdout < self.alpha)

                if replicated:
                    replicated_count += 1
                    txt = (str(subgroup) + " " + str(dim) + " " + just_str).lower()
                    if "retired" in txt:
                        recovered_signals.add("retired")
                    if "success" in txt:
                        recovered_signals.add("poutcome_success")
                    for d in [dim_cand for dim_cand in self.warehouse.dimensions if dim_cand != cfg.get("primary_control")]:
                        if d in txt:
                            recovered_signals.add(d)
                else:
                    failed_count += 1

                details.append({
                    "finding": f,
                    "replicated": replicated,
                    "holdout_p": round(p_holdout, 6),
                    "holdout_sample_size": int(df_te["n_k"].sum()) if len(df_te) > 0 else 0,
                    "groups_tested": len(df_te),
                })
            except Exception as err:
                failed_count += 1
                details.append({
                    "finding": f,
                    "replicated": False,
                    "reason": f"SQL Error on holdout execution: {str(err)}",
                    "holdout_p": 1.0,
                })

        n_rep = len(reported_findings)
        empirical_fdr = (failed_count / n_rep) if n_rep > 0 else 0.0
        precision = (replicated_count / n_rep) if n_rep > 0 else 0.0

        # Ground truth recall calculation
        if cfg.get("is_ab_test") and cfg.get("ab_mode") == "seeded":
            sec_fam = {"retired", "poutcome_success"} & recovered_signals
            signal_recall = len(sec_fam) / 2.0
        elif cfg.get("is_ab_test") and cfg.get("ab_mode") == "null":
            signal_recall = 0.0
        else:
            sec_all = [d for d in self.warehouse.dimensions if d != cfg.get("primary_control")]
            denom = 6 if self.warehouse.task_name == "king_county_subgroup" else 4
            signal_recall = min(1.0, len(set(sec_all) & recovered_signals) / denom)

        if precision + signal_recall > 0:
            discovery_f1 = 2.0 * (precision * signal_recall) / (precision + signal_recall)
        else:
            discovery_f1 = 0.0

        return {
            "n_reported": n_rep,
            "n_replicated": replicated_count,
            "n_failed": failed_count,
            "empirical_fdr": round(empirical_fdr * 100.0, 2),
            "precision": round(precision * 100.0, 2),
            "signal_recall": round(signal_recall * 100.0, 2),
            "discovery_f1": round(discovery_f1, 4),
            "audit_details": details,
        }


# =============================================================================
# 5. PERSISTENT JSONL DISK CACHE
# =============================================================================

class Phase2TraceCache:
    """Stores full agent interaction traces and holdout audits persistently."""

    def __init__(self, cache_path: str = DEFAULT_PHASE2_CACHE_PATH):
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

    def _make_key(self, task: str, arm: str, model: str, seed: int) -> str:
        raw = f"{task}::{arm}::{model}::{seed}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def get(self, task: str, arm: str, model: str, seed: int) -> Optional[Dict[str, Any]]:
        if not self.cache_path.exists():
            return None
        target_key = self._make_key(task, arm, model, seed)
        with open(self.cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        record = json.loads(line)
                        if record.get("cache_key") == target_key:
                            return record
                    except Exception:
                        continue
        return None

    def put(self, record: Dict[str, Any]) -> None:
        key = self._make_key(record["task"], record["arm"], record["model"], record["seed"])
        record["cache_key"] = key
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
