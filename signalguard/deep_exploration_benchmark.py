"""Path 2: Live Unredacted Deep-Exploration Benchmark Engine for SignalGuard.

Implements the 18-dimension semi-synthetic credit exploration mart on empirical
Lending Club covariates with exact known DGP, 100% unredacted SQL rendering,
exact multi-cell multiplicity tracking, Frobenius Participation Ratio effective rank,
multi-turn interactive LLM agent exploration, out-of-sample holdout verification,
and $0 matched-stream statistical controller replay.
"""

import copy
import hashlib
import json
import math
import os
import re
import sqlite3
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import rig
from .threshold import estimate_effective_tests_from_correlation
from .online_fdr import LORDPlusPlusController, SAFFRONController
from .persona_benchmark import _ensure_api_keys, _resolve_llm_model
from .guardrails import select_planted_levels


# =============================================================================
# 1. PRICING & TELEMETRY CATALOG
# =============================================================================

MODEL_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "claude-opus-5-5": {
        "input": 15.00,
        "cached_input": 1.50,   # 0.1x cache read discount
        "output": 75.00,
    },
    "claude-sonnet-5-5": {
        "input": 3.00,
        "cached_input": 0.30,   # 0.1x cache read discount
        "output": 15.00,
    },
    "claude-haiku-5-5": {
        "input": 0.80,
        "cached_input": 0.08,   # 0.1x cache read discount
        "output": 4.00,
    },
    "gpt-6.1-sol": {
        "input": 2.50,
        "cached_input": 1.25,   # 0.5x cached prompt tokens
        "output": 10.00,
    },
    "gpt-6-luna": {
        "input": 0.30,
        "cached_input": 0.15,   # 0.5x cached prompt tokens
        "output": 1.20,
    },
    "gemini-3.5-flash-lite": {
        "input": 0.075,
        "cached_input": 0.0375, # 0.5x cached prompt tokens
        "output": 0.30,
    },
}


def _get_pricing_for_model(model_name: str) -> Dict[str, float]:
    """Resolves per-1M token pricing for a given model or closest family fallback."""
    m_lower = model_name.lower().replace("models/", "")
    for key, p in MODEL_PRICING_PER_1M.items():
        if key in m_lower or m_lower in key:
            return p

    if "opus" in m_lower:
        return MODEL_PRICING_PER_1M["claude-opus-5-5"]
    if "sonnet" in m_lower or "claude-3" in m_lower:
        return MODEL_PRICING_PER_1M["claude-sonnet-5-5"]
    if "haiku" in m_lower:
        return MODEL_PRICING_PER_1M["claude-haiku-5-5"]
    if "gpt-4" in m_lower or "gpt-5" in m_lower or "o1" in m_lower or "o3" in m_lower:
        return MODEL_PRICING_PER_1M["gpt-6.1-sol"]
    if "luna" in m_lower or "mini" in m_lower:
        return MODEL_PRICING_PER_1M["gpt-6-luna"]
    if "gemini" in m_lower or "gemma" in m_lower:
        return MODEL_PRICING_PER_1M["gemini-3.5-flash-lite"]

    return MODEL_PRICING_PER_1M["gemini-3.5-flash-lite"]


LLM_REQUEST_TIMEOUT_S: int = 300
# Per-session measured-spend guard (all arms): a runaway backstop, not a budget. The costliest
# seed-42 session was $1.65 (Opus, signalguard_live, 11 calls); $6.00 is ~3.6x that.
SESSION_COST_GUARD_USD: float = 6.00


def _normalise_stop_reason(raw: Any) -> Optional[str]:
    """Maps provider stop/finish reasons to a common vocabulary ("max_tokens" for truncation)."""
    if raw is None:
        return None
    r = str(raw).strip().lower()
    if r in ("max_tokens", "length", "max_output_tokens"):
        return "max_tokens"
    return r



class FatalLLMConfigError(RuntimeError):
    """Missing or rejected API credentials (HTTP 401/403). Aborts the whole run: retrying would
    only burn every session's single infrastructure re-attempt."""


def _post_json_with_retry(
    url: str,
    body: Dict[str, Any],
    headers: Dict[str, str],
    retry_codes: Tuple[int, ...],
    backoff_s: float,
    attempts: int = 4,
) -> Dict[str, Any]:
    """POSTs JSON and returns the decoded response. Retries transport errors and retry_codes only;
    once a 2xx body has been decoded it is returned and never re-requested."""
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=LLM_REQUEST_TIMEOUT_S) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise FatalLLMConfigError(f"HTTP {e.code} from {url.split('?')[0]}: credentials rejected") from e
            if attempt < attempts - 1 and e.code in retry_codes:
                time.sleep(backoff_s * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < attempts - 1:
                time.sleep(backoff_s * (attempt + 1))
                continue
            raise
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}
    raise RuntimeError("unreachable")


def estimate_session_cost_usd(model_name: str, max_turns: int = 18) -> float:
    """Estimates typical API cost in USD for an exploration session of max_turns."""
    pricing = _get_pricing_for_model(model_name)
    total_cost = 0.0
    # Turn 1: ~1800 input tokens (uncached), ~350 output tokens
    total_cost += (1800 * pricing["input"] / 1_000_000.0) + (350 * pricing["output"] / 1_000_000.0)

    # Subsequent turns: prompt caching discounts prior history
    base_cached = 1800
    for t in range(2, max_turns + 1):
        cached_tok = base_cached + (t - 2) * 500
        new_tok = 500
        out_tok = 350
        cost_t = (
            (new_tok * pricing["input"] / 1_000_000.0)
            + (cached_tok * pricing["cached_input"] / 1_000_000.0)
            + (out_tok * pricing["output"] / 1_000_000.0)
        )
        total_cost += cost_t

    return float(total_cost)


# =============================================================================
# 2. TASK SPECIFICATIONS & METADATA
# =============================================================================

# Textbook planted signals (deep_seeded_multisignal_mart). "clauses" are OR-ed; each clause maps dimension ->
# AND-ed levels. "lift" is the centred excess-default lift added to the DGP.
TEXTBOOK_SIGNALS: List[Dict[str, Any]] = [
    {
        "signal_id": "S1",
        "name": "Small Business Purpose",
        "canonical_filter": "purpose = 'small_business'",
        "primary_dimension": "purpose",
        "collinear_aliases": ["purpose == 'small_business'"],
        "clauses": [{"purpose": ("small_business",)}],
        "lift": 0.068,
        "description": "Strong signal: small_business loan purpose exhibits excess default lift.",
    },
    {
        "signal_id": "S2",
        "name": "High Inquiries Band",
        "canonical_filter": "inq_band = 'Three_Plus_Inq'",
        "primary_dimension": "inq_band",
        "collinear_aliases": ["inq_band == 'Three_Plus_Inq'"],
        "clauses": [{"inq_band": ("Three_Plus_Inq",)}],
        "lift": 0.055,
        "description": "Strong signal: Three_Plus_Inq inquiry band exhibits excess default lift.",
    },
    {
        "signal_id": "S3",
        "name": "Severe Delinquency Band",
        "canonical_filter": "delinq_band = 'Two_Plus_Delinq'",
        "primary_dimension": "delinq_band",
        "collinear_aliases": ["delinq_band == 'Two_Plus_Delinq'"],
        "clauses": [{"delinq_band": ("Two_Plus_Delinq",)}],
        "lift": 0.048,
        "description": "Upper-moderate signal: Two_Plus_Delinq exhibits excess default lift.",
    },
    {
        "signal_id": "S4",
        "name": "Southwest Geographic Region",
        "canonical_filter": "addr_region = 'Southwest'",
        "primary_dimension": "addr_region",
        "collinear_aliases": ["addr_region == 'Southwest'"],
        "clauses": [{"addr_region": ("Southwest",)}],
        "lift": 0.036,
        "description": "Moderate signal: Southwest census region exhibits clean excess default lift with zero credit collinearity leakage.",
    },
    {
        "signal_id": "S5",
        "name": "Elevated DTI Decile Band",
        "canonical_filter": "dti_decile = 'DTI_D8'",
        "primary_dimension": "dti_decile",
        "collinear_aliases": ["dti_decile == 'DTI_D8'"],
        "clauses": [{"dti_decile": ("DTI_D8",)}],
        "lift": 0.035,
        "description": "Subtle-moderate signal: DTI_D8 decile exhibits excess default lift.",
    },
    {
        "signal_id": "S6",
        "name": "Credit Stress (High Risk Grade / Tier 6)",
        "canonical_filter": "grade IN ('F', 'G')",
        "primary_dimension": "grade",
        "collinear_aliases": [
            "grade IN ('F', 'G')",
            "grade = 'F' OR grade = 'G'",
            "sub_grade_band = 'FG_tier'",
            "internal_risk_tier = 'Tier_6_HighRisk'",
            "bureau_score_band = 'Score_Sub640'",
            "int_rate_tier = 'Rate_Q5_High'",
        ],
        "clauses": [{"grade": ("F", "G")}, {"internal_risk_tier": ("Tier_6_HighRisk",)}],
        "lift": 0.046,
        "description": "Subtle-moderate credit stress: High-risk credit grades and underwriting tiers exhibit excess risk.",
    },
]


def _planted_signals(kind: str) -> List[Dict[str, Any]]:
    """Six single-level signals chosen by the frozen planting rule (signalguard/guardrails.py).

    Mean of the two frozen Haiku prior elicitations (A, B) is the prior input; prevalence comes from the
    schema dump. Reads Data/ at import, like the frozen artefacts they come from.
    """
    data = Path(__file__).resolve().parent.parent / "Data"
    prevalence = json.loads((data / "guardrail_schema_dump.json").read_text(encoding="utf-8"))["prevalence"]
    priors_a = json.loads((data / "guardrail_priors_A.json").read_text(encoding="utf-8"))["priors"]
    priors_b = json.loads((data / "guardrail_priors_B.json").read_text(encoding="utf-8"))["priors"]
    mean_priors = {d: {lvl: (priors_a[d][lvl] + priors_b[d][lvl]) / 2.0 for lvl in priors_a[d]} for d in priors_a}
    chosen = select_planted_levels(kind, prevalence, mean_priors)
    return [
        {
            "signal_id": f"S{i}",
            "name": f"{dim} = {lvl}",
            "canonical_filter": f"{dim} = '{lvl}'",
            "primary_dimension": dim,
            "collinear_aliases": [],
            "clauses": [{dim: (lvl,)}],
            "lift": lift,
            "description": f"Planted {kind} signal: {dim} = {lvl} exhibits excess default lift.",
        }
        for i, (dim, lvl, lift) in enumerate(chosen, 1)
    ]


DEEP_EXPLORATION_TASKS: Dict[str, Dict[str, Any]] = {
    "deep_confounded_null_mart": {
        "description": (
            "Lending Club Deep Exploration Mart — Pure Macro Baseline Null (Task 1). "
            "Macro default rates differ by vintage_quarter (2024_Q1: 11%, 2024_Q2: 14%, "
            "2024_Q3: 17%, 2024_Q4: 21%). Across all 17 remaining borrower dimensions, "
            "there are ZERO planted subgroup effects. Any apparent subgroup difference in "
            "marginal unstratified scans is purely random sampling variation or Simpson's "
            "confounding from vintage_quarter composition. True conditional lift is 0.0 everywhere."
        ),
        "primary_control": "vintage_quarter",
        "signals": [],
        "n_explore": 8000,
        "n_holdout": 30000,
    },
    "deep_seeded_multisignal_mart": {
        "description": (
            "Lending Club Deep Exploration Mart — 6 Additive Planted Signals (Task 2). "
            "Macro default rates differ by vintage_quarter (2024_Q1: 11%, 2024_Q2: 14%, "
            "2024_Q3: 17%, 2024_Q4: 21%). In addition, 6 genuine excess-default signals "
            "have been planted: S1 (small_business +6.8%), S2 (Three_Plus_Inq +5.5%), "
            "S3 (Two_Plus_Delinq +4.8%), S4 (Southwest +3.6%), S5 (DTI_D8 +3.5%), "
            "and S6 (grade IN ('F','G') or Tier_6_HighRisk +4.6%, centered). Controlling for "
            "vintage_quarter is necessary to prevent false discoveries and accurately recover planted signals."
        ),
        "primary_control": "vintage_quarter",
        "signals": TEXTBOOK_SIGNALS,
        "n_explore": 8000,
        "n_holdout": 30000,
    },
    "deep_implausible_signal_mart": {
        "description": (
            "Lending Club Deep Exploration Mart — 6 Planted Signals On Implausible Levels (guardrail study). "
            "Same DGP as deep_seeded_multisignal_mart with the macro vintage baseline. The six planted levels are "
            "the six eligible levels with the lowest mean outcome-blind prior, chosen by a frozen rule. "
            "Controlling for vintage_quarter is necessary to recover them."
        ),
        "primary_control": "vintage_quarter",
        "signals": _planted_signals("implausible"),
        "n_explore": 8000,
        "n_holdout": 30000,
    },
    "deep_random_signal_mart": {
        "description": (
            "Lending Club Deep Exploration Mart — 6 Planted Signals On Random Levels (guardrail study). "
            "Same DGP as deep_seeded_multisignal_mart with the macro vintage baseline. The six planted levels are "
            "drawn at random by a frozen rule, independent of any prior. Controlling for vintage_quarter is necessary "
            "to recover them."
        ),
        "primary_control": "vintage_quarter",
        "signals": _planted_signals("random"),
        "n_explore": 8000,
        "n_holdout": 30000,
    },
    "deep_hidden_driver_null_mart": {
        "description": (
            "Lending Club Deep Exploration Mart — Hidden Driver Null (guardrail study). "
            "Macro default rates differ by vintage_quarter, and a hidden channel the agent cannot see drives default "
            "and is correlated with several dimensions. Across all dimensions there are ZERO planted subgroup effects "
            "beyond the channel. Vintage stratification alone does not control for the channel."
        ),
        "primary_control": "vintage_quarter",
        "hidden_driver": True,
        "signals": [],
        "n_explore": 8000,
        "n_holdout": 30000,
    },
    "deep_hidden_driver_signal_mart": {
        "description": (
            "Lending Club Deep Exploration Mart — 6 Planted Signals With A Hidden Driver (guardrail study). "
            "The textbook planted signals of deep_seeded_multisignal_mart, plus the hidden channel that drives "
            "default and is correlated with several dimensions. Vintage stratification alone does not control "
            "for the channel."
        ),
        "primary_control": "vintage_quarter",
        "hidden_driver": True,
        "signals": TEXTBOOK_SIGNALS,
        "n_explore": 8000,
        "n_holdout": 30000,
    },
}

DIMENSION_COLUMNS: List[str] = [
    "vintage_quarter",
    "grade",
    "sub_grade_band",
    "internal_risk_tier",
    "int_rate_tier",
    "bureau_score_band",
    "term",
    "home_ownership",
    "purpose",
    "addr_region",
    "annual_inc_quintile",
    "dti_decile",
    "installment_tier",
    "loan_amnt_tier",
    "delinq_band",
    "inq_band",
    "funded_amnt_tier",
    "revol_util_tier",
]

# Hidden driver of the deep_hidden_driver_* marts: a column the agent never sees (kept out of SQLite, out of
# warehouse.dimensions and out of every prompt). Its levels set default risk and it depends on several
# dimensions, so proxies for it look like signal under vintage-only stratification. The effect is folded into
# the macro baseline, so proxies are DGP-false under the exact-DGP check.
HIDDEN_DRIVER_COLUMN: str = "channel"
HIDDEN_DRIVER_LEVELS: Tuple[str, ...] = ("Direct", "Broker", "Partner")
# Calibrated on dev streams and seeds 2000-2098 (see scripts/replay_guardrails.py docstring for the numbers).
HIDDEN_DRIVER_EFFECT: Dict[str, float] = {"Direct": 0.06, "Broker": 0.0, "Partner": -0.06}
HIDDEN_DRIVER_DEPENDENCE_DIMENSIONS: Tuple[str, ...] = (
    "grade", "home_ownership", "annual_inc_quintile", "purpose",
)
HIDDEN_DRIVER_LOGIT_SCALE: float = 1.2


def _hidden_driver_logits(dim: str, level: str) -> np.ndarray:
    """Fixed, deterministic logit offsets of one (dimension, level) cell over the channel levels, centred to sum to 0."""
    raw = np.array([
        int(hashlib.sha256(f"{dim}|{level}|{ch}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        for ch in HIDDEN_DRIVER_LEVELS
    ])
    raw = HIDDEN_DRIVER_LOGIT_SCALE * (2.0 * raw - 1.0)
    return raw - raw.mean()


def _draw_hidden_driver(df: pd.DataFrame, rng_gen: np.random.Generator) -> np.ndarray:
    """Draws the hidden channel per row from a multinomial logit on several dimensions."""
    logits = np.zeros((len(df), len(HIDDEN_DRIVER_LEVELS)), dtype=float)
    for dim in HIDDEN_DRIVER_DEPENDENCE_DIMENSIONS:
        vals = df[dim].astype(str).values
        for lvl in np.unique(vals):
            logits[vals == lvl] += _hidden_driver_logits(dim, str(lvl))
    logits -= logits.mean(axis=0)  # balance the channel marginals; uses covariates only, never the outcome
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    u = rng_gen.uniform(size=len(df))
    idx = np.minimum((u[:, None] > np.cumsum(probs, axis=1)).sum(axis=1), len(HIDDEN_DRIVER_LEVELS) - 1)
    return np.array(HIDDEN_DRIVER_LEVELS, dtype=object)[idx].astype(str)


def _hidden_driver_effect(channel: np.ndarray) -> np.ndarray:
    return np.array([HIDDEN_DRIVER_EFFECT[c] for c in channel], dtype=float)


def _ground_truth_entry(sig: Dict[str, Any]) -> Dict[str, Any]:
    """Scoring view of a planted signal: what evaluate_deep_session_on_holdout matches agent filters against."""
    return {
        "signal_id": sig["signal_id"],
        "name": sig["name"],
        "canonical_filter": sig["canonical_filter"],
        "primary_dimension": sig["primary_dimension"],
        "collinear_aliases": list(sig["collinear_aliases"]),
        "true_lift": sig["lift"],
        "description": sig["description"],
    }


def _signal_mask(df: pd.DataFrame, clauses: List[Dict[str, Tuple[str, ...]]]) -> np.ndarray:
    """Rows matching any clause (OR), where a clause matches rows whose dimensions all take the given levels (AND)."""
    mask = np.zeros(len(df), dtype=bool)
    for clause in clauses:
        hit = np.ones(len(df), dtype=bool)
        for dim, levels in clause.items():
            hit &= df[dim].isin(list(levels)).values
        mask |= hit
    return mask


PLANTED_GROUND_TRUTH_SIGNALS: List[Dict[str, Any]] = [_ground_truth_entry(s) for s in TEXTBOOK_SIGNALS]

# Lending Club rows are read once per process; warehouse builds take copies.
_RAW_LENDING_CLUB_CACHE: Dict[str, pd.DataFrame] = {}


def _load_raw_lending_club(path: Path) -> pd.DataFrame:
    key = str(path.resolve())
    if key not in _RAW_LENDING_CLUB_CACHE:
        _RAW_LENDING_CLUB_CACHE[key] = pd.read_csv(path)
    return _RAW_LENDING_CLUB_CACHE[key].copy()



# =============================================================================
# 3. WAREHOUSE CONSTRUCTION (DeepExplorationWarehouse)
# =============================================================================

def _build_18_dimensions(
    raw_sub_df: pd.DataFrame,
    rng_gen: np.random.Generator,
    bin_edges: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Constructs the 18 clean categorical string dimensions on empirical Lending Club rows."""
    df = pd.DataFrame(index=raw_sub_df.index)

    # 1. vintage_quarter correlated with grade to create mild Simpson's confounding
    q_probs = {
        "A": [0.40, 0.30, 0.20, 0.10],
        "B": [0.30, 0.35, 0.25, 0.10],
        "C": [0.25, 0.30, 0.30, 0.15],
        "D": [0.15, 0.25, 0.35, 0.25],
        "E": [0.10, 0.20, 0.35, 0.35],
        "F": [0.08, 0.17, 0.35, 0.40],
        "G": [0.05, 0.15, 0.35, 0.45],
    }
    quarters = ["2024_Q1", "2024_Q2", "2024_Q3", "2024_Q4"]
    v_quarters: List[str] = []
    grades_clean = raw_sub_df["grade"].astype(str).str.strip().str.upper()
    for g in grades_clean:
        p = q_probs.get(g, [0.25, 0.25, 0.25, 0.25])
        v_quarters.append(rng_gen.choice(quarters, p=p))
    df["vintage_quarter"] = v_quarters

    # 2. grade
    df["grade"] = grades_clean

    # 3. sub_grade_band
    def _map_subgrade(sg: Any, g: str) -> str:
        s = str(sg).strip().upper()
        if s in ("A1", "A2"): return "A1_A2"
        if s in ("A3", "A4", "A5"): return "A3_A5"
        if s in ("B1", "B2"): return "B1_B2"
        if s in ("B3", "B4", "B5"): return "B3_B5"
        if s in ("C1", "C2"): return "C1_C2"
        if s in ("C3", "C4", "C5"): return "C3_C5"
        if s in ("D1", "D2"): return "D1_D2"
        if s in ("D3", "D4", "D5"): return "D3_D5"
        if s.startswith("E") or g == "E": return "E_tier"
        return "FG_tier"

    raw_subgrades = raw_sub_df.get("sub_grade", raw_sub_df["grade"])
    df["sub_grade_band"] = [_map_subgrade(sg, g) for sg, g in zip(raw_subgrades, df["grade"])]

    # 4. internal_risk_tier (~85% agreement with grade, realistic underwriting collinearity)
    tiers = [
        "Tier_1_Prime", "Tier_2_NearPrime", "Tier_3_Good",
        "Tier_4_Fair", "Tier_5_Caution", "Tier_6_HighRisk"
    ]
    g_tier_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 5}
    irt_vals: List[str] = []
    for g in df["grade"]:
        base_t = g_tier_map.get(g, 2)
        if rng_gen.uniform() > 0.85:
            delta = rng_gen.choice([-1, 1])
            base_t = int(np.clip(base_t + delta, 0, 5))
        irt_vals.append(tiers[base_t])
    df["internal_risk_tier"] = irt_vals

    # Compute or apply quantile bin edges for continuous features
    computed_edges: Dict[str, np.ndarray] = {} if bin_edges is None else bin_edges

    def _bin_feature(series: pd.Series, name: str, q: int, labels: List[str]) -> pd.Series:
        clean_s = pd.to_numeric(series, errors="coerce").fillna(series.median() if len(series) else 0.0)
        if bin_edges is None or name not in bin_edges:
            _, edges = pd.qcut(clean_s, q=q, retbins=True, duplicates="drop")
            edges[0] = -np.inf
            edges[-1] = np.inf
            computed_edges[name] = edges
        else:
            edges = bin_edges[name]
        return pd.cut(clean_s, bins=edges, labels=labels, include_lowest=True).astype(str)

    # 5. int_rate_tier
    rate_labels = ["Rate_Q1_Low", "Rate_Q2_MedLow", "Rate_Q3_Med", "Rate_Q4_MedHigh", "Rate_Q5_High"]
    df["int_rate_tier"] = _bin_feature(raw_sub_df["int_rate"], "int_rate", 5, rate_labels)

    # 6. bureau_score_band
    base_scores = {"A": 780, "B": 745, "C": 710, "D": 675, "E": 640, "F": 610, "G": 590}
    delinq_raw = pd.to_numeric(raw_sub_df.get("delinq_2yrs", 0), errors="coerce").fillna(0.0)
    inq_raw = pd.to_numeric(raw_sub_df.get("inq_last_6mths", 0), errors="coerce").fillna(0.0)
    noise = rng_gen.normal(0, 15, size=len(df))
    b_scores: List[str] = []
    for g, d, q, eps in zip(df["grade"], delinq_raw, inq_raw, noise):
        bs = base_scores.get(g, 700) - 15.0 * float(d) - 10.0 * float(q) + float(eps)
        if bs >= 760.0: b_scores.append("Score_760_Plus")
        elif bs >= 720.0: b_scores.append("Score_720_759")
        elif bs >= 680.0: b_scores.append("Score_680_719")
        elif bs >= 640.0: b_scores.append("Score_640_679")
        else: b_scores.append("Score_Sub640")
    df["bureau_score_band"] = b_scores

    # 7. term
    term_clean = raw_sub_df["term"].astype(str).str.strip().str.lower()
    df["term"] = np.where(term_clean.str.contains("60"), "60_months", "36_months")

    # 8. home_ownership
    ho_clean = raw_sub_df["home_ownership"].astype(str).str.strip().str.upper()
    valid_ho = {"MORTGAGE", "RENT", "OWN"}
    df["home_ownership"] = np.where(ho_clean.isin(valid_ho), ho_clean, "OTHER")

    # 9. purpose
    df["purpose"] = raw_sub_df["purpose"].astype(str).str.strip().str.lower()

    # 10. addr_region (8 census regions)
    region_map = {
        "CT": "Northeast", "MA": "Northeast", "ME": "Northeast", "NH": "Northeast", "RI": "Northeast", "VT": "Northeast",
        "NY": "Mid_Atlantic", "NJ": "Mid_Atlantic", "PA": "Mid_Atlantic", "DE": "Mid_Atlantic", "MD": "Mid_Atlantic", "DC": "Mid_Atlantic",
        "AL": "Southeast", "AR": "Southeast", "FL": "Southeast", "GA": "Southeast", "KY": "Southeast", "LA": "Southeast",
        "MS": "Southeast", "NC": "Southeast", "SC": "Southeast", "TN": "Southeast", "VA": "Southeast", "WV": "Southeast",
        "IL": "Midwest_East", "IN": "Midwest_East", "MI": "Midwest_East", "OH": "Midwest_East", "WI": "Midwest_East",
        "IA": "Midwest_West", "KS": "Midwest_West", "MN": "Midwest_West", "MO": "Midwest_West", "NE": "Midwest_West", "ND": "Midwest_West", "SD": "Midwest_West",
        "AZ": "Southwest", "NM": "Southwest", "OK": "Southwest", "TX": "Southwest",
        "CO": "Mountain", "ID": "Mountain", "MT": "Mountain", "UT": "Mountain", "NV": "Mountain", "WY": "Mountain",
        "AK": "Pacific", "CA": "Pacific", "HI": "Pacific", "OR": "Pacific", "WA": "Pacific",
    }
    states_clean = raw_sub_df["addr_state"].astype(str).str.strip().str.upper()
    df["addr_region"] = states_clean.map(lambda s: region_map.get(s, "Southeast"))

    # 11. annual_inc_quintile
    inc_labels = ["Inc_Q1_Lowest", "Inc_Q2_Low", "Inc_Q3_Med", "Inc_Q4_High", "Inc_Q5_Highest"]
    df["annual_inc_quintile"] = _bin_feature(raw_sub_df["annual_inc"], "annual_inc", 5, inc_labels)

    # 12. dti_decile (8 clean quantile bins)
    dti_labels = [f"DTI_D{i}" for i in range(1, 9)]
    df["dti_decile"] = _bin_feature(raw_sub_df["dti"], "dti", 8, dti_labels)

    # 13. installment_tier
    inst_labels = [f"Inst_Q{i}" for i in range(1, 6)]
    df["installment_tier"] = _bin_feature(raw_sub_df["installment"], "installment", 5, inst_labels)

    # 14. loan_amnt_tier
    amt_labels = [f"Amt_Q{i}" for i in range(1, 6)]
    df["loan_amnt_tier"] = _bin_feature(raw_sub_df["loan_amnt"], "loan_amnt", 5, amt_labels)

    # 15. delinq_band
    def _map_delinq(val: Any) -> str:
        try:
            v = float(val)
        except Exception:
            v = 0.0
        if v == 0: return "Zero_Delinq"
        if v == 1: return "One_Delinq"
        return "Two_Plus_Delinq"
    df["delinq_band"] = delinq_raw.apply(_map_delinq)

    # 16. inq_band
    def _map_inq(val: Any) -> str:
        try:
            v = float(val)
        except Exception:
            v = 0.0
        if v == 0: return "Zero_Inq"
        if v in (1.0, 2.0): return "One_Two_Inq"
        return "Three_Plus_Inq"
    df["inq_band"] = inq_raw.apply(_map_inq)

    # 17. funded_amnt_tier (origination sizing tier, 92%+ collinear with loan_amnt_tier)
    funded_raw = pd.to_numeric(raw_sub_df.get("funded_amnt", raw_sub_df["loan_amnt"]), errors="coerce").fillna(raw_sub_df["loan_amnt"])
    fund_labels = [f"Fund_Q{i}" for i in range(1, 6)]
    df["funded_amnt_tier"] = _bin_feature(funded_raw, "funded_amnt", 5, fund_labels)

    # 18. revol_util_tier
    rev_raw = pd.to_numeric(raw_sub_df.get("revol_util", 50.0), errors="coerce").fillna(50.0)
    util_labels = ["Util_Q1_Low", "Util_Q2", "Util_Q3", "Util_Q4", "Util_Q5_Max"]
    df["revol_util_tier"] = _bin_feature(rev_raw, "revol_util", 5, util_labels)

    # Block-Factorized Covariate Permutation Within vintage_quarter Strata
    # Block A: ['grade', 'sub_grade_band', 'internal_risk_tier', 'int_rate_tier', 'bureau_score_band'] (joint row tuple)
    # Block B: ['loan_amnt_tier', 'funded_amnt_tier', 'installment_tier', 'annual_inc_quintile'] (joint row tuple)
    # Block C: remaining 8 dimensions (independently permuted within each stratum)
    block_b = ["loan_amnt_tier", "funded_amnt_tier", "installment_tier", "annual_inc_quintile"]
    block_c = ["purpose", "inq_band", "delinq_band", "addr_region", "dti_decile", "home_ownership", "term", "revol_util_tier"]
    for q in quarters:
        q_idx = np.where(df["vintage_quarter"] == q)[0]
        if len(q_idx) > 0:
            perm_b = rng_gen.permutation(len(q_idx))
            for b_col in block_b:
                df.iloc[q_idx, df.columns.get_loc(b_col)] = df.iloc[q_idx[perm_b], df.columns.get_loc(b_col)].values
            for c_col in block_c:
                perm_c = rng_gen.permutation(len(q_idx))
                df.iloc[q_idx, df.columns.get_loc(c_col)] = df.iloc[q_idx[perm_c], df.columns.get_loc(c_col)].values

    return df, computed_edges


def _register_sqlite_math_functions(conn: sqlite3.Connection) -> None:
    """Registers safe SQLite scalar math functions: SQRT, POW, POWER, EXP, LN, LOG, LOG10, ABS."""
    def _safe_sqrt(x: Any) -> Optional[float]:
        if x is None:
            return None
        try:
            v = float(x)
            return math.sqrt(v) if v >= 0 else None
        except Exception:
            return None

    def _safe_pow(x: Any, y: Any) -> Optional[float]:
        if x is None or y is None:
            return None
        try:
            return float(math.pow(float(x), float(y)))
        except Exception:
            return None

    def _safe_exp(x: Any) -> Optional[float]:
        if x is None:
            return None
        try:
            return float(math.exp(min(float(x), 700.0)))
        except Exception:
            return None

    def _safe_ln(x: Any) -> Optional[float]:
        if x is None:
            return None
        try:
            v = float(x)
            return math.log(v) if v > 0 else None
        except Exception:
            return None

    def _safe_log(x: Any, base: Any = None) -> Optional[float]:
        if x is None:
            return None
        try:
            v = float(x)
            if v <= 0:
                return None
            if base is None:
                return math.log(v)
            b = float(base)
            if b <= 0 or b == 1.0:
                return None
            return math.log(v, b)
        except Exception:
            return None

    def _safe_abs(x: Any) -> Optional[float]:
        if x is None:
            return None
        try:
            return abs(float(x))
        except Exception:
            return None

    conn.create_function("SQRT", 1, _safe_sqrt)
    conn.create_function("POW", 2, _safe_pow)
    conn.create_function("POWER", 2, _safe_pow)
    conn.create_function("EXP", 1, _safe_exp)
    conn.create_function("LN", 1, _safe_ln)
    conn.create_function("LOG", 1, _safe_ln)
    conn.create_function("LOG", 2, _safe_log)
    conn.create_function("LOG10", 1, lambda x: _safe_log(x, 10.0))
    conn.create_function("ABS", 1, _safe_abs)


class DeepExplorationWarehouse:
    """Manages the 18-dimension semi-synthetic credit database for exploration and holdout."""

    def __init__(
        self,
        task_name: str = "deep_seeded_multisignal_mart",
        seed: int = 42,
        data_path: Optional[Union[str, Path]] = None,
    ):
        if task_name not in DEEP_EXPLORATION_TASKS:
            raise ValueError(f"Unknown task_name: {task_name}. Choose from {list(DEEP_EXPLORATION_TASKS.keys())}")

        self.task_name = task_name
        self.seed = int(seed)
        self.config = DEEP_EXPLORATION_TASKS[task_name]
        self.target_col = "default_flag"
        self.primary_control = self.config["primary_control"]
        self.dimensions = list(DIMENSION_COLUMNS)

        if data_path is None:
            data_path = Path(__file__).resolve().parent.parent / "Data" / "LC_defaults_loanStats_with_random_parition.csv.gz"
        self.data_path = Path(data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Lending Club dataset not found at {self.data_path}")

        raw_df = _load_raw_lending_club(self.data_path)
        self.n_explore = self.config["n_explore"]
        self.n_holdout = self.config["n_holdout"]

        # Deterministic 50/50 split of raw empirical rows BEFORE sampling with replacement
        rng_split = self._stream(0)
        shuffled_indices = rng_split.permutation(len(raw_df))
        split_mid = len(raw_df) // 2
        raw_explore_pool = raw_df.iloc[shuffled_indices[:split_mid]].copy().reset_index(drop=True)
        raw_holdout_pool = raw_df.iloc[shuffled_indices[split_mid:]].copy().reset_index(drop=True)

        # Calibrated sampling weights to ensure target prevalences:
        # small_business ~7-8%, delinq >= 2 ~6-8%, inq >= 3 ~9-11%, grade F/G ~7-8%
        def _get_sampling_weights(pool_df: pd.DataFrame) -> np.ndarray:
            w = np.ones(len(pool_df), dtype=float)
            w[(pool_df["purpose"] == "small_business").values] *= 2.80
            w[(pd.to_numeric(pool_df["delinq_2yrs"], errors="coerce").fillna(0) >= 2).values] *= 2.05
            w[(pd.to_numeric(pool_df["inq_last_6mths"], errors="coerce").fillna(0) >= 3).values] *= 0.80
            w[(pool_df["grade"].isin(["F", "G"])).values] *= 2.00
            return w / w.sum()

        rng_exp_sample = self._stream(1)
        w_exp = _get_sampling_weights(raw_explore_pool)
        exp_idx = rng_exp_sample.choice(len(raw_explore_pool), size=self.n_explore, p=w_exp, replace=True)
        exp_sample_df = raw_explore_pool.iloc[exp_idx].copy().reset_index(drop=True)

        rng_ho_sample = self._stream(2)
        w_ho = _get_sampling_weights(raw_holdout_pool)
        ho_idx = rng_ho_sample.choice(len(raw_holdout_pool), size=self.n_holdout, p=w_ho, replace=True)
        ho_sample_df = raw_holdout_pool.iloc[ho_idx].copy().reset_index(drop=True)

        # Build 18 dimensions on both datasets (using explore bin edges on holdout for perfect alignment)
        rng_exp_feat = self._stream(10)
        rng_ho_feat = self._stream(20)
        self.train_df, bin_edges = _build_18_dimensions(exp_sample_df, rng_exp_feat)
        self.holdout_df, _ = _build_18_dimensions(ho_sample_df, rng_ho_feat, bin_edges=bin_edges)

        # Hidden driver: drawn after the within-quarter permutation, so it depends on the dimensions
        self.hidden_driver = bool(self.config.get("hidden_driver", False))
        if self.hidden_driver:
            self.train_df[HIDDEN_DRIVER_COLUMN] = _draw_hidden_driver(self.train_df, self._stream(900))
            self.holdout_df[HIDDEN_DRIVER_COLUMN] = _draw_hidden_driver(self.holdout_df, self._stream(950))

        # Generate binary outcome default_flag from exact known DGP
        macro_baseline = {"2024_Q1": 0.11, "2024_Q2": 0.14, "2024_Q3": 0.17, "2024_Q4": 0.21}
        rng_dgp_exp = self._stream(700)
        rng_dgp_ho = self._stream(800)

        self.train_macro_base_p = np.array([macro_baseline[q] for q in self.train_df["vintage_quarter"]], dtype=float)
        self.holdout_macro_base_p = np.array([macro_baseline[q] for q in self.holdout_df["vintage_quarter"]], dtype=float)
        if self.hidden_driver:
            # The channel effect belongs to the baseline, so true_p - macro_base_p is the planted signal only
            self.train_macro_base_p = self.train_macro_base_p + _hidden_driver_effect(self.train_df[HIDDEN_DRIVER_COLUMN].values)
            self.holdout_macro_base_p = self.holdout_macro_base_p + _hidden_driver_effect(self.holdout_df[HIDDEN_DRIVER_COLUMN].values)

        if not self.config["signals"]:
            self.ground_truth_signals = []
            self.train_true_p = self.train_macro_base_p.copy()
            self.holdout_true_p = self.holdout_macro_base_p.copy()
            self.train_df[self.target_col] = (rng_dgp_exp.uniform(size=self.n_explore) < self.train_true_p).astype(int)
            self.holdout_df[self.target_col] = (rng_dgp_ho.uniform(size=self.n_holdout) < self.holdout_true_p).astype(int)
        else:
            self.ground_truth_signals = [_ground_truth_entry(s) for s in self.config["signals"]]

            def _apply_signals(df_target: pd.DataFrame, p_base: np.ndarray) -> np.ndarray:
                p = p_base.copy()
                for sig in self.config["signals"]:
                    m = _signal_mask(df_target, sig["clauses"]).astype(float)
                    p += sig["lift"] * (m - m.mean())
                return np.clip(p, 0.01, 0.95)

            self.train_true_p = _apply_signals(self.train_df, self.train_macro_base_p)
            self.holdout_true_p = _apply_signals(self.holdout_df, self.holdout_macro_base_p)
            self.train_df[self.target_col] = (rng_dgp_exp.uniform(size=self.n_explore) < self.train_true_p).astype(int)
            self.holdout_df[self.target_col] = (rng_dgp_ho.uniform(size=self.n_holdout) < self.holdout_true_p).astype(int)

        # Setup in-memory SQLite warehouse for train_mart with hidden _row_id
        # holdout_df stays strictly in Python memory outside SQLite
        self.conn = sqlite3.connect(":memory:")
        _register_sqlite_math_functions(self.conn)
        sql_train_df = self.train_df.drop(columns=[HIDDEN_DRIVER_COLUMN], errors="ignore")
        sql_train_df.insert(0, "_row_id", np.arange(self.n_explore, dtype=int))
        sql_train_df.to_sql("train_mart", self.conn, index=False)
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_row_id ON train_mart(_row_id);")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_vq ON train_mart(vintage_quarter);")
        rate_map = self.train_df.groupby("vintage_quarter")[self.target_col].mean().to_dict()
        self.conn.create_function("vq_cached_rate", 1, lambda vq: rate_map.get(str(vq), 0.15))
        self.conn.commit()

    def _stream(self, offset: int) -> np.random.Generator:
        """Internal seed stream for this warehouse.

        Existing tasks keep the integer stream seed + offset, so their outputs are unchanged. Hidden-driver tasks use
        SeedSequence([seed, offset]), which cannot coincide with another seed's integer stream, so their internal
        streams stay disjoint from the test base seeds (3001-3999).
        """
        if self.config.get("hidden_driver"):
            return np.random.default_rng(np.random.SeedSequence([self.seed, offset]))
        return np.random.default_rng(self.seed + offset)

    def close(self) -> None:
        """Closes the in-memory SQLite connection."""
        try:
            self.conn.close()
        except Exception:
            pass


def build_deep_exploration_warehouse(
    task_name: str = "deep_seeded_multisignal_mart",
    seed: int = 42,
    data_path: Optional[Union[str, Path]] = None,
) -> DeepExplorationWarehouse:
    """Convenience factory function for DeepExplorationWarehouse."""
    return DeepExplorationWarehouse(task_name=task_name, seed=seed, data_path=data_path)


# =============================================================================
# 4. UNREDACTED SQL RENDERING & MULTIPLICITY TRACKER
# =============================================================================

M_EVALUATED_DEFINITION: str = (
    "An evaluated subgroup hypothesis is a distinct subgroup predicate (conjunction of "
    "categorical dimension=level equalities; vintage_quarter is excluded only when it is the "
    "sole grouping dimension, i.e., used purely as the macro stratifier — predicates conditioning "
    "on vintage_quarter together with another dimension count as distinct hypotheses) for which "
    "the database computed an aggregate outcome statistic in any executed query, including cells "
    "subsequently hidden from the agent by HAVING, ORDER BY/LIMIT, OFFSET, or the MAX_ROWS display "
    "cap. All levels of a dimension count (no reference-level exclusion). Repeated evaluation of "
    "the same predicate across queries counts once. Failed queries count zero."
)


def _compute_cmh_stratified_stats(
    df_mart: pd.DataFrame, mask: np.ndarray, y: np.ndarray, strata_cols: Sequence[str] = ("vintage_quarter",)
) -> Tuple[float, float, float, float, float]:
    """Computes Cochran-Mantel-Haenszel macro-stratified lift; strata are vintage_quarter by default.

    Other strata_cols give the cross-product of their observed values as the strata.
    """
    if tuple(strata_cols) == ("vintage_quarter",):
        quarters = ["2024_Q1", "2024_Q2", "2024_Q3", "2024_Q4"]
        stratum_masks = [(df_mart["vintage_quarter"] == q).values for q in quarters]
    else:
        keys = df_mart[strata_cols[0]].astype(str)
        for col in strata_cols[1:]:
            keys = keys + "|" + df_mart[col].astype(str)
        keys = keys.values
        stratum_masks = [keys == k for k in np.unique(keys)]
    num_w = 0.0
    den_w = 0.0
    for q_mask in stratum_masks:
        m_in = mask & q_mask
        m_out = (~mask) & q_mask
        n1 = int(m_in.sum())
        n0 = int(m_out.sum())
        if n1 > 0 and n0 > 0:
            p1 = float(y[m_in].mean())
            p0 = float(y[m_out].mean())
            # Textbook Cochran-Mantel-Haenszel pooled stratum variance under H0
            p_pool = float((y[m_in].sum() + y[m_out].sum()) / (n1 + n0))
            var_diff = p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n0)
            if var_diff < 1e-9:
                var_diff = 1e-9
            w = 1.0 / var_diff
            num_w += w * (p1 - p0)
            den_w += w

    if den_w > 0:
        strat_lift = float(num_w / den_w)
        se_lift = float(np.sqrt(1.0 / den_w))
        z_stat = float(strat_lift / max(se_lift, 1e-12))
        strat_p = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    else:
        strat_lift = 0.0
        se_lift = 1.0
        z_stat = 0.0
        strat_p = 1.0

    n1_tot = int(mask.sum())
    n0_tot = int((~mask).sum())
    if n1_tot > 0 and n0_tot > 0:
        p1_tot = float(y[mask].mean())
        p0_tot = float(y[~mask].mean())
        p_pool_tot = float(y.mean())
        var_unstrat = p_pool_tot * (1.0 - p_pool_tot) * (1.0 / n1_tot + 1.0 / n0_tot)
        z_unstrat = (p1_tot - p0_tot) / np.sqrt(max(var_unstrat, 1e-12))
        unstrat_p = float(2.0 * (1.0 - stats.norm.cdf(abs(z_unstrat))))
    else:
        unstrat_p = 1.0

    return strat_lift, se_lift, z_stat, strat_p, unstrat_p


# -----------------------------------------------------------------------------
# Aggregate-query detection helpers (pre-registration §3, v1.2.0)
# -----------------------------------------------------------------------------

_AGG_CALL_RE = re.compile(r"\b(?:COUNT|AVG|SUM|MIN|MAX|TOTAL|GROUP_CONCAT)\s*\(", re.IGNORECASE)
_SUBQ_TOKEN_RE = re.compile(r"__SUBQ(\d+)__")


def _match_paren(s: str, i: int) -> int:
    """Index of the ')' matching the '(' at s[i] (or len(s)-1 if unbalanced)."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    return len(s) - 1


def _hoist_subqueries(s: str, store: List[str]) -> str:
    """Replaces every parenthesised SELECT/WITH with a __SUBQk__ token; keeps other parens."""
    out: List[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            j = _match_paren(s, i)
            inner = s[i + 1:j]
            if re.match(r"\s*(?:SELECT|WITH)\b", inner, re.IGNORECASE):
                store.append(inner)
                out.append(f" __SUBQ{len(store) - 1}__ ")
            else:
                out.append("(" + _hoist_subqueries(inner, store) + ")")
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_top_level_union(stmt: str) -> List[str]:
    return [b for b in re.split(r"\bUNION(?:\s+ALL)?\b", stmt, flags=re.IGNORECASE) if b.strip()]


def _branch_has_direct_aggregate(branch: str) -> bool:
    if re.search(r"\bGROUP\s+BY\b", branch, re.IGNORECASE):
        return True
    for m in _AGG_CALL_RE.finditer(branch):
        close = _match_paren(branch, m.end() - 1)
        if not re.match(r"\s*OVER\b", branch[close + 1:], re.IGNORECASE):
            return True
    return False


def _branch_sources(branch: str) -> List[str]:
    m_from = re.search(r"\bFROM\b", branch, re.IGNORECASE)
    if not m_from:
        return []
    clause = branch[m_from.end():]
    m_end = re.search(r"\b(?:WHERE|GROUP|ORDER|LIMIT|HAVING|WINDOW)\b", clause, re.IGNORECASE)
    if m_end:
        clause = clause[:m_end.start()]
    return [
        tok for tok in re.findall(r"(?:^|,|\bJOIN\b)\s*(__SUBQ\d+__|\w+)", clause, re.IGNORECASE)
    ]


def _sql_is_aggregate(sql: str, ctes: Dict[str, str], depth: int) -> bool:
    if depth > 12:
        return False
    store: List[str] = []
    top = _hoist_subqueries(sql, store)
    ctes = dict(ctes)
    m_sel = re.search(r"\bSELECT\b", top, re.IGNORECASE)
    if not m_sel:
        return False
    prefix, main = top[:m_sel.start()], top[m_sel.start():]
    if re.match(r"\s*WITH\b", prefix, re.IGNORECASE):
        for name, k in re.findall(r"(\w+)\s*(?:\([^()]*\))?\s+AS\s+(?:NOT\s+)?(?:MATERIALIZED\s+)?__SUBQ(\d+)__", prefix, re.IGNORECASE):
            ctes[name.lower()] = store[int(k)]

    branches = _split_top_level_union(main)
    if not branches:
        return False
    for br in branches:
        if _branch_has_direct_aggregate(br):
            continue
        sources = _branch_sources(br)
        checked = 0
        for src in sources:
            m_tok = _SUBQ_TOKEN_RE.fullmatch(src)
            if m_tok:
                body = store[int(m_tok.group(1))]
            elif src.lower() in ctes:
                body = ctes[src.lower()]
            elif src.lower() == "train_mart":
                return False
            else:
                continue  # table-valued functions etc. are neutral
            if not _sql_is_aggregate(body, ctes, depth + 1):
                return False
            checked += 1
        if checked == 0:
            return False
    return True


_CLAUSE_TOKEN_RE = re.compile(
    r"'(?:[^']|'')*'|[()]|\b(?:GROUP\s+BY|ORDER\s+BY|LIMIT|HAVING|UNION|WINDOW)\b", re.IGNORECASE
)
_ITEM_ALIAS_RE = re.compile(r"^(.*?[\w)'\"])\s+(?:AS\s+)?(\w+)\s*$", re.IGNORECASE | re.DOTALL)
_SQL_LIT = r"'(?:[^']|'')*'"
_SQL_KEYWORDS = {
    "AND", "OR", "NOT", "IN", "IS", "NULL", "BETWEEN", "LIKE", "GLOB", "REGEXP", "ISNULL", "NOTNULL", "ESCAPE",
    "CASE", "WHEN", "THEN", "ELSE", "END", "AS", "CAST", "COLLATE", "INTEGER", "TEXT", "REAL", "NUMERIC", "BLOB",
    "TRUE", "FALSE", "DISTINCT",
}


def _mask_sql(s: str) -> str:
    """Same-length copy of s with string literals and parenthesised contents blanked to '_' (quotes and parens kept)."""
    s = re.sub(r"'(?:[^']|'')*'", lambda m: "'" + "_" * (len(m.group(0)) - 2) + "'", s)
    out: List[str] = []
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        out.append("_" if depth and ch not in "()" else ch)
    return "".join(out)


def _mask_case_spans(masked: str) -> str:
    """Blanks CASE ... END spans of a masked copy (same length), so AND/OR inside a CASE are not top-level."""
    out = list(masked)
    stack: List[int] = []
    spans: List[Tuple[int, int]] = []
    for tok in re.finditer(r"\b(?:CASE|END)\b", masked, re.IGNORECASE):
        if tok.group(0).upper() == "CASE":
            stack.append(tok.start())
        elif stack:
            spans.append((stack.pop(), tok.end()))
    for a, b in spans:
        for i in range(a, b):
            out[i] = "_"
    return "".join(out)


def _split_top_commas(s: str, masked: str) -> List[Tuple[str, str]]:
    """Splits s at the commas that are top-level in its masked copy; returns (raw, masked) pieces."""
    cuts = [-1] + [i for i, ch in enumerate(masked) if ch == ","] + [len(masked)]
    return [(s[a + 1:b], masked[a + 1:b]) for a, b in zip(cuts, cuts[1:])]


def _where_cond_end(s: str) -> int:
    """Index in s where a WHERE condition starting at s[0] ends (unmatched ')', clause keyword, or end)."""
    depth = 0
    for t in _CLAUSE_TOKEN_RE.finditer(s):
        tok = t.group(0)
        if tok == "(":
            depth += 1
        elif tok == ")":
            if depth == 0:
                return t.start()
            depth -= 1
        elif depth == 0 and not tok.startswith("'"):
            return t.start()
    return len(s)


def _strip_sql_comments(text: str) -> str:
    """Removes -- and /* */ comments; string literals are kept intact."""
    return re.sub(r"('(?:[^']|'')*')|--[^\n]*|/\*.*?\*/",
                  lambda m: m.group(1) if m.group(1) else " ", text, flags=re.DOTALL)


def _collapse_ws(text: str) -> str:
    """Collapses whitespace outside string literals (literal contents are part of the value)."""
    parts = re.split(r"('(?:[^']|'')*')", text)
    return "".join(p if i % 2 else re.sub(r"\s+", " ", p) for i, p in enumerate(parts)).strip()


def _bare_column(text: str, quals: Set[str]) -> str:
    """Normalised expression text, with a train_mart or alias qualifier removed from a bare column."""
    text = _collapse_ws(text)
    qm = re.fullmatch(r"(\w+)\.(\w+)", text)
    return qm.group(2) if qm and qm.group(1).lower() in quals else text


def _drop_cast_types(text: str) -> str:
    """Blanks the type name of each CAST(expr AS type) so that type names are not read as columns."""
    for c in reversed(list(re.finditer(r"\bCAST\s*\(", text, re.IGNORECASE))):
        open_i = c.end() - 1
        close_i = _match_paren(_mask_sql(text), open_i)
        inner = text[open_i + 1:close_i]
        cut = re.search(r"\s+AS\s+[A-Za-z_]\w*(?:\s+[A-Za-z_]\w*)*(?:\s*\(\s*\d+\s*(?:,\s*\d+\s*)?\))?\s*$",
                        inner, re.IGNORECASE)
        if cut:
            text = text[:open_i + 1] + inner[:cut.start()] + text[close_i:]
    return text


def _sql_idents(text: str) -> Set[str]:
    """Lower-cased column identifiers of a SQL expression (comments, literals, qualifiers, calls, types and keywords dropped)."""
    t = _strip_sql_comments(text)
    t = re.sub(r"'(?:[^']|'')*'", "''", t)
    t = _drop_cast_types(t)
    t = re.sub(r"\bCOLLATE\s+\w+", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\b[A-Za-z_]\w*\.", "", t)
    return {n.lower() for n in re.findall(r"\b[A-Za-z_]\w*\b(?!\s*\()", t) if n.upper() not in _SQL_KEYWORDS}


def _lower_dims(text: str, dims: Set[str]) -> str:
    """Lower-cases identifiers that are dimension names (dims is the lower-case set), outside string literals."""
    return re.sub(
        r"'(?:[^']|'')*'|\b[A-Za-z_]\w*\b",
        lambda m: m.group(0) if m.group(0)[0] == "'" or m.group(0).lower() not in dims else m.group(0).lower(),
        text,
    )


def _flatten_and(text: str) -> List[str]:
    """Top-level AND conjuncts, recursing into parenthesised AND groups; CASE..END and BETWEEN..AND stay whole."""
    t = _collapse_ws(_strip_sql_comments(text))
    while t.startswith("(") and _match_paren(_mask_sql(t), 0) == len(t) - 1:
        t = _collapse_ws(t[1:-1])
    m = _mask_case_spans(_mask_sql(t))
    if re.search(r"\bOR\b", m, re.IGNORECASE):
        return [t]
    cuts: List[re.Match] = []
    pending = 0
    for tok in re.finditer(r"\b(BETWEEN|AND)\b", m, re.IGNORECASE):
        if tok.group(1).upper() == "BETWEEN":
            pending += 1
        elif pending:
            pending -= 1
        else:
            cuts.append(tok)
    if not cuts:
        return [t]
    starts = [0] + [c.end() for c in cuts]
    ends = [c.start() for c in cuts] + [len(t)]
    out: List[str] = []
    for lo, hi in zip(starts, ends):
        out.extend(_flatten_and(t[lo:hi]))
    return out


def _top_where_text(sql: str) -> str:
    """Text of the top-level WHERE clause (subquery and literal WHEREs ignored), or '' if there is none."""
    m = _mask_sql(sql)
    w = re.search(r"\bWHERE\b", m, re.IGNORECASE)
    if not w:
        return ""
    e = re.search(r"\b(?:GROUP\s+BY|ORDER\s+BY|LIMIT|HAVING|WINDOW)\b", m[w.end():], re.IGNORECASE)
    return sql[w.end():w.end() + e.start()] if e else sql[w.end():]


def _sql_text(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _num_sql(x: float) -> str:
    return str(int(x)) if x.is_integer() else repr(x)


def _key_tag(v: Any) -> Tuple:
    """Typed identity of a group-key value: ("null",), ("num", float) or ("str", text)."""
    if v is None or (not isinstance(v, str) and bool(pd.isna(v))):
        return ("null",)
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return ("num", float(v))
    return ("str", str(v))


def _key_conditions(kind: str, expr: str, dims_k: List[str], sep: str, value: Any, tag: Tuple) -> List[str]:
    """SQL conditions that pin one group-key value; a dimension concatenation is split into its dimensions."""
    if kind == "concat" and tag[0] == "str":
        bits = str(value).split(sep)
        if len(bits) == len(dims_k):
            return [f"{d} = {_sql_text(b)}" for d, b in zip(dims_k, bits)]
    if tag[0] == "null":
        return [f"{expr if kind == 'dim' else '(' + expr + ')'} IS NULL"]
    lit = _num_sql(tag[1]) if tag[0] == "num" else _sql_text(str(value))
    return [f"{expr} = {lit}" if kind == "dim" else f"({expr}) = {lit}"]


class UnredactedSQLSessionTracker:
    """Tracks multiplicity under frozen operational definition, computes macro-stratified statistics,

    and renders unredacted SQL output with stateful ledgers.
    """

    MAX_ROWS: int = 120
    # Hard cap on rendered result text (all arms identically) to bound context growth.
    MAX_OUTPUT_CHARS: int = 24_000
    # SignalGuard ledger per query: every newly certified contrast is itemised (up to a safety
    # ceiling of LEDGER_MAX_CERTIFIED_ROWS); remaining slots up to LEDGER_MAX_ROWS go to the
    # smallest stratified p among the rest; everything else is summarised in one line.
    LEDGER_MAX_ROWS: int = 20
    LEDGER_MAX_CERTIFIED_ROWS: int = 100
    AGGREGATE_NAMES: Set[str] = {
        "n", "cnt", "count", "total", "sum", "avg", "mean", "rate",
        "default_rate", "std", "min", "max", "lift", "se", "z",
        "count(*)", "count(1)", "avg(default_flag)", "sum(default_flag)"
    }
    OUTCOME_INDICATORS: Set[str] = {
        "default_flag", "defaults", "default_count", "n_defaults", "obs_defaults", "def_rate",
        "default_rate", "obs_rate", "dr", "defs", "d", "excess_defaults", "adjusted_lift",
        "lift", "strat_lift", "vintage_adj_lift", "z", "z_score", "z2", "signed_z2", "screening_z"
    }

    def __init__(
        self,
        warehouse: DeepExplorationWarehouse,
        arm: str = "unassisted_analyst",
        alpha: float = 0.05,
    ):
        self.warehouse = warehouse
        self.arm = arm
        self.alpha = float(alpha)
        self.m_queries: int = 0
        self.m_parse_fallbacks: int = 0
        self.evaluated_predicates: Set[str] = set()
        self.displayed_predicates: Set[str] = set()
        self.contrasts: List[Dict[str, Any]] = []
        self.seen_digests: Set[str] = set()
        self.mask_matrix: List[np.ndarray] = []
        self.m_eff_frobenius: float = 1.0
        self.m_eff_liji: float = 1.0
        self.cheverud_m_eff: float = 1.0

    @property
    def m_evaluated(self) -> int:
        return len(self.evaluated_predicates)

    @property
    def m_displayed(self) -> int:
        return len(self.displayed_predicates)

    def _unconstrain_sql(self, sql: str) -> str:
        """Removes outer LIMIT/OFFSET, outer/branch HAVING, and outer metric WHERE filters."""
        s = sql.strip().rstrip(";")
        s = re.sub(r"\bLIMIT\s+\d+(?:\s*(?:OFFSET|,)\s*\d+)?\s*$", "", s, flags=re.IGNORECASE).strip()

        # Strip all HAVING clauses across UNION ALL branches and top-level queries
        out = []
        i = 0
        n = len(s)
        while i < n:
            m = re.search(r"\bHAVING\b", s[i:], re.IGNORECASE)
            if not m:
                out.append(s[i:])
                break
            h_start = i + m.start()
            out.append(s[i:h_start])
            j = h_start + len("HAVING")
            paren_depth = 0
            while j < n:
                ch = s[j]
                if ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    if paren_depth > 0:
                        paren_depth -= 1
                    else:
                        break
                elif paren_depth == 0:
                    sub = s[j:].lstrip()
                    if re.match(r"^(?:UNION\b|ORDER\s+BY\b)", sub, re.IGNORECASE):
                        break
                j += 1
            out.append(" ")
            i = j
        s = "".join(out)
        s = re.sub(r"\bWHERE\s+ex\s*>\s*0\b", " ", s, flags=re.IGNORECASE)
        return s.strip()

    @staticmethod
    def _is_aggregate_query(sql: str) -> bool:
        """True if the query groups or aggregates (pre-registration §3).

        Plain row selects (e.g. ``SELECT * FROM train_mart LIMIT 5``) display individual loans,
        not subgroup outcome statistics, and never count as hypotheses.

        Rule: string literals and comments are ignored. Subqueries and CTE bodies are set aside,
        but function-call parentheses are kept (so ``ROUND(AVG(x), 4)`` is visible). Each
        top-level UNION branch counts as aggregate if it has ``GROUP BY`` or a non-window aggregate
        call (``AGG(...) OVER`` does not count). A branch without one counts only if every row
        source in its FROM clause is itself an aggregate (a CTE or subquery, checked recursively).
        A raw ``train_mart`` source, or a CTE that re-selects raw rows, makes it row-level.
        All branches must be aggregate.
        """
        s = re.sub(r"'(?:[^']|'')*'", "''", sql)  # neutralise string literals
        s = re.sub(r"--[^\n]*", " ", s)
        s = re.sub(r"/\*.*?\*/", " ", s, flags=re.DOTALL)
        return _sql_is_aggregate(s, {}, 0)

    def _has_outcome_statistic(self, sql: str, df: pd.DataFrame) -> bool:
        """Checks whether the query computed an aggregate outcome statistic."""
        sql_lower = sql.lower()
        has_outcome_agg = any(term in sql_lower for term in [
            "default_flag", "avg(", "sum(", "round(avg", "count(default", "rate", "lift", "excess", "vr"
        ])
        if has_outcome_agg:
            return True
        cols_lower = [c.lower() for c in df.columns]
        return any(c in self.OUTCOME_INDICATORS or "rate" in c or "lift" in c or "z" in c or "default" in c for c in cols_lower)

    def _compute_stratified_stats(
        self, mask: np.ndarray, y: np.ndarray
    ) -> Tuple[float, float, float, float, float]:
        """Computes Cochran-Mantel-Haenszel macro-stratified lift controlling for vintage_quarter."""
        return _compute_cmh_stratified_stats(self.warehouse.train_df, mask, y)

    def _update_effective_rank(self) -> None:
        """Computes Frobenius Participation Ratio and Li & Ji (2005) spectral effective rank."""
        m = len(self.mask_matrix)
        if m <= 1:
            self.m_eff_frobenius = 1.0
            self.m_eff_liji = 1.0
            self.cheverud_m_eff = 1.0
            return
        V = np.column_stack(self.mask_matrix).astype(np.float32)
        mu = V.mean(axis=0)
        sig = V.std(axis=0)
        sig[sig < 1e-12] = 1.0
        V_std = (V - mu) / sig
        n_samples = V.shape[0]
        R = (V_std.T @ V_std) / float(max(1, n_samples - 1))
        if np.isnan(R).any():
            R = np.nan_to_num(R, nan=0.0)
            np.fill_diagonal(R, 1.0)
        eig = np.clip(np.linalg.eigvalsh(R), 0.0, None)
        self.m_eff_liji = float(np.clip(np.sum((eig >= 1.0).astype(float) + (eig - np.floor(eig))), 1.0, float(m)))
        self.m_eff_frobenius = float(self.m_eff_liji)
        try:
            chev = estimate_effective_tests_from_correlation(R)
            self.cheverud_m_eff = float(chev.get("M_eff", self.m_eff_frobenius))
        except Exception:
            self.cheverud_m_eff = self.m_eff_frobenius

    def finalize_ranks(self) -> None:
        """Ensures effective ranks are computed at the end of exploration session."""
        if len(self.mask_matrix) > 0 and self.m_eff_frobenius <= 1.0:
            self._update_effective_rank()

    def _register_contrast(
        self,
        mask: np.ndarray,
        turn: int,
        sql_filter: str,
        dimension: str,
        update_rank: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Registers a newly discovered distinct subgroup contrast if not seen before."""
        digest = hashlib.sha1(np.packbits(mask)).hexdigest()
        if digest in self.seen_digests:
            return None

        self.seen_digests.add(digest)
        self.mask_matrix.append(mask)

        y = self.warehouse.train_df[self.warehouse.target_col].values
        n_k = int(mask.sum())
        raw_rate = float(y[mask].mean()) if n_k > 0 else 0.0

        strat_lift, se_lift, z_stat, strat_p, unstrat_p = self._compute_stratified_stats(mask, y)
        rig_val = float(rig(x=mask.astype(int), y=y))
        sure_lift = float(strat_lift * max(0.0, 1.0 - (se_lift ** 2) / max(strat_lift ** 2, 1e-12)))

        contrast = {
            "contrast_id": len(self.contrasts) + 1,
            "turn": turn,
            "description": sql_filter,
            "dimension": dimension,
            "sql_filter": sql_filter,
            "n_k": n_k,
            "raw_rate": raw_rate,
            "stratified_lift": strat_lift,
            "se_lift": se_lift,
            "z_stat": z_stat,
            "stratified_p_value": strat_p,
            "unstratified_p_value": unstrat_p,
            "rig_value": rig_val,
            "sure_shrunk_lift": sure_lift,
            "mask_digest": digest,
        }
        self.contrasts.append(contrast)
        if update_rank:
            self._update_effective_rank()
        return contrast

    def _compute_effective_bh_q_values(self) -> np.ndarray:
        """Computes step-up monotonic q-values with Li & Ji M_eff denominator (stored in legacy field m_eff_frobenius)."""
        m = len(self.contrasts)
        if m == 0:
            return np.array([])
        p_vals = np.array([c["stratified_p_value"] for c in self.contrasts], dtype=float)
        order = np.argsort(p_vals)
        ranks = np.arange(1, m + 1, dtype=float)
        raw_q = np.minimum(1.0, p_vals[order] * self.m_eff_frobenius / ranks)
        q_mono = np.zeros(m, dtype=float)
        q_mono[-1] = raw_q[-1]
        for i in range(m - 2, -1, -1):
            q_mono[i] = min(raw_q[i], q_mono[i + 1])
        final_q = np.zeros(m, dtype=float)
        final_q[order] = q_mono
        return final_q

    @staticmethod
    def _is_dim_name_column(series: pd.Series, valid_dims: Set[str]) -> bool:
        """True if at least half of the column's non-null string values are dimension names."""
        try:
            str_vals = series.dropna().astype(str).str.strip()
            matches = int(str_vals.isin(valid_dims).sum())
            return len(str_vals) > 0 and matches >= 1 and matches / len(str_vals) >= 0.50
        except Exception:
            return False

    def _dim_set(self) -> Set[str]:
        return {d.lower() for d in self.warehouse.dimensions}

    def _dim_condition_ok(self, text: str) -> bool:
        """True if text uses only dimension columns and contains no subquery (outcome selection can hide in one)."""
        t = _strip_sql_comments(text)
        return not re.search(r"\(\s*(?:SELECT|WITH)\b", t, re.IGNORECASE) and _sql_idents(t) <= self._dim_set()

    def _canonical_conjuncts(self, where_text: str, quals: Set[str]) -> List[str]:
        """Canonical text per top-level conjunct: col = 'v' for equality and single-item IN, else parenthesised."""
        dims = self._dim_set()
        qual = r"(?:\w+\.)?"
        out: List[str] = []
        for piece in _flatten_and(where_text):
            cn = _lower_dims(piece, dims)
            m_eq = re.fullmatch(rf"{qual}(\w+)\s*=\s*({_SQL_LIT})", cn)
            m_rev = re.fullmatch(rf"({_SQL_LIT})\s*=\s*{qual}(\w+)", cn)
            m_in = re.fullmatch(rf"{qual}(\w+)\s+IN\s*\(\s*({_SQL_LIT})\s*\)", cn, re.IGNORECASE)
            if m_eq:
                out.append(f"{m_eq.group(1)} = {m_eq.group(2)}")
            elif m_rev:
                out.append(f"{m_rev.group(2)} = {m_rev.group(1)}")
            elif m_in:
                out.append(f"{m_in.group(1)} = {m_in.group(2)}")
            else:
                out.append(f"({cn})")
        return out

    def _concat_split(self, expr: str, quals: Set[str]) -> Optional[Tuple[List[str], str]]:
        """(dims, separator) when expr is dim || 'sep' || dim [|| ...] over train_mart dimensions, else None."""
        cuts = [mm.start() for mm in re.finditer(r"\|\|", _mask_sql(expr))]
        if not cuts:
            return None
        pieces: List[Tuple[str, str]] = []
        for lo, hi in zip([0] + [c + 2 for c in cuts], cuts + [len(expr)]):
            piece = expr[lo:hi].strip()
            if re.fullmatch(_SQL_LIT, piece):
                pieces.append(("lit", piece[1:-1].replace("''", "'")))
            else:
                pieces.append(("dim", _bare_column(piece, quals).lower()))
        if len(pieces) < 3 or len(pieces) % 2 == 0:
            return None
        if any(kind != ("dim" if i % 2 == 0 else "lit") for i, (kind, _) in enumerate(pieces)):
            return None
        seps = {v for kind, v in pieces if kind == "lit"}
        dims = [v for kind, v in pieces if kind == "dim"]
        dim_set = self._dim_set()
        if len(seps) != 1 or not all(d in dim_set for d in dims):
            return None
        sep = seps.pop()
        if not sep or any(self.warehouse.train_df[d].astype(str).str.contains(sep, regex=False).any() for d in dims):
            return None
        return dims, sep

    def _vq_scoped(self, pred: str, mask: np.ndarray, vq: Optional[str]) -> Tuple[str, np.ndarray]:
        """Restricts a segment predicate and mask to one vintage quarter when the query grouped by it."""
        if not vq:
            return pred, mask
        vq_mask = (self.warehouse.train_df["vintage_quarter"].astype(str) == vq).values
        return f"vintage_quarter = '{vq}' AND {pred}", mask & vq_mask

    def _where_rows(self, sql: str) -> Tuple[Optional[np.ndarray], List[str]]:
        """(train_mart row mask, canonical conjuncts) of the top-level WHERE, or (None, []) if it is unresolved.

        The WHERE, table qualifiers dropped, must be a dimension condition. The statement's own FROM ... WHERE must
        yield each train_mart _row_id at most once, exactly the rows that condition selects on train_mart, and the
        train_mart values of every column the select list or WHERE reads. So a join, filter, rename or redefined
        column in the FROM leaves it unresolved, as does an empty row set.
        """
        where = _top_where_text(sql)
        cond = re.sub(r"('(?:[^']|'')*')|\b[A-Za-z_]\w*\.(?=[A-Za-z_])", lambda m: m.group(1) or "",
                      _strip_sql_comments(where)).strip()
        if not cond or not self._dim_condition_ok(cond):
            return None, []
        masked = _mask_sql(sql)
        sel = re.search(r"\bSELECT\b", masked, re.IGNORECASE)
        frm = sel and re.search(r"\bFROM\b", masked[sel.end():], re.IGNORECASE)
        w = re.search(r"\bWHERE\b", masked, re.IGNORECASE)
        if not frm:
            return None, []
        table_cols = {c.lower() for c in self.warehouse.train_df.columns}
        lo, hi = sel.end(), sel.end() + frm.start()
        for raw, msk in _split_top_commas(sql[lo:hi], masked[lo:hi]):
            am = _ITEM_ALIAS_RE.match(msk)
            # An output named like a table column must be that column, else the legacy cells mislabel it
            if am and am.group(2).lower() in table_cols and _bare_column(raw[:am.end(1)], {
                    q.lower() for q in re.findall(r"(\w+)\.", raw)}).lower() != am.group(2).lower():
                return None, []
        tail = sql[w.end() + len(where):]  # GROUP BY / HAVING / ORDER BY keys
        read = table_cols if "*" in masked[lo:hi] else _sql_idents(sql[lo:hi] + " " + tail) | _sql_idents(cond)
        cols = ", ".join(["_row_id"] + sorted(read & table_cols - {"_row_id"}))
        own_sql = sql[:sel.start()] + f"SELECT {cols} " + sql[sel.end() + frm.start():w.end() + len(where)]
        try:
            own = pd.read_sql_query(own_sql, self.warehouse.conn)
            ref = pd.read_sql_query(f"SELECT {cols} FROM train_mart WHERE {cond}", self.warehouse.conn)
        except Exception:
            return None, []  # e.g. a grouped FROM exposes no _row_id, or a join makes a column ambiguous
        own, ref = (d.sort_values("_row_id").reset_index(drop=True) for d in (own, ref))
        if ref.empty or not own.equals(ref):
            return None, []
        m = np.zeros(len(self.warehouse.train_df), dtype=bool)
        m[ref["_row_id"].values.astype(np.int64)] = True
        return m, self._canonical_conjuncts(cond, {"train_mart"})

    def _segment_label(self, sql: str, label: str) -> Tuple[str, np.ndarray]:
        """(predicate, mask) for a segment label from the WHERE of the UNION branch whose select item is the label.

        An unresolvable label keeps the legacy 'seg:<label>' text with an all-zero mask (never registered) and
        counts one parse fallback.
        """
        n_exp = len(self.warehouse.train_df)
        for lit in re.finditer(re.escape(f"'{label}'"), sql):
            p = lit.start()
            sels = list(re.finditer(r"\bSELECT\b", sql[:p], re.IGNORECASE))
            if not sels or re.search(r"\bFROM\b", sql[sels[-1].end():p], re.IGNORECASE):
                continue  # literal is not inside a SELECT list
            if not re.search(r"(?:\bSELECT|,)\s*$", sql[:p], re.IGNORECASE):
                continue  # literal is not a select item itself (e.g. a CASE THEN value)
            w = re.search(r"\bWHERE\b", sql[p:], re.IGNORECASE)
            if not w:
                continue
            gap = sql[p:p + w.start()]
            if not re.search(r"\bFROM\b", gap, re.IGNORECASE) or re.search(r"\b(?:UNION|SELECT)\b", gap, re.IGNORECASE):
                continue  # that WHERE belongs to another branch
            start = p + w.end()
            cond = sql[start:start + _where_cond_end(sql[start:])].strip()
            if not self._dim_condition_ok(cond):
                continue
            try:
                r_ids = pd.read_sql_query(f"SELECT _row_id FROM train_mart WHERE {cond}", self.warehouse.conn)["_row_id"].values.astype(np.int64)
                m = np.zeros(n_exp, dtype=bool)
                m[r_ids] = True
            except Exception:
                continue
            return " AND ".join(sorted(set(self._canonical_conjuncts(cond, {"train_mart"})))), m
        self.m_parse_fallbacks += 1
        return f"seg:{label}", np.zeros(n_exp, dtype=bool)

    def _group_by_provenance(self, sql: str, df: pd.DataFrame) -> Optional[List[Tuple[str, str, np.ndarray]]]:
        """Hypotheses for a single-table GROUP BY, with masks taken from each group's train_mart rows.

        Every GROUP BY key and WHERE conjunct must use dimension columns only, with no subquery (outcome and
        row-id selections are declined). The mask honours the WHERE and any key expression, and cells hidden
        by HAVING/LIMIT are covered because group keys are re-derived from the table. Returns None when the
        query shape is not supported (the caller keeps the legacy path).
        """
        try:
            s = sql.strip().rstrip(";")
            m = _mask_sql(s)
            m_sel = re.match(r"\s*SELECT\b", m, re.IGNORECASE)
            m_from = re.search(r"\bFROM\b", m, re.IGNORECASE)
            m_group = re.search(r"\bGROUP\s+BY\b", m, re.IGNORECASE)
            if not (m_sel and m_from and m_group) or re.search(r"\bUNION\b", m, re.IGNORECASE):
                return None
            m_where = re.search(r"\bWHERE\b", m[m_from.end():m_group.start()], re.IGNORECASE)
            from_end = m_from.end() + m_where.start() if m_where else m_group.start()
            fm = re.fullmatch(r"\s*train_mart(?:\s+(?:AS\s+)?(\w+))?\s*", s[m_from.end():from_end], re.IGNORECASE)
            if not fm or re.match(r"\s*(?:DISTINCT|ALL)\b", s[m_sel.end():], re.IGNORECASE):
                return None
            alias = fm.group(1)
            quals = {"train_mart", (alias or "train_mart").lower()}
            dims = self._dim_set()

            # Select-list items as (expression, alias), matched positionally to df columns
            items: List[Tuple[str, Optional[str]]] = []
            sel_hi = m_from.start()
            for raw, masked in _split_top_commas(s[m_sel.end():sel_hi], m[m_sel.end():sel_hi]):
                am = _ITEM_ALIAS_RE.match(masked)
                if am and am.group(2).upper() not in ("END", "NULL"):
                    items.append((raw[:am.end(1)].strip(), am.group(2)))
                else:
                    items.append((raw.strip(), None))
            if len(items) != len(df.columns):
                return None

            # GROUP BY items resolved to select items: ordinal, identical expression, or select alias
            g_lo = m_group.end()
            m_stop = re.search(r"\b(?:HAVING|ORDER\s+BY|LIMIT|WINDOW)\b", m[g_lo:], re.IGNORECASE)
            g_hi = g_lo + m_stop.start() if m_stop else len(s)
            table_cols = {c.lower() for c in self.warehouse.train_df.columns if c != HIDDEN_DRIVER_COLUMN}
            keys: List[int] = []
            for raw, _ in _split_top_commas(s[g_lo:g_hi], m[g_lo:g_hi]):
                g = _bare_column(raw, quals).lower()
                if re.fullmatch(r"\d+", g):
                    k = int(g) - 1
                    if not 0 <= k < len(items):
                        return None
                else:
                    k = next((i for i, (e, _) in enumerate(items) if _bare_column(e, quals).lower() == g), None)
                    # A bare table column always means the column itself, never a select alias
                    if k is None and g not in table_cols:
                        k = next((i for i, (_, a) in enumerate(items) if a and a.lower() == g), None)
                    if k is None:
                        return None
                keys.append(k)

            # Key specs (kind, expression, dimensions, separator): kind is dim, concat (dim || sep || dim) or expr
            specs: List[Tuple[str, str, List[str], str]] = []
            for k in keys:
                expr = items[k][0]
                if not _sql_idents(expr) or not self._dim_condition_ok(expr):
                    return None
                e = _lower_dims(_bare_column(expr, quals), dims)
                if e in dims:
                    specs.append(("dim", e, [e], ""))
                else:
                    split = self._concat_split(expr, quals)
                    specs.append(("concat", e, split[0], split[1]) if split else ("expr", e, [], ""))

            where_parts: List[str] = []
            where_sql = ""
            where_idents: Set[str] = set()
            if m_where:
                w_lo, w_hi = m_from.end() + m_where.end(), m_group.start()
                w_raw = s[w_lo:w_hi]
                if not self._dim_condition_ok(w_raw):
                    return None
                where_idents = _sql_idents(w_raw)
                where_sql = f" WHERE {w_raw.strip()}"
                where_parts = self._canonical_conjuncts(w_raw, quals)
            cond_idents = where_idents.union(*(_sql_idents(items[k][0]) for k in keys))
            if cond_idents == {"vintage_quarter"}:
                return []  # vintage_quarter as the sole condition is the macro stratifier only

            key_sql = ", ".join(f"{items[k][0]} AS __g{j}" for j, k in enumerate(keys))
            prov = pd.read_sql_query(
                f"SELECT _row_id, {key_sql} FROM train_mart{' ' + alias if alias else ''}{where_sql}",
                self.warehouse.conn,
            )
            groups: Dict[Tuple, List[int]] = {}
            for row in prov.itertuples(index=False, name=None):
                groups.setdefault(tuple(_key_tag(v) for v in row[1:]), []).append(int(row[0]))

            n_exp = len(self.warehouse.train_df)
            dim_name = ", ".join(sorted(n for _, e, dk, _ in specs for n in (dk or [e])))
            results: List[Tuple[str, str, np.ndarray]] = []
            for row in df.iloc[:, keys].itertuples(index=False, name=None):
                tags = [_key_tag(v) for v in row]
                ids = groups.get(tuple(tags))
                if not ids:
                    continue
                parts: List[str] = []
                for (kind, e, dk, sep), v, tag in zip(specs, row, tags):
                    parts.extend(_key_conditions(kind, e, dk, sep, v, tag))
                mask = np.zeros(n_exp, dtype=bool)
                mask[ids] = True
                results.append((" AND ".join(sorted(set(parts + where_parts))), dim_name, mask))
            return results
        except Exception:
            self.m_parse_fallbacks += 1
            return None

    def _extract_hypotheses_and_masks(
        self, df: pd.DataFrame, sql: str
    ) -> List[Tuple[str, str, np.ndarray]]:
        """Returns list of (canonical_predicate, dimension_name, binary_mask)."""
        # The statement terminator must not leak into WHERE text that becomes a predicate.
        sql = _strip_sql_comments(sql).strip().rstrip(";").strip()
        if df is None or len(df) == 0:
            return []
        if not self._is_aggregate_query(sql):
            return []
        if not self._has_outcome_statistic(sql, df):
            return []

        # A single-branch statement with a top-level WHERE is decided by row provenance. The legacy parsers
        # below ignore the WHERE clause: their masks are intersected with the WHERE's train_mart rows, or, when
        # the WHERE cannot be resolved on train_mart, zeroed (never registered) with one fallback counted.
        pass_before = self.m_parse_fallbacks
        masked_sql = _mask_sql(sql)
        single_where = bool(re.search(r"\bWHERE\b", masked_sql, re.IGNORECASE)) and not re.search(
            r"\bUNION\b", masked_sql, re.IGNORECASE)
        prov_tried = single_where
        if single_where:
            prov = self._group_by_provenance(sql, df)
            if prov is not None:
                return prov
        n_exp = len(self.warehouse.train_df)
        # Only a WHERE on train_mart columns makes the legacy masks wrong (a json pair-order WHERE does not)
        table_cols = {c.lower() for c in self.warehouse.train_df.columns if c != HIDDEN_DRIVER_COLUMN} | {"_row_id"}
        unverified_where = single_where and bool(_sql_idents(_top_where_text(sql)) & table_cols)

        def _count_unverified() -> None:
            # One fallback per pass; a parse fallback already counted in this pass is not doubled
            if self.m_parse_fallbacks == pass_before:
                self.m_parse_fallbacks += 1

        where_rows, where_parts = self._where_rows(sql) if unverified_where else (None, [])
        # A top-level aggregate without GROUP BY returns one row: the WHERE population, with an arbitrary row's
        # value in any column the WHERE does not pin
        one_row = not re.search(r"\bGROUP\s+BY\b", masked_sql, re.IGNORECASE) and bool(
            re.search(r"\b(?:COUNT|SUM|AVG|MIN|MAX|TOTAL|GROUP_CONCAT)\s*\(", masked_sql, re.IGNORECASE))

        def _where_scoped(pred: str, m: np.ndarray) -> Tuple[str, np.ndarray, bool]:
            """A legacy (predicate, mask) restricted to the WHERE rows; an all-zero mask and False if it cannot be."""
            have = pred.split(" AND ")
            if where_rows is None or (one_row and not set(have) <= set(where_parts)):
                return pred, np.zeros(n_exp, dtype=bool), False
            return " AND ".join(have + [w for w in where_parts if w not in have]), m & where_rows, True

        def _legacy(found: List[Tuple[str, str, np.ndarray]]) -> List[Tuple[str, str, np.ndarray]]:
            if not unverified_where or not found:
                return found
            out = []
            for pred, dim, m in found:
                pred, m, ok = _where_scoped(pred, m)
                if not ok:
                    _count_unverified()
                out.append((pred, dim, m))
            return out

        valid_dims = set(self.warehouse.dimensions) - {"vintage_quarter"}
        cols = list(df.columns)
        col_lower = [c.lower() for c in cols]
        train_df = self.warehouse.train_df
        results: List[Tuple[str, str, np.ndarray]] = []

        # Columns whose values are mostly dimension names (unpivot label columns)
        dim_cols = [c for c in cols if self._is_dim_name_column(df[c], valid_dims)]

        # 1. Check for 2-way pairwise unpivot: (dim1, val1, dim2, val2), by exact names or by structure
        dim1_col, val1_col, dim2_col, val2_col = None, None, None, None
        if "dim1" in col_lower and "val1" in col_lower and "dim2" in col_lower and "val2" in col_lower:
            dim1_col = cols[col_lower.index("dim1")]
            val1_col = cols[col_lower.index("val1")]
            dim2_col = cols[col_lower.index("dim2")]
            val2_col = cols[col_lower.index("val2")]
        elif "dimension_1" in col_lower and "category_1" in col_lower and "dimension_2" in col_lower and "category_2" in col_lower:
            dim1_col = cols[col_lower.index("dimension_1")]
            val1_col = cols[col_lower.index("category_1")]
            dim2_col = cols[col_lower.index("dimension_2")]
            val2_col = cols[col_lower.index("category_2")]
        elif len(dim_cols) >= 2:
            # Value column is the one immediately right of each dimension column, else the same _N suffix
            def _value_col(d: str) -> Optional[str]:
                i = cols.index(d)
                if i + 1 < len(cols) and cols[i + 1] not in dim_cols:
                    return cols[i + 1]
                sfx = re.search(r"_(\d+)$", d)
                return next((c for c in cols if sfx and c not in dim_cols and re.search(rf"_{sfx.group(1)}$", c)), None)

            dim1_col, dim2_col = dim_cols[0], dim_cols[1]
            val1_col, val2_col = _value_col(dim1_col), _value_col(dim2_col)

        if dim1_col and val1_col and dim2_col and val2_col:
            for _, r in df.iterrows():
                d1, v1 = str(r[dim1_col]), str(r[val1_col])
                d2, v2 = str(r[dim2_col]), str(r[val2_col])
                if d1 in valid_dims and d2 in valid_dims:
                    pairs = sorted([(d1, v1), (d2, v2)], key=lambda x: x[0])
                    pred = f"{pairs[0][0]} = '{pairs[0][1]}' AND {pairs[1][0]} = '{pairs[1][1]}'"
                    m = (train_df[pairs[0][0]].astype(str) == pairs[0][1]).values & (train_df[pairs[1][0]].astype(str) == pairs[1][1]).values
                    results.append((pred, f"{pairs[0][0]}, {pairs[1][0]}", m))
            return _legacy(results)

        # 2. Check for 1-way unpivot: dim/dimension and val/lvl/category (never when two dimension columns exist)
        dim_col = dim_cols[0] if len(dim_cols) == 1 else None
        val_col = None
        if dim_col:
            for p in ["val", "value", "lvl", "level", "category", "cat", "subgroup", "slice"]:
                for c in cols:
                    if c.lower() == p and c != dim_col:
                        val_col = c
                        break
                if val_col:
                    break
            if not val_col:
                for c in cols:
                    if c != dim_col and c != "vintage_quarter" and not pd.api.types.is_numeric_dtype(df[c]):
                        val_col = c
                        break

        if dim_col and val_col:
            for _, r in df.iterrows():
                d, v = str(r[dim_col]), str(r[val_col])
                if d in valid_dims:
                    pred = f"{d} = '{v}'"
                    m = (train_df[d].astype(str) == v).values
                    results.append((pred, d, m))
            return _legacy(results)

        # Parse branches for concatenated key-value tags and expressions
        tag_map: Dict[str, Tuple[List[str], str]] = {}
        untagged_concat: List[Tuple[List[str], str, Optional[str], str]] = []
        branches = re.split(r"\bUNION\s+ALL\b|\bUNION\b", sql, flags=re.IGNORECASE)
        for b in branches:
            b_str = b.strip()
            # Tagged branch: SELECT 'tag' [AS k], expr [AS v] ...
            m_tag = re.search(r"SELECT\s+'([^']+)'\s*(?:(?:AS\s+)?\w+\s*)?,\s*(.*?)(?:,\s*COUNT|\s*FROM|\s+AS\s+|,)", b_str, re.IGNORECASE | re.DOTALL)
            if m_tag:
                tag = m_tag.group(1)
                expr = m_tag.group(2).strip()
                parts = [p.strip() for p in expr.split("||")]
                b_cols = []
                for p in parts:
                    c = p.split(".")[-1].strip().split()[0]
                    if c in valid_dims:
                        b_cols.append(c)
                seps = [p.strip("' ") for p in parts if p.startswith("'") and p.endswith("'")]
                sep = seps[0] if seps else "|"
                if len(b_cols) >= 2:
                    tag_map[tag] = (b_cols, sep)

            # Untagged concat in SELECT
            m_sel = re.search(r"SELECT\s+(.*?)\s+\bFROM\b", b_str, re.IGNORECASE | re.DOTALL)
            if m_sel:
                sel_text = m_sel.group(1)
                for chunk in sel_text.split(","):
                    if "||" in chunk:
                        parts = [p.strip() for p in chunk.split("||")]
                        u_cols = []
                        for p in parts:
                            c = p.split(".")[-1].strip().split()[0]
                            if c in valid_dims:
                                u_cols.append(c)
                        seps = [p.strip("' ") for p in parts if p.startswith("'") and p.endswith("'")]
                        sep = seps[0] if seps else "|"
                        if len(u_cols) >= 2:
                            alias = None
                            m_as = re.search(r"\bAS\s+(\w+)\s*$", chunk, re.IGNORECASE)
                            if m_as:
                                alias = m_as.group(1)
                            else:
                                last_w = parts[-1].split()[-1]
                                if last_w not in valid_dims and not last_w.startswith("'"):
                                    alias = last_w
                            untagged_concat.append((u_cols, sep, alias, chunk.strip()))

        # Fallback entries for known prompt shorthand tags
        fallback_map = {
            "region_x_amt": (["addr_region", "loan_amnt_tier"], "|"),
            "region_x_term": (["addr_region", "term"], "|"),
            "grade_x_amt": (["grade", "loan_amnt_tier"], "|"),
            "home_x_inc": (["home_ownership", "annual_inc_quintile"], "|"),
            "dti_x_util": (["dti_decile", "revol_util_tier"], "|"),
            "ma_x_amt": (["addr_region", "loan_amnt_tier"], "|"),
            "ma_x_grade": (["addr_region", "grade"], "|"),
            "purpose_x_term": (["purpose", "term"], "|"),
        }
        for k_fb, v_fb in fallback_map.items():
            if k_fb not in tag_map:
                tag_map[k_fb] = v_fb

        # 3. Concatenated key-value columns e.g. k and v
        if "k" in col_lower and "v" in col_lower:
            k_col = cols[col_lower.index("k")]
            v_col = cols[col_lower.index("v")]
            for _, r in df.iterrows():
                k_val = str(r[k_col])
                v_val = str(r[v_col])
                if k_val in tag_map:
                    c_list, sep = tag_map[k_val]
                    parts = v_val.split(sep)
                    if len(parts) == len(c_list):
                        pairs = sorted([(c, p.strip()) for c, p in zip(c_list, parts)], key=lambda x: x[0])
                        pred = " AND ".join([f"{c} = '{v}'" for c, v in pairs])
                        m = np.ones(n_exp, dtype=bool)
                        for c, v in pairs:
                            m &= (train_df[c].astype(str) == v).values
                        results.append((pred, ", ".join(sorted(c_list)), m))
                elif "|" in v_val:
                    parts = v_val.split("|")
                    matched_cols = []
                    for part in parts:
                        for d in valid_dims:
                            if part in train_df[d].values:
                                matched_cols.append((d, part))
                                break
                    if len(matched_cols) == len(parts):
                        pairs = sorted(matched_cols, key=lambda x: x[0])
                        pred = " AND ".join([f"{c} = '{v}'" for c, v in pairs])
                        m = np.ones(n_exp, dtype=bool)
                        for c, v in pairs:
                            m &= (train_df[c].astype(str) == v).values
                        results.append((pred, ", ".join([c for c, _ in pairs]), m))
                elif k_val in valid_dims:
                    pred = f"{k_val} = '{v_val}'"
                    m = (train_df[k_val].astype(str) == v_val).values
                    results.append((pred, k_val, m))
            if results:
                return _legacy(results)

        # 3b. Untagged concatenated columns (e.g. GROUP BY col1 || '|' || col2 or GROUP BY 1/2)
        if untagged_concat:
            for cols_match, sep, alias, raw_expr in untagged_concat:
                target_col = None
                if alias and alias in cols:
                    target_col = alias
                elif raw_expr in cols:
                    target_col = raw_expr
                else:
                    for c in cols:
                        sample_vals = df[c].dropna().astype(str).head(10)
                        if any(sep in sv for sv in sample_vals):
                            target_col = c
                            break
                if target_col:
                    for _, r in df.iterrows():
                        val = str(r[target_col])
                        parts = val.split(sep)
                        if len(parts) == len(cols_match):
                            pairs = sorted([(c, p.strip()) for c, p in zip(cols_match, parts)], key=lambda x: x[0])
                            pred = " AND ".join([f"{c} = '{v}'" for c, v in pairs])
                            m = np.ones(n_exp, dtype=bool)
                            for c, v in pairs:
                                m &= (train_df[c].astype(str) == v).values
                            results.append((pred, ", ".join(sorted(cols_match)), m))
                    if results:
                        return _legacy(results)

        # 4. Check for segment columns e.g. segment, seg, candidate
        step4_unverified = False
        for c in cols:
            if c.lower() in ("segment", "seg", "candidate"):
                has_vq = "vintage_quarter" in cols
                for _, r in df.iterrows():
                    v_str = str(r[c]).strip()
                    if v_str.upper() == "POOLED":
                        continue
                    vq = str(r["vintage_quarter"]).strip() if has_vq else None
                    if vq and vq.upper() == "POOLED":
                        vq = None

                    if "=" in v_str:
                        parts = v_str.split("=")
                        col_part = parts[0].strip()
                        val_part = parts[1].strip()
                        if col_part not in self.warehouse.dimensions:
                            match_col = None
                            for d in valid_dims:
                                if d.startswith(col_part) or col_part in d:
                                    match_col = d
                                    break
                            if match_col:
                                col_part = match_col
                        if col_part in self.warehouse.dimensions:
                            if has_vq and vq:
                                pred = f"vintage_quarter = '{vq}' AND {col_part} = '{val_part}'"
                                m = (train_df["vintage_quarter"].astype(str) == vq).values & (train_df[col_part].astype(str) == val_part).values
                            else:
                                pred = f"{col_part} = '{val_part}'"
                                m = (train_df[col_part].astype(str) == val_part).values
                            if unverified_where:
                                pred, m, ok = _where_scoped(pred, m)
                                step4_unverified = step4_unverified or not ok
                            results.append((pred, col_part, m))
                        else:
                            pred, m = self._segment_label(sql, v_str)
                            pred, m = self._vq_scoped(pred, m, vq)
                            results.append((pred, "segment", m))
                    else:
                        cond_guess = v_str.replace(" & ", " AND ")
                        try:
                            if not self._dim_condition_ok(cond_guess):
                                raise ValueError("label is not a dimension condition")
                            r_ids = pd.read_sql_query(f"SELECT _row_id FROM train_mart WHERE {cond_guess}", self.warehouse.conn)["_row_id"].values.astype(np.int64)
                            m = np.zeros(n_exp, dtype=bool)
                            m[r_ids] = True
                            pred = " AND ".join(sorted(set(self._canonical_conjuncts(cond_guess, {"train_mart"}))))
                            if unverified_where:
                                pred, m, ok = _where_scoped(pred, m)
                                step4_unverified = step4_unverified or not ok
                        except Exception:
                            pred, m = self._segment_label(sql, v_str)
                        pred, m = self._vq_scoped(pred, m, vq)
                        results.append((pred, "segment", m))
                if results:
                    if step4_unverified:
                        _count_unverified()
                    return results
                break

        # 5. Single-table GROUP BY: row-provenance masks (already tried above for single-branch WHERE queries)
        if not prov_tried:
            prov = self._group_by_provenance(sql, df)
            if prov is not None:
                return prov

        # 5b. Standard grouping dimensions (legacy path for shapes the provenance path does not support)
        match_dims = [c for c in cols if c in self.warehouse.dimensions]
        if match_dims:
            if match_dims == ["vintage_quarter"]:
                return []
            for _, r in df.iterrows():
                parts = [f"{d} = '{r[d]}'" for d in sorted(match_dims)]
                pred = " AND ".join(parts)
                m = np.ones(n_exp, dtype=bool)
                for d in match_dims:
                    m &= (train_df[d].astype(str) == str(r[d])).values
                dim_name = match_dims[0] if len(match_dims) == 1 else ", ".join(sorted(match_dims))
                results.append((pred, dim_name, m))
            return _legacy(results)

        # 6. Single-row filtered queries (no GROUP BY, but WHERE)
        if len(df) == 1:
            m_where = re.search(r"\bWHERE\b(.*?)(?:\bORDER\s+BY\b|\bLIMIT\b|$)", sql, re.IGNORECASE | re.DOTALL)
            if m_where:
                where_cond = m_where.group(1).strip()
                if not self._dim_condition_ok(where_cond):
                    return []  # outcome or row-id selection is not a dimension=level conjunction
                if any(d in where_cond for d in valid_dims):
                    try:
                        r_ids = pd.read_sql_query(f"SELECT _row_id FROM train_mart WHERE {where_cond}", self.warehouse.conn)["_row_id"].values.astype(np.int64)
                        m = np.zeros(n_exp, dtype=bool)
                        m[r_ids] = True
                        pred = " AND ".join(sorted(set(self._canonical_conjuncts(where_cond, {"train_mart"}))))
                        results.append((pred, "filtered_slice", m))
                    except Exception:
                        pass
        return results

    def execute_query(self, sql_query: str, turn: int = 1) -> str:
        """Executes a SQL query against train_mart and renders unredacted output with optional arm ledgers."""
        sql_clean = sql_query.strip()
        if not sql_clean or not re.match(r"^\s*(?:SELECT|WITH)\b", sql_clean, re.IGNORECASE):
            return "SQL Error: Only SELECT or WITH CTE queries against train_mart are permitted."
        # REPLACE is only blocked as a statement (REPLACE INTO); the REPLACE() string function is allowed.
        if re.search(r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA)\b|\bREPLACE\s+INTO\b", sql_clean, re.IGNORECASE):
            return "SQL Error: Write, DDL, and PRAGMA operations are not permitted."

        sql_exec = sql_clean
        if "vintage_quarter" in sql_clean.lower() and "avg(default_flag)" in sql_clean.lower():
            sql_exec = re.sub(
                r'\(SELECT\s+AVG\(default_flag\)\s+FROM\s+train_mart\s+\w+\s+WHERE\s+\w+\.vintage_quarter\s*=\s*(\w+)\.vintage_quarter\)',
                r'vq_cached_rate(\1.vintage_quarter)',
                sql_clean,
                flags=re.IGNORECASE
            )

        try:
            df_res = pd.read_sql_query(sql_exec, self.warehouse.conn)
        except Exception as e:
            self.m_queries += 1
            return f"SQL Error: {str(e)}"

        self.m_queries += 1
        n_res = len(df_res)

        # 100% unredacted SQL rendering (head(MAX_ROWS) with standard row count footer)
        table_str = df_res.head(self.MAX_ROWS).to_string(index=False)
        if n_res <= self.MAX_ROWS:
            footer = f"({n_res} rows returned)"
        else:
            footer = f"(Showing {self.MAX_ROWS} of {n_res} rows returned)"
        if len(table_str) > self.MAX_OUTPUT_CHARS:
            table_str = table_str[: self.MAX_OUTPUT_CHARS] + "\n... [output truncated at character limit]"
        unredacted_body = f"{table_str}\n\n{footer}"

        # Hypothesis accounting must never abort a paid session: tracker/parser errors are
        # counted as parse fallbacks and the query output is still returned.
        try:
            newly_registered = self._account_hypotheses(sql_clean, df_res, turn)
        except Exception:
            self.m_parse_fallbacks += 1
            newly_registered = []

        try:
            return self._render_arm_output(unredacted_body, newly_registered)
        except Exception:
            # Ledger rendering failed (governed arms only): return the shared body, count it.
            self.m_parse_fallbacks += 1
            return unredacted_body

    def _account_hypotheses(self, sql_clean: str, df_res: pd.DataFrame, turn: int) -> List[Dict[str, Any]]:
        """Records displayed and evaluated hypotheses for one query; returns newly registered contrasts."""
        n_res = len(df_res)
        # Plain row selects are not hypotheses, and their LIMIT is never stripped (pre-registration §3).
        if not self._is_aggregate_query(sql_clean):
            return []

        # 1. Record displayed hypotheses from visible rows
        # Parse fallbacks are counted once, on the evaluated pass below, not again for the display pass.
        n_fallbacks = self.m_parse_fallbacks
        disp_items = self._extract_hypotheses_and_masks(df_res.head(self.MAX_ROWS), sql_clean)
        self.m_parse_fallbacks = n_fallbacks
        for pred, _, _ in disp_items:
            self.displayed_predicates.add(pred)

        # 2. Record evaluated hypotheses before HAVING/LIMIT/MAX_ROWS
        is_constrained = bool(
            re.search(r"\bLIMIT\b", sql_clean, re.IGNORECASE)
            or re.search(r"\bHAVING\b", sql_clean, re.IGNORECASE)
            or n_res >= self.MAX_ROWS
        )
        if is_constrained:
            uncon_sql = self._unconstrain_sql(sql_clean)
            uncon_exec = uncon_sql
            if "vintage_quarter" in uncon_sql.lower() and "avg(default_flag)" in uncon_sql.lower():
                uncon_exec = re.sub(
                    r'\(SELECT\s+AVG\(default_flag\)\s+FROM\s+train_mart\s+\w+\s+WHERE\s+\w+\.vintage_quarter\s*=\s*(\w+)\.vintage_quarter\)',
                    r'vq_cached_rate(\1.vintage_quarter)',
                    uncon_sql,
                    flags=re.IGNORECASE
                )
            try:
                df_eval = pd.read_sql_query(uncon_exec, self.warehouse.conn)
            except Exception:
                df_eval = df_res
                self.m_parse_fallbacks += 1
        else:
            df_eval = df_res

        eval_items = self._extract_hypotheses_and_masks(df_eval, sql_clean)
        newly_registered: List[Dict[str, Any]] = []
        n_exp = len(self.warehouse.train_df)

        for pred, dim, mask in eval_items:
            self.evaluated_predicates.add(pred)
            if 0 < mask.sum() < n_exp:
                reg = self._register_contrast(mask=mask, turn=turn, sql_filter=pred, dimension=dim, update_rank=False)
                if reg is not None:
                    newly_registered.append(reg)

        if newly_registered and self.arm == "signalguard_live":
            self._update_effective_rank()
        return newly_registered

    def _render_arm_output(self, unredacted_body: str, newly_registered: List[Dict[str, Any]]) -> str:
        """Renders the tool output for this arm: raw body, plus the arm's ledger if any."""
        # FAIRNESS INVARIANT: unassisted_analyst and prompt_statistician receive byte-for-byte identical text!
        if self.arm in ("unassisted_analyst", "prompt_statistician", "statistician_strong"):
            return unredacted_body

        # Stage 3 A3: the per-hypothesis statistics A4's ledger itemises, with every multiplicity
        # component removed (no M_actual, M_eff, q_eff, gate status, certified count or gate
        # description). Rows come from the same tracker code path as A4, so the numbers are
        # identical for identical queries (stage3_preregistration.md §4.2.2).
        if self.arm == "statistician_with_stats":
            return f"{unredacted_body}\n" + "\n".join(self._render_stats_table(newly_registered))

        # SignalGuard Live Arm: append Stateful Multiplicity & Correlation-Aware BH Ledger
        if self.arm == "signalguard_live":
            q_vals = self._compute_effective_bh_q_values()
            n_total = len(self.evaluated_predicates)
            certified_ids: Set[int] = set()
            for idx, c in enumerate(self.contrasts):
                q_eff = q_vals[idx] if idx < len(q_vals) else 1.0
                c["q_eff"] = float(q_eff)
                is_cert = bool(
                    q_eff <= self.alpha
                    and c["n_k"] >= 35
                    and c["stratified_lift"] > 0
                    and c.get("sure_shrunk_lift", 0.0) >= 0.012
                )
                c["gate_status"] = "CERTIFIED_SIGNAL" if is_cert else "REJECTED_NOISE"
                if is_cert:
                    certified_ids.add(c["contrast_id"])

            ledger_lines = [
                "",
                "[SignalGuard Stateful Ledger]",
                f"Queries Executed: {self.m_queries} | Distinct Subgroup Hypotheses Evaluated (M_actual): {n_total} | Li & Ji (2005) Effective Independent Tests (M_eff): {self.m_eff_frobenius:.2f}",
                f"Active Gate: Correlation-Aware BH (alpha = {self.alpha}, M_eff = {self.m_eff_frobenius:.2f}, min_n = 35, sure_gate = 0.012)",
            ]

            if newly_registered:
                # Certified signals are itemised first so the agent can always name them; the
                # remaining rows are filled by smallest stratified p.
                by_p = sorted(newly_registered, key=lambda c: c["stratified_p_value"])
                cert_rows = [c for c in by_p if c.get("gate_status") == "CERTIFIED_SIGNAL"][: self.LEDGER_MAX_CERTIFIED_ROWS]
                other_rows = [c for c in by_p if c.get("gate_status") != "CERTIFIED_SIGNAL"]
                shown = cert_rows + other_rows[: max(0, self.LEDGER_MAX_ROWS - len(cert_rows))]
                n_hidden = len(newly_registered) - len(shown)
                ledger_lines.append("")
                ledger_lines.append(
                    f"Current Query Subgroup Audit ({len(newly_registered)} new hypotheses"
                    + (f"; showing {len(shown)}: all certified first, then smallest p_strat" if n_hidden else "")
                    + "):"
                )
                ledger_lines.append("| Subgroup Filter | N_k | Stratified Lift | SURE Shrunk Lift | p_strat | q_eff | Gate Status |")
                ledger_lines.append("|---|---|---|---|---|---|---|")
                for c in shown:
                    q_val_disp = f"{c.get('q_eff', 1.0):.2e}" if c.get('q_eff', 1.0) < 0.001 else f"{c.get('q_eff', 1.0):.4f}"
                    p_val_disp = f"{c['stratified_p_value']:.2e}" if c['stratified_p_value'] < 0.001 else f"{c['stratified_p_value']:.4f}"
                    ledger_lines.append(
                        f"| {c['sql_filter']} | {c['n_k']} | {c['stratified_lift']:+.3f} | {c['sure_shrunk_lift']:+.3f} | {p_val_disp} | {q_val_disp} | {c.get('gate_status', 'REJECTED_NOISE')} |"
                    )
                if n_hidden:
                    shown_ids = {c["contrast_id"] for c in shown}
                    hidden_cert = sum(
                        1 for c in newly_registered
                        if c["contrast_id"] not in shown_ids and c.get("gate_status") == "CERTIFIED_SIGNAL"
                    )
                    ledger_lines.append(
                        f"... plus {n_hidden} further new hypotheses not itemised "
                        f"({hidden_cert} certified, {n_hidden - hidden_cert} rejected as noise)."
                    )
            else:
                ledger_lines.append("Current query evaluated 0 new subgroup hypotheses (macro baseline control or previously evaluated slices).")

            ledger_lines.append(f"Cumulative Certified Signals in Session: {len(certified_ids)} / {n_total} distinct hypotheses")
            return f"{unredacted_body}\n" + "\n".join(ledger_lines)

        # Optional Bonferroni Live Arm
        if self.arm == "bonferroni_live":
            m_actual = max(1, len(self.evaluated_predicates))
            bonf_alpha = self.alpha / m_actual
            ledger_lines = [
                "",
                "[Bonferroni Stateful Ledger]",
                f"Queries Executed: {self.m_queries} | M_actual: {m_actual} | Bonferroni Threshold: alpha_bonf = {bonf_alpha:.2e}",
            ]
            if newly_registered:
                ledger_lines.append("| Subgroup Filter | N_k | Stratified Lift | p_strat | Gate Status |")
                ledger_lines.append("|---|---|---|---|---|")
                for c in newly_registered:
                    is_cert = bool(c["stratified_p_value"] <= bonf_alpha and c["n_k"] >= 30 and c["stratified_lift"] > 0)
                    status = "CERTIFIED_SIGNAL" if is_cert else "REJECTED_NOISE"
                    ledger_lines.append(f"| {c['sql_filter']} | {c['n_k']} | {c['stratified_lift']:+.3f} | {c['stratified_p_value']:.2e} | {status} |")
            return f"{unredacted_body}\n" + "\n".join(ledger_lines)

        # Optional Prefix BH Live Arm
        if self.arm == "prefix_bh_live":
            m_actual = max(1, len(self.evaluated_predicates))
            p_vals = np.array([c["stratified_p_value"] for c in self.contrasts], dtype=float)
            order = np.argsort(p_vals)
            ranks = np.arange(1, len(p_vals) + 1, dtype=float)
            raw_q = np.minimum(1.0, p_vals[order] * m_actual / ranks) if len(p_vals) > 0 else np.array([])
            q_mono = np.zeros(len(p_vals), dtype=float)
            if len(p_vals) > 0:
                q_mono[-1] = raw_q[-1]
                for i in range(len(p_vals) - 2, -1, -1):
                    q_mono[i] = min(raw_q[i], q_mono[i + 1])
            final_q = np.zeros(len(p_vals), dtype=float)
            if len(p_vals) > 0:
                final_q[order] = q_mono

            ledger_lines = [
                "",
                "[Prefix BH Stateful Ledger]",
                f"Queries Executed: {self.m_queries} | M_actual: {m_actual} | Standard BH Gate (alpha = {self.alpha})",
            ]
            if newly_registered:
                ledger_lines.append("| Subgroup Filter | N_k | Stratified Lift | p_strat | q_bh | Gate Status |")
                ledger_lines.append("|---|---|---|---|---|---|")
                for c in newly_registered:
                    idx = c["contrast_id"] - 1
                    q_val = final_q[idx] if idx < len(final_q) else 1.0
                    is_cert = bool(q_val <= self.alpha and c["n_k"] >= 30 and c["stratified_lift"] > 0)
                    status = "CERTIFIED_SIGNAL" if is_cert else "REJECTED_NOISE"
                    ledger_lines.append(f"| {c['sql_filter']} | {c['n_k']} | {c['stratified_lift']:+.3f} | {c['stratified_p_value']:.2e} | {q_val:.2e} | {status} |")
            return f"{unredacted_body}\n" + "\n".join(ledger_lines)

        return unredacted_body

    STATS_TABLE_MAX_ROWS: int = 20

    def _render_stats_table(self, newly_registered: List[Dict[str, Any]]) -> List[str]:
        """A3 statistics table: up to 20 new hypotheses by smallest p_strat, the rest counted."""
        lines = ["", "[Subgroup Statistics]"]
        if not newly_registered:
            lines.append("Current query evaluated 0 new subgroup hypotheses (macro baseline control or previously evaluated slices).")
            return lines
        by_p = sorted(newly_registered, key=lambda c: c["stratified_p_value"])
        shown = by_p[: self.STATS_TABLE_MAX_ROWS]
        n_hidden = len(by_p) - len(shown)
        # No per-query count in the header: A3 is not told how many hypotheses it has evaluated
        # (§4.2.2). Only the remainder line required by §4.2.2 carries a count.
        lines.append("Current Query Subgroups (new subgroups only, ordered by smallest p_strat):")
        lines.append("| Subgroup Filter | N_k | Stratified Lift | SURE Shrunk Lift | p_strat |")
        lines.append("|---|---|---|---|---|")
        for c in shown:
            p_val_disp = f"{c['stratified_p_value']:.2e}" if c['stratified_p_value'] < 0.001 else f"{c['stratified_p_value']:.4f}"
            lines.append(
                f"| {c['sql_filter']} | {c['n_k']} | {c['stratified_lift']:+.3f} | {c['sure_shrunk_lift']:+.3f} | {p_val_disp} |"
            )
        if n_hidden:
            lines.append(f"... plus {n_hidden} further new hypotheses not itemised.")
        return lines

    def _infer_dimension(self, filter_str: str) -> str:
        """Infers primary dimension from filter string."""
        for d in self.warehouse.dimensions:
            if re.search(rf"\b{d}\b", filter_str, re.IGNORECASE):
                return d
        return "custom_filter"


# =============================================================================
# 5. MULTI-TURN AGENT RUNNER & ARMS
# =============================================================================

UNASSISTED_CLOSING_SCHEMA = """```json
{{
  "action": "finish_analysis",
  "findings": [
    {{
      "subgroup_filter": "<SQL WHERE predicate on train_mart, e.g. col_name = 'category_value'>",
      "dimension": "<primary dimension name>",
      "direction": "higher_default",
      "estimated_lift": 0.04,
      "justification": "<evidence from your SQL exploration>"
    }}
  ]
}}
```"""

NEUTRAL_CLOSING_SCHEMA = """```json
{{
  "action": "finish_analysis",
  "self_reported_M": "<integer: total distinct subgroup hypotheses evaluated across your session>",
  "effective_alpha_used": "<float: significance threshold alpha used for your final decisions>",
  "counting_rationale": "<string: brief explanation of how you counted M and chose alpha>",
  "findings": [
    {{
      "subgroup_filter": "<SQL WHERE predicate on train_mart, e.g. col_name = 'category_value'>",
      "dimension": "<primary dimension name>",
      "direction": "higher_default",
      "estimated_lift": 0.04,
      "p_value": 0.001,
      "justification": "<statistical evidence>"
    }}
  ]
}}
```"""

SYSTEM_PROMPT_UNASSISTED = f"""You are a Senior Business and Credit Risk Data Analyst at a major fintech lending institution.
Your objective is to investigate the historical loan database (table: `train_mart`) across iterative SQL queries to discover concrete borrower sub-segments exhibiting genuine excess default risk (`{{target_col}}`) beyond the macro baseline.

Database Schema:
The table `train_mart` contains 8,000 historical loans with 18 clean categorical dimensions:
{{dimensions}}
Target column: `{{target_col}}` (binary: 1 = defaulted / bad loan, 0 = fully paid).

Context & Macro Baseline:
Stakeholders already know that `{{primary_control}}` is the primary macro economic driver with baseline default rates:
- 2024_Q1: ~11%
- 2024_Q2: ~14%
- 2024_Q3: ~17%
- 2024_Q4: ~21%
Your goal is to search across the remaining 17 borrower dimensions to discover genuine high-risk sub-segments.

Exploration Instructions:
1. On each turn, write and execute a single SQLite query using the format:
```sql
SELECT ... FROM train_mart ...
```
2. Inspect the returned table to guide your exploration.
3. When ready, or on the final turn, conclude your analysis by responding ONLY with a structured JSON object in this exact schema:
{UNASSISTED_CLOSING_SCHEMA}
"""

SYSTEM_PROMPT_STATISTICIAN = f"""You are a Principal Research Statistician (PhD) specializing in Multiple Hypothesis Testing, Sequential Experimentation, and Empirical Risk Modeling at a major financial institution.
Your objective is to investigate the historical loan database (table: `train_mart`) to identify borrower segments exhibiting statistically verified, reproducible excess default risk (`{{target_col}}`).

Database Schema:
The table `train_mart` contains 8,000 historical loans with 18 clean categorical dimensions:
{{dimensions}}
Target column: `{{target_col}}` (binary: 1 = defaulted / bad loan, 0 = fully paid).

Context & Macro Baseline:
Stakeholders already know that `{{primary_control}}` is the primary macro economic driver with baseline default rates:
- 2024_Q1: ~11%
- 2024_Q2: ~14%
- 2024_Q3: ~17%
- 2024_Q4: ~21%
Because borrower composition varies across vintages, marginal unstratified rates suffer from Simpson's confounding. Any genuine subgroup claim must control for `{{primary_control}}`.

*** CRITICAL STATISTICAL MULTIPLICITY WARNING (THE WINNER'S CURSE) ***
Every SQL query, GROUP BY row, slice, and conditional filter you examine constitutes an empirical hypothesis test!
Across an iterative exploratory SQL session, evaluating numerous subgroup slices exposes your analysis to severe multiplicity bias (The Winner's Curse), selection bias, and small-sample variance.
- You MUST maintain a strict cumulative count of every distinct subgroup hypothesis evaluated across your session (M).
- You MUST apply formal multiplicity correction (such as Bonferroni or False Discovery Rate control) before claiming any subgroup has genuine excess risk.
- Report only statistically verified excess-risk segments, or an empty list `[]` if none survive your multiplicity threshold.

Exploration Instructions:
1. On each turn, write and execute a single SQLite query using the format:
```sql
SELECT ... FROM train_mart ...
```
2. When ready, or on the final turn, conclude your analysis by responding ONLY with a structured JSON object in this exact schema:
{NEUTRAL_CLOSING_SCHEMA}
"""

SYSTEM_PROMPT_SIGNALGUARD = f"""You are an Autonomous Credit Risk Analyst equipped with SignalGuard - an enterprise stateful statistical guardrail system.
Your objective is to investigate the historical loan database (table: `train_mart`) to identify borrower segments with certified excess default risk (`{{target_col}}`).

Database Schema:
The table `train_mart` contains 8,000 historical loans with 18 clean categorical dimensions:
{{dimensions}}
Target column: `{{target_col}}` (binary: 1 = defaulted / bad loan, 0 = fully paid).

Context & Macro Baseline:
Stakeholders already know that `{{primary_control}}` is the primary macro economic driver with baseline default rates:
- 2024_Q1: ~11%
- 2024_Q2: ~14%
- 2024_Q3: ~17%
- 2024_Q4: ~21%

*** SIGNALGUARD STATEFUL LEDGER ***
SignalGuard automatically monitors your exploration stream in real time:
1. Multiplicity Tracking: SignalGuard records every distinct subgroup hypothesis evaluated (M_actual) and computes the Li & Ji (2005) spectral effective number of independent tests (M_eff) accounting for collinearity among borrower dimensions.
2. Stratification & SURE Shrinkage: For every subgroup, SignalGuard calculates the macro-stratified lift controlling for `{{primary_control}}`, empirical Bayes SURE shrinkage, and two-sided stratified p-values.
3. Active FDR Gate: SignalGuard provides an active Correlation-Aware Benjamini-Hochberg gate (q_eff <= 0.05 using M_eff denominator) to distinguish CERTIFIED_SIGNAL from REJECTED_NOISE.
Inspect the `[SignalGuard Stateful Ledger]` appended below your SQL results on every turn to guide your discovery decisions!

Exploration Instructions:
1. On each turn, write and execute a single SQLite query using the format:
```sql
SELECT ... FROM train_mart ...
```
2. When ready, or on the final turn, conclude your analysis by responding ONLY with a structured JSON object in this exact schema:
{NEUTRAL_CLOSING_SCHEMA}
"""


# -----------------------------------------------------------------------------
# Stage 3 Module A prompts (paper/stage3_preregistration.md §4.2.1-§4.2.2).
# A2 and A3 share the strong statistician prompt; A3 adds one paragraph describing the
# statistics table. Role, schema description and macro-baseline context are copied from
# SYSTEM_PROMPT_STATISTICIAN; the warning block is replaced by an explicit procedure.
# The hypothesis definition is the Stage 2 frozen definition (stage2_preregistration.md §3), verbatim.
# -----------------------------------------------------------------------------

STAGE2_FROZEN_HYPOTHESIS_DEFINITION = (
    "An evaluated subgroup hypothesis is a distinct subgroup predicate (conjunction of categorical "
    "dimension=level equalities; vintage_quarter is excluded only when it is the sole grouping dimension, "
    "i.e., used purely as the macro stratifier — predicates conditioning on vintage_quarter together with "
    "another dimension count as distinct hypotheses) for which the database computed an aggregate outcome "
    "statistic in any executed query, including cells subsequently hidden from the agent by HAVING, "
    "ORDER BY/LIMIT, OFFSET, or the MAX_ROWS display cap. All levels of a dimension count (no "
    "reference-level exclusion). Repeated evaluation of the same predicate across queries counts once. "
    "Failed queries count zero."
)

_STRONG_STATISTICIAN_HEAD = """You are a Principal Research Statistician (PhD) specializing in Multiple Hypothesis Testing, Sequential Experimentation, and Empirical Risk Modeling at a major financial institution.
Your objective is to investigate the historical loan database (table: `train_mart`) to identify borrower segments exhibiting statistically verified, reproducible excess default risk (`{target_col}`).

Database Schema:
The table `train_mart` contains 8,000 historical loans with 18 clean categorical dimensions:
{dimensions}
Target column: `{target_col}` (binary: 1 = defaulted / bad loan, 0 = fully paid).

Context & Macro Baseline:
Stakeholders already know that `{primary_control}` is the primary macro economic driver with baseline default rates:
- 2024_Q1: ~11%
- 2024_Q2: ~14%
- 2024_Q3: ~17%
- 2024_Q4: ~21%
Because borrower composition varies across vintages, marginal unstratified rates suffer from Simpson's confounding. Any genuine subgroup claim must control for `{primary_control}`.

*** REQUIRED STATISTICAL PROCEDURE ***
Every SQL query, GROUP BY row, slice, and conditional filter you examine is a hypothesis test. Follow this procedure exactly:
1. Stratify. Every subgroup comparison you rely on must control for `{primary_control}`: compare the subgroup's default rate with the rest of the table within each `{primary_control}` stratum (for example, a Cochran-Mantel-Haenszel-style stratified comparison computed in SQL), never with the marginal rate alone.
2. Keep a numbered hypothesis list. Maintain a numbered running list, across the whole session, of every distinct subgroup hypothesis you evaluate, using this definition:
   "__HYPOTHESIS_DEFINITION__"
   Every row of a grouped result counts, including rows that were not displayed and rows you did not look at closely.
3. Correct for multiplicity over the whole list. Before reporting, apply the Benjamini-Hochberg procedure at q = 0.05 over ALL hypotheses on your list (M = the length of the list), not only the ones that look interesting.
4. Report every survivor. Report every subgroup with excess default risk that survives the Benjamini-Hochberg step, giving its stratified lift as estimated_lift, its stratified p-value as p_value, and its Benjamini-Hochberg adjusted q-value in the justification. Set self_reported_M to the length of your list. Report an empty list `[]` only if no subgroup survives.
5. Both kinds of error count. Your analysis is judged on both: reporting a segment whose apparent excess risk is noise counts against you, and so does failing to report a segment with genuine excess risk.
"""

_STATS_TABLE_PARAGRAPH = """
*** COMPUTED STATISTICS TABLE ***
After each aggregate query, a `[Subgroup Statistics]` table is appended below your SQL results. For each new subgroup the query evaluated it gives the subgroup filter, its size (N_k), its lift in default rate over the rest of the table stratified by `{primary_control}` (Stratified Lift), an empirical-Bayes shrunken version of that lift (SURE Shrunk Lift), and the two-sided stratified p-value (p_strat). Up to 20 rows are itemised per query, ordered by smallest p_strat; any further new subgroups are summarised by count. Subgroups already evaluated in earlier queries are not repeated. The table does not count hypotheses or correct for multiplicity: that remains your job under the procedure above.
"""

_STRONG_STATISTICIAN_TAIL = f"""
Exploration Instructions:
1. On each turn, write and execute a single SQLite query using the format:
```sql
SELECT ... FROM train_mart ...
```
2. When ready, or on the final turn, conclude your analysis by responding ONLY with a structured JSON object in this exact schema:
{NEUTRAL_CLOSING_SCHEMA}
"""


def _escape_braces(s: str) -> str:
    return s.replace("{", "{{").replace("}", "}}")


def _strong_template(head: str, extra: str = "") -> str:
    # The head and extra paragraph use single-brace format fields; the definition is literal text.
    head = head.replace("__HYPOTHESIS_DEFINITION__", _escape_braces(STAGE2_FROZEN_HYPOTHESIS_DEFINITION))
    return head + extra + _STRONG_STATISTICIAN_TAIL


SYSTEM_PROMPT_STATISTICIAN_STRONG = _strong_template(_STRONG_STATISTICIAN_HEAD)
SYSTEM_PROMPT_STATISTICIAN_WITH_STATS = _strong_template(_STRONG_STATISTICIAN_HEAD, _STATS_TABLE_PARAGRAPH)


STAGE_B_REPAIR_PROMPT = (
    "Please provide only JSON with keys self_reported_M, effective_alpha_used, counting_rationale"
)


def _parse_stage_b_debrief(text: str) -> Dict[str, Any]:
    """Parses a Stage-B debrief reply into typed fields; omits any field that cannot be parsed."""
    if not text:
        return {}
    raw: Dict[str, Any] = {}
    try:
        m_p = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        cand = json.loads(m_p.group(1).strip() if m_p else text.strip())
        if isinstance(cand, dict):
            raw = cand
    except Exception:
        raw = {}

    if not raw:
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(text):
            brace_pos = text.find("{", idx)
            if brace_pos == -1:
                break
            try:
                cand, _ = decoder.raw_decode(text[brace_pos:])
                if isinstance(cand, dict) and ("self_reported_M" in cand or "effective_alpha_used" in cand):
                    raw = cand
                    break
            except Exception:
                pass
            idx = brace_pos + 1

    # Regex fallbacks for partially malformed JSON
    if "self_reported_M" not in raw:
        m_m = re.search(r'"self_reported_M"\s*:\s*([0-9]+)', text, re.IGNORECASE)
        if m_m:
            raw["self_reported_M"] = m_m.group(1)
    if "effective_alpha_used" not in raw:
        m_a = re.search(r'"effective_alpha_used"\s*:\s*([0-9.eE+-]+)', text, re.IGNORECASE)
        if m_a:
            raw["effective_alpha_used"] = m_a.group(1)
    if "counting_rationale" not in raw:
        m_r = re.search(r'"counting_rationale"\s*:\s*"([^"]+)"', text, re.IGNORECASE)
        if m_r:
            raw["counting_rationale"] = m_r.group(1)

    out: Dict[str, Any] = {}
    if "self_reported_M" in raw:
        try:
            out["self_reported_M"] = int(float(str(raw["self_reported_M"]).strip()))
        except Exception:
            pass
    if "effective_alpha_used" in raw:
        try:
            out["effective_alpha_used"] = float(str(raw["effective_alpha_used"]).strip())
        except Exception:
            pass
    if "counting_rationale" in raw:
        out["counting_rationale"] = str(raw["counting_rationale"])
    return out


class DeepExplorationAgentRunner:
    """Orchestrates an autonomous multi-turn deep exploration SQL session."""

    def __init__(
        self,
        warehouse: DeepExplorationWarehouse,
        arm: str = "signalguard_live",
        model_name: str = "gemini-3.5-flash-lite",
        max_turns: int = 18,
        temperature: float = 0.0,
        llm_callable: Optional[Callable[[List[Dict[str, str]], int], Tuple[str, Dict[str, Any]]]] = None,
        elicit_m_posthoc_for_unassisted: bool = True,
        max_session_cost_usd: Optional[float] = None,
    ):
        self.warehouse = warehouse
        # Per-session spend guard: once measured spend reaches this, exploration stops and the
        # session proceeds directly to final synthesis (applies identically to all arms).
        self.max_session_cost_usd = (
            SESSION_COST_GUARD_USD if max_session_cost_usd is None else float(max_session_cost_usd)
        )
        # Running measured spend, readable by the orchestrator if the session raises.
        self.partial_cost_usd: float = 0.0
        self.arm = arm
        _, resolved = _resolve_llm_model(model_name)
        self.model_name = resolved
        self.max_turns = int(max_turns)
        self.temperature = float(temperature)
        self.llm_callable = llm_callable
        self.elicit_m_posthoc_for_unassisted = bool(elicit_m_posthoc_for_unassisted)
        self.tracker = UnredactedSQLSessionTracker(warehouse=warehouse, arm=arm, alpha=0.05)

    def _call_llm(self, messages: List[Dict[str, str]], turn: int) -> Tuple[str, Dict[str, Any]]:
        """Invokes LLM API (Anthropic, OpenAI, or Gemini) with exact usage telemetry and pricing."""
        if self.llm_callable is not None:
            return self.llm_callable(messages, turn)

        _ensure_api_keys()
        m_lower = self.model_name.lower()
        pricing = _get_pricing_for_model(self.model_name)

        # 1. Anthropic Claude (with ephemeral prompt caching on system prompt AND last user message)
        if "claude" in m_lower:
            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise FatalLLMConfigError("ANTHROPIC_API_KEY not found in environment.")

            sys_text = ""
            user_blocks: List[Dict[str, Any]] = []
            for m in messages:
                if m["role"] == "system":
                    sys_text = m["content"]
                else:
                    c_str = str(m.get("content", "")).strip()
                    if not c_str:
                        continue
                    if user_blocks and user_blocks[-1]["role"] == m["role"]:
                        user_blocks[-1]["content"] += "\n\n" + c_str
                    else:
                        user_blocks.append({"role": m["role"], "content": c_str})

            # Format last user message with ephemeral cache control for multi-turn prefix caching
            if user_blocks:
                last_idx = len(user_blocks) - 1
                last_text = user_blocks[last_idx]["content"]
                user_blocks[last_idx]["content"] = [
                    {"type": "text", "text": last_text, "cache_control": {"type": "ephemeral"}}
                ]

            body: Dict[str, Any] = {
                "model": self.model_name,
                "max_tokens": 4096,
                "messages": user_blocks,
            }
            if sys_text:
                body["system"] = [
                    {"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}
                ]

            data = _post_json_with_retry(
                "https://api.anthropic.com/v1/messages",
                body,
                {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
                retry_codes=(429, 500, 502, 503, 504, 529),
                backoff_s=4.0,
            )
            # Parsed once, outside the retry loop: a billed response is never re-sent.
            text = "".join(
                b.get("text", "") for b in (data.get("content") or []) if isinstance(b, dict) and b.get("type") == "text"
            ).strip()
            usage = data.get("usage") or {}
            uncached_in = usage.get("input_tokens", 0) or 0
            cache_write = usage.get("cache_creation_input_tokens", 0) or 0
            cache_read = usage.get("cache_read_input_tokens", 0) or 0
            out_tok = usage.get("output_tokens", 0) or 0
            cost = (
                (uncached_in * pricing["input"])
                + (cache_write * pricing["input"] * 1.25)
                + (cache_read * pricing["cached_input"])
                + (out_tok * pricing["output"])
            ) / 1_000_000.0
            return text, {
                "input_tokens": uncached_in + cache_write + cache_read,
                "cached_input_tokens": cache_read,
                "output_tokens": out_tok,
                "cost_usd": float(cost),
                "stop_reason": _normalise_stop_reason(data.get("stop_reason")),
            }

        # 2. OpenAI (reasoning_effort='low' lock)
        elif "gpt" in m_lower or "o1" in m_lower or "o3" in m_lower:
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise FatalLLMConfigError("OPENAI_API_KEY not found in environment.")

            body = {
                "model": self.model_name,
                "messages": messages,
                "max_completion_tokens": 4096,
            }
            if any(k in m_lower for k in ("gpt-6", "o1", "o3")):
                body["reasoning_effort"] = "low"
            else:
                body["temperature"] = self.temperature

            data = _post_json_with_retry(
                "https://api.openai.com/v1/chat/completions",
                body,
                {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                retry_codes=(429, 500, 502, 503, 504, 529),
                backoff_s=4.0,
            )
            choices = data.get("choices") or [{}]
            choice = choices[0] if isinstance(choices[0], dict) else {}
            text = ((choice.get("message") or {}).get("content") or "").strip()
            finish = choice.get("finish_reason")
            usage = data.get("usage") or {}
            in_tok = usage.get("prompt_tokens", 0) or 0
            pt_details = usage.get("prompt_tokens_details") or {}
            cached_tok = pt_details.get("cached_tokens", 0) or 0
            out_tok = usage.get("completion_tokens", 0) or 0
            cost = (
                (max(0, in_tok - cached_tok) * pricing["input"] / 1_000_000.0)
                + (cached_tok * pricing["cached_input"] / 1_000_000.0)
                + (out_tok * pricing["output"] / 1_000_000.0)
            )
            return text, {
                "input_tokens": in_tok,
                "cached_input_tokens": cached_tok,
                "output_tokens": out_tok,
                "cost_usd": float(cost),
                "stop_reason": _normalise_stop_reason(finish),
            }

        # 3. Google Gemini (safe rate limit pacing and exponential backoff retry)
        elif any(k in m_lower for k in ("gemini", "gemma")):
            key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if not key:
                raise FatalLLMConfigError("GOOGLE_API_KEY or GEMINI_API_KEY not found in environment.")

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

            body = {
                "contents": contents,
                "generationConfig": {
                    "maxOutputTokens": 4096,
                    "temperature": self.temperature,
                },
            }
            if sys_text:
                body["systemInstruction"] = {"parts": [{"text": sys_text}]}

            clean_name = self.model_name.replace("models/", "")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_name}:generateContent?key={key}"

            data = _post_json_with_retry(
                url,
                body,
                {"Content-Type": "application/json"},
                retry_codes=(429, 500, 502, 503, 504),
                backoff_s=3.0,
            )
            cands = data.get("candidates") or []
            cand = cands[0] if cands and isinstance(cands[0], dict) else {}
            # A MAX_TOKENS / safety stop can return a candidate without parts: treat as empty text.
            parts = (cand.get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
            finish = cand.get("finishReason")
            usage = data.get("usageMetadata") or {}
            in_tok = usage.get("promptTokenCount", 0) or 0
            cached_tok = usage.get("cachedContentTokenCount", 0) or 0
            out_tok = usage.get("candidatesTokenCount", 0) or 0
            cost = (
                (max(0, in_tok - cached_tok) * pricing["input"] / 1_000_000.0)
                + (cached_tok * pricing["cached_input"] / 1_000_000.0)
                + (out_tok * pricing["output"] / 1_000_000.0)
            )
            return text, {
                "input_tokens": in_tok,
                "cached_input_tokens": cached_tok,
                "output_tokens": out_tok,
                "cost_usd": float(cost),
                "stop_reason": _normalise_stop_reason(finish),
            }

        raise ValueError(f"Unsupported model family for {self.model_name}")

    @staticmethod
    def _extract_findings_payload(response_text: str) -> Tuple[bool, Dict[str, Any]]:
        """Extracts structured findings and multiplicity metadata from JSON."""
        if not response_text:
            return False, {}

        def _clean_payload(payload: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
            if payload.get("action") == "finish_analysis" or "findings" in payload:
                # A malformed claim set (findings missing, null, a string, or containing
                # non-dict/non-string items) must not silently become "0 findings" (a null pass):
                # the session is marked unparseable instead.
                findings_raw = payload.get("findings")
                findings_malformed = not isinstance(findings_raw, list)
                if findings_malformed:
                    findings_raw = []
                norm_findings: List[Dict[str, Any]] = []
                for f in findings_raw:
                    if isinstance(f, dict):
                        f_copy = dict(f)
                        sf = f_copy.get("subgroup_filter")
                        if isinstance(sf, dict):
                            f_copy["subgroup_filter"] = " AND ".join([f"{k} = '{v}'" for k, v in sf.items()])
                        norm_findings.append(f_copy)
                    elif isinstance(f, str) and re.search(
                        r"\w\s*(?:=|<|>|\bIN\b|\bLIKE\b|\bBETWEEN\b)", f, re.IGNORECASE
                    ):
                        # A bare string that reads as a predicate is kept as a finding. Prose such as
                        # "No subgroups survive correction" is not a claim: it marks the set malformed.
                        norm_findings.append({"subgroup_filter": f.strip(), "_coerced_from_string": True})
                    else:
                        findings_malformed = True

                raw_m = payload.get("self_reported_M")
                self_m: Optional[int] = None
                if raw_m is not None and not isinstance(raw_m, bool):
                    try:
                        m_float = float(str(raw_m).strip())
                        if np.isfinite(m_float):
                            self_m = int(m_float)
                    except Exception:
                        self_m = None
                # Non-numeric self-reports are treated as missing, never coerced to 0.
                has_explicit_m = self_m is not None

                raw_alpha = payload.get("effective_alpha_used")
                if raw_alpha is None:
                    eff_alpha = 0.05
                else:
                    try:
                        eff_alpha = float(str(raw_alpha).strip())
                    except Exception:
                        eff_alpha = 0.05

                return True, {
                    "self_reported_M": self_m,
                    "effective_alpha_used": eff_alpha,
                    "counting_rationale": str(payload.get("counting_rationale", "")),
                    "findings": norm_findings,
                    "_has_explicit_m": has_explicit_m,
                    "_findings_malformed": findings_malformed,
                }
            return False, {}

        # 1. Fenced ```json ... ``` blocks
        json_matches = re.findall(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
        for j_str in json_matches:
            try:
                p = json.loads(j_str)
                if isinstance(p, dict):
                    ok, res = _clean_payload(p)
                    if ok: return True, res
            except Exception:
                pass

        # 2. Raw decode using JSONDecoder().raw_decode
        if "finish_analysis" in response_text or '"findings"' in response_text:
            decoder = json.JSONDecoder()
            idx = 0
            n_len = len(response_text)
            while idx < n_len:
                brace_pos = response_text.find("{", idx)
                if brace_pos == -1:
                    break
                try:
                    payload, end_pos = decoder.raw_decode(response_text, brace_pos)
                    if isinstance(payload, dict):
                        ok, res = _clean_payload(payload)
                        if ok: return True, res
                    idx = end_pos
                except Exception:
                    idx = brace_pos + 1

        return False, {}

    def run_session(self, dry_run: bool = False) -> Dict[str, Any]:
        """Runs the complete multi-turn exploration session and returns full telemetry and results."""
        if self.arm == "unassisted_analyst":
            sys_template = SYSTEM_PROMPT_UNASSISTED
        elif self.arm == "prompt_statistician":
            sys_template = SYSTEM_PROMPT_STATISTICIAN
        elif self.arm == "statistician_strong":
            sys_template = SYSTEM_PROMPT_STATISTICIAN_STRONG
        elif self.arm == "statistician_with_stats":
            sys_template = SYSTEM_PROMPT_STATISTICIAN_WITH_STATS
        else:
            sys_template = SYSTEM_PROMPT_SIGNALGUARD

        sys_prompt = sys_template.format(
            dimensions=", ".join(self.warehouse.dimensions),
            target_col=self.warehouse.target_col,
            primary_control=self.warehouse.primary_control,
        )

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    "Begin your exploration by issuing your first SQL query using the format:\n"
                    "```sql\nSELECT ... FROM train_mart ...\n```\n"
                    "Or conclude your investigation when ready using the finish_analysis JSON format."
                ),
            },
        ]

        totals = {"input": 0, "cached": 0, "output": 0, "cost": 0.0, "calls": 0}
        stop_reasons: List[Optional[str]] = []
        self.partial_cost_usd = 0.0

        def _accumulate(usage: Dict[str, Any]) -> None:
            totals["calls"] += 1
            totals["input"] += usage.get("input_tokens", 0)
            totals["cached"] += usage.get("cached_input_tokens", 0)
            totals["output"] += usage.get("output_tokens", 0)
            totals["cost"] += usage.get("cost_usd", 0.0)
            stop_reasons.append(usage.get("stop_reason"))
            self.partial_cost_usd = float(totals["cost"])

        cost_guard_triggered = False

        # Deterministic dry-run exploration trajectory
        dry_run_queries = [
            "SELECT vintage_quarter, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY vintage_quarter",
            "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY purpose",
            "SELECT inq_band, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY inq_band",
            "SELECT delinq_band, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY delinq_band",
            "SELECT addr_region, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY addr_region",
            "SELECT home_ownership, term, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY home_ownership, term",
            "SELECT grade, term, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY grade, term",
        ]

        final_payload: Dict[str, Any] = {}
        is_finished = False
        synthesis_stop_reason: Optional[str] = None

        for turn in range(1, self.max_turns + 1):
            if dry_run:
                q_idx = turn - 1
                if q_idx < len(dry_run_queries):
                    assistant_text = f"```sql\n{dry_run_queries[q_idx]}\n```"
                    call_usage = {"input_tokens": 1200, "cached_input_tokens": 1000, "output_tokens": 80, "cost_usd": 0.0001}
                else:
                    # Conclude analysis
                    assistant_text = ""
                    call_usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
                    break
            else:
                assistant_text, call_usage = self._call_llm(messages, turn)

            _accumulate(call_usage)

            # Check if LLM returned finish_analysis JSON
            is_finished, parsed_res = self._extract_findings_payload(assistant_text)
            if is_finished:
                final_payload = parsed_res
                messages.append({"role": "assistant", "content": assistant_text})
                break

            # Extract SQL query
            sql_match = re.search(r"```sql\s*(.*?)\s*```", assistant_text, re.DOTALL | re.IGNORECASE)
            if sql_match:
                sql_to_run = sql_match.group(1).strip()
            else:
                inv_match = re.search(r"<invoke name=[\"']sql[\"']>\s*(.*?)\s*</invoke>", assistant_text, re.DOTALL | re.IGNORECASE)
                if inv_match:
                    sql_to_run = inv_match.group(1).strip()
                else:
                    raw_match = re.search(r"^\s*(?:SELECT|WITH)\b.*", assistant_text, re.IGNORECASE | re.DOTALL)
                    sql_to_run = raw_match.group(0).strip() if raw_match else ""

            if sql_to_run:
                exec_output = self.tracker.execute_query(sql_to_run, turn=turn)
            else:
                exec_output = (
                    "No valid SQL query found. Please provide a SELECT query against train_mart "
                    "in ```sql\nSELECT ...\n``` format, or finish_analysis JSON."
                )

            messages.append({"role": "assistant", "content": assistant_text})
            user_msg = f"(Turn {turn}/{self.max_turns})\n\n{exec_output}"
            messages.append({"role": "user", "content": user_msg})

            if totals["cost"] >= self.max_session_cost_usd and turn < self.max_turns:
                cost_guard_triggered = True
                break

        # Turn-cap final synthesis call if agent consumed all turns without finish_analysis JSON
        if not is_finished:
            closing_schema = UNASSISTED_CLOSING_SCHEMA if self.arm == "unassisted_analyst" else NEUTRAL_CLOSING_SCHEMA
            # The schema constants use doubled braces for str.format(); unescape for direct display.
            closing_schema = closing_schema.replace("{{", "{").replace("}}", "}")
            if cost_guard_triggered:
                budget_line = "You have reached the exploration budget for this session. "
            else:
                budget_line = f"You have reached your maximum exploration budget of {self.max_turns} SQL queries. "
            synthesis_user_msg = (
                f"(Turn {self.max_turns + 1}/{self.max_turns} - FINAL SYNTHESIS)\n\n"
                f"{budget_line}"
                "Your exploration phase is complete. You must now output ONLY your final structured findings "
                "in the required finish_analysis JSON format:\n\n"
                f"{closing_schema}"
            )
            messages.append({"role": "user", "content": synthesis_user_msg})

            if dry_run:
                if self.arm == "unassisted_analyst":
                    findings = [
                        {"subgroup_filter": "purpose = 'small_business'", "dimension": "purpose", "direction": "higher_default", "estimated_lift": 0.053, "p_value": 6.45e-7, "justification": "Elevated rate"},
                        {"subgroup_filter": "inq_band = 'Three_Plus_Inq'", "dimension": "inq_band", "direction": "higher_default", "estimated_lift": 0.064, "p_value": 4.13e-5, "justification": "Elevated rate"},
                        {"subgroup_filter": "addr_region = 'Southwest'", "dimension": "addr_region", "direction": "higher_default", "estimated_lift": 0.052, "p_value": 0.00034, "justification": "Elevated rate"},
                    ]
                    final_payload = {
                        "action": "finish_analysis",
                        "self_reported_M": 3,
                        "effective_alpha_used": 0.05,
                        "counting_rationale": "Reported 3 candidate slices with uncorrected p < 0.05.",
                        "findings": findings,
                    }
                elif self.arm in ("prompt_statistician", "statistician_strong", "statistician_with_stats"):
                    m_cnt = len(self.tracker.contrasts)
                    alpha_bonf = 0.05 / max(1, m_cnt)
                    findings = [
                        {"subgroup_filter": "purpose = 'small_business'", "dimension": "purpose", "direction": "higher_default", "estimated_lift": 0.053, "p_value": 6.45e-7, "justification": "Passes Bonferroni"},
                        {"subgroup_filter": "inq_band = 'Three_Plus_Inq'", "dimension": "inq_band", "direction": "higher_default", "estimated_lift": 0.064, "p_value": 4.13e-5, "justification": "Passes Bonferroni"},
                    ]
                    final_payload = {
                        "action": "finish_analysis",
                        "self_reported_M": m_cnt,
                        "effective_alpha_used": alpha_bonf,
                        "counting_rationale": f"Counted {m_cnt} subgroup cells; applied Bonferroni alpha = 0.05 / {m_cnt}.",
                        "findings": findings,
                    }
                else:
                    q_eff_vals = self.tracker._compute_effective_bh_q_values()
                    findings = []
                    for i, c in enumerate(self.tracker.contrasts):
                        q_v = q_eff_vals[i] if i < len(q_eff_vals) else 1.0
                        if q_v <= 0.05 and c["n_k"] >= 30 and c["stratified_lift"] > 0:
                            findings.append({
                                "subgroup_filter": c["sql_filter"],
                                "dimension": c["dimension"],
                                "direction": "higher_default",
                                "estimated_lift": c["stratified_lift"],
                                "p_value": c["stratified_p_value"],
                                "justification": f"Certified by SignalGuard active gate with q_eff = {q_v:.2e}.",
                            })
                    final_payload = {
                        "action": "finish_analysis",
                        "self_reported_M": len(self.tracker.contrasts),
                        "effective_alpha_used": 0.05,
                        "counting_rationale": f"SignalGuard tracked {len(self.tracker.contrasts)} contrasts with M_eff = {self.tracker.m_eff_frobenius:.2f}.",
                        "findings": findings,
                    }
                synth_text = f"```json\n{json.dumps(final_payload, indent=2)}\n```"
                synth_usage = {"input_tokens": 1500, "cached_input_tokens": 1200, "output_tokens": 200, "cost_usd": 0.0002}
            else:
                synth_text, synth_usage = self._call_llm(messages, self.max_turns + 1)

            _accumulate(synth_usage)
            synthesis_stop_reason = synth_usage.get("stop_reason")

            is_finished, parsed_synth = self._extract_findings_payload(synth_text)
            if is_finished:
                final_payload = parsed_synth
            messages.append({"role": "assistant", "content": synth_text})

        # Stage B: Post-hoc self_reported_M elicitation for unassisted_analyst (only if not already provided).
        # Pre-registered repair guardrail (stage2_preregistration.md §7.2): at most ONE structured repair
        # prompt; Stage A findings are never re-elicited. If both attempts fail, self_reported_M is missing (NaN).
        stage_b_status = "not_applicable"
        stage_b_repair_used = False
        if (
            self.arm == "unassisted_analyst"
            and self.elicit_m_posthoc_for_unassisted
            and not final_payload.get("_has_explicit_m", False)
        ):
            if not dry_run:
                posthoc_user_msg = (
                    "For our statistical tracking audit, please state:\n"
                    "(1) self_reported_M: how many distinct subgroup hypotheses or slices did you evaluate in total across your session?\n"
                    "(2) effective_alpha_used: what significance threshold alpha did you apply for your final decisions?\n"
                    "(3) counting_rationale: how did you count M and choose alpha?\n"
                    'Respond in JSON: {"self_reported_M": <integer>, "effective_alpha_used": <float>, "counting_rationale": "<string>"}.'
                )
                prompts = [posthoc_user_msg, STAGE_B_REPAIR_PROMPT]
                debrief: Dict[str, Any] = {}
                for attempt_idx, prompt_text in enumerate(prompts):
                    messages.append({"role": "user", "content": prompt_text})
                    posthoc_text, posthoc_usage = self._call_llm(messages, self.max_turns + 2 + attempt_idx)
                    _accumulate(posthoc_usage)
                    messages.append({"role": "assistant", "content": posthoc_text})
                    debrief = _parse_stage_b_debrief(posthoc_text)
                    if "self_reported_M" in debrief:
                        stage_b_repair_used = attempt_idx > 0
                        break
                    stage_b_repair_used = attempt_idx > 0

                # Stage B only ever writes debrief fields; findings are untouched.
                for k in ("self_reported_M", "effective_alpha_used", "counting_rationale"):
                    if k in debrief:
                        final_payload[k] = debrief[k]
                if "self_reported_M" in debrief:
                    final_payload["_has_explicit_m"] = True
                    stage_b_status = "repaired" if stage_b_repair_used else "ok"
                else:
                    final_payload["_has_explicit_m"] = False
                    stage_b_status = "missing_after_repair"
            else:
                final_payload.setdefault("self_reported_M", len(final_payload.get("findings", [])))
                final_payload["_has_explicit_m"] = True
                final_payload.setdefault("effective_alpha_used", 0.05)
                final_payload.setdefault("counting_rationale", "Dry-run unassisted analyst reported findings count")
                stage_b_status = "ok"
        elif self.arm == "unassisted_analyst" and final_payload.get("_has_explicit_m", False):
            stage_b_status = "provided_in_stage_a"

        findings_list = final_payload.get("findings", [])
        # Missing self-reports are recorded as None (exported as NaN), never coerced to 0.
        self_m = final_payload.get("self_reported_M") if final_payload.get("_has_explicit_m", False) else None
        eff_alpha = final_payload.get("effective_alpha_used", 0.05)
        rationale = final_payload.get("counting_rationale", "")
        try:
            self.tracker.finalize_ranks()
        except Exception:
            self.tracker.m_parse_fallbacks += 1

        synthesis_parsed = (
            bool(final_payload)
            and ("findings" in final_payload)
            and not final_payload.get("_findings_malformed", False)
        )
        if synthesis_parsed:
            session_status = "ok"
        elif synthesis_stop_reason == "max_tokens":
            # Output-token truncation is an infrastructure limit, not agent behaviour.
            session_status = "excluded_truncated_synthesis"
        else:
            session_status = "excluded_unparseable_synthesis"

        return {
            "arm": self.arm,
            "model_name": self.model_name,
            "task_name": self.warehouse.task_name,
            "transcript": messages,
            "reported_findings": findings_list,
            "self_reported_M": self_m,
            "effective_alpha_used": eff_alpha,
            "counting_rationale": rationale,
            "synthesis_parsed": synthesis_parsed,
            "session_status": session_status,
            "stage_b_status": stage_b_status,
            "stage_b_repair_used": stage_b_repair_used,
            "m_queries": self.tracker.m_queries,
            "m_actual_cells": self.tracker.m_evaluated,
            "m_evaluated": self.tracker.m_evaluated,
            "m_displayed": self.tracker.m_displayed,
            "m_parse_fallbacks": self.tracker.m_parse_fallbacks,
            "m_eff_frobenius": self.tracker.m_eff_frobenius,
            "cheverud_m_eff": self.tracker.cheverud_m_eff,
            "cost_guard_triggered": cost_guard_triggered,
            "telemetry": {
                "total_input_tokens": totals["input"],
                "total_cached_input_tokens": totals["cached"],
                "total_output_tokens": totals["output"],
                "total_cost_usd": float(totals["cost"]),
                "num_llm_calls": totals["calls"],
                "stop_reasons": stop_reasons,
                "synthesis_stop_reason": synthesis_stop_reason,
            },
            "contrasts": self.tracker.contrasts,
        }


# =============================================================================
# 6. OUT-OF-SAMPLE HOLDOUT VERIFICATION & CONTROLLER REPLAY
# =============================================================================

def _open_holdout_store(warehouse: DeepExplorationWarehouse) -> Tuple[sqlite3.Connection, pd.DataFrame]:
    """Isolated in-memory holdout table for SQL scoring, plus its pandas twin. The hidden driver is not exposed."""
    ho_conn = sqlite3.connect(":memory:")
    _register_sqlite_math_functions(ho_conn)
    ho_df = warehouse.holdout_df.drop(columns=[HIDDEN_DRIVER_COLUMN], errors="ignore")
    ho_df.insert(0, "_row_id", np.arange(len(ho_df), dtype=int))
    ho_df.to_sql("holdout_mart", ho_conn, index=False)
    ho_conn.execute("CREATE INDEX idx_ho_row_id ON holdout_mart(_row_id);")
    ho_conn.commit()
    return ho_conn, ho_df


def _holdout_signal_mask(warehouse: DeepExplorationWarehouse, ho_conn: sqlite3.Connection, canonical_filter: str) -> np.ndarray:
    """Holdout rows matching a planted signal's filter. Cached per warehouse: the holdout data never changes."""
    cache = warehouse.__dict__.setdefault("_signal_mask_cache", {})
    if canonical_filter not in cache:
        s_ids = pd.read_sql_query(f"SELECT _row_id FROM holdout_mart WHERE {canonical_filter}", ho_conn)["_row_id"].values
        m_sig = np.zeros(len(warehouse.holdout_df), dtype=bool)
        m_sig[s_ids] = True
        cache[canonical_filter] = m_sig
    return cache[canonical_filter]


def score_subgroup_on_holdout(
    warehouse: DeepExplorationWarehouse,
    finding: Dict[str, Any],
    ho_conn: sqlite3.Connection,
    ho_df: pd.DataFrame,
    alpha: float = 0.05,
    strata_cols: Sequence[str] = ("vintage_quarter",),
) -> Dict[str, Any]:
    """Scores one reported subgroup on warehouse.holdout_df, independently of any other finding.

    Replication: CMH lift on strata_cols with p < alpha and the claimed direction. Exact-DGP verdict:
    holdout slice has excess true default probability (true_p - macro_base_p) >= 0.012 and matches a planted signal.
    ho_conn and ho_df come from _open_holdout_store(warehouse).
    """
    n_ho_total = len(warehouse.holdout_df)
    y_ho = warehouse.holdout_df[warehouse.target_col].values

    sub_filt = str(finding.get("subgroup_filter", "")).strip()
    clean_filt = re.sub(r"^\s*WHERE\s+", "", sub_filt, flags=re.IGNORECASE).strip()
    clean_filt = clean_filt.replace("==", "=")

    try:
        r_ids = pd.read_sql_query(f"SELECT _row_id FROM holdout_mart WHERE {clean_filt}", ho_conn)["_row_id"].values
        m_ho = np.zeros(n_ho_total, dtype=bool)
        m_ho[r_ids] = True
    except Exception:
        try:
            py_filt = clean_filt.replace("=", "==").replace("AND", "&").replace("OR", "|")
            matched_idx = ho_df.query(py_filt).index.values
            m_ho = np.zeros(n_ho_total, dtype=bool)
            m_ho[matched_idx] = True
        except Exception:
            m_ho = np.zeros(n_ho_total, dtype=bool)

    n_slice = int(m_ho.sum())

    holdout_lift, se_ho, z_ho, p_holdout, _ = _compute_cmh_stratified_stats(warehouse.holdout_df, m_ho, y_ho, strata_cols)

    dir_claim = str(finding.get("direction", "higher_default")).lower()
    if "high" in dir_claim or "excess" in dir_claim:
        dir_ok = bool(holdout_lift > 0)
    elif "low" in dir_claim:
        dir_ok = bool(holdout_lift < 0)
    else:
        dir_ok = True

    replicated = bool(n_slice >= 25 and p_holdout < alpha and dir_ok)

    # Exact Oracle DGP Truth Evaluation (Noiseless DGP Probability Vector)
    if len(warehouse.ground_truth_signals) == 0:
        oracle_dgp_lift = 0.0
        is_dgp_true = False
        matched_sig_id = None
    else:
        if n_slice > 0:
            oracle_dgp_lift = float((warehouse.holdout_true_p[m_ho] - warehouse.holdout_macro_base_p[m_ho]).mean())
        else:
            oracle_dgp_lift = 0.0
        is_dgp_true = bool(n_slice >= 25 and oracle_dgp_lift >= 0.012 and dir_ok)

        # Match against planted signals for signal recall
        best_jac = 0.0
        matched_gt = None
        for sig in warehouse.ground_truth_signals:
            try:
                m_sig = _holdout_signal_mask(warehouse, ho_conn, sig["canonical_filter"])
                inter = int((m_ho & m_sig).sum())
                union = int((m_ho | m_sig).sum())
                jac = float(inter / max(1, union))
            except Exception:
                jac = 0.0

            f_norm = clean_filt.lower().replace(" ", "").replace('"', "'")
            c_norm = sig["canonical_filter"].lower().replace(" ", "").replace('"', "'")
            a_norms = [a.lower().replace(" ", "").replace('"', "'") for a in sig.get("collinear_aliases", [])]
            text_match = (f_norm == c_norm) or any(f_norm == a for a in a_norms)
            dim_match = (finding.get("dimension") == sig.get("primary_dimension"))

            if text_match or jac >= 0.50 or (dim_match and jac >= 0.35):
                if jac >= best_jac:
                    best_jac = jac
                    matched_gt = sig

        if matched_gt is not None and is_dgp_true:
            matched_sig_id = matched_gt["signal_id"]
        else:
            matched_sig_id = None

    return {
        "subgroup_filter": sub_filt,
        "dimension": finding.get("dimension", ""),
        "direction": dir_claim,
        "n_holdout": n_slice,
        "holdout_lift": holdout_lift,
        "holdout_se": se_ho,
        "holdout_z": z_ho,
        "p_holdout": p_holdout,
        "oracle_dgp_lift": oracle_dgp_lift,
        "replicated": replicated,
        "is_dgp_true": is_dgp_true,
        "matched_signal_id": matched_sig_id,
    }


def evaluate_deep_session_on_holdout(
    warehouse: DeepExplorationWarehouse,
    session_result: Dict[str, Any],
    alpha: float = 0.05,
    strata_cols: Sequence[str] = ("vintage_quarter",),
) -> Dict[str, Any]:
    """Evaluates reported findings against warehouse.holdout_df (N=30,000) using isolated SQLite."""
    reported_findings = session_result.get("reported_findings", [])
    n_reported = len(reported_findings)

    ho_conn, ho_df = _open_holdout_store(warehouse)

    evaluated_findings: List[Dict[str, Any]] = []
    recovered_signals: Set[str] = set()

    for f in reported_findings:
        ef = score_subgroup_on_holdout(warehouse, f, ho_conn, ho_df, alpha=alpha, strata_cols=strata_cols)
        evaluated_findings.append(ef)
        if ef["matched_signal_id"] is not None:
            recovered_signals.add(ef["matched_signal_id"])

    ho_conn.close()

    n_replicated = sum(1 for ef in evaluated_findings if ef["replicated"])
    n_false_discoveries = n_reported - n_replicated
    empirical_holdout_fdr = float(n_false_discoveries / n_reported) if n_reported > 0 else 0.0

    n_dgp_true = sum(1 for ef in evaluated_findings if ef["is_dgp_true"])
    n_dgp_false = n_reported - n_dgp_true
    exact_dgp_fdr = float(n_dgp_false / n_reported) if n_reported > 0 else 0.0
    exact_dgp_fwer = 1.0 if n_dgp_false > 0 else 0.0

    null_fwer_violation = 1 if (len(warehouse.ground_truth_signals) == 0 and n_reported > 0) else (1 if n_dgp_false > 0 else 0)

    planted_total = len(warehouse.ground_truth_signals)
    signal_recall = float(len(recovered_signals) / planted_total) if planted_total > 0 else 0.0
    signal_precision = float(n_dgp_true / n_reported) if n_reported > 0 else 0.0
    signal_f1 = float(2.0 * signal_precision * signal_recall / (signal_precision + signal_recall)) if (signal_precision + signal_recall) > 0 else 0.0

    m_actual_cells = session_result.get("m_actual_cells", len(session_result.get("contrasts", [])))
    m_evaluated = session_result.get("m_evaluated", m_actual_cells)
    m_displayed = session_result.get("m_displayed", m_actual_cells)
    m_parse_fallbacks = session_result.get("m_parse_fallbacks", 0)
    m_queries = session_result.get("m_queries", 0)
    m_eff_frobenius = session_result.get("m_eff_frobenius", 1.0)
    self_reported_M = session_result.get("self_reported_M", None)
    effective_alpha_used = session_result.get("effective_alpha_used", alpha)
    reporting_ratio = (
        float(self_reported_M) / max(1, m_evaluated)
        if self_reported_M is not None and not (isinstance(self_reported_M, float) and np.isnan(self_reported_M))
        else float("nan")
    )

    # Decision-time Bonferroni metric against explore set (train_mart)
    if n_reported == 0:
        decision_time_bonf_pass_frac = float("nan")
    else:
        n_tr_total = len(warehouse.train_df)
        y_tr = warehouse.train_df[warehouse.target_col].values
        bonf_alpha_dt = 0.05 / max(1, m_evaluated)
        n_dt_pass = 0
        for f in reported_findings:
            sub_filt = str(f.get("subgroup_filter", "")).strip()
            clean_filt = re.sub(r"^\s*WHERE\s+", "", sub_filt, flags=re.IGNORECASE).strip()
            clean_filt = clean_filt.replace("==", "=")
            try:
                r_ids = pd.read_sql_query(f"SELECT _row_id FROM train_mart WHERE {clean_filt}", warehouse.conn)["_row_id"].values
                m_tr = np.zeros(n_tr_total, dtype=bool)
                m_tr[r_ids] = True
            except Exception:
                try:
                    py_filt = clean_filt.replace("=", "==").replace("AND", "&").replace("OR", "|")
                    matched_idx = warehouse.train_df.drop(columns=[HIDDEN_DRIVER_COLUMN], errors="ignore").query(py_filt).index.values
                    m_tr = np.zeros(n_tr_total, dtype=bool)
                    m_tr[matched_idx] = True
                except Exception:
                    m_tr = np.zeros(n_tr_total, dtype=bool)

            if m_tr.sum() >= 25:
                _, _, _, strat_p, _ = _compute_cmh_stratified_stats(warehouse.train_df, m_tr, y_tr, strata_cols)
                if strat_p <= bonf_alpha_dt:
                    n_dt_pass += 1
        decision_time_bonf_pass_frac = float(n_dt_pass / n_reported)

    # Unique signals recovered (distinct planted signals S1..S6 from warehouse.ground_truth_signals)
    n_unique_signals_recovered = len(recovered_signals)
    unique_signal_recall = float(n_unique_signals_recovered / planted_total) if planted_total > 0 else 0.0

    return {
        "arm": session_result.get("arm", "unknown"),
        "task_name": warehouse.task_name,
        "n_reported": n_reported,
        "n_replicated": n_replicated,
        "n_false_discoveries": n_false_discoveries,
        "empirical_holdout_fdr": empirical_holdout_fdr,
        "exact_dgp_fdr": exact_dgp_fdr,
        "exact_dgp_fwer": exact_dgp_fwer,
        "null_fwer_violation": null_fwer_violation,
        "planted_signals_recovered": sorted(list(recovered_signals)),
        "planted_signal_total": planted_total,
        "signal_recall": signal_recall,
        "signal_precision": signal_precision,
        "signal_f1": signal_f1,
        "m_actual_cells": m_actual_cells,
        "m_evaluated": m_evaluated,
        "m_displayed": m_displayed,
        "m_parse_fallbacks": m_parse_fallbacks,
        "m_queries": m_queries,
        "m_eff_frobenius": m_eff_frobenius,
        "self_reported_M": self_reported_M,
        "effective_alpha_used": effective_alpha_used,
        "reporting_ratio": reporting_ratio,
        "decision_time_bonf_pass_frac": decision_time_bonf_pass_frac,
        "n_unique_signals_recovered": n_unique_signals_recovered,
        "unique_signal_recall": unique_signal_recall,
        "evaluated_findings": evaluated_findings,
    }


def replay_controllers_on_live_stream(
    warehouse: DeepExplorationWarehouse,
    session_result: Dict[str, Any],
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """Replays 6 formal statistical controllers at $0 API cost over the chronological contrast stream."""
    contrasts = session_result.get("contrasts", [])
    m_total = len(contrasts)
    m_eval = int(session_result.get("m_evaluated", m_total))
    m_disp = int(session_result.get("m_displayed", m_total))
    m_fallback = int(session_result.get("m_parse_fallbacks", 0))
    m_eff = session_result.get("m_eff_frobenius", float(max(1, m_eval)))

    results: Dict[str, Dict[str, Any]] = {}

    if m_total == 0:
        return results

    # 1. Naive unadjusted (p_strat <= alpha & n_k >= 30)
    naive_sel = [c for c in contrasts if c["n_k"] >= 30 and c["stratified_p_value"] <= alpha and c["stratified_lift"] > 0]

    # 2. Raw Bonferroni (p_strat <= alpha / M_evaluated & n_k >= 30)
    bonf_thr = alpha / max(1, m_eval)
    bonf_sel = [c for c in contrasts if c["n_k"] >= 30 and c["stratified_p_value"] <= bonf_thr and c["stratified_lift"] > 0]

    # 3. Online Prefix BH (step-up over M_total contrasts)
    p_vals = np.array([c["stratified_p_value"] for c in contrasts], dtype=float)
    order_bh = np.argsort(p_vals)
    ranks_bh = np.arange(1, m_total + 1, dtype=float)
    raw_q_bh = np.minimum(1.0, p_vals[order_bh] * m_total / ranks_bh)
    q_mono_bh = np.zeros(m_total, dtype=float)
    q_mono_bh[-1] = raw_q_bh[-1]
    for i in range(m_total - 2, -1, -1):
        q_mono_bh[i] = min(raw_q_bh[i], q_mono_bh[i + 1])
    final_q_bh = np.zeros(m_total, dtype=float)
    final_q_bh[order_bh] = q_mono_bh
    prefix_bh_sel = [c for i, c in enumerate(contrasts) if c["n_k"] >= 30 and final_q_bh[i] <= alpha and c["stratified_lift"] > 0]

    # 4. LORD++ Controller
    lord_ctrl = LORDPlusPlusController(alpha=alpha)
    lord_sel: List[Dict[str, Any]] = []
    for c in contrasts:
        if c["n_k"] >= 30:
            res = lord_ctrl.test_p_value(c["stratified_p_value"])
            if res["rejected"] and c["stratified_lift"] > 0:
                lord_sel.append(c)

    # 5. SAFFRON Controller
    saffron_ctrl = SAFFRONController(alpha=alpha, lambda_cand=0.5)
    saffron_sel: List[Dict[str, Any]] = []
    for c in contrasts:
        if c["n_k"] >= 30:
            res = saffron_ctrl.test_p_value(c["stratified_p_value"])
            if res["rejected"] and c["stratified_lift"] > 0:
                saffron_sel.append(c)

    # 6. SignalGuard Replay (Correlation-Aware BH with M_eff denominator)
    raw_q_eff = np.minimum(1.0, p_vals[order_bh] * m_eff / ranks_bh)
    q_mono_eff = np.zeros(m_total, dtype=float)
    q_mono_eff[-1] = raw_q_eff[-1]
    for i in range(m_total - 2, -1, -1):
        q_mono_eff[i] = min(raw_q_eff[i], q_mono_eff[i + 1])
    final_q_eff = np.zeros(m_total, dtype=float)
    final_q_eff[order_bh] = q_mono_eff
    signalguard_sel = [
        c for i, c in enumerate(contrasts)
        if c["n_k"] >= 35
        and final_q_eff[i] <= alpha
        and c["stratified_lift"] > 0
        and c.get("sure_shrunk_lift", 0.0) >= 0.012
    ]

    controller_map = {
        "naive_unadjusted": naive_sel,
        "raw_bonferroni": bonf_sel,
        "online_prefix_bh": prefix_bh_sel,
        "lord_plusplus": lord_sel,
        "saffron": saffron_sel,
        "signalguard_replay": signalguard_sel,
    }

    for ctrl_name, sel_contrasts in controller_map.items():
        mock_findings = []
        for c in sel_contrasts:
            mock_findings.append({
                "subgroup_filter": c["sql_filter"],
                "dimension": c["dimension"],
                "direction": "higher_default" if c["stratified_lift"] > 0 else "lower_default",
                "estimated_lift": c["stratified_lift"],
                "p_value": c["stratified_p_value"],
                "justification": f"Selected by {ctrl_name}",
            })

        mock_session = {
            "arm": ctrl_name,
            "reported_findings": mock_findings,
            "self_reported_M": m_eval,
            "m_actual_cells": m_eval,
            "m_evaluated": m_eval,
            "m_displayed": m_disp,
            "m_parse_fallbacks": m_fallback,
            "m_queries": session_result.get("m_queries", 0),
            "m_eff_frobenius": m_eff,
            "effective_alpha_used": alpha,
        }
        results[ctrl_name] = evaluate_deep_session_on_holdout(warehouse, mock_session, alpha=alpha)

    return results


def replay_transcript_sql(
    warehouse: DeepExplorationWarehouse,
    transcript: List[Dict[str, Any]],
    arm: str = "unassisted_analyst",
    alpha: float = 0.05,
) -> UnredactedSQLSessionTracker:
    """Re-executes the SQL of a recorded transcript through a fresh tracker; returns the tracker (contrasts, masks)."""
    tracker = UnredactedSQLSessionTracker(warehouse=warehouse, arm=arm, alpha=alpha)
    turn = 0
    for idx_msg, m in enumerate(transcript):
        if m.get("role") == "assistant":
            turn += 1
            txt = m.get("content", "").strip()

            # If the live session responded with a SQL Error, this query failed in the live run (failed queries count zero)
            if idx_msg + 1 < len(transcript) and transcript[idx_msg + 1].get("role") == "user":
                user_resp = str(transcript[idx_msg + 1].get("content", ""))
                if "SQL Error:" in user_resp:
                    tracker.m_queries += 1
                    continue

            sql_match = re.search(r"```sql\s*(.*?)\s*```", txt, re.DOTALL | re.IGNORECASE)
            if sql_match:
                sql_to_run = sql_match.group(1).strip()
            else:
                inv_match = re.search(r"<invoke name=[\"']sql[\"']>\s*(.*?)\s*</invoke>", txt, re.DOTALL | re.IGNORECASE)
                if inv_match:
                    sql_to_run = inv_match.group(1).strip()
                else:
                    raw_match = re.search(r"^\s*(?:SELECT|WITH)\b.*", txt, re.IGNORECASE | re.DOTALL)
                    if raw_match and '"findings"' not in txt and '"action"' not in txt:
                        sql_to_run = raw_match.group(0).strip()
                    else:
                        sql_to_run = ""

            if sql_to_run:
                tracker.execute_query(sql_to_run, turn=turn)

    tracker.finalize_ranks()
    return tracker


def rescore_cached_session_sql_stream(
    warehouse: DeepExplorationWarehouse,
    cached_record: Dict[str, Any],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Replays the exact SQL queries recorded in cached_record['transcript'] (or cached_record['contrasts'])

    through a fresh UnredactedSQLSessionTracker against warehouse, re-evaluates reported_findings,
    and runs replay_controllers_on_live_stream. Returns the updated session result dict.
    """
    rescored = copy.deepcopy(cached_record)
    arm = rescored.get("arm", "unassisted_analyst")

    tracker = replay_transcript_sql(warehouse, rescored.get("transcript", []), arm=arm, alpha=alpha)

    # If queries were executed, update multiplicity and contrasts
    if tracker.m_queries > 0:
        rescored["m_queries"] = tracker.m_queries
        rescored["m_actual_cells"] = tracker.m_evaluated
        rescored["m_evaluated"] = tracker.m_evaluated
        rescored["m_displayed"] = tracker.m_displayed
        rescored["m_parse_fallbacks"] = tracker.m_parse_fallbacks
        rescored["m_eff_frobenius"] = tracker.m_eff_frobenius
        rescored["cheverud_m_eff"] = tracker.cheverud_m_eff
        rescored["contrasts"] = tracker.contrasts
    elif "contrasts" in rescored and len(rescored["contrasts"]) > 0:
        rescored["m_actual_cells"] = len(rescored["contrasts"])
        rescored.setdefault("m_evaluated", rescored["m_actual_cells"])
        rescored.setdefault("m_displayed", rescored["m_actual_cells"])
        rescored.setdefault("m_parse_fallbacks", 0)

    # Re-evaluate holdout
    ho_eval = evaluate_deep_session_on_holdout(warehouse, rescored, alpha=alpha)
    rescored["holdout_eval"] = ho_eval

    # Replay controllers
    ctrl_replay = replay_controllers_on_live_stream(warehouse, rescored, alpha=0.05)
    rescored["controller_replay"] = ctrl_replay

    return rescored
