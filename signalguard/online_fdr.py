"""Online False Discovery Rate (FDR) Controllers & Paired Cluster Bootstrap Engine.

Implements formal online multiple testing procedures for streaming / agentic hypothesis tests:
  - LORD++ (Ramdas et al., 2017): Online alpha-wealth spending with discovery wealth recovery.
  - SAFFRON (Ramdas et al., 2018): Candidate-aware online alpha-wealth spending, preserving wealth
    for non-candidate slices.
  - Paired Cluster Bootstrap (Efron & Tibshirani, 1993; Cameron et al., 2008): Clustered resampling
    across identical task/seed splits for paired treatment effect differences (Delta FDR, Delta F1).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd


# =============================================================================
# 1. MONOTONE GAMMA SEQUENCE FOR ONLINE FDR
# =============================================================================

def _gamma_raw_single(m: float) -> float:
    """Computes unnormalized raw gamma value for integer/float m >= 1."""
    m_val = max(float(m), 1.0)
    log_m = np.log(max(m_val, 1.0))
    num = np.log(max(m_val, 2.0))
    den = m_val * np.exp(np.sqrt(log_m))
    return float(num / den)


def default_gamma_schedule(max_steps: int = 2000) -> np.ndarray:
    """Computes the standard monotone LORD++/SAFFRON gamma sequence.

    Formula:
        gamma_m proportional to log(max(m, 2)) / (m * exp(sqrt(log(m)))), m = 1 ... max_steps
    Normalized so that sum_{m=1}^{max_steps} gamma_m == 1.0.

    Parameters:
        max_steps: Number of initial steps in the schedule (default: 2000).

    Returns:
        np.ndarray of shape (max_steps,) with sum == 1.0.
    """
    m = np.arange(1, max_steps + 1, dtype=float)
    log_m = np.log(np.maximum(m, 1.0))
    num = np.log(np.maximum(m, 2.0))
    den = m * np.exp(np.sqrt(log_m))
    raw = num / den
    total = np.sum(raw)
    return raw / total


# =============================================================================
# 2. LORD++ ONLINE FDR CONTROLLER (Ramdas et al., 2017)
# =============================================================================

class LORDPlusPlusController:
    """Online False Discovery Rate control via LORD++ (Ramdas et al., 2017).

    Guarantees online FDR control at level alpha for sequential hypotheses:
      alpha_t = gamma_t * W0 + (alpha - W0) * gamma_{t - tau_1} * I{tau_1 < t}
                + alpha * sum_{j >= 2: tau_j < t} gamma_{t - tau_j}
    """

    def __init__(
        self,
        alpha: float = 0.05,
        w0: Optional[float] = None,
        max_steps: int = 2000,
    ):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)

        if w0 is None:
            self.w0 = 0.5 * self.alpha
        else:
            if not (0.0 <= w0 <= self.alpha):
                raise ValueError(f"w0 must be in [0, alpha], got {w0} for alpha={alpha}")
            self.w0 = float(w0)

        self.gamma = default_gamma_schedule(max_steps=max_steps)
        self._raw_scale = float(self.gamma[0] / _gamma_raw_single(1.0))
        self.discovery_times: List[int] = []
        self.step_idx: int = 0

    def _ensure_gamma(self, required_len: int) -> None:
        """Dynamically extends the gamma sequence if step t exceeds current capacity."""
        if required_len > len(self.gamma):
            curr_len = len(self.gamma)
            new_len = max(required_len + 1000, curr_len * 2)
            m_extra = np.arange(curr_len + 1, new_len + 1, dtype=float)
            log_extra = np.log(np.maximum(m_extra, 1.0))
            num_extra = np.log(np.maximum(m_extra, 2.0))
            den_extra = m_extra * np.exp(np.sqrt(log_extra))
            raw_extra = num_extra / den_extra
            gamma_extra = raw_extra * self._raw_scale
            self.gamma = np.concatenate([self.gamma, gamma_extra])

    def reset(self) -> None:
        """Resets controller state to initial empty history."""
        self.discovery_times = []
        self.step_idx = 0

    def test_p_value(self, p_value: float) -> Dict[str, Any]:
        """Tests sequential p-value under LORD++ online FDR rule.

        Returns:
            Dict containing step, p_value, alpha_t, rejected, and n_discoveries.
        """
        self.step_idx += 1
        t = self.step_idx
        self._ensure_gamma(t)

        alpha_t = self.gamma[t - 1] * self.w0
        if len(self.discovery_times) > 0:
            tau_1 = self.discovery_times[0]
            if tau_1 < t:
                lag_1 = t - tau_1
                self._ensure_gamma(lag_1)
                alpha_t += (self.alpha - self.w0) * self.gamma[lag_1 - 1]

            for tau_j in self.discovery_times[1:]:
                if tau_j < t:
                    lag_j = t - tau_j
                    self._ensure_gamma(lag_j)
                    alpha_t += self.alpha * self.gamma[lag_j - 1]

        p_val = float(p_value)
        rejected = bool(p_val <= alpha_t)
        if rejected:
            self.discovery_times.append(t)

        return {
            "step": t,
            "p_value": p_val,
            "alpha_t": float(alpha_t),
            "rejected": rejected,
            "n_discoveries": len(self.discovery_times),
        }


# =============================================================================
# 3. SAFFRON ONLINE FDR CONTROLLER (Ramdas et al., 2018)
# =============================================================================

class SAFFRONController:
    """Online False Discovery Rate control via SAFFRON (Ramdas et al., 2018).

    Adaptive candidate-aware online FDR rule. Non-candidate p-values (p > lambda)
    do not advance the gamma wealth penalty, preserving alpha-wealth across null streams.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        w0: Optional[float] = None,
        lambda_cand: float = 0.5,
        max_steps: int = 2000,
    ):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not (0.0 < lambda_cand < 1.0):
            raise ValueError(f"lambda_cand must be in (0, 1), got {lambda_cand}")

        self.alpha = float(alpha)
        self.lambda_cand = float(lambda_cand)

        max_w0 = (1.0 - self.lambda_cand) * self.alpha
        if w0 is None:
            self.w0 = 0.5 * max_w0
        else:
            if not (0.0 <= w0 < max_w0):
                raise ValueError(
                    f"w0 must be in [0, (1 - lambda) * alpha) = [0, {max_w0:.6f}), got {w0}"
                )
            self.w0 = float(w0)

        self.gamma = default_gamma_schedule(max_steps=max_steps)
        self._raw_scale = float(self.gamma[0] / _gamma_raw_single(1.0))
        self.discovery_times: List[int] = []
        self.candidate_history: List[bool] = []
        self.step_idx: int = 0

    def _ensure_gamma(self, required_len: int) -> None:
        """Dynamically extends the gamma sequence if required step exceeds current capacity."""
        if required_len > len(self.gamma):
            curr_len = len(self.gamma)
            new_len = max(required_len + 1000, curr_len * 2)
            m_extra = np.arange(curr_len + 1, new_len + 1, dtype=float)
            log_extra = np.log(np.maximum(m_extra, 1.0))
            num_extra = np.log(np.maximum(m_extra, 2.0))
            den_extra = m_extra * np.exp(np.sqrt(log_extra))
            raw_extra = num_extra / den_extra
            gamma_extra = raw_extra * self._raw_scale
            self.gamma = np.concatenate([self.gamma, gamma_extra])

    def reset(self) -> None:
        """Resets controller state to initial empty history."""
        self.discovery_times = []
        self.candidate_history = []
        self.step_idx = 0

    def test_p_value(self, p_value: float) -> Dict[str, Any]:
        """Tests sequential p-value under SAFFRON candidate-aware online FDR rule."""
        self.step_idx += 1
        t = self.step_idx

        # Candidate count before step t: C_{0, t} = sum_{i < t} C_i
        c_0_t = sum(self.candidate_history)
        k_0 = max(1, t - c_0_t)
        self._ensure_gamma(k_0)

        term1 = self.w0 * self.gamma[k_0 - 1]
        term2 = 0.0
        term3 = 0.0

        if len(self.discovery_times) > 0:
            tau_1 = self.discovery_times[0]
            if tau_1 < t:
                # C_{1, t} = sum_{i = tau_1 + 1}^{t - 1} C_i
                c_1_t = sum(self.candidate_history[tau_1 : t - 1])
                k_1 = max(1, t - tau_1 - c_1_t)
                self._ensure_gamma(k_1)
                term2 = ((1.0 - self.lambda_cand) * self.alpha - self.w0) * self.gamma[k_1 - 1]

            for tau_j in self.discovery_times[1:]:
                if tau_j < t:
                    c_j_t = sum(self.candidate_history[tau_j : t - 1])
                    k_j = max(1, t - tau_j - c_j_t)
                    self._ensure_gamma(k_j)
                    term3 += (1.0 - self.lambda_cand) * self.alpha * self.gamma[k_j - 1]

        alpha_tilde = term1 + term2 + term3
        alpha_t = min(self.lambda_cand, alpha_tilde)

        p_val = float(p_value)
        rejected = bool(p_val <= alpha_t)
        if rejected:
            self.discovery_times.append(t)

        is_cand = bool(p_val <= self.lambda_cand)
        self.candidate_history.append(is_cand)

        return {
            "step": t,
            "p_value": p_val,
            "alpha_t": float(alpha_t),
            "is_candidate": is_cand,
            "rejected": rejected,
            "n_discoveries": len(self.discovery_times),
        }


# =============================================================================
# 4. PAIRED CLUSTER BOOTSTRAP ENGINE (Phase 2 Cross-Validation CIs)
# =============================================================================

def paired_cluster_bootstrap_phase2(
    records: Sequence[Dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Computes paired cluster bootstrap confidence intervals across Phase 2 sessions.

    Resamples the 12 (task, seed) clusters with replacement, ensuring identical cluster
    draws across all arms so paired comparisons (Delta FDR, Delta F1) are exact.

    Parameters:
        records: List of 240 Phase 2 session records from phase2_v2_contrast_cache.jsonl.
        n_boot: Number of bootstrap iterations (default: 10000).
        seed: Random seed for cluster resampling.

    Returns:
        Dict with keys:
          'per_model_arm_df': DataFrame with 20 rows (5 models x 4 arms), point means,
                              bootstrap SEs, 95% CIs, and paired deltas vs SignalGuard.
          'pooled_arm_df': DataFrame with 4 rows (pooled across 60 sessions per arm),
                           pooled precision, recall, F1, Delta FDR vs SignalGuard, and p-values.
    """
    df = pd.DataFrame(records)

    # Establish sorted canonical cluster map (task, seed)
    clusters = sorted(list(set((r["task"], int(r["seed"])) for r in records)))
    n_clusters = len(clusters)
    cluster_map = {c: i for i, c in enumerate(clusters)}
    df["cluster_id"] = [cluster_map[(r["task"], int(r["seed"]))] for _, r in df.iterrows()]

    models = sorted(df["model"].unique())
    arms = ["unassisted", "bonferroni", "benjamini_hochberg", "signalguard"]
    sg_idx = arms.index("signalguard")

    # Every (model, arm, cluster) cell must hold exactly one record: missing cells would be zero-filled and
    # duplicates silently collapsed, both biasing the bootstrap.
    cell_counts = df[df["arm"].isin(arms)].groupby(["model", "arm", "cluster_id"]).size()
    full_index = pd.MultiIndex.from_product([models, arms, range(n_clusters)], names=["model", "arm", "cluster_id"])
    cell_counts = cell_counts.reindex(full_index, fill_value=0)
    bad = cell_counts[cell_counts != 1]
    if len(bad):
        raise ValueError(
            f"paired_cluster_bootstrap_phase2 needs exactly one record per (model, arm, cluster): "
            f"{int((bad == 0).sum())} missing, {int((bad > 1).sum())} duplicated; first: {bad.index[0]}"
        )

    rng = np.random.default_rng(seed)
    # Common cluster bootstrap draws: shape (n_boot, n_clusters)
    boot_clusters = rng.choice(n_clusters, size=(n_boot, n_clusters), replace=True)

    # -------------------------------------------------------------------------
    # Part 1: Per-Model-Arm DataFrame (20 rows)
    # -------------------------------------------------------------------------
    per_model_rows = []

    for model in models:
        df_m = df[df["model"] == model]

        # Pre-extract (4 arms, 12 clusters) matrices
        fdr_mat = np.zeros((len(arms), n_clusters))
        prec_mat = np.zeros((len(arms), n_clusters))
        rec_mat = np.zeros((len(arms), n_clusters))
        f1_mat = np.zeros((len(arms), n_clusters))

        for a_idx, arm in enumerate(arms):
            sub_a = df_m[df_m["arm"] == arm]
            for c_idx in range(n_clusters):
                row = sub_a[sub_a["cluster_id"] == c_idx]
                if len(row) > 0:
                    r0 = row.iloc[0]
                    fdr_mat[a_idx, c_idx] = float(r0["empirical_fdr"])
                    prec_mat[a_idx, c_idx] = float(r0["precision"])
                    rec_mat[a_idx, c_idx] = float(r0["signal_recall"])
                    f1_mat[a_idx, c_idx] = float(r0["discovery_f1"])

        # Vectorized resampling across all arms simultaneously:
        # shape: (4, n_boot, n_clusters) -> mean over clusters -> shape: (4, n_boot)
        boot_fdr = fdr_mat[:, boot_clusters].mean(axis=2)
        boot_prec = prec_mat[:, boot_clusters].mean(axis=2)
        boot_rec = rec_mat[:, boot_clusters].mean(axis=2)
        boot_f1 = f1_mat[:, boot_clusters].mean(axis=2)

        # Paired differences vs signalguard:
        # Delta FDR = FDR_arm - FDR_signalguard (positive = arm is worse / higher FDR)
        # Delta F1 = F1_signalguard - F1_arm (positive = signalguard is better / higher F1)
        boot_delta_fdr = boot_fdr - boot_fdr[sg_idx : sg_idx + 1, :]
        boot_delta_f1 = boot_f1[sg_idx : sg_idx + 1, :] - boot_f1

        for a_idx, arm in enumerate(arms):
            pt_fdr = float(fdr_mat[a_idx].mean())
            pt_prec = float(prec_mat[a_idx].mean())
            pt_rec = float(rec_mat[a_idx].mean())
            pt_f1 = float(f1_mat[a_idx].mean())

            fdr_ci = np.percentile(boot_fdr[a_idx], [2.5, 97.5])
            prec_ci = np.percentile(boot_prec[a_idx], [2.5, 97.5])
            rec_ci = np.percentile(boot_rec[a_idx], [2.5, 97.5])
            f1_ci = np.percentile(boot_f1[a_idx], [2.5, 97.5])

            pt_d_fdr = float(pt_fdr - fdr_mat[sg_idx].mean())
            pt_d_f1 = float(f1_mat[sg_idx].mean() - pt_f1)
            d_fdr_ci = np.percentile(boot_delta_fdr[a_idx], [2.5, 97.5])
            d_f1_ci = np.percentile(boot_delta_f1[a_idx], [2.5, 97.5])

            per_model_rows.append({
                "model": model,
                "arm": arm,
                "n_sessions": n_clusters,
                "fdr_mean": round(pt_fdr, 2),
                "fdr_se": round(float(np.std(boot_fdr[a_idx], ddof=1)), 2),
                "fdr_ci_low": round(float(fdr_ci[0]), 2),
                "fdr_ci_high": round(float(fdr_ci[1]), 2),
                "precision_mean": round(pt_prec, 2),
                "precision_se": round(float(np.std(boot_prec[a_idx], ddof=1)), 2),
                "precision_ci_low": round(float(prec_ci[0]), 2),
                "precision_ci_high": round(float(prec_ci[1]), 2),
                "recall_mean": round(pt_rec, 2),
                "recall_se": round(float(np.std(boot_rec[a_idx], ddof=1)), 2),
                "recall_ci_low": round(float(rec_ci[0]), 2),
                "recall_ci_high": round(float(rec_ci[1]), 2),
                "f1_mean": round(pt_f1, 4),
                "f1_se": round(float(np.std(boot_f1[a_idx], ddof=1)), 4),
                "f1_ci_low": round(float(f1_ci[0]), 4),
                "f1_ci_high": round(float(f1_ci[1]), 4),
                "delta_fdr_mean": round(pt_d_fdr, 2),
                "delta_fdr_se": round(float(np.std(boot_delta_fdr[a_idx], ddof=1)), 2),
                "delta_fdr_ci_low": round(float(d_fdr_ci[0]), 2),
                "delta_fdr_ci_high": round(float(d_fdr_ci[1]), 2),
                "delta_f1_mean": round(pt_d_f1, 4),
                "delta_f1_se": round(float(np.std(boot_delta_f1[a_idx], ddof=1)), 4),
                "delta_f1_ci_low": round(float(d_f1_ci[0]), 4),
                "delta_f1_ci_high": round(float(d_f1_ci[1]), 4),
            })

    per_model_arm_df = pd.DataFrame(per_model_rows)

    # -------------------------------------------------------------------------
    # Part 2: Pooled Arm DataFrame (4 rows, pooled across all 60 sessions per arm)
    # -------------------------------------------------------------------------
    fdr_sums = np.zeros((len(arms), n_clusters))
    n_rep_sums = np.zeros((len(arms), n_clusters))
    n_rpt_sums = np.zeros((len(arms), n_clusters))
    rec_sums = np.zeros((len(arms), n_clusters))
    f1_sums = np.zeros((len(arms), n_clusters))
    n_sessions_per_arm = len(models) * n_clusters  # 60

    for a_idx, arm in enumerate(arms):
        sub_a = df[df["arm"] == arm]
        for c_idx in range(n_clusters):
            c_rows = sub_a[sub_a["cluster_id"] == c_idx]
            fdr_sums[a_idx, c_idx] = float(c_rows["empirical_fdr"].sum())
            n_rep_sums[a_idx, c_idx] = float(c_rows["n_replicated"].sum())
            n_rpt_sums[a_idx, c_idx] = float(c_rows["n_reported"].sum())
            rec_sums[a_idx, c_idx] = float(c_rows["signal_recall"].sum())
            f1_sums[a_idx, c_idx] = float(c_rows["discovery_f1"].sum())

    boot_pool_fdr = fdr_sums[:, boot_clusters].sum(axis=2) / float(n_sessions_per_arm)
    boot_pool_n_rep = n_rep_sums[:, boot_clusters].sum(axis=2)
    boot_pool_n_rpt = n_rpt_sums[:, boot_clusters].sum(axis=2)
    boot_pool_prec = np.where(boot_pool_n_rpt > 0, (boot_pool_n_rep / boot_pool_n_rpt) * 100.0, 100.0)
    boot_pool_rec = rec_sums[:, boot_clusters].sum(axis=2) / float(n_sessions_per_arm)
    boot_pool_f1 = f1_sums[:, boot_clusters].sum(axis=2) / float(n_sessions_per_arm)

    boot_pool_delta_fdr = boot_pool_fdr - boot_pool_fdr[sg_idx : sg_idx + 1, :]

    pooled_rows = []
    for a_idx, arm in enumerate(arms):
        sub_a = df[df["arm"] == arm]
        pt_fdr = float(sub_a["empirical_fdr"].mean())
        tot_rep = float(sub_a["n_replicated"].sum())
        tot_rpt = float(sub_a["n_reported"].sum())
        pt_prec = float((tot_rep / tot_rpt) * 100.0 if tot_rpt > 0 else 100.0)
        pt_rec = float(sub_a["signal_recall"].mean())
        pt_f1 = float(sub_a["discovery_f1"].mean())

        fdr_ci = np.percentile(boot_pool_fdr[a_idx], [2.5, 97.5])
        prec_ci = np.percentile(boot_pool_prec[a_idx], [2.5, 97.5])
        rec_ci = np.percentile(boot_pool_rec[a_idx], [2.5, 97.5])
        f1_ci = np.percentile(boot_pool_f1[a_idx], [2.5, 97.5])

        sg_mean_fdr = float(df[df["arm"] == "signalguard"]["empirical_fdr"].mean())
        pt_d_fdr = float(pt_fdr - sg_mean_fdr)
        d_fdr_ci = np.percentile(boot_pool_delta_fdr[a_idx], [2.5, 97.5])

        # Two-sided empirical bootstrap p-value for H0: Delta FDR == 0
        if arm == "signalguard":
            p_val = 1.0
        else:
            boot_d = boot_pool_delta_fdr[a_idx]
            p_val = float(min(1.0, 2.0 * min(np.mean(boot_d <= 0), np.mean(boot_d >= 0))))

        pooled_rows.append({
            "arm": arm,
            "n_sessions": n_sessions_per_arm,
            "fdr_mean": round(pt_fdr, 2),
            "fdr_se": round(float(np.std(boot_pool_fdr[a_idx], ddof=1)), 2),
            "fdr_ci_low": round(float(fdr_ci[0]), 2),
            "fdr_ci_high": round(float(fdr_ci[1]), 2),
            "pooled_precision_mean": round(pt_prec, 2),
            "pooled_precision_se": round(float(np.std(boot_pool_prec[a_idx], ddof=1)), 2),
            "pooled_precision_ci_low": round(float(prec_ci[0]), 2),
            "pooled_precision_ci_high": round(float(prec_ci[1]), 2),
            "recall_mean": round(pt_rec, 2),
            "recall_se": round(float(np.std(boot_pool_rec[a_idx], ddof=1)), 2),
            "recall_ci_low": round(float(rec_ci[0]), 2),
            "recall_ci_high": round(float(rec_ci[1]), 2),
            "f1_mean": round(pt_f1, 4),
            "f1_se": round(float(np.std(boot_pool_f1[a_idx], ddof=1)), 4),
            "f1_ci_low": round(float(f1_ci[0]), 4),
            "f1_ci_high": round(float(f1_ci[1]), 4),
            "delta_fdr_mean": round(pt_d_fdr, 2),
            "delta_fdr_se": round(float(np.std(boot_pool_delta_fdr[a_idx], ddof=1)), 2),
            "delta_fdr_ci_low": round(float(d_fdr_ci[0]), 2),
            "delta_fdr_ci_high": round(float(d_fdr_ci[1]), 2),
            "delta_fdr_p_value": round(p_val, 4),
        })

    pooled_arm_df = pd.DataFrame(pooled_rows)

    return {
        "per_model_arm_df": per_model_arm_df,
        "pooled_arm_df": pooled_arm_df,
    }
