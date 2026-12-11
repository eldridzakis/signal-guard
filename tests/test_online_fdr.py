"""Comprehensive Unit Tests for Online FDR Controllers & Paired Cluster Bootstrap Engine.

Tests:
  - default_gamma_schedule mathematical properties (monotonic decay, normalization, positivity).
  - LORDPlusPlusController invariants, wealth decay on null, discovery wealth boost, and dynamic extension.
  - SAFFRONController candidate-aware alpha-wealth preservation and discovery wealth boosts.
  - Monte Carlo FDR control under the global null: P(any rejection in a stream) <= 0.05 across 1000 null streams.
  - Paired cluster bootstrap engine (CIs ordering, pairing consistency, zero-delta on self).
  - StatisticalArmAuditor integration with lord_pp, saffron, and the k_groups < 2 edge case.
"""

import unittest
import pytest
import numpy as np
import pandas as pd
from scipy import stats

from signalguard.online_fdr import (
    default_gamma_schedule,
    LORDPlusPlusController,
    SAFFRONController,
    paired_cluster_bootstrap_phase2,
)
from signalguard.phase2_benchmark import (
    StatisticalArmAuditor,
    Phase2SQLWarehouse,
)


class TestOnlineFDRControllers(unittest.TestCase):
    """Verifies mathematical validity of LORD++ and SAFFRON online FDR controllers."""

    def test_default_gamma_schedule(self):
        """Verifies gamma schedule normalization, monotonicity, and positivity."""
        gamma = default_gamma_schedule(max_steps=1000)
        self.assertEqual(len(gamma), 1000)
        self.assertAlmostEqual(float(np.sum(gamma)), 1.0, places=6)
        self.assertTrue(np.all(gamma > 0.0))
        # Monotone non-increasing
        self.assertTrue(np.all(np.diff(gamma) <= 1e-12))

    def test_lord_plus_plus_invariants_and_wealth_boost(self):
        """Verifies LORD++ initialization, wealth decay, discovery wealth boost, and reset."""
        # Parameter validation
        with self.assertRaises(ValueError):
            LORDPlusPlusController(alpha=-0.05)
        with self.assertRaises(ValueError):
            LORDPlusPlusController(alpha=0.05, w0=0.10)  # w0 > alpha

        lord = LORDPlusPlusController(alpha=0.05, w0=0.025)
        self.assertEqual(lord.w0, 0.025)
        self.assertEqual(lord.alpha, 0.05)

        # Step 1: Null p-value (fails to reject)
        r1 = lord.test_p_value(0.50)
        self.assertEqual(r1["step"], 1)
        self.assertFalse(r1["rejected"])
        self.assertEqual(r1["n_discoveries"], 0)
        alpha_1 = r1["alpha_t"]
        self.assertGreater(alpha_1, 0.0)

        # Step 2: Another null p-value
        r2 = lord.test_p_value(0.30)
        self.assertFalse(r2["rejected"])
        alpha_2 = r2["alpha_t"]
        # Without discovery, alpha_t decays monotonically
        self.assertLess(alpha_2, alpha_1)

        # Step 3: Strong signal (discovery)
        r3 = lord.test_p_value(1e-6)
        self.assertTrue(r3["rejected"])
        self.assertEqual(r3["n_discoveries"], 1)
        self.assertEqual(lord.discovery_times, [3])

        # Step 4: After discovery tau_1=3, alpha_4 receives wealth boost: (alpha - w0) * gamma_1
        r4 = lord.test_p_value(0.50)
        alpha_4 = r4["alpha_t"]
        expected_boost = (lord.alpha - lord.w0) * lord.gamma[0]
        self.assertGreater(alpha_4, alpha_2, "Discovery must boost alpha_wealth above pre-discovery decay")
        self.assertGreaterEqual(alpha_4, expected_boost)

        # Reset
        lord.reset()
        self.assertEqual(lord.step_idx, 0)
        self.assertEqual(len(lord.discovery_times), 0)

    def test_lord_dynamic_extension(self):
        """Verifies LORD++ dynamically extends gamma schedule if t > max_steps."""
        lord = LORDPlusPlusController(alpha=0.05, max_steps=10)
        self.assertEqual(len(lord.gamma), 10)
        # Query beyond initial 10 steps
        for _ in range(25):
            res = lord.test_p_value(0.99)
        self.assertEqual(res["step"], 25)
        self.assertGreaterEqual(len(lord.gamma), 25)
        self.assertTrue(np.all(lord.gamma > 0.0))

    def test_saffron_invariants_and_candidate_preservation(self):
        """Verifies SAFFRON candidate-aware wealth preservation and candidate tracking."""
        # Parameter validation
        with self.assertRaises(ValueError):
            SAFFRONController(alpha=0.05, lambda_cand=1.5)
        with self.assertRaises(ValueError):
            # w0 must be < (1 - lambda) * alpha = 0.5 * 0.05 = 0.025
            SAFFRONController(alpha=0.05, lambda_cand=0.5, w0=0.030)

        saff = SAFFRONController(alpha=0.05, lambda_cand=0.5)
        # Step 1: non-candidate p = 0.8 > lambda_cand (0.5)
        r1 = saff.test_p_value(0.80)
        self.assertFalse(r1["is_candidate"])
        self.assertFalse(r1["rejected"])
        self.assertEqual(r1["alpha_t"], pytest.approx(saff.w0 * saff.gamma[0]))
        alpha_1 = r1["alpha_t"]

        # Step 2: Because step 1 was NOT a candidate, C_{0, 2} = 0
        # So k_0 = 2 - 0 = 2 (advances 1 step)
        r2 = saff.test_p_value(0.90)
        self.assertFalse(r2["is_candidate"])
        alpha_2 = r2["alpha_t"]

        # Contrast with candidate test:
        saff_cand = SAFFRONController(alpha=0.05, lambda_cand=0.5)
        saff_cand.test_p_value(0.20)  # candidate! p <= 0.5
        r2_cand = saff_cand.test_p_value(0.90)

        # Non-candidate stream preserves wealth because candidate index does not advance as aggressively
        self.assertNotEqual(alpha_2, r2_cand["alpha_t"])

        # Discovery boost in SAFFRON
        r3_sig = saff.test_p_value(1e-7)
        self.assertTrue(r3_sig["rejected"])
        self.assertTrue(r3_sig["is_candidate"])
        self.assertEqual(len(saff.discovery_times), 1)

        # Reset
        saff.reset()
        self.assertEqual(saff.step_idx, 0)
        self.assertEqual(len(saff.discovery_times), 0)
        self.assertEqual(len(saff.candidate_history), 0)

    def test_monte_carlo_null_stream_fdr_control(self):
        """Under the global null, FDR = P(any rejection), so P(any rejection in a stream) must stay <= alpha.

        Counting discoveries per test does not measure this. A naive per-test rule (reject if p <= alpha) fails it.
        """
        n_trials = 1000
        stream_len = 40
        rng = np.random.default_rng(42)

        lord_any = saff_any = naive_any = 0

        for _ in range(n_trials):
            null_p_vals = rng.uniform(0.0, 1.0, size=stream_len)

            lord = LORDPlusPlusController(alpha=0.05)
            saff = SAFFRONController(alpha=0.05, lambda_cand=0.5)

            lord_rejected = saff_rejected = False
            for p in null_p_vals:
                lord_rejected |= bool(lord.test_p_value(p)["rejected"])
                saff_rejected |= bool(saff.test_p_value(p)["rejected"])

            lord_any += lord_rejected
            saff_any += saff_rejected
            naive_any += bool(np.any(null_p_vals <= 0.05))

        se = np.sqrt(0.05 * 0.95 / n_trials)
        lord_fwer = lord_any / float(n_trials)
        saff_fwer = saff_any / float(n_trials)
        naive_fwer = naive_any / float(n_trials)

        self.assertLessEqual(lord_fwer, 0.05 + 3 * se, f"LORD++ P(any null rejection) {lord_fwer} exceeded 0.05")
        self.assertLessEqual(saff_fwer, 0.05 + 3 * se, f"SAFFRON P(any null rejection) {saff_fwer} exceeded 0.05")
        # The naive rule fails the check (about 1 - 0.95**40), so the check has power.
        self.assertGreater(naive_fwer, 0.5)


class TestPairedClusterBootstrap(unittest.TestCase):
    """Verifies paired cluster bootstrap confidence interval calculations."""

    def test_paired_cluster_bootstrap_structure_and_invariants(self):
        """Verifies DataFrame output columns, CI ordering, and delta pairing against SignalGuard."""
        # Create synthetic 240 records matching Phase 2 schema
        records = []
        models = ["model_a", "model_b"]
        arms = ["unassisted", "bonferroni", "benjamini_hochberg", "signalguard"]
        tasks = ["task_1", "task_2"]
        seeds = [42, 59]

        rng = np.random.default_rng(123)
        for m in models:
            for t in tasks:
                for s in seeds:
                    for a in arms:
                        base_fdr = 10.0 if a == "signalguard" else (20.0 if a == "unassisted" else 15.0)
                        fdr_val = float(np.clip(base_fdr + rng.normal(0, 2), 0.0, 100.0))
                        prec_val = float(np.clip(100.0 - fdr_val, 0.0, 100.0))
                        rec_val = float(np.clip(40.0 + rng.normal(0, 5), 0.0, 100.0))
                        f1_val = float(np.clip(2 * (prec_val * rec_val) / (prec_val + rec_val + 1e-6) / 100.0, 0.0, 1.0))
                        n_rpt = int(rng.integers(2, 6))
                        n_rep = int(round(n_rpt * (prec_val / 100.0)))
                        records.append({
                            "model": m,
                            "arm": a,
                            "task": t,
                            "seed": s,
                            "empirical_fdr": fdr_val,
                            "precision": prec_val,
                            "signal_recall": rec_val,
                            "discovery_f1": f1_val,
                            "n_reported": n_rpt,
                            "n_replicated": n_rep,
                        })

        boot_res = paired_cluster_bootstrap_phase2(records, n_boot=200, seed=42)
        self.assertIn("per_model_arm_df", boot_res)
        self.assertIn("pooled_arm_df", boot_res)

        per_model = boot_res["per_model_arm_df"]
        pooled = boot_res["pooled_arm_df"]

        self.assertEqual(len(per_model), len(models) * len(arms))
        self.assertEqual(len(pooled), len(arms))

        # Check CI ordering on pooled
        for _, row in pooled.iterrows():
            self.assertLessEqual(row["fdr_ci_low"], row["fdr_ci_high"])
            self.assertLessEqual(row["pooled_precision_ci_low"], row["pooled_precision_ci_high"])
            self.assertLessEqual(row["recall_ci_low"], row["recall_ci_high"])
            self.assertLessEqual(row["f1_ci_low"], row["f1_ci_high"])

        # SignalGuard self-pairing must have delta_fdr == 0
        sg_row = pooled[pooled["arm"] == "signalguard"].iloc[0]
        self.assertEqual(sg_row["delta_fdr_mean"], 0.0)
        self.assertEqual(sg_row["delta_fdr_ci_low"], 0.0)
        self.assertEqual(sg_row["delta_fdr_ci_high"], 0.0)
        self.assertEqual(sg_row["delta_fdr_p_value"], 1.0)

    def test_paired_cluster_bootstrap_rejects_missing_and_duplicate_cells(self):
        def make_records():
            return [
                {"model": m, "arm": a, "task": t, "seed": s, "empirical_fdr": 10.0, "precision": 90.0,
                 "signal_recall": 40.0, "discovery_f1": 0.5, "n_reported": 3, "n_replicated": 2}
                for m in ("model_a", "model_b") for t in ("task_1", "task_2") for s in (42, 59)
                for a in ("unassisted", "bonferroni", "benjamini_hochberg", "signalguard")
            ]

        paired_cluster_bootstrap_phase2(make_records(), n_boot=20, seed=1)  # complete grid is accepted
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap_phase2(make_records()[:-1], n_boot=20, seed=1)
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap_phase2(make_records() + [make_records()[0]], n_boot=20, seed=1)


class TestStatisticalArmAuditorOnlineFDR(unittest.TestCase):
    """Verifies StatisticalArmAuditor integration with lord_pp, saffron, and k_groups < 2."""

    def test_auditor_lord_and_saffron_arms(self):
        """Verifies that lord_pp and saffron arms produce proper diagnostics and guidance."""
        aud_lord = StatisticalArmAuditor(arm="lord_pp", target_type="binary", alpha=0.05)
        self.assertIsNotNone(aud_lord.lord_controller)
        self.assertIsNone(aud_lord.saffron_controller)

        # Auditing a valid 2-group table
        df_sig = pd.DataFrame({"n_k": [500, 500], "sum_y": [10, 80]})
        res_lord = aud_lord.audit_query_result(
            query="SELECT term, count(*), sum(bad_loans) FROM train_mart GROUP BY term",
            df_result=df_sig,
            target_col="bad_loans",
            n_table_rows=1000,
        )
        self.assertIn("verdict", res_lord)
        self.assertIn("alpha_t", res_lord)
        self.assertIn("cumulative_M", res_lord)
        self.assertIn("guidance", res_lord)
        self.assertIn("LORD++", res_lord["guidance"])

        # Test SAFFRON arm
        aud_saff = StatisticalArmAuditor(arm="saffron", target_type="binary", alpha=0.05)
        self.assertIsNotNone(aud_saff.saffron_controller)
        res_saff = aud_saff.audit_query_result(
            query="SELECT term, count(*), sum(bad_loans) FROM train_mart GROUP BY term",
            df_result=df_sig,
            target_col="bad_loans",
            n_table_rows=1000,
        )
        self.assertIn("verdict", res_saff)
        self.assertIn("alpha_t", res_saff)
        self.assertIn("is_candidate", res_saff)
        self.assertIn("guidance", res_saff)
        self.assertIn("SAFFRON", res_saff["guidance"])

    def test_auditor_k_groups_under_2_safety(self):
        """Verifies that queries with <2 groups include all required keys and do not trigger KeyError."""
        empty_or_single_group_df = pd.DataFrame({"n_k": [100], "sum_y": [5]})

        for arm in ["unassisted", "bonferroni", "benjamini_hochberg", "lord_pp", "saffron", "signalguard"]:
            aud = StatisticalArmAuditor(arm=arm, target_type="binary", alpha=0.05)
            # Turn 1: 1 group (<2)
            diag1 = aud.audit_query_result(
                query="SELECT term FROM train_mart WHERE term='36 months'",
                df_result=empty_or_single_group_df,
                target_col="bad_loans",
                n_table_rows=100,
            )
            # Verify required keys that prevent KeyError: 'guidance' and KeyError: 'naive_p'
            self.assertIn("degrees_of_freedom", diag1)
            self.assertEqual(diag1["degrees_of_freedom"], 0)
            self.assertIn("observed_rig", diag1)
            self.assertEqual(diag1["observed_rig"], 0.0)
            self.assertIn("naive_p", diag1)
            self.assertEqual(diag1["naive_p"], 1.0)
            self.assertIn("p_value", diag1)
            self.assertEqual(diag1["p_value"], 1.0)
            self.assertIn("guidance", diag1)
            self.assertIn("Insufficient groups", diag1["guidance"])

            # Turn 2: Valid 2-group query following turn 1
            df_valid = pd.DataFrame({"n_k": [100, 100], "sum_y": [5, 25]})
            diag2 = aud.audit_query_result(
                query="SELECT term, count(*), sum(bad_loans) FROM train_mart GROUP BY term",
                df_result=df_valid,
                target_col="bad_loans",
                n_table_rows=200,
            )
            self.assertIn("verdict", diag2)
            self.assertIn("guidance", diag2)
            self.assertEqual(len(aud.history), 2)


if __name__ == "__main__":
    unittest.main()
