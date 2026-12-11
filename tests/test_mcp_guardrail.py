"""Unit tests for the stateful MCP statistical guardrail engine and agent tools."""

import inspect
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from signalguard.mcp_server import (
    AGENT_PARAMS,
    GuardedSessionLedger,
    NoiseGateSessionLedger,
    HAS_MCP,
    create_mcp_server,
)
from signalguard.agent_tools import (
    create_agent_tools,
    get_openai_tools,
    get_anthropic_tools,
)


class TestMCPGuardrail(unittest.TestCase):

    def setUp(self):
        self.ledger = NoiseGateSessionLedger()

    def test_monotonic_hypothesis_budget_and_gate_ratchet(self):
        """Tests that cumulative M increases and statistical gates ratchet upwards."""
        session_id = "test_ratchet"
        n = 5000
        p = 0.20

        # Step 1: Evaluate 1st hypothesis
        res1 = self.ledger.evaluate_feature_or_slice(
            observed_rig=0.010,
            nrows=n,
            minority_frac=p,
            hypotheses_in_batch=1,
            session_id=session_id
        )
        self.assertEqual(res1["cumulative_session_tests_M"], 1)
        tau_evt_1 = res1["evt_expected_noise_max"]
        tau_sig_1 = res1["bonferroni_significance_gate"]

        # Step 2: Evaluate 50 more hypotheses
        res2 = self.ledger.evaluate_feature_or_slice(
            observed_rig=0.010,
            nrows=n,
            minority_frac=p,
            hypotheses_in_batch=50,
            session_id=session_id
        )
        self.assertEqual(res2["cumulative_session_tests_M"], 51)
        tau_evt_51 = res2["evt_expected_noise_max"]
        tau_sig_51 = res2["bonferroni_significance_gate"]

        # Gates must strictly increase
        self.assertGreater(tau_evt_51, tau_evt_1)
        self.assertGreater(tau_sig_51, tau_sig_1)

        # Step 3: Check budget status
        status = self.ledger.get_search_budget_status(
            session_id=session_id,
            nrows=n,
            minority_frac=p
        )
        self.assertEqual(status["cumulative_hypotheses_M"], 51)
        self.assertGreater(status["gate_inflation_factor"], 1.0)

        # Step 4: Reset budget
        reset_res = self.ledger.reset_session_budget(session_id=session_id)
        self.assertEqual(reset_res["cumulative_hypotheses_M"], 0)
        status_after = self.ledger.get_search_budget_status(session_id=session_id)
        self.assertEqual(status_after["cumulative_hypotheses_M"], 0)

    def test_three_verdict_states(self):
        """Verifies VERIFIED_SIGNAL, BORDERLINE_WARNING, and REJECT_SPURIOUS_NOISE."""
        session_id = "test_verdicts"
        n = 5000
        p = 0.20

        # Evaluate at M=10
        status = self.ledger.get_search_budget_status(
            session_id=session_id, nrows=n, minority_frac=p
        )

        # Thresholds for n=5000, p=0.2, M=1: tau_sig ~ 0.00078, tau_evt ~ 0.00010
        # 1. High RIG -> VERIFIED_SIGNAL
        res_sig = self.ledger.evaluate_feature_or_slice(
            observed_rig=0.020,
            nrows=n,
            minority_frac=p,
            session_id=session_id
        )
        self.assertEqual(res_sig["verdict"], "VERIFIED_SIGNAL")
        self.assertIn("PROCEED", res_sig["agent_directive"])

        # 2. Intermediate RIG between tau_evt and tau_sig -> BORDERLINE_WARNING
        tau_evt = res_sig["evt_expected_noise_max"]
        tau_sig = res_sig["bonferroni_significance_gate"]
        mid_rig = (tau_evt + tau_sig) / 2.0

        res_border = self.ledger.evaluate_feature_or_slice(
            observed_rig=mid_rig,
            nrows=n,
            minority_frac=p,
            session_id=session_id
        )
        self.assertEqual(res_border["verdict"], "BORDERLINE_WARNING")
        self.assertIn("BORDERLINE", res_border["agent_directive"])

        # 3. Negligible RIG -> REJECT_SPURIOUS_NOISE
        res_reject = self.ledger.evaluate_feature_or_slice(
            observed_rig=0.00001,
            nrows=n,
            minority_frac=p,
            session_id=session_id
        )
        self.assertEqual(res_reject["verdict"], "REJECT_SPURIOUS_NOISE")
        self.assertIn("DISCARD", res_reject["agent_directive"])

    def test_contingency_counts_and_small_cell_warning(self):
        """Verifies 2x2 contingency count derivation and small-cell warning."""
        session_id = "test_contingency"

        # Case A: Adequate cell counts (n00=3000, n01=1000, n10=600, n11=400)
        # N = 5000, Y minority count = 1400 (28%), X support = 1000/5000 = 0.20
        # E11 = 5000 * 0.28 * 0.20 = 280 >> 5
        res_adequate = self.ledger.evaluate_feature_or_slice(
            contingency_counts=[3000, 1000, 600, 400],
            session_id=session_id
        )
        self.assertFalse(res_adequate["small_cell_warning"])
        self.assertGreater(res_adequate["observed_rig"], 0.0)

        # Case B: Tiny cell counts triggering Cochran's rule (E11 < 5)
        # N = 1000, Y minority count = 20 (p=0.02), feature support = 10/1000 = 0.01
        # E11 = 1000 * 0.02 * 0.01 = 0.2 < 5
        res_small = self.ledger.evaluate_feature_or_slice(
            contingency_counts=[972, 18, 8, 2],
            session_id=session_id
        )
        self.assertTrue(res_small["small_cell_warning"])
        self.assertIn("WARNING: Expected co-occurrence E11", res_small["agent_directive"])

    def test_audit_dataframe_workflow(self):
        """Tests the audit_dataframe method end-to-end with synthetic data."""
        session_id = "test_audit"
        rng = np.random.default_rng(42)
        n = 600

        # Target: binary 30% minority
        y = rng.choice([0, 1], size=n, p=[0.70, 0.30])

        # Feature 1: Genuine strong feature
        x_genuine = y.copy()
        flip = rng.random(n) < 0.15
        x_genuine[flip] = 1 - x_genuine[flip]

        # Feature 2: Weak/borderline feature
        x_weak = y.copy()
        flip2 = rng.random(n) < 0.40
        x_weak[flip2] = 1 - x_weak[flip2]

        # Feature 3: Pure random noise
        x_noise = rng.integers(0, 2, size=n)

        df_train = pd.DataFrame({
            "target": y,
            "feat_genuine": x_genuine,
            "feat_weak": x_weak,
            "feat_noise": x_noise
        })

        summary = self.ledger.audit_dataframe(
            df_train=df_train,
            target_col="target",
            candidate_cols=["feat_genuine", "feat_weak", "feat_noise"],
            n_bootstraps=50,
            session_id=session_id
        )

        self.assertEqual(summary["features_audited_in_batch"], 3)
        self.assertEqual(summary["cumulative_session_tests_M"], 3)
        self.assertIn("feat_genuine", summary["promoted_2_sigma_features"])
        self.assertIn("feat_noise", summary["rejected_noise_features"])
        self.assertIn("AUDIT COMPLETE", summary["agent_directive"])

    def test_agent_tools_wrapper_and_schemas(self):
        """Verifies OpenAI and Anthropic tool schema definitions and execution."""
        openai_tools = get_openai_tools()
        self.assertIsInstance(openai_tools, list)
        self.assertGreaterEqual(len(openai_tools), 3)

        anthropic_tools = get_anthropic_tools()
        self.assertIsInstance(anthropic_tools, list)
        self.assertGreaterEqual(len(anthropic_tools), 3)

        continuous = "evaluate_continuous_group_aggregation"
        openai_continuous = next(t["function"] for t in openai_tools if t["function"]["name"] == continuous)
        anthropic_continuous = next(t for t in anthropic_tools if t["name"] == continuous)
        self.assertIn("group_stds", openai_continuous["parameters"]["required"])
        self.assertIn("group_stds", anthropic_continuous["input_schema"]["required"])

        agent_tools = create_agent_tools(self.ledger)
        dispatch = agent_tools.to_callable_dict()
        self.assertIn("evaluate_feature_or_slice", dispatch)
        self.assertIn("get_search_budget_status", dispatch)
        # Only advertised tools are dispatched: no file audit, schema registration or reset by default
        self.assertNotIn("audit_dataframe_candidates", dispatch)
        self.assertNotIn("register_schema_correlation", dispatch)
        self.assertNotIn("reset_session_budget", dispatch)

        # Execute through dispatch (the session is the operator-bound default session)
        eval_res = dispatch["evaluate_feature_or_slice"](
            observed_rig=0.015,
            nrows=3000,
            minority_frac=0.25,
        )
        self.assertIn("verdict", eval_res)

        # Test continuous group aggregation dispatch
        cont_res = dispatch["evaluate_continuous_group_aggregation"](
            group_counts=[100, 150, 120],
            group_means=[10.5, 12.0, 9.8],
            group_stds=[1.2, 1.4, 1.1],
        )
        self.assertIn("verdict", cont_res)
        self.assertIn("observed_rig", cont_res)
        self.assertGreater(cont_res["observed_rig"], 0.0)

    def test_frob_effective_m_in_ledger_and_audit(self):
        """Verifies Frobenius M_eff tracking inside NoiseGateSessionLedger."""
        rng = np.random.default_rng(101)
        n = 400
        base_vec = rng.integers(0, 2, size=n).astype(float)
        # 20 identical columns -> M_raw = 20, M_eff ~= 1.0
        collinear_mat = np.column_stack([base_vec for _ in range(20)])

        res = self.ledger.evaluate_feature_or_slice(
            observed_rig=0.008,
            nrows=n,
            minority_frac=0.20,
            hypotheses_in_batch=20,
            candidate_df=collinear_mat,
            session_id="test_ledger_meff"
        )
        self.assertEqual(res["cumulative_session_tests_M"], 20)
        self.assertAlmostEqual(res["cumulative_effective_tests_M_eff"], 1.0, places=4)
        self.assertLess(res["bonferroni_significance_gate"], res["bonferroni_significance_gate_raw"])

        status = self.ledger.get_search_budget_status(
            session_id="test_ledger_meff", nrows=n, minority_frac=0.20
        )
        self.assertAlmostEqual(status["cumulative_effective_M"], 1.0, places=4)
        self.assertAlmostEqual(status["redundancy_ratio"], 1.0 / 20.0, places=4)

    def test_guard_fixes_alpha_and_refuses_agent_alpha_and_effective_m(self):
        """alpha is operator-set; agent-supplied alpha or effective_M is refused before any state changes."""
        with self.assertRaises(ValueError):
            GuardedSessionLedger(self.ledger, alpha=0.2)
        with self.assertRaises(ValueError):
            GuardedSessionLedger(self.ledger, alpha=0.0)
        guard = GuardedSessionLedger(self.ledger, alpha=0.05)

        with self.assertRaises(PermissionError):
            guard.evaluate_feature_or_slice(observed_rig=0.02, nrows=5000, minority_frac=0.2, alpha=0.5)
        with self.assertRaises(PermissionError):
            guard.evaluate_feature_or_slice(observed_rig=0.02, nrows=5000, minority_frac=0.2, effective_M=1.0)
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)

        res = guard.evaluate_feature_or_slice(observed_rig=0.02, nrows=5000, minority_frac=0.2, alpha=0.05)
        self.assertEqual(res["cumulative_session_tests_M"], 1)

    def test_guard_binds_agent_to_one_session(self):
        guard = GuardedSessionLedger(self.ledger, session_id="bound")
        with self.assertRaises(PermissionError):
            guard.evaluate_feature_or_slice(observed_rig=0.02, nrows=5000, minority_frac=0.2, session_id="other")
        self.assertNotIn("other", self.ledger._sessions)
        with self.assertRaises(PermissionError):
            guard.get_search_budget_status(session_id="other")
        res = guard.evaluate_feature_or_slice(observed_rig=0.02, nrows=5000, minority_frac=0.2, session_id="bound")
        self.assertEqual(res["session_id"], "bound")

    def test_feature_support_singleton_is_accepted_and_empty_is_refused_before_charge(self):
        guard = GuardedSessionLedger(self.ledger)
        single = guard.evaluate_feature_or_slice(observed_rig=0.01, nrows=600, minority_frac=0.5, feature_support=[0.5])
        self.assertEqual(single["cumulative_session_tests_M"], 1)
        scalar = GuardedSessionLedger(NoiseGateSessionLedger()).evaluate_feature_or_slice(
            observed_rig=0.01, nrows=600, minority_frac=0.5, feature_support=0.5
        )
        self.assertAlmostEqual(single["expected_minority_cooccurrence_E11"], scalar["expected_minority_cooccurrence_E11"])
        for bad in ([], [0.0], [1.2, -0.1]):
            with self.subTest(feature_support=bad), self.assertRaises(ValueError):
                guard.evaluate_feature_or_slice(observed_rig=0.01, nrows=600, minority_frac=0.5, feature_support=bad)
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 1)

    def test_agent_declared_dimensions_and_strata_are_refused(self):
        guard = GuardedSessionLedger(self.ledger)
        with self.assertRaises(TypeError):
            guard.evaluate_feature_or_slice(observed_rig=0.01, nrows=500, minority_frac=0.2, query_dimensions=["a"])
        with self.assertRaises(TypeError):
            guard.evaluate_continuous_group_aggregation(
                group_counts=[10, 12], group_means=[1.0, 2.0], group_stds=[1.0, 1.0], stratum_key="x"
            )
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)

    def test_dispatch_rejects_unadvertised_arguments(self):
        """df, n_classes, target_distribution and candidate_df must not reach the ledger (df=1 flipped a REJECT)."""
        tools = create_agent_tools(self.ledger)
        base = {"observed_rig": 0.01, "nrows": 500, "minority_frac": 0.2}
        for extra in ({"df": 1}, {"n_classes": 5}, {"candidate_df": [[0.0]]}):
            with self.subTest(extra=extra):
                with self.assertRaises(TypeError):
                    tools.execute_tool("evaluate_feature_or_slice", {**base, **extra})
        with self.assertRaises(TypeError):
            tools.execute_tool(
                "evaluate_continuous_group_aggregation",
                {"group_counts": [10, 12], "group_means": [1.0, 2.0], "group_stds": [1.0, 1.0], "target_distribution": 0.1},
            )
        self.assertEqual(self.ledger.get_or_create_session("default").cumulative_hypotheses_M, 0)

    def test_advertised_parameters_match_the_agent_whitelist(self):
        for tool in get_openai_tools(allow_reset=True):
            name = tool["function"]["name"]
            self.assertEqual(set(tool["function"]["parameters"]["properties"]), AGENT_PARAMS[name], name)

    def test_audit_refuses_holdout_without_target_before_charging(self):
        rng = np.random.default_rng(5)
        df_train = pd.DataFrame({"target": rng.integers(0, 2, 200), "f": rng.integers(0, 2, 200)})
        df_val = pd.DataFrame({"f": rng.integers(0, 2, 100)})
        with self.assertRaises(ValueError):
            self.ledger.audit_dataframe(
                df_train=df_train, target_col="target", candidate_cols=["f"], df_val=df_val,
                n_bootstraps=5, session_id="val_check",
            )
        self.assertEqual(self.ledger.get_search_budget_status(session_id="val_check")["cumulative_hypotheses_M"], 0)

    def test_non_finite_inputs_are_refused_before_budget_is_charged(self):
        guard = GuardedSessionLedger(self.ledger)
        with self.assertRaises(ValueError):
            guard.evaluate_continuous_group_aggregation(
                group_counts=[10, 12], group_means=[1.0, float("nan")], group_stds=[1.0, 1.0]
            )
        with self.assertRaises(ValueError):
            guard.evaluate_feature_or_slice(observed_rig=float("inf"), nrows=500, minority_frac=0.2)
        with self.assertRaises(ValueError):
            guard.evaluate_feature_or_slice(observed_rig=0.01, nrows=500, minority_frac=0.2, hypotheses_in_batch=0)
        with self.assertRaises(ValueError):
            guard.evaluate_feature_or_slice(observed_rig=0.01, nrows=0, minority_frac=0.2)
        for bad_mf in (0.0, 1.5):
            with self.subTest(minority_frac=bad_mf), self.assertRaises(ValueError):
                guard.evaluate_feature_or_slice(observed_rig=0.01, nrows=500, minority_frac=bad_mf)
        with self.assertRaises(ValueError):
            guard.evaluate_feature_or_slice(contingency_counts=[10, -1, 5, 5])
        with self.assertRaises(ValueError):
            guard.evaluate_feature_or_slice(contingency_counts=[10, 0, 10, 0])
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)

    def test_budget_reset_is_refused_unless_operator_enables_it(self):
        guard = GuardedSessionLedger(self.ledger)
        guard.evaluate_feature_or_slice(observed_rig=0.01, nrows=500, minority_frac=0.2)
        with self.assertRaises(PermissionError):
            guard.reset_session_budget()
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 1)

        enabled = GuardedSessionLedger(self.ledger, allow_reset=True)
        # the response reports the lifetime count, which still gates (the one test above is still charged)
        self.assertEqual(enabled.reset_session_budget()["cumulative_hypotheses_M"], 1)
        self.assertNotIn("reset_session_budget", create_agent_tools(self.ledger).to_callable_dict())
        self.assertIn("reset_session_budget", create_agent_tools(guard=enabled).to_callable_dict())

    def test_file_audit_is_confined_to_operator_data_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "data")
            os.makedirs(root)
            rng = np.random.default_rng(3)
            n = 200
            y = rng.integers(0, 2, size=n)
            df = pd.DataFrame({
                "target": y,
                "feat": np.where(rng.random(n) < 0.7, y, 1 - y),
                "noise": rng.integers(0, 2, size=n),
            })
            df.to_csv(os.path.join(root, "train.csv"), index=False)
            df.to_csv(os.path.join(tmp, "holdout.csv"), index=False)

            guard = GuardedSessionLedger(self.ledger, data_root=root)
            res = guard.audit_dataframe_candidates(
                "train.csv", target_col="target", candidate_cols=["feat", "noise"], n_bootstraps=5
            )
            self.assertEqual(res["features_audited_in_batch"], 2)

            outside = [
                "../holdout.csv",
                os.path.join(tmp, "holdout.csv"),
                "https://example.com/train.csv",
                "file:///" + os.path.join(tmp, "holdout.csv").replace("\\", "/"),
            ]
            for path in outside:
                with self.subTest(path=path):
                    with self.assertRaises(PermissionError):
                        guard.audit_dataframe_candidates(path, target_col="target", candidate_cols=["feat"], n_bootstraps=5)
            with self.assertRaises(PermissionError):
                GuardedSessionLedger(self.ledger).audit_dataframe_candidates(
                    "train.csv", target_col="target", candidate_cols=["feat"]
                )
            # No holdout / validation path is accepted from the agent-facing API
            self.assertNotIn(
                "val_csv_or_parquet_path",
                inspect.signature(GuardedSessionLedger.audit_dataframe_candidates).parameters,
            )
            with self.assertRaises(TypeError):
                guard.audit_dataframe_candidates(
                    "train.csv", target_col="target", candidate_cols=["feat"], val_csv_or_parquet_path="holdout.csv"
                )

    def test_concurrent_evaluations_keep_exact_budget(self):
        """The ledger lock keeps M exact when agents call concurrently."""
        guard = GuardedSessionLedger(self.ledger, session_id="race")

        def _one(_):
            guard.evaluate_feature_or_slice(observed_rig=0.001, nrows=500, minority_frac=0.2)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_one, range(200)))
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 200)

    def test_mcp_tools_follow_operator_policy(self):
        """Tool registration follows the operator policy; checked with a stub FastMCP because the mcp SDK is optional."""
        import signalguard.mcp_server as mcp_mod

        class _StubFastMCP:
            def __init__(self, name, instructions=None):
                self.tools = {}

            def tool(self):
                def register(fn):
                    self.tools[fn.__name__] = fn
                    return fn
                return register

        saved = (mcp_mod.FastMCP, mcp_mod.HAS_MCP)
        mcp_mod.FastMCP, mcp_mod.HAS_MCP = _StubFastMCP, True
        try:
            with tempfile.TemporaryDirectory() as tmp:
                default = mcp_mod.create_mcp_server(guard=GuardedSessionLedger(self.ledger))
                self.assertEqual(set(default.tools), {
                    "evaluate_feature_or_slice", "evaluate_continuous_group_aggregation",
                    "get_search_budget_status",
                })
                self.assertNotIn("query_dimensions", inspect.signature(default.tools["evaluate_feature_or_slice"]).parameters)
                self.assertNotIn("alpha", inspect.signature(default.tools["evaluate_feature_or_slice"]).parameters)
                res = default.tools["evaluate_feature_or_slice"](observed_rig=0.02, nrows=5000, minority_frac=0.2)
                self.assertEqual(res["cumulative_session_tests_M"], 1)

                opened = mcp_mod.create_mcp_server(
                    guard=GuardedSessionLedger(NoiseGateSessionLedger(), allow_reset=True, data_root=tmp)
                )
                self.assertIn("reset_session_budget", opened.tools)
                self.assertIn("audit_dataframe_candidates", opened.tools)
        finally:
            mcp_mod.FastMCP, mcp_mod.HAS_MCP = saved

    def test_reset_keeps_the_online_gate_on_the_lifetime_count(self):
        """Verifier L2: after an operator reset the gate must still count every test charged to the session."""
        base = dict(nrows=600, minority_frac=0.5)
        ledger = NoiseGateSessionLedger()
        guard = GuardedSessionLedger(ledger, session_id="gate", allow_reset=True)
        for _ in range(20):
            last = guard.evaluate_feature_or_slice(observed_rig=0.0, **base)
        tau_20 = last["bonferroni_significance_gate"]
        guard.reset_session_budget()
        after = guard.evaluate_feature_or_slice(observed_rig=0.0, **base)

        fresh = GuardedSessionLedger(NoiseGateSessionLedger(), session_id="fresh")
        for _ in range(21):
            expected = fresh.evaluate_feature_or_slice(observed_rig=0.0, **base)
        self.assertEqual(after["cumulative_session_tests_M"], 21)
        self.assertAlmostEqual(after["bonferroni_significance_gate"], expected["bonferroni_significance_gate"])
        self.assertGreater(after["bonferroni_significance_gate"], tau_20)
        borderline = (tau_20 + after["bonferroni_significance_gate"]) / 2
        self.assertEqual(
            guard.evaluate_feature_or_slice(observed_rig=borderline, **base)["verdict"],
            fresh.evaluate_feature_or_slice(observed_rig=borderline, **base)["verdict"],
        )

    def test_status_after_reset_reports_the_lifetime_count(self):
        ledger = NoiseGateSessionLedger()
        guard = GuardedSessionLedger(ledger, session_id="status", allow_reset=True)
        for _ in range(10):
            guard.evaluate_feature_or_slice(observed_rig=0.0, nrows=600, minority_frac=0.5)
        guard.reset_session_budget()
        for _ in range(5):
            guard.evaluate_feature_or_slice(observed_rig=0.0, nrows=600, minority_frac=0.5)
        status = guard.get_search_budget_status(nrows=600, minority_frac=0.5)
        self.assertEqual(status["cumulative_hypotheses_M"], 15)
        self.assertEqual(status["cumulative_effective_M"], 15.0)

    def test_two_dimensional_feature_support_is_refused_before_any_charge(self):
        """Verifier F: a 2-D feature_support used to charge one test and then raise."""
        guard = GuardedSessionLedger(self.ledger, session_id="twod")
        with self.assertRaises(ValueError):
            guard.evaluate_feature_or_slice(observed_rig=0.1, nrows=600, minority_frac=0.5,
                                            feature_support=[[0.2, 0.3], [0.1, 0.4]])
        tools = create_agent_tools(guard=guard)
        with self.assertRaises(ValueError):
            tools.execute_tool("evaluate_feature_or_slice", {
                "observed_rig": 0.1, "nrows": 600, "minority_frac": 0.5, "feature_support": [[0.2, 0.3], [0.1, 0.4]],
            })
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)

    def test_agent_schemas_do_not_offer_alpha_effective_m_or_default_reset(self):
        for tool in get_openai_tools(allow_reset=True):
            props = tool["function"]["parameters"]["properties"]
            self.assertNotIn("alpha", props)
            self.assertNotIn("effective_M", props)
        self.assertNotIn("reset_session_budget", [t["function"]["name"] for t in get_openai_tools()])

    def _file_guard(self, df, session_id="file"):
        """A guard whose data root holds df as train.csv; returns (guard, file name)."""
        tmp = tempfile.mkdtemp()
        df.to_csv(os.path.join(tmp, "train.csv"), index=False)
        return GuardedSessionLedger(self.ledger, session_id=session_id, allow_reset=True, data_root=tmp), "train.csv"

    def test_out_of_range_rig_is_refused_before_any_charge(self):
        guard = GuardedSessionLedger(self.ledger, session_id="rig")
        for rig in (-0.1, 1.7):
            with self.subTest(observed_rig=rig), self.assertRaises(ValueError):
                guard.evaluate_feature_or_slice(observed_rig=rig, nrows=500, minority_frac=0.2)
        guard.evaluate_feature_or_slice(observed_rig=1.0 + 1e-12, nrows=500, minority_frac=0.2)  # float noise is tolerated
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 1)

    def test_bootstrap_counts_must_be_whole_numbers_of_at_least_two_before_any_charge(self):
        rng = np.random.default_rng(8)
        df = pd.DataFrame({"target": rng.integers(0, 2, 200), "f": rng.integers(0, 2, 200)})
        guard, name = self._file_guard(df, session_id="boots")
        for bad in (0, 1, 2.5, 50.0, True):
            with self.subTest(n_bootstraps=bad), self.assertRaises(ValueError):
                guard.audit_dataframe_candidates(name, target_col="target", candidate_cols=["f"], n_bootstraps=bad)
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)

    def test_file_audit_refuses_missing_target_values_and_empty_files_before_any_charge(self):
        rng = np.random.default_rng(14)
        df = pd.DataFrame({"target": [0.0, 1.0] * 100, "f": rng.integers(0, 2, 200)})
        df.loc[5, "target"] = np.nan
        guard, name = self._file_guard(df, session_id="nan_target")
        with self.assertRaises(ValueError):
            guard.audit_dataframe_candidates(name, target_col="target", candidate_cols=["f"], n_bootstraps=5)
        empty = pd.DataFrame({"target": pd.Series([], dtype=int), "f": pd.Series([], dtype=int)})
        guard_empty, name_empty = self._file_guard(empty, session_id="empty")
        with self.assertRaises(ValueError):
            guard_empty.audit_dataframe_candidates(name_empty, target_col="target", candidate_cols=["f"], n_bootstraps=5)
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)
        self.assertEqual(guard_empty.get_search_budget_status()["cumulative_hypotheses_M"], 0)

    def test_group_counts_and_group_magnitudes_are_checked_before_any_charge(self):
        guard = GuardedSessionLedger(self.ledger, session_id="counts")
        with self.assertRaises(ValueError):
            guard.evaluate_continuous_group_aggregation(group_counts=[0.3, 0.3], group_means=[1.0, 2.0], group_stds=[1.0, 1.0])
        with self.assertRaises(ValueError):
            guard.evaluate_continuous_group_aggregation(group_counts=[30, 40], group_means=[1e300, 1.0], group_stds=[1.0, 1.0])
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)
        guard.evaluate_continuous_group_aggregation(group_counts=[30.0, 40.0], group_means=[1.0, 2.0], group_stds=[1.0, 1.0])
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 1)

    def test_contingency_tables_that_would_fail_after_the_charge_are_refused(self):
        bad_tables = [
            {"n00": 5, "n10": 5},          # dict: the missing cells become a zero column
            [[5], [5]],                    # one column: a single class
            [0, 0, 3, 4],                  # a zero row
            [3, 0, 4, 0],                  # a zero column
            [1, 2, 3],                     # not a table
            [30, 10, 6, 4.5],              # not whole counts
        ]
        guard = GuardedSessionLedger(self.ledger, session_id="tables")
        tools = create_agent_tools(guard=guard)
        for table in bad_tables:
            with self.subTest(table=table), self.assertRaises(ValueError):
                guard.evaluate_feature_or_slice(contingency_counts=table)
            with self.subTest(tool=table), self.assertRaises(ValueError):
                tools.execute_tool("evaluate_feature_or_slice", {
                    "contingency_counts": table,
                })
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)
        guard.evaluate_feature_or_slice(contingency_counts={"n00": 30, "n01": 10, "n10": 6, "n11": 4})
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 1)

    def test_huge_or_fractional_counts_and_non_string_names_are_refused_before_any_charge(self):
        guard = GuardedSessionLedger(self.ledger, session_id="limits")
        bad_calls = [
            dict(hypotheses_in_batch=10 ** 400), dict(hypotheses_in_batch=1e400), dict(hypotheses_in_batch=2.5),
            dict(nrows=10 ** 400), dict(nrows=2.5), dict(feature_name=7), dict(slice_description=["x"]),
        ]
        for extra in bad_calls:
            with self.subTest(extra=extra), self.assertRaises((ValueError, TypeError)):
                guard.evaluate_feature_or_slice(**{"observed_rig": 0.1, "nrows": 100, "minority_frac": 0.5, **extra})
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)

    def test_audit_after_a_reset_gates_on_the_lifetime_count(self):
        rng = np.random.default_rng(21)
        df = pd.DataFrame({"target": rng.integers(0, 2, 300), "a": rng.integers(0, 2, 300),
                           "b": rng.integers(0, 2, 300), "c": rng.integers(0, 2, 300)})
        guard, name = self._file_guard(df, session_id="lifetime_audit")
        for _ in range(10):
            guard.evaluate_feature_or_slice(observed_rig=0.0, nrows=300, minority_frac=0.5)
        guard.reset_session_budget()
        out = guard.audit_dataframe_candidates(name, target_col="target", candidate_cols=["a", "b", "c"], n_bootstraps=5)
        self.assertEqual(out["cumulative_session_tests_M"], 13)
        self.assertEqual(out["cumulative_effective_tests_M_eff"], 13.0)

    def test_agents_never_get_a_correlation_discount(self):
        """Identical candidate columns would earn a discount under the old agent option; agents now always count in full."""
        rng = np.random.default_rng(22)
        base = rng.integers(0, 2, 300)
        df = pd.DataFrame({"target": rng.integers(0, 2, 300), "a": base, "b": base, "c": base})
        guard, name = self._file_guard(df, session_id="no_discount")
        out = guard.audit_dataframe_candidates(name, target_col="target", candidate_cols=["a", "b", "c"], n_bootstraps=5)
        self.assertEqual(out["cumulative_effective_tests_M_eff"], 3.0)
        self.assertNotIn("discount_correlation", inspect.signature(GuardedSessionLedger.__init__).parameters)
        for tool in get_openai_tools(allow_reset=True):
            self.assertNotIn("feature_values", tool["function"]["parameters"]["properties"])
        with self.assertRaises(TypeError):
            guard.evaluate_feature_or_slice(observed_rig=0.1, nrows=300, minority_frac=0.5, feature_values=[0.0, 1.0] * 15)
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 3)

    @unittest.skipUnless(HAS_MCP, "the mcp SDK is optional")
    def test_protocol_refuses_unadvertised_arguments_before_the_charge(self):
        """FastMCP drops arguments a tool does not advertise, so over the protocol alpha, effective_M,
        query_dimensions, stratum_key and feature_values used to be ignored while the call was charged."""
        import anyio
        from mcp.shared.memory import create_connected_server_and_client_session

        guard = GuardedSessionLedger(self.ledger, session_id="protocol")
        server = create_mcp_server(guard=guard)
        base = {"observed_rig": 0.02, "nrows": 5000, "minority_frac": 0.2}

        async def call(arguments):
            async with create_connected_server_and_client_session(server._mcp_server) as client:
                return await client.call_tool("evaluate_feature_or_slice", arguments)

        for extra in ({"alpha": 0.5}, {"effective_M": 1.0}, {"query_dimensions": ["a"]}, {"stratum_key": "x"},
                      {"feature_values": [0.0, 1.0] * 15}, {"bogus": 1}):
            with self.subTest(extra=extra):
                result = anyio.run(call, {**base, **extra})
                self.assertTrue(result.isError)
                self.assertIn("does not accept", result.content[0].text)
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)
        result = anyio.run(call, base)
        self.assertFalse(result.isError)
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 1)

    def test_a_reused_feature_name_still_charges_each_test_once(self):
        """feature_name only labels the result now: reusing a name neither overwrites evidence nor drops a charge."""
        guard = GuardedSessionLedger(self.ledger, session_id="names")
        for _ in range(3):
            res = guard.evaluate_feature_or_slice(observed_rig=0.001, nrows=500, minority_frac=0.2, feature_name="same")
        self.assertEqual(res["cumulative_session_tests_M"], 3)
        self.assertEqual(res["feature_name"], "same")

    def test_group_statistics_whose_sums_overflow_are_refused_before_the_charge(self):
        """Overflow made eta^2 NaN, so observed_rig 1.0 was read as VERIFIED_SIGNAL."""
        guard = GuardedSessionLedger(self.ledger, session_id="overflow")
        for counts, means, stds in (
            ([1e9, 1e9], [-1e150, 1e150], [1.0, 1.0]),  # sums overflow
            ([1, 1], [-1e150, 1e150], [0.0, 0.0]),  # finite sums, infinite F
            ([2, 2], [0.0, 1e150], [1e-300, 1e-300]),
        ):
            with self.subTest(counts=counts, means=means), self.assertRaises(ValueError):
                guard.evaluate_continuous_group_aggregation(group_counts=counts, group_means=means, group_stds=stds)
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)
        # Zero within-group variance alone is legitimate and still evaluated
        res = guard.evaluate_continuous_group_aggregation(
            group_counts=[50, 50], group_means=[1.0, 2.0], group_stds=[0.0, 0.0]
        )
        self.assertEqual(res["cumulative_session_tests_M"], 1)

    def test_repeated_candidates_and_single_class_targets_are_refused_before_the_charge(self):
        rng = np.random.default_rng(31)
        frame = pd.DataFrame({"target": rng.integers(0, 2, 200), "f": rng.integers(0, 2, 200)})
        single = pd.DataFrame({"target": [1] * 200, "f": rng.integers(0, 2, 200)})
        for name, df, cols in (("repeat.csv", frame, ["f", "f"]), ("single.csv", single, ["f"])):
            tmp = tempfile.mkdtemp()
            df.to_csv(os.path.join(tmp, name), index=False)
            guard = GuardedSessionLedger(self.ledger, session_id=name, data_root=tmp)
            with self.subTest(file=name), self.assertRaises(ValueError):
                guard.audit_dataframe_candidates(name, target_col="target", candidate_cols=cols, n_bootstraps=5)
            self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)

    def test_reset_response_reports_the_lifetime_count_that_still_gates(self):
        guard = GuardedSessionLedger(self.ledger, session_id="reset_text", allow_reset=True)
        for _ in range(3):
            guard.evaluate_feature_or_slice(observed_rig=0.0, nrows=600, minority_frac=0.5)
        reset = guard.reset_session_budget()
        self.assertEqual(reset["cumulative_hypotheses_M"], 3)
        self.assertEqual(reset["lifetime_tests"], 3)
        self.assertIn("still sets the gate", reset["message"])

    def test_agent_nrows_cannot_contradict_the_contingency_or_group_total(self):
        """A null 2x2 table (N=200) must not pass as N=10000. Refused calls charge nothing; matching N still works."""
        guard = GuardedSessionLedger(self.ledger, session_id="nrows_table")
        table = [52, 48, 48, 52]
        group = dict(group_means=[1.0, 2.0], group_stds=[1.0, 1.0])
        bad_calls = [
            dict(contingency_counts=table, nrows=10000),
            dict(contingency_counts=table, nrows=199),
            dict(contingency_counts=table, nrows=10000, observed_rig=0.5),
            dict(contingency_counts=table, observed_rig=0.5),
            dict(contingency_counts=table, minority_frac=0.2),
            dict(contingency_counts=table, feature_support=0.5),
            dict(contingency_counts=table, group_counts=[100, 100], **group),
            dict(group_counts=[5000, 5000], nrows=10, **group),
        ]
        for extra in bad_calls:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                guard.evaluate_feature_or_slice(**extra)
        with self.assertRaises(ValueError):
            create_agent_tools(guard=guard).execute_tool(
                "evaluate_feature_or_slice", {"contingency_counts": table, "nrows": 10000}
            )
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)

        omitted = guard.evaluate_feature_or_slice(contingency_counts=table)
        matching = guard.evaluate_feature_or_slice(contingency_counts=table, nrows=200)
        self.assertEqual(omitted["verdict"], "REJECT_SPURIOUS_NOISE")
        self.assertEqual(matching["verdict"], omitted["verdict"])
        self.assertAlmostEqual(matching["observed_rig"], omitted["observed_rig"])
        matching_group = guard.evaluate_feature_or_slice(group_counts=[30, 40], nrows=70, **group)
        self.assertEqual(matching_group["cumulative_session_tests_M"], 3)

    def test_audit_without_holdout_uses_the_evt_ceiling_as_its_bias(self):
        rng = np.random.default_rng(7)
        n = 600
        df = pd.DataFrame({
            "target": rng.integers(0, 2, size=n),
            "f_noise": rng.integers(0, 2, size=n),
            "f_noise_wide": rng.integers(0, 3, size=n),
        })
        summary = self.ledger.audit_dataframe(
            df_train=df, target_col="target", candidate_cols=["f_noise", "f_noise_wide"], n_bootstraps=20,
            session_id="audit_evt_bias",
        )
        ceilings = pd.DataFrame(summary["stability_table"])["evt_noise_ceiling"].to_numpy(dtype=float)
        self.assertAlmostEqual(summary["estimated_optimism_bias"], float(np.median(ceilings)))

        # Without a holdout the audit must not consult the out-of-fold difference at all
        from unittest import mock
        from signalguard.debias import FeatureDebiaser

        with mock.patch.object(FeatureDebiaser, "compute_oof_metric") as oof:
            self.ledger.audit_dataframe(
                df_train=df, target_col="target", candidate_cols=["f_noise", "f_noise_wide"], n_bootstraps=20,
                session_id="audit_evt_bias_patched",
            )
        oof.assert_not_called()

    def test_agent_cannot_override_group_statistics_or_send_numeric_strings(self):
        """A null two-group comparison must not pass on an agent-supplied RIG; refused calls charge nothing."""
        guard = GuardedSessionLedger(self.ledger, session_id="group_override")
        null_groups = dict(group_counts=[100, 100], group_means=[0.0, 0.0001], group_stds=[1.0, 1.0])
        bad_calls = [
            (ValueError, dict(null_groups, observed_rig=0.5)),
            (ValueError, dict(null_groups, minority_frac=0.2)),
            (TypeError, dict(observed_rig=0.01, nrows=500, minority_frac="0.2")),
            (TypeError, dict(observed_rig="0.5", nrows=500, minority_frac=0.2)),
            (TypeError, dict(contingency_counts=["52", 48, 48, 52])),
            (TypeError, dict(group_counts=[100, "100"], group_means=[0.0, 1.0], group_stds=[1.0, 1.0])),
            (TypeError, dict(observed_rig=True, nrows=500, minority_frac=0.2)),
        ]
        for error, call in bad_calls:
            with self.subTest(call=call), self.assertRaises(error):
                guard.evaluate_feature_or_slice(**call)
        with self.assertRaises(TypeError):
            create_agent_tools(guard=guard).execute_tool(
                "evaluate_feature_or_slice", {"observed_rig": 0.01, "nrows": 500, "minority_frac": "0.2"}
            )
        self.assertEqual(guard.get_search_budget_status()["cumulative_hypotheses_M"], 0)
        self.assertEqual(guard.evaluate_feature_or_slice(**null_groups)["verdict"], "REJECT_SPURIOUS_NOISE")
        # numpy scalars are numbers: np.float32 is not a Python float subclass and used to fail after the charge
        # Fresh ledgers so both calls run at the same M; float32(0.2) is not exactly 0.2, hence assertAlmostEqual
        def fresh():
            return GuardedSessionLedger(NoiseGateSessionLedger(), session_id="np_scalars")
        as_float = fresh().evaluate_feature_or_slice(observed_rig=0.01, nrows=500, minority_frac=0.2)
        as_np32 = fresh().evaluate_feature_or_slice(
            observed_rig=np.float32(0.01), nrows=np.int64(500), minority_frac=np.float32(0.2)
        )
        self.assertEqual(as_np32["verdict"], as_float["verdict"])
        self.assertAlmostEqual(as_np32["bonferroni_significance_gate"], as_float["bonferroni_significance_gate"], places=6)


if __name__ == "__main__":
    unittest.main()
