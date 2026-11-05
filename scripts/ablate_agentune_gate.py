"""Ablation experiment for Agentune AutoML benchmark:
Disentangling the contribution of the closed-form noise gate (bonf_passed)
vs. the minimum cell size heuristic (min_cell >= 25).
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from signalguard.real_world_benchmark import load_real_world_benchmark_dataset
from signalguard.agentune_benchmark import (
    AgentuneFeatureSynthesizer,
    calculate_holdout_replication_metrics,
    GeneratedFeature,
)
from signalguard.mcp_server import NoiseGateSessionLedger
from signalguard.metrics import rig


def run_ablation(
    dataset_name="lending_club",
    max_candidates=1000,
    top_k=15,
    sample_train=5000,
    sample_test=2500,
    seed=42,
):
    print(f"\n=======================================================")
    print(
        f"Running Agentune Ablation on {dataset_name} "
        f"(seed={seed}, M={max_candidates}, N_tr={sample_train}, N_te={sample_test})"
    )
    print(f"=======================================================")

    data = load_real_world_benchmark_dataset(
        dataset_name=dataset_name,
        sample_train=sample_train,
        sample_test=sample_test,
        seed=seed,
    )
    train_df = data["train_df"]
    test_df = data["test_df"]
    target_col = data["target_col"]
    candidate_cols = data["candidate_features"]

    y_train = train_df[target_col].to_numpy().astype(int)
    y_test = test_df[target_col].to_numpy().astype(int)
    n_train = len(y_train)
    minority_frac = float(y_train.mean())

    synthesizer = AgentuneFeatureSynthesizer(seed=seed)
    candidates = synthesizer.synthesize_candidates(
        train_df=train_df,
        test_df=test_df,
        candidate_cols=candidate_cols,
        max_candidates=max_candidates,
        noise_feature_ratio=0.25
    )

    ledger = NoiseGateSessionLedger()
    session_id = f"ablation_{dataset_name}_{seed}"
    ledger.reset_session_budget(session_id)

    evaluated_records = []
    for idx, cand in enumerate(candidates):
        tr_vec = cand.train_vector.astype(int)
        obs_rig = float(rig(tr_vec, y_train))
        t_active = int(tr_vec.sum())

        n11 = int((tr_vec & y_train).sum())
        n10 = t_active - n11
        n01 = int((((1 - tr_vec) & y_train)).sum())
        n00 = (n_train - t_active) - n01
        min_cell = min(n00, n01, n10, n11)
        small_cell = bool(min_cell < 25)

        gate_res = ledger.evaluate_feature_or_slice(
            observed_rig=obs_rig,
            nrows=n_train,
            minority_frac=minority_frac,
            feature_support=float(t_active / n_train),
            hypotheses_in_batch=1,
            alpha=0.05,
            session_id=session_id,
            feature_name=cand.name,
            feature_values=tr_vec,
        )

        bonf_passed = bool(gate_res["verdict"] == "VERIFIED_SIGNAL")
        evt_passed = bool(obs_rig >= float(gate_res["evt_expected_noise_max"]))

        evaluated_records.append({
            "cand_idx": idx,
            "feature_name": cand.name,
            "train_rig": obs_rig,
            "min_cell": min_cell,
            "small_cell": small_cell,
            "bonf_passed": bonf_passed,
            "evt_passed": evt_passed,
            "cand_obj": cand,
        })

    eval_df = pd.DataFrame(evaluated_records)
    print(f"Evaluated {len(eval_df)} candidates:")
    print(f"  Passed bonf_gate (VERIFIED_SIGNAL): {eval_df['bonf_passed'].sum()}")
    print(f"  Passed min_cell >= 25: {(~eval_df['small_cell']).sum()}")
    print(f"  Passed BOTH: {(eval_df['bonf_passed'] & ~eval_df['small_cell']).sum()}")
    print(f"  Passed bonf_gate but failed min_cell (sparse high RIG): {(eval_df['bonf_passed'] & eval_df['small_cell']).sum()}")
    print(f"  Passed min_cell but failed bonf_gate (dense low RIG noise): {(~eval_df['small_cell'] & ~eval_df['bonf_passed']).sum()}")

    # Base feature matrix for downstream evaluation
    top_base_cols = [c for c in candidate_cols[:10] if c in train_df.columns]
    combined_base = pd.concat([train_df[top_base_cols], test_df[top_base_cols]], axis=0)
    combined_dummies = pd.get_dummies(combined_base, drop_first=True, dtype=float)
    X_base_tr = combined_dummies.iloc[:n_train].to_numpy()
    X_base_te = combined_dummies.iloc[n_train:].to_numpy()

    clf_base = LogisticRegression(max_iter=1000, random_state=seed, solver='lbfgs')
    clf_base.fit(X_base_tr, y_train)
    raw_test_auc = float(roc_auc_score(y_test, clf_base.predict_proba(X_base_te)[:, 1]))

    # Define the 4 strategies
    strategies = {
        "1. Unassisted (Greedy RIG)": eval_df.sort_values(by="train_rig", ascending=False).head(top_k),
        "2. Min-Cell Only (min_cell >= 25)": eval_df[~eval_df["small_cell"]].sort_values(by="train_rig", ascending=False).head(top_k),
        "3. Noise Gate Only (bonf_passed)": eval_df[eval_df["bonf_passed"]].sort_values(by="train_rig", ascending=False).head(top_k),
        "4. Full SignalGuard (Gate + Min-Cell)": eval_df[eval_df["bonf_passed"] & ~eval_df["small_cell"]].sort_values(by="train_rig", ascending=False).head(top_k),
    }

    results = []
    for strat_name, subset in strategies.items():
        if len(subset) == 0:
            print(f"Warning: {strat_name} has 0 candidates!")
            continue

        holdout_rows = []
        for _, row in subset.iterrows():
            cand = row["cand_obj"]
            metrics = calculate_holdout_replication_metrics(
                y_test=y_test,
                test_feature=cand.test_vector,
                train_rig=row["train_rig"],
            )
            holdout_rows.append(metrics)
        
        h_df = pd.DataFrame(holdout_rows)
        rep_rate = float(h_df["replicated"].mean())
        fdr = 1.0 - rep_rate
        mean_bias = float(h_df["generalization_bias"].mean())
        mean_decay = float(h_df["decay_pct"].mean())

        # Downstream model
        feats_tr = [r["cand_obj"].train_vector for _, r in subset.iterrows()]
        feats_te = [r["cand_obj"].test_vector for _, r in subset.iterrows()]
        X_tr = np.column_stack([X_base_tr] + feats_tr)
        X_te = np.column_stack([X_base_te] + feats_te)

        clf = LogisticRegression(max_iter=1000, random_state=seed, solver='lbfgs')
        clf.fit(X_tr, y_train)
        pred_te = clf.predict_proba(X_te)[:, 1]
        aug_test_auc = float(roc_auc_score(y_test, pred_te))

        results.append({
            "Strategy": strat_name,
            "N_Selected": len(subset),
            "Holdout_Rep (%)": round(rep_rate * 100, 1),
            "Holdout_FDR (%)": round(fdr * 100, 1),
            "Gen_Bias": round(mean_bias, 5),
            "Decay (%)": round(mean_decay, 1),
            "Base_AUC": round(raw_test_auc, 4),
            "Aug_AUC": round(aug_test_auc, 4),
            "Delta_AUC": round(aug_test_auc - raw_test_auc, 4),
        })

    res_df = pd.DataFrame(results)
    print("\n--- ABLATION RESULTS ---")
    print(res_df.to_string(index=False))
    return res_df


if __name__ == "__main__":
    for ds in ["lending_club", "king_county", "bank_marketing"]:
        run_ablation(ds)
