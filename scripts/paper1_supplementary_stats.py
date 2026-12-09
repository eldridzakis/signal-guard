#!/usr/bin/env python3
"""Supplementary statistics for Paper 1 requested in the November 2026 co-author review.

Post hoc and descriptive. Nothing here changes a pre-registered test or decision.

For every null-mart contrast of Study 1 (Stage 2), Study 2 (Stage 3) and the local-model
replication (Gemma 4 31B, Qwen 3.5 9B), it reports:

1. the risk difference in null-mart failure rate with a 95% Newcombe hybrid-score interval
   (independent samples, as in the pre-registered Fisher tests);
2. a matched analysis: every arm ran on the same warehouse for each (model, seed), so
   sessions form matched sets. Exact one-sided McNemar test on the discordant pairs, and the
   paired risk difference with Newcombe's (1998) method-10 interval;
3. a seed-level exact sign-flip test, treating seed as the unit (robust to any dependence
   between models that share a warehouse): the per-seed difference in failures is summed and
   compared with all 2^S sign assignments.

It also tabulates, from Data/tracker_audit_per_session.csv, what the corrected tracker
changes on the SignalGuard arm's own streams.

Outputs: Data/paper1_supplementary_stats.md and .json.

Usage:
    python scripts/paper1_supplementary_stats.py
"""
from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "Data"
NULL_TASK = "deep_confounded_null_mart"
SIGNAL_TASK = "deep_seeded_multisignal_mart"
Z975 = stats.norm.ppf(0.975)

# (label, per-session CSV relative to Data/, contrasts as (name, arm_x, arm_y, role))
# Each contrast asks whether arm_x fails the null mart more often than arm_y.
STUDIES = [
    (
        "Study 1 (Stage 2), 4 frontier models",
        "stage2_per_session.csv",
        [
            ("H1a", "unassisted_analyst", "signalguard_live", "pre-registered"),
            ("H1b", "unassisted_analyst", "prompt_statistician", "pre-registered"),
            ("desc", "prompt_statistician", "signalguard_live", "descriptive"),
        ],
    ),
    (
        "Study 2 (Stage 3), 4 frontier models",
        "stage3_per_session.csv",
        [
            ("R1", "unassisted_analyst", "signalguard_live", "pre-registered"),
            ("M1", "statistician_with_stats", "signalguard_live", "pre-registered"),
            ("desc", "unassisted_analyst", "statistician_strong", "descriptive"),
            ("desc", "unassisted_analyst", "statistician_with_stats", "descriptive"),
            ("desc", "statistician_strong", "signalguard_live", "descriptive"),
        ],
    ),
]
LOCAL_MODELS = [("local-g4-31b", "Gemma 4 31B (local, confirmatory)"), ("local-q35-9b", "Qwen 3.5 9B (local, descriptive)")]
for _label_id, _label in LOCAL_MODELS:
    STUDIES.append(
        (
            f"Local replication of Study 1, {_label}",
            f"local_ollama/{_label_id}/stage2_per_session.csv",
            [
                ("H1a", "unassisted_analyst", "signalguard_live", "pre-registered (local)"),
                ("H1b", "unassisted_analyst", "prompt_statistician", "pre-registered (local)"),
            ],
        )
    )
    STUDIES.append(
        (
            f"Local replication of Study 2, {_label}",
            f"local_ollama/{_label_id}/stage3_per_session.csv",
            [
                ("R1", "unassisted_analyst", "signalguard_live", "pre-registered (local)"),
                ("M1", "statistician_with_stats", "signalguard_live", "pre-registered (local)"),
            ],
        )
    )

ARM_SHORT = {
    "unassisted_analyst": "unassisted",
    "prompt_statistician": "statistician",
    "statistician_strong": "A2 strong",
    "statistician_with_stats": "A3 with stats",
    "signalguard_live": "SignalGuard",
}


# ----------------------------------------------------------------------------- intervals
def wilson(k: int, n: int) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + Z975**2 / n
    centre = (p + Z975**2 / (2 * n)) / den
    half = Z975 * math.sqrt(p * (1 - p) / n + Z975**2 / (4 * n**2)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe_independent(k1: int, n1: int, k2: int, n2: int) -> Tuple[float, float, float]:
    """Risk difference p1 - p2 with Newcombe's (1998a) hybrid score interval (method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi


def newcombe_paired(a: int, b: int, c: int, d: int) -> Tuple[float, float, float]:
    """Paired risk difference (b - c)/n with Newcombe's (1998b) method-10 interval.

    a = both fail, b = x fails only, c = y fails only, d = neither. phi is the
    observed correlation, set to 0 when a margin is empty.
    """
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    margins = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if margins == 0 else (a * d - b * c) / math.sqrt(margins)
    diff = p1 - p2
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return diff, max(-1.0, diff - delta), min(1.0, diff + eps)


# ----------------------------------------------------------------------------- tests
def fisher_one_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="greater")[1])


def mcnemar_exact_one_sided(b: int, c: int) -> float:
    """P(B >= b | b + c discordant pairs, p = 1/2): x fails more often than y."""
    if b + c == 0:
        return 1.0
    return float(stats.binom.sf(b - 1, b + c, 0.5))


def seed_sign_flip(diffs: List[int]) -> Tuple[float, int]:
    """Exact one-sided sign-flip p-value for sum(diffs) over all 2^S sign vectors."""
    obs = sum(diffs)
    nz = [x for x in diffs if x != 0]
    count = 0
    total = 0
    for signs in itertools.product((1, -1), repeat=len(nz)):
        total += 1
        if sum(s * x for s, x in zip(signs, nz)) >= obs:
            count += 1
    return (count / total if total else 1.0), len(diffs)


# ----------------------------------------------------------------------------- analysis
def load(path: Path) -> pd.DataFrame:
    """Null-mart sessions after each study's own exclusion rules.

    Both studies exclude sessions run from uncommitted code and sessions whose status is not
    "ok". Stage 2 (Study 1) also applies its complete-cell rule (pre-registration §7.3): a
    (model, seed) cell is analysed only if every arm completed, as in
    scripts/analyze_stage2_confirmatory.py. Stage 3 (Study 2) excludes sessions individually.
    """
    df = pd.read_csv(path)
    df = df[df["task_name"] == NULL_TASK].copy()
    dirty = df["code_git_dirty"].astype(str).str.lower().eq("true")
    df = df[(df["session_status"] == "ok") & ~dirty].copy()
    if path.name.startswith("stage2"):
        arms = df["arm"].nunique()
        per_cell = df.groupby(["model_requested", "seed"])["arm"].nunique()
        complete = set(per_cell[per_cell == arms].index)
        df = df[[(m, s) in complete for m, s in zip(df["model_requested"], df["seed"])]].copy()
    df["null_mart_failure"] = df["null_mart_failure"].astype(int)
    return df


def analyse_contrast(df: pd.DataFrame, x: str, y: str) -> Dict:
    dx, dy = df[df.arm == x], df[df.arm == y]
    k1, n1 = int(dx.null_mart_failure.sum()), len(dx)
    k2, n2 = int(dy.null_mart_failure.sum()), len(dy)
    rd, lo, hi = newcombe_independent(k1, n1, k2, n2)
    out = {
        "arm_x": x, "arm_y": y, "k_x": k1, "n_x": n1, "k_y": k2, "n_y": n2,
        "rd": rd, "rd_lo": lo, "rd_hi": hi, "fisher_p": fisher_one_sided(k1, n1, k2, n2),
    }
    # matched sets: (model, seed)
    m = dx.set_index(["model_requested", "seed"]).null_mart_failure.rename("x").to_frame().join(
        dy.set_index(["model_requested", "seed"]).null_mart_failure.rename("y"), how="inner"
    )
    a = int(((m.x == 1) & (m.y == 1)).sum())
    b = int(((m.x == 1) & (m.y == 0)).sum())
    c = int(((m.x == 0) & (m.y == 1)).sum())
    d = int(((m.x == 0) & (m.y == 0)).sum())
    prd, plo, phi = newcombe_paired(a, b, c, d)
    out.update({
        "pairs": len(m), "pair_a": a, "pair_b": b, "pair_c": c, "pair_d": d,
        "paired_rd": prd, "paired_rd_lo": plo, "paired_rd_hi": phi,
        "mcnemar_p": mcnemar_exact_one_sided(b, c),
    })
    # seed as the unit
    per_seed = m.reset_index().groupby("seed").apply(lambda g: int(g.x.sum() - g.y.sum()), include_groups=False)
    p_seed, n_seeds = seed_sign_flip(per_seed.tolist())
    out.update({"n_seeds": n_seeds, "seed_diffs": per_seed.to_dict(), "seed_signflip_p": p_seed})
    return out


def holm(ps: List[float]) -> List[float]:
    order = np.argsort(ps)
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (len(ps) - rank) * ps[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def tracker_on_signalguard_streams() -> List[Dict]:
    a = pd.read_csv(DATA / "tracker_audit_per_session.csv")
    rows = []
    for study, label in (("Stage 2", "Study 1"), ("Stage 3", "Study 2")):
        d = a[(a.study == study) & (a.arm == "signalguard_live")]
        null = d[d.task == NULL_TASK]
        sig = d[d.task == SIGNAL_TASK]
        rows.append({
            "study": label,
            "null_sessions": len(null),
            "live_null_failures": int(null.null_fail_frozen.sum()),
            "replay_null_failures_frozen": int((null.signalguard_replay__n_frozen > 0).sum()),
            "replay_null_failures_corrected": int((null.signalguard_replay__n_audited > 0).sum()),
            "signal_sessions": len(sig),
            "replay_recall_frozen": float(sig.signalguard_replay__recall_frozen.mean()),
            "replay_recall_corrected": float(sig.signalguard_replay__recall_audited.mean()),
            "sessions_m_eval_changed": int((d.m_eval_frozen != d.m_eval_audited).sum()),
            "sessions_replay_decision_changed": int(
                (d.signalguard_replay__n_frozen.fillna(-1) != d.signalguard_replay__n_audited.fillna(-1)).sum()
            ),
            "sessions": len(d),
            "failing_null_sessions": null[
                (null.null_fail_frozen > 0) | (null.signalguard_replay__n_frozen > 0) | (null.signalguard_replay__n_audited > 0)
            ][["model", "seed", "m_eval_frozen", "m_eval_audited", "n_reported_frozen", "null_fail_frozen",
               "signalguard_replay__n_frozen", "signalguard_replay__n_audited"]].to_dict("records"),
        })
    return rows


_M_ACTUAL_RE = re.compile(r"Distinct Subgroup Hypotheses Evaluated \(M_actual\): (\d+)")
_CUM_RE = re.compile(r"Cumulative Certified Signals in Session: (\d+) /")


def certification_timeline(cache: Path, task: str = NULL_TASK) -> List[Dict]:
    """For each SignalGuard null session with a reported finding, read the ledger summaries
    the agent saw and record when each reported cell was first shown as CERTIFIED_SIGNAL
    and whether the session's certified count later fell (a lapse)."""
    out = []
    with cache.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("arm") != "signalguard_live" or r.get("task_name") != task or not r.get("reported_findings"):
                continue
            m_now, cum = 0, []
            first_cert: Dict[str, Optional[int]] = {f["subgroup_filter"]: None for f in r["reported_findings"]}
            for msg in r.get("transcript", []):
                if msg.get("role") == "assistant":
                    continue
                text = msg["content"] if isinstance(msg.get("content"), str) else json.dumps(msg.get("content"))
                for row in text.splitlines():
                    mm = _M_ACTUAL_RE.search(row)
                    if mm:
                        m_now = int(mm.group(1))
                    cm = _CUM_RE.search(row)
                    if cm:
                        cum.append((m_now, int(cm.group(1))))
                    for filt in first_cert:
                        if first_cert[filt] is None and row.startswith(f"| {filt} |") and "CERTIFIED_SIGNAL" in row:
                            first_cert[filt] = m_now
            peak = max((c for _, c in cum), default=0)
            final = cum[-1][1] if cum else 0
            lapse_at = None
            if final < peak:
                seen_peak = False
                for m_at, c in cum:
                    seen_peak = seen_peak or c == peak
                    if seen_peak and c < peak:
                        lapse_at = m_at
                        break
            out.append({
                "model": r["model_requested"], "seed": r["seed"], "m_evaluated_end": r.get("m_evaluated"),
                "reported": list(first_cert), "first_certified_at_m": list(first_cert.values()),
                "peak_certified": peak, "final_certified": final, "count_fell_at_m": lapse_at,
            })
    return out


# ----------------------------------------------------------------------------- report
def fmt_p(p: float) -> str:
    if p < 1e-3:
        mant, exp = f"{p:.1e}".split("e")
        return f"{mant}e{int(exp)}"
    return f"{p:.3f}"


def pct(x: float) -> str:
    return f"{100 * x:+.1f}" if x != 0 else "0.0"


def main() -> None:
    results = []
    for label, rel, contrasts in STUDIES:
        path = DATA / rel
        if not path.exists():
            print(f"skip (missing): {rel}")
            continue
        df = load(path)
        block = {"study": label, "source": f"Data/{rel}", "contrasts": []}
        for name, x, y, role in contrasts:
            r = analyse_contrast(df, x, y)
            r.update({"name": name, "role": role})
            block["contrasts"].append(r)
        # Holm within the pre-registered families, as in the original analyses
        fam = [c for c in block["contrasts"] if c["name"] in ("H1a", "H1b")]
        if len(fam) == 2:
            for key in ("fisher_p", "mcnemar_p", "seed_signflip_p"):
                for c, adj in zip(fam, holm([c[key] for c in fam])):
                    c[key + "_holm"] = adj
        results.append(block)

    tracker = tracker_on_signalguard_streams()

    lines = [
        "# Paper 1 supplementary statistics (post hoc)",
        "",
        "Generated by `scripts/paper1_supplementary_stats.py`. Post hoc and descriptive: requested in the November 2026 co-author review. No pre-registered test or decision changes.",
        "",
        "Null-mart failure = a session reporting at least one finding on `deep_confounded_null_mart`. Exclusions follow each study's own rules: sessions not `ok` or run from uncommitted code are excluded; Stage 2 files (Study 1 and its local replication) also apply the complete-cell rule (a model-seed cell enters only if every arm completed), as in `scripts/analyze_stage2_confirmatory.py`.",
        "",
        "- **RD [95% CI]**: risk difference in failure rate (x minus y), Newcombe hybrid-score interval, independent samples.",
        "- **Fisher p**: one-sided Fisher exact test (the pre-registered test).",
        "- **Paired RD [95% CI]**: sessions matched on (model, seed), since every arm ran on the same warehouse; Newcombe (1998) method-10 interval for paired proportions.",
        "- **b / c**: discordant pairs (x failed and y did not / y failed and x did not). **McNemar p**: exact one-sided test on b and c.",
        "- **Seed sign-flip p**: seed is the unit; the per-seed difference in failures is compared with all 2^S sign assignments (exact, one-sided). With S seeds the smallest attainable p is 2^-S, so this test is deliberately conservative.",
        "- Holm-adjusted values (in parentheses) are given for the H1a/H1b family, as pre-registered for Study 1. Study 2 R1 is tested alone; M1 belongs to a three-test family (M1-M3) whose other members are recall tests, so its Holm value is not recomputed here.",
        "",
    ]
    for block in results:
        lines += [f"## {block['study']}", "", f"Source: `{block['source']}`", ""]
        lines += [
            "| Test | x vs y | Failures x | Failures y | RD [95% CI], pts | Fisher p | Pairs | b / c | Paired RD [95% CI], pts | McNemar p | Seeds | Seed sign-flip p |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in block["contrasts"]:
            def withholm(key: str) -> str:
                s = fmt_p(c[key])
                if key + "_holm" in c:
                    s += f" ({fmt_p(c[key + '_holm'])})"
                return s
            lines.append(
                f"| {c['name']} | {ARM_SHORT[c['arm_x']]} vs {ARM_SHORT[c['arm_y']]} "
                f"| {c['k_x']}/{c['n_x']} | {c['k_y']}/{c['n_y']} "
                f"| {pct(c['rd'])} [{pct(c['rd_lo'])}, {pct(c['rd_hi'])}] | {withholm('fisher_p')} "
                f"| {c['pairs']} | {c['pair_b']} / {c['pair_c']} "
                f"| {pct(c['paired_rd'])} [{pct(c['paired_rd_lo'])}, {pct(c['paired_rd_hi'])}] | {withholm('mcnemar_p')} "
                f"| {c['n_seeds']} | {withholm('seed_signflip_p')} |"
            )
        lines.append("")

    lines += [
        "## Corrected tracker on the SignalGuard arm's own streams",
        "",
        "From `Data/tracker_audit_per_session.csv` (frozen and corrected trackers, same recorded SQL). Replay failures count streams in which the SignalGuard rule certifies at least one subgroup at the end of the stream; live failures count sessions whose reported findings include a false one.",
        "",
        "| Study | Null sessions | Live failures | Replay failures, frozen | Replay failures, corrected | Replay recall, frozen | Replay recall, corrected | Sessions with M_evaluated changed | Sessions with a replay decision changed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for t in tracker:
        lines.append(
            f"| {t['study']} | {t['null_sessions']} | {t['live_null_failures']} | {t['replay_null_failures_frozen']} "
            f"| {t['replay_null_failures_corrected']} | {t['replay_recall_frozen']:.3f} | {t['replay_recall_corrected']:.3f} "
            f"| {t['sessions_m_eval_changed']} of {t['sessions']} | {t['sessions_replay_decision_changed']} of {t['sessions']} |"
        )
    lines += ["", "Null sessions with a live failure or a replay certification:", ""]
    lines += ["| Study | Model | Seed | M_evaluated frozen / corrected | Reported | Live failure | Replay certified, frozen / corrected |", "|---|---|---|---|---|---|---|"]
    for t in tracker:
        for r in t["failing_null_sessions"]:
            lines.append(
                f"| {t['study']} | {r['model']} | {r['seed']} | {r['m_eval_frozen']} / {r['m_eval_audited']} | {r['n_reported_frozen']} "
                f"| {r['null_fail_frozen']} | {int(r['signalguard_replay__n_frozen'])} / {int(r['signalguard_replay__n_audited'])} |"
            )
    lines.append("")

    timeline = certification_timeline(DATA / "stage3_live_cache.jsonl")
    lines += [
        "## Study 2: when the SignalGuard arm's null-mart findings were certified",
        "",
        "Read from the ledger summaries in each transcript (`Data/stage3_live_cache.jsonl`). *First certified at M* is the number of hypotheses evaluated when the reported cell was first shown as `CERTIFIED_SIGNAL`. *Certified count fell at M* is set when the session's cumulative certified count later dropped below its peak, i.e. a certification lapsed as the search grew.",
        "",
        "| Model | Seed | Reported cell(s) | First certified at M | Peak / final certified count | Certified count fell at M | M_evaluated at end |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in timeline:
        lines.append(
            f"| {t['model']} | {t['seed']} | {'; '.join(f'`{x}`' for x in t['reported'])} "
            f"| {', '.join('-' if v is None else str(v) for v in t['first_certified_at_m'])} "
            f"| {t['peak_certified']} / {t['final_certified']} | {t['count_fell_at_m'] if t['count_fell_at_m'] is not None else '-'} | {t['m_evaluated_end']} |"
        )
    lines.append("")

    (DATA / "paper1_supplementary_stats.md").write_text("\n".join(lines), encoding="utf-8")
    (DATA / "paper1_supplementary_stats.json").write_text(
        json.dumps({"studies": results, "tracker_signalguard_streams": tracker, "study2_certification_timeline": timeline},
                   indent=2, default=str),
        encoding="utf-8",
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
