"""Builds the frozen schema dump and the outcome-blind prior-elicitation prompts.

The prompts show only dimension names and level labels (alphabetical), never data, outcomes or the
planted signals. Run once, before any priors exist; the hashes go into the offline protocol.

    PYTHONPATH=. python scripts/elicit_priors_prompts.py
writes Data/guardrail_schema_dump.json and Data/guardrail_elicitation_prompts.json.
"""

import hashlib
import json
from pathlib import Path

from signalguard.deep_exploration_benchmark import build_deep_exploration_warehouse

ROOT = Path(__file__).resolve().parents[1]
SEEDS_CHECKED = (43, 2000, 3000)  # one recorded, one dev, one test seed: labels must not drift

TEMPLATE = """You are estimating prior beliefs about consumer credit risk, without seeing any data.

Setting: US consumer installment loans from an online lending platform. Each loan has a binary
outcome: default (1) or fully paid (0). Default rates differ by loan vintage quarter; compare each
group only with other loans from the same vintage quarter.

Borrower attribute: `{dim}`
Its levels, in alphabetical order:
{levels}

For EACH level, give your probability (0 to 1) that loans with this level have a HIGHER default
rate than other loans from the same vintage quarter. Use 0.5 when you have no reason to expect
either direction. Answer from general domain knowledge only.

Reply with JSON only, mapping every level exactly as written to a number, e.g. {{"level": 0.5}}."""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    whs = [build_deep_exploration_warehouse("deep_confounded_null_mart", s) for s in SEEDS_CHECKED]
    dims = [d for d in whs[0].dimensions if d != "vintage_quarter"]
    schema = {}
    for dim in dims:
        levels = [sorted(w.train_df[dim].astype(str).unique()) for w in whs]
        if any(l != levels[0] for l in levels):
            raise SystemExit(f"level labels of {dim} differ across seeds {SEEDS_CHECKED}")
        share = whs[0].train_df[dim].astype(str).value_counts(normalize=True)
        schema[dim] = {lvl: round(float(share[lvl]), 4) for lvl in levels[0]}

    prompts = {}
    for dim in dims:
        text = TEMPLATE.format(dim=dim, levels="\n".join(f"- {l}" for l in schema[dim]))
        prompts[dim] = {"prompt": text, "sha256": sha256(text)}
    bundle_hash = sha256(json.dumps({d: p["sha256"] for d, p in prompts.items()}, sort_keys=True))

    (ROOT / "Data/guardrail_schema_dump.json").write_text(
        json.dumps({"seeds_checked": list(SEEDS_CHECKED), "prevalence_seed": SEEDS_CHECKED[0],
                    "prevalence": schema}, indent=2) + "\n")
    (ROOT / "Data/guardrail_elicitation_prompts.json").write_text(
        json.dumps({"template_sha256": sha256(TEMPLATE), "bundle_sha256": bundle_hash,
                    "prompts": prompts}, indent=2) + "\n")
    print(f"{len(dims)} prompts, bundle sha256 {bundle_hash}")


if __name__ == "__main__":
    main()
