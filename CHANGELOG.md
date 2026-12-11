# Changelog

## 2.0.0 (2026-12-11, public release paper1-arxiv-v1.2)

### Breaking changes

**Python**
- Python 3.8 and 3.9 are no longer supported. `requires-python` is `>=3.10`.

**MCP server and agent tools** (`signalguard-mcp`, `signalguard.mcp_server`, `signalguard.agent_tools`)
- The `register_schema_correlation` tool is removed from the MCP server and from `AgentGuardrailTools`. The library method `NoiseGateSessionLedger.register_schema_correlation` remains.
- Agents can no longer set `alpha` (a value equal to the operator's is accepted) or pass `effective_M`, `feature_values`, `query_dimensions` or `stratum_key` to `evaluate_feature_or_slice`. `evaluate_continuous_group_aggregation` no longer accepts `alpha`, `effective_M`, `query_dimensions` or `stratum_key`. `get_search_budget_status` and `audit_dataframe_candidates` no longer accept `alpha`. Alpha is set by the operator with `--alpha`, and the server computes M_eff. Calls with a removed argument are refused before the ledger changes state.
- `audit_dataframe_candidates` no longer accepts `val_csv_or_parquet_path`, so agents cannot supply a holdout. The tool is offered only when the server starts with `--data-root`, and it reads files only under that root.
- `reset_session_budget` is offered only when the server starts with `--allow-reset`. It was previously always offered.
- `get_openai_tools()` and `get_anthropic_tools()` take `allow_reset=False`, so they omit `reset_session_budget` by default. `AgentGuardrailTools.to_callable_dict()` also omits it by default, and no longer includes `register_schema_correlation`.
- Agent inputs are validated before any test is charged, and some inputs that were previously accepted are now refused. Examples: an `observed_rig` outside [0, 1] (previously clipped), a `contingency_counts` table that is not a valid table of whole counts, `group_counts` that are not positive whole numbers, an `nrows` or `hypotheses_in_batch` outside its range, and non-string names.
- Agents can no longer pass `observed_rig`, `minority_frac`, `feature_support` or `group_counts` together with `contingency_counts`. An agent `nrows` that differs from the table total (or from `sum(group_counts)`) is refused. With `group_counts`, an agent `observed_rig` or `minority_frac` is refused (an `observed_rig` previously replaced the ANOVA RIG). Numeric inputs sent as strings or booleans (for example `"0.2"`) are refused before the charge. The library `NoiseGateSessionLedger` still accepts an explicit `nrows` (some callers count rows before missing values are dropped). Previously an `nrows` override set N for the threshold regardless of the table, so a null 2x2 table with N=200 could pass as N=10000.

**`signalguard-mcp` command line**
- `--csv`, `--sqlite-db`, `--table` and `--target-col` are removed. They preloaded an R_schema correlation matrix at startup.
- `--session-id` now binds the agent to that session, and other session IDs are refused. It previously named the session for preloaded correlations.
- New flags: `--alpha` (operator-fixed family-wise alpha, default 0.05), `--allow-reset` and `--data-root`.
- `--check` output no longer has `preloaded_sessions`. It reports `alpha`, `session_id`, `allow_reset` and `data_root`.

**Governed drivers** (`signalguard.governed_driver`)
- `GovernedSQLConnection` refuses statements outside its SQL grammar by default (`refuse_unclassified=True`). `FROM` must name a governed table. `refuse_unclassified=False` skips the grammar and output checks, as the published replay did.
- `GovernedSQLConnection` and `GovernedDataFrameSandbox` default to `discount_correlation=False`. The correlation discount is no longer applied unless it is requested, so M_eff equals M_raw and the gate is stricter on the same data. Pass `discount_correlation=True` for the replay setting.
- Constructing a governed driver raises `ValueError` if the target holds a NULL, if a binary target holds a value other than 0 or 1, or if a governed table cannot be read.

### Fixes

- **Audit bias.** Without a holdout, `audit_dataframe` and `audit_dataframe_candidates` now use each feature's EVT noise ceiling as its bias. They no longer take `max(oof_bias, EVT ceiling)`. For a model-free metric the out-of-fold difference has expectation zero, so `estimated_optimism_bias`, the stable-feature classification and the agent directive can change. `FeatureDebiaser.compute_oof_metric` and its `oof_bias` column are unchanged, and their documentation now says the difference is not an optimism estimate.
- **Grouped queries.** A GROUP BY result is charged as one omnibus test of the K-group table, as before. Its verdict covers only that the groups differ. The README and the `GuardedSessionLedger` docstring now say so. The counting did not change.

### Other

- Package version is 2.0.0 (`pyproject.toml`, `signalguard.__version__`, and the `--check` output).
- Added the `Programming Language :: Python :: 3.14` classifier.
