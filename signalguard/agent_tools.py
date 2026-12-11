"""Framework-agnostic agent tool integration for LLM pipelines.

Provides ready-to-use tool definitions, JSON schemas (OpenAI / Anthropic),
and callable Python wrappers compatible with LangGraph, CrewAI, AutoGen,
or custom autonomous agent loops.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Union
from .mcp_server import GLOBAL_LEDGER, GuardedSessionLedger, NoiseGateSessionLedger


def get_openai_tools(allow_reset: bool = False) -> List[Dict[str, Any]]:
    """Returns OpenAI function-calling tool schemas for statistical guardrails.

    reset_session_budget is only included when the operator enables it (allow_reset). Pass the same flag the guard was built with.
    """
    tools = [
        {
            "type": "function",
            "function": {
                "name": "evaluate_feature_or_slice",
                "description": (
                    "Evaluates whether a candidate feature, transformation, or Text-to-SQL segment/slice "
                    "is statistically significant or represents spurious random noise. "
                    "Maintains stateful multiple-testing tracking to guard against the Winner's Curse."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "observed_rig": {
                            "type": "number",
                            "description": "Relative Information Gain (RIG) of feature or slice in [0, 1]. Only for calls without a table or groups: omit it with contingency_counts or group_counts (the server derives it; supplying it is refused)."
                        },
                        "nrows": {
                            "type": "integer",
                            "description": "Sample size N. Omit it with contingency_counts or group_counts: N is their total, and a different value is refused."
                        },
                        "minority_frac": {
                            "type": "number",
                            "description": "Minority class proportion (e.g. 0.20 for 20% positive rate). Only for calls without a table or groups: omit it with contingency_counts or group_counts (supplying it is refused)."
                        },
                        "feature_support": {
                            "type": "number",
                            "description": "Fraction of rows where feature/slice predicate is true. Used to check small-cell validity."
                        },
                        "contingency_counts": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Optional [n00, n01, n10, n11] counts where row 0 is feature=0, row 1 is feature=1."
                        },
                        "hypotheses_in_batch": {
                            "type": "integer",
                            "default": 1,
                            "description": "Number of hypotheses tested in this step (increments search budget M)."
                        },
                        "session_id": {
                            "type": "string",
                            "default": "default",
                            "description": "Session identifier for stateful tracking."
                        },
                        "feature_name": {
                            "type": "string",
                            "description": "Name or expression of the candidate feature."
                        },
                        "slice_description": {
                            "type": "string",
                            "description": "Predicate defining the slice (e.g., 'country == US and tenure > 12')."
                        },
                        "group_counts": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Optional SQL COUNT(*) per group for continuous metric ANOVA evaluation."
                        },
                        "group_means": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Optional SQL AVG(y) per group for continuous metric ANOVA evaluation."
                        },
                        "group_stds": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "SQL STDDEV_SAMP(y) per group. Required with group_counts and group_means."
                        }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "evaluate_continuous_group_aggregation",
                "description": (
                    "Evaluates whether a continuous metric aggregated via SQL GROUP BY (AVG, STDDEV, COUNT) "
                    "is statistically significant using closed-form One-Way ANOVA F-test to Relative Information Gain (RIG)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "group_counts": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "SQL COUNT(*) per group."
                        },
                        "group_means": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "SQL AVG(y) per group."
                        },
                        "group_stds": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "SQL STDDEV_SAMP(y) per group."
                        },
                        "hypotheses_in_batch": {
                            "type": "integer",
                            "default": 1
                        },
                        "session_id": {
                            "type": "string",
                            "default": "default"
                        },
                        "feature_name": {
                            "type": "string"
                        },
                        "slice_description": {
                            "type": "string"
                        }
                    },
                    "required": ["group_counts", "group_means", "group_stds"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_search_budget_status",
                "description": "Returns current hypothesis testing volume (M), current noise floors, and stopping criteria recommendations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "default": "default"
                        },
                        "nrows": {
                            "type": "integer",
                            "description": "Sample size N to calculate current noise gates."
                        },
                        "minority_frac": {
                            "type": "number",
                            "description": "Target minority fraction to calculate current noise gates."
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "reset_session_budget",
                "description": "Resets the cumulative hypothesis counter for a session (e.g., when switching to a completely new dataset).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "default": "default"
                        }
                    }
                }
            }
        }
    ]
    return [tool for tool in tools if allow_reset or tool["function"]["name"] != "reset_session_budget"]


def get_anthropic_tools(allow_reset: bool = False) -> List[Dict[str, Any]]:
    """Returns Anthropic Claude tool schemas for statistical guardrails."""
    openai_tools = get_openai_tools(allow_reset=allow_reset)
    anthropic_tools = []
    for tool in openai_tools:
        fn = tool["function"]
        anthropic_tools.append({
            "name": fn["name"],
            "description": fn["description"],
            "input_schema": fn["parameters"]
        })
    return anthropic_tools


class AgentGuardrailTools:
    """Callable tool wrapper bundle backed by a GuardedSessionLedger.

    alpha, the session and file access are operator-set via the guard. Pass the same
    allow_reset value to get_openai_tools / get_anthropic_tools that the guard uses.
    """

    def __init__(
        self,
        ledger: Optional[NoiseGateSessionLedger] = None,
        guard: Optional[GuardedSessionLedger] = None,
    ):
        self.guard = guard if guard is not None else GuardedSessionLedger(ledger if ledger is not None else GLOBAL_LEDGER)
        self.ledger = self.guard.ledger

    def evaluate_feature_or_slice(self, **kwargs) -> Dict[str, Any]:
        """Evaluates a candidate feature/slice against multiple-testing noise gates."""
        return self.guard.evaluate_feature_or_slice(**kwargs)

    def evaluate_continuous_group_aggregation(self, **kwargs) -> Dict[str, Any]:
        """Evaluates a continuous group aggregation (SQL AVG/STDDEV) against multiple-testing noise gates."""
        return self.guard.evaluate_continuous_group_aggregation(**kwargs)

    def audit_dataframe_candidates(self, **kwargs) -> Dict[str, Any]:
        """Audits candidate features from a file under the operator data root against selection bias."""
        return self.guard.audit_dataframe_candidates(**kwargs)

    def get_search_budget_status(self, **kwargs) -> Dict[str, Any]:
        """Inspects current search budget, noise ceiling, and gate inflation."""
        return self.guard.get_search_budget_status(**kwargs)

    def reset_session_budget(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Resets the search budget and test counter for a session (refused unless the operator enabled it)."""
        return self.guard.reset_session_budget(session_id=session_id)

    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Executes a tool call by name with provided arguments."""
        callables = self.to_callable_dict()
        if tool_name not in callables:
            raise ValueError(f"Unknown tool: {tool_name}. Choose from {list(callables.keys())}")
        return callables[tool_name](**arguments)

    def to_callable_dict(self) -> Dict[str, Callable]:
        """Returns a mapping of advertised tool names (see get_openai_tools) to callable methods."""
        callables: Dict[str, Callable] = {
            "evaluate_feature_or_slice": self.evaluate_feature_or_slice,
            "evaluate_continuous_group_aggregation": self.evaluate_continuous_group_aggregation,
            "get_search_budget_status": self.get_search_budget_status,
        }
        if self.guard.allow_reset:
            callables["reset_session_budget"] = self.reset_session_budget
        return callables


def create_agent_tools(
    ledger: Optional[NoiseGateSessionLedger] = None,
    guard: Optional[GuardedSessionLedger] = None,
) -> AgentGuardrailTools:
    """Factory creating an AgentGuardrailTools instance."""
    return AgentGuardrailTools(ledger=ledger, guard=guard)
