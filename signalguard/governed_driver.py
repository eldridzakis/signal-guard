"""Driver-level execution interception and statistical governance.

Closes the single-turn Python / DuckDB / SQLite code-interpreter loop blindspot
where an autonomous data science agent loops over candidate slices or features
inside a single Python cell and only promotes the empirical winner.

Provides:
- GovernedSQLConnection: Thread-safe interception for SQLite and DuckDB connections.
- GovernedDataFrameSandbox: Thread-safe interception for Pandas DataFrame slice exploration.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .mcp_server import NoiseGateSessionLedger
from .metrics import anova_rig_from_group_stats
from .threshold import (
    FeatureNoiseThreshold,
    compute_schema_correlation_matrix,
)

# Keywords refused on every block_writes path, checked on SQL with comments and literals removed
MUTATING_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|ATTACH|DETACH|PRAGMA|TRUNCATE|VACUUM|COPY|EXPORT|IMPORT|CHECKPOINT)\b",
    re.IGNORECASE,
)
WHERE_PATTERN = re.compile(
    r"WHERE\s+(.*?)(?:\s+GROUP\s+BY|\s+ORDER\s+BY|\s+LIMIT|\s*$)",
    re.IGNORECASE | re.DOTALL,
)
GROUP_BY_PATTERN = re.compile(r"GROUP\s+BY\s+([^\s,;]+)", re.IGNORECASE)
# Single-quoted literals, comments and double-quoted identifiers, matched left to right
_SQL_SEGMENT = re.compile(r"('(?:[^']|'')*')|(--[^\n]*|/\*.*?\*/)|(\"(?:[^\"]|\"\")*\")", re.DOTALL)
_READ_STATEMENT = re.compile(r"\(*\s*(SELECT|WITH)\b", re.IGNORECASE)
# SQLite authorizer actions a read-only query may use (READ, SELECT, FUNCTION, RECURSIVE)
_SQLITE_READ_ACTIONS = frozenset({
    sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
})
_SQLITE_DENIED_FUNCTIONS = frozenset({"load_extension"})

# Strict grammar: identifiers and the summary names the grammar accepts. On the strict path _audit_query_df reads the
# names the grammar matched, so a GROUP BY key may reuse another summary's name. The priority tuples serve replay only
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_COUNT_ALIASES = ("n_k", "n", "count", "cnt", "group_count", "sample_size")
_SUM_ALIASES = ("sum_y", "positives", "target_sum", "successes")
_AVG_ALIASES = ("mean_y", "mean", "avg", "target_mean", "avg_y")
_MEAN_SQUARE_ALIASES = ("mean_y2", "avg_y2")
_STD_ALIASES = ("std_y", "std", "stddev", "stdev")
# Characters a strict query may contain at all: no quotes except ', no $, #, :, ?, [ ], { }, |, \ ...
_SQL_ALLOWED_CHARS = re.compile(r"[A-Za-z0-9_ \t\r\n,()*=<>!.+\-/%']*")
_SQL_FORBIDDEN_WORDS = re.compile(
    r"\b(HAVING|LIMIT|OFFSET|UNION|INTERSECT|EXCEPT|JOIN|WITH|DISTINCT|OVER|QUALIFY|WINDOW|INTO|CASE|WHEN|THEN|ELSE|END|"
    r"ON|USING|EXISTS|ANY|ALL|SOME|VALUES|FETCH|SAMPLE|PIVOT|UNPIVOT|LATERAL|TABLE|TABLESAMPLE|FILTER|ROLLUP|CUBE|GROUPING)\b",
    re.IGNORECASE,
)


def _sql_code(sql: str, keep_literals: bool = True) -> str:
    """Returns SQL with comments removed; string literal contents are blanked unless keep_literals."""
    def _repl(m: "re.Match[str]") -> str:
        if m.group(2) is not None:
            return " "
        if m.group(1) is not None:
            return m.group(1) if keep_literals else "''"
        return m.group(3)
    return _SQL_SEGMENT.sub(_repl, sql)


def _sql_skeleton(sql: str) -> str:
    """SQL with comments removed and the contents of literals and quoted identifiers blanked (keyword checks)."""
    def _repl(m: "re.Match[str]") -> str:
        if m.group(2) is not None:
            return " "
        return "''" if m.group(1) is not None else '""'
    return _SQL_SEGMENT.sub(_repl, sql)


def _is_single_read_statement(sql: str) -> bool:
    """True only for one statement that starts with SELECT or WITH (no statement separator)."""
    skeleton = _sql_skeleton(sql).strip()
    if skeleton.endswith(";"):
        skeleton = skeleton[:-1].rstrip()
    return bool(_READ_STATEMENT.match(skeleton)) and ";" not in skeleton


def _sqlite_read_only(action: int, arg1, arg2, db_name, source) -> int:
    """sqlite3 authorizer: permits only read actions, so writes, ATTACH, VACUUM INTO and PRAGMA are denied."""
    if action == sqlite3.SQLITE_FUNCTION and str(arg2).lower() in _SQLITE_DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in _SQLITE_READ_ACTIONS else sqlite3.SQLITE_DENY


def _single_statement_refusal(sql: str, conn: Any) -> Optional[str]:
    """Single-statement protection applied on every block_writes path. Returns the reason, or None."""
    text = sql.strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()
    if ";" in text:
        return "only one statement is permitted"
    if "$" in text:
        return "dollar-quoted text is not permitted"
    if "duckdb" in type(conn).__module__:
        import duckdb
        try:
            statements = duckdb.extract_statements(sql)
        except Exception:
            return "the DuckDB parser rejects the statement"
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            return "the DuckDB parser does not see exactly one SELECT"
    return None


_WHERE_TOKEN = re.compile(
    r"(?:(?P<num>-?[0-9]+(?:\.[0-9]+)?)|(?P<str>'[A-Za-z0-9_ .\-]*')|(?P<op><>|!=|<=|>=|=|<|>)"
    r"|(?P<punct>[(),])|(?P<word>[A-Za-z_][A-Za-z0-9_]*))"
)
_WHERE_RESERVED = frozenset({"AND", "OR", "NOT", "IN", "IS", "NULL", "BETWEEN"})
_WHERE_GRAMMAR_REASON = "WHERE accepts only comparisons, IN lists, BETWEEN and IS NULL on governed columns"
# Returned for every result withheld after execution: the same class and text whatever the rows contain
_RELEASE_REFUSAL_MESSAGE = (
    "Query did not produce releasable group summaries: no rows are returned and one test was charged."
)


class _WhereRefused(Exception):
    pass


class _WhereParser:
    """Recursive-descent parser for the WHERE allowlist over a token list."""

    def __init__(self, tokens: List[Tuple[str, str]], columns: frozenset):
        self.tokens = tokens
        self.columns = columns
        self.i = 0

    def _peek(self) -> Tuple[Optional[str], Optional[str]]:
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None)

    def _take(self, kind: str, value: Optional[str] = None) -> bool:
        k, v = self._peek()
        if k == kind and (value is None or v == value):
            self.i += 1
            return True
        return False

    def _take_word(self, word: str) -> bool:
        k, v = self._peek()
        if k == "word" and v.upper() == word:
            self.i += 1
            return True
        return False

    def _fail(self):
        raise _WhereRefused()

    def parse(self) -> None:
        self._expr()
        if self.i != len(self.tokens):
            self._fail()

    def _expr(self) -> None:
        self._and()
        while self._take_word("OR"):
            self._and()

    def _and(self) -> None:
        self._not()
        while self._take_word("AND"):
            self._not()

    def _not(self) -> None:
        if self._take_word("NOT"):
            self._not()
            return
        if self._take("punct", "("):
            self._expr()
            if not self._take("punct", ")"):
                self._fail()
            return
        self._predicate()

    def _column(self) -> None:
        k, v = self._peek()
        if k != "word" or v.upper() in _WHERE_RESERVED or v.lower() not in self.columns:
            self._fail()
        self.i += 1

    def _literal(self) -> None:
        if self._peek()[0] not in ("num", "str"):
            self._fail()
        self.i += 1

    def _predicate(self) -> None:
        self._column()
        if self._take("op"):
            self._literal()
            return
        if self._take_word("IS"):
            self._take_word("NOT")
            if not self._take_word("NULL"):
                self._fail()
            return
        self._take_word("NOT")  # NOT IN / NOT BETWEEN
        if self._take_word("IN"):
            if not self._take("punct", "("):
                self._fail()
            self._literal()
            while self._take("punct", ","):
                self._literal()
            if not self._take("punct", ")"):
                self._fail()
            return
        if self._take_word("BETWEEN"):
            self._literal()
            if not self._take_word("AND"):
                self._fail()
            self._literal()
            return
        self._fail()


def _where_refusal(text: str, columns: frozenset) -> Optional[str]:
    """Allowlist for WHERE: column op literal, column [NOT] IN (literals), column BETWEEN literal AND literal,
    column IS [NOT] NULL, combined with AND / OR / NOT and parentheses. No functions, subqueries, table
    references or column-to-column comparisons. Returns the refusal reason, or None."""
    tokens: List[Tuple[str, str]] = []
    pos, n = 0, len(text)
    while True:
        while pos < n and text[pos] == " ":
            pos += 1
        if pos >= n:
            break
        match = _WHERE_TOKEN.match(text, pos)
        if match is None:
            return _WHERE_GRAMMAR_REASON
        tokens.append((match.lastgroup, match.group(match.lastgroup)))
        pos = match.end()
    if not tokens:
        return "WHERE is empty"
    try:
        _WhereParser(tokens, columns).parse()
    except _WhereRefused:
        return _WHERE_GRAMMAR_REASON
    return None


def _strict_query_refusal(
    sql: str, target_col: str, target_type: str, governed: Dict[str, frozenset], summary_names: Optional[Dict[str, str]] = None
) -> Optional[str]:
    """Allowlist gate for refuse_unclassified=True. Returns the refusal reason, or None if the query is accepted.

    Accepted form only:  SELECT <items> FROM <table> [WHERE <condition>] GROUP BY <keys> [ORDER BY <name> [ASC|DESC]]
    where every item is a bare GROUP BY key (optionally AS an alias), COUNT(*) AS <count alias>, or
    SUM / AVG (and STDDEV_SAMP for continuous targets) of the target column AS a recognised alias.
    Comments, $, quoted identifiers, subqueries, HAVING, LIMIT, joins, CASE and every other expression are refused.
    Over-strict by design: anything not understood is refused.
    """
    if not sql.isascii():
        return "non-ASCII characters are not permitted"
    text = sql.strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()
    if "--" in text or "/*" in text or "*/" in text or "#" in text:
        return "comments are not permitted"
    if ";" in text or "$" in text:
        return "only one statement, without dollar quoting, is permitted"
    if _SQL_ALLOWED_CHARS.fullmatch(text) is None:
        return "a character outside the grouped-summary grammar is used"
    if _SQL_FORBIDDEN_WORDS.search(text):
        return "a keyword outside the grouped-summary grammar is used"

    hits = {
        name: list(re.finditer(pattern, text, re.IGNORECASE))
        for name, pattern in (
            ("select", r"\bSELECT\b"), ("from", r"\bFROM\b"), ("where", r"\bWHERE\b"),
            ("group", r"\bGROUP\s+BY\b"), ("order", r"\bORDER\s+BY\b"),
        )
    }
    if len(hits["select"]) != 1 or len(hits["from"]) != 1 or len(hits["group"]) != 1:
        return "expected exactly one SELECT, FROM and GROUP BY"
    if len(hits["where"]) > 1 or len(hits["order"]) > 1:
        return "expected at most one WHERE and one ORDER BY"
    select, frm, group = hits["select"][0], hits["from"][0], hits["group"][0]
    where = hits["where"][0] if hits["where"] else None
    order = hits["order"][0] if hits["order"] else None
    if text[:select.start()].strip() or not (select.end() <= frm.start() < group.start()):
        return "clauses are out of order"
    if where is not None and not (frm.end() <= where.start() < where.end() <= group.start()):
        return "clauses are out of order"
    if order is not None and order.start() < group.end():
        return "clauses are out of order"

    items_text = text[select.end():frm.start()]
    table_text = text[frm.end():(where or group).start()].strip()
    keys_text = text[group.end():(order.start() if order is not None else len(text))]
    order_text = text[order.end():].strip() if order is not None else None
    if not re.fullmatch(_IDENT, table_text) or table_text.lower() not in governed:
        return "FROM must name a governed table"
    columns = governed[table_text.lower()]
    if target_col.lower() not in columns:
        return "the target is not a governed column"
    if where is not None:
        # The target is not a column WHERE may name: a predicate on it can make the groups look perfectly associated
        where_reason = _where_refusal(text[where.end():group.start()], columns - {target_col.lower()})
        if where_reason is not None:
            return where_reason
    key_names = []
    for key in keys_text.split(","):
        key = key.strip()
        if not re.fullmatch(_IDENT, key) or key.lower() not in columns:
            return "GROUP BY accepts governed column names only"
        if key.lower() == target_col.lower():
            return "the target cannot be a GROUP BY key"
        key_names.append(key.lower())

    tgt = re.escape(target_col)
    summary_forms = [
        ("count", rf"COUNT\s*\(\s*\*\s*\)\s+AS\s+({_IDENT})", _COUNT_ALIASES),
        ("sum", rf"SUM\s*\(\s*{tgt}\s*\)\s+AS\s+({_IDENT})", _SUM_ALIASES),
        ("avg", rf"AVG\s*\(\s*{tgt}\s*\)\s+AS\s+({_IDENT})", _AVG_ALIASES),
    ]
    if target_type == "continuous":
        summary_forms.append(("std", rf"STDDEV(?:_SAMP)?\s*\(\s*{tgt}\s*\)\s+AS\s+({_IDENT})", _STD_ALIASES))
    key_form = re.compile(rf"({_IDENT})(?:\s+AS\s+({_IDENT}))?", re.IGNORECASE)

    output_names: set = set()
    kinds: Dict[str, int] = {}
    for item in (part.strip() for part in items_text.split(",")):
        if not item:
            return "empty select item"
        kind = name = None
        for form_kind, pattern, aliases in summary_forms:
            match = re.fullmatch(pattern, item, re.IGNORECASE)
            if match:
                kind, name = form_kind, match.group(1)
                if name.lower() not in aliases:
                    return f"alias {name!r} is not a recognised {form_kind} column name"
                break
        if kind is None:
            match = key_form.fullmatch(item)
            if match is None or match.group(1).lower() not in key_names:
                return f"select item {item!r} is neither a GROUP BY key nor a permitted summary"
            kind, name = "key", (match.group(2) or match.group(1))
            if name.lower() in _MEAN_SQUARE_ALIASES:
                return f"key output name {name!r} is reserved for mean-square columns"
            if name.lower() in columns and name.lower() != match.group(1).lower():
                return f"key output name {name!r} is another governed column"  # a route to the target, e.g. SUM(y) on DuckDB
        if name.lower() in output_names:
            return f"duplicate output name {name!r}"
        output_names.add(name.lower())
        kinds[kind] = kinds.get(kind, 0) + 1
        if kind != "key" and kinds[kind] > 1:
            return f"each {kind} summary may appear once"
        if kind != "key" and summary_names is not None:
            summary_names[kind] = name  # the audit reads exactly these columns
    if kinds.get("count", 0) != 1:
        return "exactly one COUNT(*) AS <alias> is required"
    # A result without the target's sums (binary) or mean and STDDEV (continuous) can never release a verdict
    if target_type == "binary" and not (kinds.get("sum") or kinds.get("avg")):
        return "a binary result needs SUM or AVG of the target"
    if target_type == "continuous" and not (kinds.get("avg") and kinds.get("std")):
        return "a continuous result needs AVG and STDDEV of the target"

    if order_text is not None:
        match = re.fullmatch(rf"({_IDENT})(?:\s+(?:ASC|DESC))?", order_text, re.IGNORECASE)
        if match is None or match.group(1).lower() not in (output_names | set(key_names)):
            return "ORDER BY accepts one selected name"
    return None


def _refusal_message(reason: str) -> str:
    return f"Query refused, rows not returned: {reason}. Only group summaries with at least two groups are evaluated."


def _final_budget(ledger: NoiseGateSessionLedger, session_id: str, discount_correlation: bool) -> Tuple[int, float]:
    """Final (M, M_eff) for retrospective verification.

    The lifetime count lives on the ledger session and reset_session_budget cannot clear it, so a reset
    cannot lower the M used here. After a reset, Bonferroni on the lifetime count is used for both values.
    """
    session = ledger.get_or_create_session(session_id=session_id)
    lifetime = session.lifetime_tests
    if session.cumulative_hypotheses_M < lifetime:
        return lifetime, float(lifetime)
    if not discount_correlation:
        m_final = max(1, session.cumulative_hypotheses_M)
        return m_final, float(m_final)
    ledger._update_session_effective_m(session)
    m_final = max(1, session.cumulative_hypotheses_M)
    m_eff_final = session.cumulative_effective_M if session.cumulative_effective_M >= 1.0 else float(m_final)
    return m_final, m_eff_final


def _register_schema_once(ledger: NoiseGateSessionLedger, session_id: str, r_schema: pd.DataFrame, target_col: str) -> None:
    """Registers a driver-computed R_schema; refuses to replace one already registered for the session."""
    if ledger.get_or_create_session(session_id=session_id).schema_corr_matrix is not None:
        raise ValueError(f"R_schema is already registered for session {session_id!r}; the driver will not replace it.")
    ledger.register_schema_correlation(r_schema, session_id=session_id, target_name=target_col)


class GovernedSQLConnection:
    """Thread-safe SQL driver interception for SQLite and DuckDB.

    Intercepts every query executed inside code-interpreter loops, enforces
    read-only safety, parses group contrast statistics, dynamically tracks
    hypothesis testing budget (M_raw) and Frobenius eigenvalue collinearity (M_eff),
    and validates discoveries against multi-testing noise gates.
    """

    def __init__(
        self,
        conn: Any = None,
        target_col: str = "target",
        target_type: str = "binary",
        alpha: float = 0.05,
        min_cell_count: int = 40,
        session_id: str = "governed_sql",
        ledger: Optional[NoiseGateSessionLedger] = None,
        schema_df: Optional[pd.DataFrame] = None,
        dimensions: Optional[List[str]] = None,
        block_writes: bool = True,
        tables: Optional[Dict[str, pd.DataFrame]] = None,
        refuse_unclassified: bool = True,
        discount_correlation: bool = False,
        governed_tables: Optional[Dict[str, Sequence[str]]] = None,
    ):
        self.target_col = target_col
        self.target_type = target_type.lower()
        if self.target_type not in ("binary", "continuous"):
            raise ValueError(f"target_type must be 'binary' or 'continuous', got {target_type}")

        self.alpha = float(alpha)
        self.min_cell_count = int(min_cell_count)
        self.session_id = session_id
        self.block_writes = bool(block_writes)
        self.refuse_unclassified = bool(refuse_unclassified)
        self.discount_correlation = bool(discount_correlation)
        self.dimensions = list(dimensions) if dimensions is not None else None
        self.lock = threading.RLock()
        self.audit_log: List[Dict[str, Any]] = []

        # Handle tables dictionary passed as conn or tables argument
        if isinstance(conn, dict) and tables is None:
            tables = conn
            conn = None

        if tables is not None:
            # Build thread-safe in-memory SQLite connection from table dict
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            for tbl_name, tbl_df in tables.items():
                tbl_df.to_sql(tbl_name, self._conn, index=False, if_exists="replace")
            if schema_df is None:
                # Prefer table containing target_col, or first table
                schema_df = next(
                    (tbl for tbl in tables.values() if target_col in tbl.columns),
                    next(iter(tables.values())),
                )
        elif conn is not None:
            self._conn = conn
        else:
            raise ValueError("Either a database connection or a dictionary of tables must be provided.")
        if self.block_writes:
            self._enforce_read_only_engine()
        # Governed tables: the operator's tables only (never every table on the connection)
        governed: Dict[str, Sequence[str]] = dict(governed_tables or {})
        if tables is not None:
            governed.update({name: list(tbl.columns) for name, tbl in tables.items()})
        self._governed = {name.lower(): frozenset(c.lower() for c in cols) for name, cols in governed.items()}
        self._check_governed_targets(governed)

        self.ledger = ledger if ledger is not None else NoiseGateSessionLedger()

        # Compute target distribution baseline for analytical thresholds
        self.target_dist: float = 0.5
        if schema_df is not None and self.target_col in schema_df.columns:
            s_target = schema_df[self.target_col].dropna()
            if self.target_type == "binary":
                p1 = float(s_target.mean())
                self.target_dist = min(p1, 1.0 - p1) if (0.0 < p1 < 1.0) else 0.5
            else:
                self.target_dist = 0.5
        else:
            self.target_dist = 0.5 if self.target_type == "continuous" else 0.20

        # Pre-register schema association matrix R_schema for zero-row-scan M_eff
        if schema_df is not None:
            cols_to_use = self.dimensions
            if cols_to_use is None:
                cols_to_use = [c for c in schema_df.columns if c != self.target_col]
            else:
                cols_to_use = [c for c in cols_to_use if c in schema_df.columns]

            if cols_to_use:
                r_schema = compute_schema_correlation_matrix(schema_df, columns=cols_to_use)
                _register_schema_once(self.ledger, self.session_id, r_schema, self.target_col)
                if self.dimensions is None:
                    self.dimensions = cols_to_use

    def _enforce_read_only_engine(self) -> None:
        """Installs engine-level read-only guards that also apply to raw access to the connection."""
        if isinstance(self._conn, sqlite3.Connection):
            self._conn.set_authorizer(_sqlite_read_only)
        elif "duckdb" in type(self._conn).__module__:  # real module is "_duckdb" in duckdb 1.x
            if str(self._conn.execute("SELECT current_setting('lock_configuration')").fetchone()[0]).lower() != "true":
                self._conn.execute("SET enable_external_access = false")
                self._conn.execute("SET lock_configuration = true")

    def _check_governed_targets(self, governed: Dict[str, Sequence[str]]) -> None:
        """Refuses a governed table whose target holds NULLs or, for a binary target, a value other than 0 or 1.

        The gate takes group counts as given: a NULL would count as a 'no', and a value such as 2 would make the
        contingency total differ from the row count. Checked here, before any query, on the operator's own tables.
        """
        target = '"' + self.target_col.replace('"', '""') + '"'
        for name, cols in governed.items():
            if self.target_col.lower() not in {c.lower() for c in cols}:
                continue
            if self.target_type == "binary":
                bad = f"SUM(CASE WHEN {target} IN (0, 1) THEN 0 ELSE 1 END)"  # a NULL target is counted here too
            else:
                bad = f"COUNT(*) - COUNT({target})"
                if "duckdb" in type(self._conn).__module__:  # a DuckDB NaN is a value, not a NULL (sqlite stores it as NULL)
                    bad += f" + COUNT(*) FILTER (WHERE isnan(CAST({target} AS DOUBLE)))"
            table = '"' + name.replace('"', '""') + '"'
            try:
                n_bad = self._execute_raw_sql(f"SELECT {bad} AS n_bad FROM {table}").iloc[0, 0]
                readable = True
            except Exception:
                readable = False  # raised below, outside this block, so no engine message is chained on
            if not readable:
                raise ValueError(f"governed table {name!r} cannot be read on this connection; create it before building the driver.")
            if not pd.isna(n_bad) and int(n_bad) > 0:
                rule = "0 or 1 with no NULLs" if self.target_type == "binary" else "no NULLs"
                raise ValueError(f"target {self.target_col!r} in governed table {name!r} must hold {rule}.")

    def _execute_raw_sql(self, sql: str) -> pd.DataFrame:
        """Executes SQL once against the sqlite3 or DuckDB connection, returning pd.DataFrame."""
        # SQLite connection fast-path
        if isinstance(self._conn, sqlite3.Connection):
            if not hasattr(self, "_cursor") or self._cursor is None:
                self._cursor = self._conn.cursor()
            cursor = self._cursor
            cursor.execute(sql)
            if cursor.description is None:
                return pd.DataFrame()
            cols = [d[0] for d in cursor.description]
            return pd.DataFrame(cursor.fetchall(), columns=cols)
        # DuckDB connection duck-typing; the statement is never re-run on failure
        if hasattr(self._conn, "execute"):
            res = self._conn.execute(sql)
            if hasattr(res, "df"):
                return res.df()
            if res.description is None:
                return pd.DataFrame()
            return pd.DataFrame(res.fetchall(), columns=[d[0] for d in res.description])
        return pd.read_sql_query(sql, self._conn)

    def query_df(self, sql: str) -> pd.DataFrame:
        """Executes SQL query, intercepts group contrast statistics, and evaluates noise gates.

        Strict mode (default) accepts only the grouped-summary grammar in _strict_query_refusal; anything else
        raises PermissionError before execution. Every block_writes path accepts one statement only.
        refuse_unclassified=False is the replay setting: it skips the grammar and the output checks.
        """
        if self.block_writes:
            if not _is_single_read_statement(sql) or MUTATING_SQL_PATTERN.search(_sql_skeleton(sql)):
                raise PermissionError(
                    f"Statement blocked by GovernedSQLConnection (one read-only SELECT or WITH is permitted): {sql.strip()}"
                )
            reason = _single_statement_refusal(sql, self._conn)
            if reason is not None:
                raise PermissionError(f"Statement blocked by GovernedSQLConnection: {reason}: {sql.strip()}")

        with self.lock:
            summary_names: Dict[str, str] = {}
            if self.refuse_unclassified:
                # Decided from the statement text alone, before execution: refusals here are free
                reason = _strict_query_refusal(sql, self.target_col, self.target_type, self._governed, summary_names)
                if reason is not None:
                    self.audit_log.append({
                        "turn": len(self.audit_log) + 1,
                        "query": sql,
                        "n_groups": 0,
                        "sample_size": 0,
                        "verdict": "NOT_EVALUATED",
                        "reason": reason,
                        "online_verdict": "NOT_EVALUATED",
                        "session_final_verdict": "NOT_EVALUATED",
                        "observed_rig": 0.0,
                        "degrees_of_freedom": 0,
                        "df": 0,
                    })
                    raise PermissionError(_refusal_message(reason))
            try:
                df = self._execute_raw_sql(sql)
            except Exception:
                if not self.refuse_unclassified:
                    raise
                df = None  # refused below, outside this block, so the engine exception is not chained onto the refusal
            if df is None:
                # Engine messages can echo row values, so they are withheld; the failed test is charged
                raise self._refuse_after_execution(sql, None)
            if self.refuse_unclassified:
                audit_entry, charged = self._audit_withheld(sql, df, summary_names)
                if audit_entry is None or audit_entry["verdict"] == "NOT_EVALUATED":
                    raise self._refuse_after_execution(sql, audit_entry, charged=charged)
            else:
                audit_entry = self._audit_query_df(sql, df)
            df.attrs["signalguard_audit"] = audit_entry
            return df

    def _audit_withheld(self, sql: str, df: pd.DataFrame, summary_names: Dict[str, str]) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Strict-path audit that never raises. Returns (entry, charged): entry is None if the audit raised, and charged
        says whether the ledger already charged this query, so the refusal does not charge it twice. The ledger lock is
        held so another thread sharing the ledger cannot change the count between the two reads."""
        with self.ledger._lock:
            session = self.ledger.get_or_create_session(session_id=self.session_id)
            before = session.lifetime_tests
            try:
                entry = self._audit_query_df(sql, df, summary_names)
            except Exception:
                entry = None
            return entry, session.lifetime_tests != before

    def _refuse_after_execution(self, sql: str, entry: Optional[Dict[str, Any]], charged: bool = False) -> PermissionError:
        """Charges one test for a result withheld after execution (unless already charged) and records no sizes."""
        if not charged:
            self.ledger.charge_unevaluated_tests(session_id=self.session_id)
        record = {
            "turn": entry["turn"] if entry is not None else len(self.audit_log) + 1,
            "query": sql,
            "verdict": "NOT_EVALUATED",
            "reason": _RELEASE_REFUSAL_MESSAGE,
            "online_verdict": "NOT_EVALUATED",
            "session_final_verdict": "NOT_EVALUATED",
            "observed_rig": 0.0,
            "degrees_of_freedom": 0,
            "df": 0,
        }
        if entry is not None and self.audit_log and self.audit_log[-1] is entry:
            self.audit_log[-1] = record
        else:
            self.audit_log.append(record)
        return PermissionError(_RELEASE_REFUSAL_MESSAGE)

    def execute_df(self, sql: str) -> pd.DataFrame:
        """Alias for query_df."""
        return self.query_df(sql)

    def sql_df(self, sql: str) -> pd.DataFrame:
        """Alias for query_df."""
        return self.query_df(sql)

    def query(self, sql: str) -> pd.DataFrame:
        """Alias for query_df."""
        return self.query_df(sql)

    def execute_audited(self, sql: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Executes SQL query and returns both DataFrame and the SignalGuard audit record."""
        df = self.query_df(sql)
        audit_entry = df.attrs.get("signalguard_audit", {})
        return df, audit_entry

    def audit_last_query(self) -> Optional[Dict[str, Any]]:
        """Returns the audit entry for the most recent executed query."""
        with self.lock:
            return self.audit_log[-1] if self.audit_log else None

    def _audit_query_df(self, sql: str, df: pd.DataFrame, summary_names: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Evaluates DataFrame against session ledger if group statistics are present."""
        m_step = len(self.audit_log) + 1

        # Check row count
        if len(df) < 2:
            entry = {
                "turn": m_step,
                "query": sql,
                "n_groups": len(df),
                "sample_size": len(df),
                "verdict": "NOT_EVALUATED",
                "reason": "Insufficient groups (< 2 rows) for contrast evaluation.",
                "online_verdict": "NOT_EVALUATED",
                "session_final_verdict": "NOT_EVALUATED",
                "observed_rig": 0.0,
                "degrees_of_freedom": 0,
                "df": 0,
            }
            self.audit_log.append(entry)
            return entry

        # Identify group summary columns
        col_map = {c.lower(): c for c in df.columns}
        if summary_names is None:  # replay: the first recognised name in priority order
            nk_col = next((col_map[k] for k in _COUNT_ALIASES if k in col_map), None)
            sumy_col = next((col_map[k] for k in _SUM_ALIASES if k in col_map), None)
            meany_col = next((col_map[k] for k in _AVG_ALIASES if k in col_map), None)
            meany2_col = next((col_map[k] for k in _MEAN_SQUARE_ALIASES if k in col_map), None)
            stdy_col = next((col_map[k] for k in _STD_ALIASES if k in col_map), None)
        else:  # strict: exactly the columns the grammar matched, so a key that reuses a summary name is never read as one
            def matched(kind: str) -> Optional[str]:
                return col_map.get(summary_names.get(kind, "").lower())
            nk_col, sumy_col, meany_col, stdy_col = matched("count"), matched("sum"), matched("avg"), matched("std")
            meany2_col = None

        missing_summary = None
        if nk_col is None or (sumy_col is None and meany_col is None):
            missing_summary = "Query result does not contain group summary statistics (n_k, sum_y / mean_y)."
        elif self.target_type == "continuous" and (meany_col is None or (stdy_col is None and meany2_col is None)):
            missing_summary = "Continuous groups require a mean and either a sample standard deviation (std_y) or mean square (mean_y2)."

        if missing_summary is not None:
            entry = {
                "turn": m_step,
                "query": sql,
                "n_groups": len(df),
                "sample_size": len(df),
                "verdict": "NOT_EVALUATED",
                "reason": missing_summary,
                "online_verdict": "NOT_EVALUATED",
                "session_final_verdict": "NOT_EVALUATED",
                "observed_rig": 0.0,
                "degrees_of_freedom": 0,
                "df": 0,
            }
            self.audit_log.append(entry)
            return entry

        # Extract counts and metrics
        n_k = df[nk_col].values.astype(float)
        n_total = int(np.sum(n_k))
        min_nk = float(np.min(n_k)) if len(n_k) > 0 else 0.0
        small_cell = bool((min_nk < self.min_cell_count) or (n_total < self.min_cell_count))

        # Refuse before any ledger change: column names alone never qualify a result
        if self.refuse_unclassified:
            reason = None
            summaries = [c for c in (nk_col, sumy_col, meany_col, meany2_col, stdy_col) if c is not None]
            if small_cell:
                reason = f"smallest group has {int(min_nk)} rows, below min_cell_count={self.min_cell_count}"
            elif not np.isfinite(df[summaries].to_numpy(dtype=float)).all():
                reason = "non-finite group summary (an all-NULL group)"
            if reason is None and self.target_type == "binary":
                positives = float(df[sumy_col].sum()) if sumy_col is not None else float(np.sum(n_k * df[meany_col].values.astype(float)))
                if positives <= 0 or positives >= n_total:
                    reason = "single-class summary (no positives or no negatives in the groups)"
            if reason is not None:
                entry = {
                    "turn": m_step,
                    "query": sql,
                    "n_groups": len(df),
                    "sample_size": n_total,
                    "nrows": n_total,
                    "min_cell_count": min_nk,
                    "small_cell": small_cell,
                    "verdict": "NOT_EVALUATED",
                    "reason": reason,
                    "online_verdict": "NOT_EVALUATED",
                    "session_final_verdict": "NOT_EVALUATED",
                    "observed_rig": 0.0,
                    "degrees_of_freedom": 0,
                    "df": 0,
                }
                self.audit_log.append(entry)
                return entry

        # Parse WHERE stratum and query dimensions; comments and string literal contents are ignored
        where_match = WHERE_PATTERN.search(_sql_code(sql))
        where_stratum = where_match.group(1).strip() if where_match else "ALL"
        code = _sql_code(sql, keep_literals=False)

        query_dims: List[str] = []
        session = self.ledger.get_or_create_session(session_id=self.session_id)
        avail_dims = self.dimensions
        if avail_dims is None and session.schema_corr_matrix is not None:
            avail_dims = list(session.schema_corr_matrix.columns)
        if avail_dims:
            query_dims = [d for d in avail_dims if re.search(rf"(?<!\w){re.escape(d)}(?!\w)", code, re.IGNORECASE)]

        if not query_dims:
            grp_match = GROUP_BY_PATTERN.search(code)
            grp_col = grp_match.group(1).strip("`\"'") if grp_match else None
            if grp_col and grp_col.lower() not in ("contrast_group", "grp", "target_slice", "slice", "1"):
                query_dims = [grp_col]

        # Smooth effective M tracking (recomputing Gram matrix periodically like ledger vectors)
        should_recompute = (m_step <= 5) or (m_step % 10 == 0) or (session.redundancy_ratio == 1.0)
        eff_m_param = None if should_recompute else float(np.clip(session.redundancy_ratio * m_step, 1.0, float(m_step)))

        # Evaluate against ledger
        if self.target_type == "continuous":
            mean_y = df[meany_col].values.astype(float)
            if stdy_col is not None:
                std_y = df[stdy_col].values.astype(float)
            else:
                mean_y2 = df[meany2_col].values.astype(float)
                pop_var = np.maximum(0.0, mean_y2 - mean_y ** 2)
                samp_var = np.where(n_k > 1.0, pop_var * (n_k / np.maximum(1.0, n_k - 1.0)), 0.0)
                std_y = np.sqrt(samp_var)

            gate_res = self.ledger.evaluate_continuous_group_aggregation(
                group_counts=n_k,
                group_means=mean_y,
                group_stds=std_y,
                alpha=self.alpha,
                session_id=self.session_id,
                feature_name=f"turn_{m_step}",
                query_dimensions=query_dims if query_dims else None,
                stratum_key=where_stratum,
                effective_M=eff_m_param,
                discount_correlation=self.discount_correlation,
                budget_from_lifetime=True,
            )
        elif sumy_col is not None:
            sum_y = df[sumy_col].values.astype(float)
            sum_no_y = np.maximum(0.0, n_k - sum_y)
            table_counts = np.vstack([sum_no_y, sum_y])  # 2 x K
            gate_res = self.ledger.evaluate_feature_or_slice(
                contingency_counts=table_counts.T,  # K x 2
                alpha=self.alpha,
                session_id=self.session_id,
                feature_name=f"turn_{m_step}",
                query_dimensions=query_dims if query_dims else None,
                stratum_key=where_stratum,
                effective_M=eff_m_param,
                discount_correlation=self.discount_correlation,
                budget_from_lifetime=True,
            )
        else:
            # Binary target with mean rate
            mean_rate = df[meany_col].values.astype(float)
            sum_y = np.round(n_k * mean_rate)
            sum_no_y = np.maximum(0.0, n_k - sum_y)
            table_counts = np.vstack([sum_no_y, sum_y])
            gate_res = self.ledger.evaluate_feature_or_slice(
                contingency_counts=table_counts.T,
                alpha=self.alpha,
                session_id=self.session_id,
                feature_name=f"turn_{m_step}",
                query_dimensions=query_dims if query_dims else None,
                stratum_key=where_stratum,
                effective_M=eff_m_param,
                discount_correlation=self.discount_correlation,
                budget_from_lifetime=True,
            )

        online_verdict = gate_res["verdict"]
        if small_cell:
            online_verdict = "REJECT_SMALL_SAMPLE"

        entry = {
            "turn": m_step,
            "query": sql,
            "n_groups": len(df),
            "sample_size": n_total,
            "nrows": n_total,
            "min_cell_count": min_nk,
            "small_cell": small_cell,
            "degrees_of_freedom": int(gate_res.get("degrees_of_freedom_k", len(df) - 1)),
            "df": int(gate_res.get("degrees_of_freedom_k", len(df) - 1)),
            "observed_rig": float(gate_res.get("observed_rig", 0.0)),
            "online_verdict": online_verdict,
            "verdict": online_verdict,
            "session_final_verdict": online_verdict,  # Updated retrospectively
            "bonferroni_significance_gate": float(gate_res.get("bonferroni_significance_gate", 0.0)),
            "evt_expected_noise_max": float(gate_res.get("evt_expected_noise_max", 0.0)),
            "M_raw": int(gate_res.get("cumulative_session_tests_M", m_step)),
            "M_eff": float(gate_res.get("cumulative_effective_tests_M_eff", float(m_step))),
            "redundancy_ratio": float(gate_res.get("redundancy_ratio", 1.0)),
            "query_dimensions": query_dims,
            "where_stratum": where_stratum,
            "target_distribution": float(gate_res.get("minority_class_fraction_p", self.target_dist)) if self.target_type == "binary" else 0.5,
            "agent_directive": gate_res.get("agent_directive", ""),
        }
        self.audit_log.append(entry)
        return entry

    def get_verified_discoveries(
        self, retrospective_session_consistent: bool = True
    ) -> List[Dict[str, Any]]:
        """Returns all audit log entries qualifying as VERIFIED_SIGNAL.

        When retrospective_session_consistent=True (default), each query is re-verified
        against the final accumulated session effective tests M_eff (tau_sig_final)
        preventing early-turn winners from sneaking through when subsequent queries run.
        """
        with self.lock:
            m_final, m_eff_final = _final_budget(self.ledger, self.session_id, self.discount_correlation)

            verified: List[Dict[str, Any]] = []
            for entry in self.audit_log:
                if entry.get("verdict") == "NOT_EVALUATED":
                    continue

                nrows = int(entry.get("nrows", entry.get("sample_size", 1000)))
                k_df = int(entry.get("degrees_of_freedom", entry.get("df", 1)))
                obs_rig = float(entry.get("observed_rig", 0.0))
                small_cell = bool(entry.get("small_cell", False))
                dist = entry.get("target_distribution", self.target_dist)

                estimator = FeatureNoiseThreshold(
                    nrows=nrows,
                    target_distribution=dist,
                    df=k_df,
                )
                tau_sig_final = float(estimator.analytical_threshold(
                    effective_features_evaluated=m_eff_final, alpha=self.alpha
                ))
                tau_evt_final = float(estimator.evt_expected_max(
                    effective_features_evaluated=m_eff_final
                ))

                if small_cell:
                    final_verdict = "REJECT_SMALL_SAMPLE"
                elif obs_rig >= tau_sig_final:
                    final_verdict = "VERIFIED_SIGNAL"
                elif obs_rig >= tau_evt_final:
                    final_verdict = "BORDERLINE_WARNING"
                else:
                    final_verdict = "REJECT_SPURIOUS_NOISE"

                entry["session_final_verdict"] = final_verdict
                entry["tau_sig_final"] = tau_sig_final
                entry["tau_evt_final"] = tau_evt_final
                entry["final_M_raw"] = m_final
                entry["final_M_eff"] = m_eff_final

                qualified = (final_verdict == "VERIFIED_SIGNAL") if retrospective_session_consistent else (entry.get("online_verdict") == "VERIFIED_SIGNAL")
                if qualified:
                    verified.append(entry)

            return verified

    def get_budget_status(self) -> Dict[str, Any]:
        """Returns the current hypothesis testing budget status and discovery counts."""
        with self.lock:
            session = self.ledger.get_or_create_session(session_id=self.session_id)
            m_raw = max(session.cumulative_hypotheses_M, session.lifetime_tests)
            reset = session.cumulative_hypotheses_M < session.lifetime_tests
            m_eff = session.cumulative_effective_M if (not reset and self.discount_correlation and session.cumulative_effective_M >= 1.0) else float(max(1, m_raw))
            n_online = sum(1 for e in self.audit_log if e.get("online_verdict") == "VERIFIED_SIGNAL")
            n_session = len(self.get_verified_discoveries(retrospective_session_consistent=True))

            return {
                "M_raw": int(m_raw),
                "M_eff": float(m_eff),
                "n_online_verified": int(n_online),
                "n_session_verified": int(n_session),
                "redundancy_ratio": float(session.redundancy_ratio),
                "mean_abs_correlation": float(session.mean_abs_correlation),
            }


class GovernedDataFrameSandbox:
    """Thread-safe slice and feature exploration sandbox for Pandas DataFrames.

    Wraps a DataFrame, pre-registers its schema correlation structure, intercepts
    slice evaluations, enforces Cochran small-cell guards, and tracks M_eff across
    autonomous exploratory loops.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str,
        target_type: str = "binary",
        dimensions: Optional[List[str]] = None,
        alpha: float = 0.05,
        min_cell_count: int = 40,
        session_id: str = "governed_df",
        ledger: Optional[NoiseGateSessionLedger] = None,
        discount_correlation: bool = False,
    ):
        if target_col not in df.columns:
            raise ValueError(f"target_col '{target_col}' not found in DataFrame columns.")

        self.df = df
        self.target_col = target_col
        self.target_type = target_type.lower()
        if self.target_type not in ("binary", "continuous"):
            raise ValueError(f"target_type must be 'binary' or 'continuous', got {target_type}")

        self.alpha = float(alpha)
        self.min_cell_count = int(min_cell_count)
        self.session_id = session_id
        self.lock = threading.RLock()
        self.audit_log: List[Dict[str, Any]] = []
        self.discount_correlation = bool(discount_correlation)

        self.ledger = ledger if ledger is not None else NoiseGateSessionLedger()

        # Refused here, as on the SQL path: a NULL target, or a binary value other than 0 and 1, would skew the counts
        if self.df[self.target_col].isna().any():
            raise ValueError(f"target_col '{target_col}' must hold no NULLs.")
        if self.target_type == "binary" and not self.df[self.target_col].isin([0, 1]).all():
            raise ValueError(f"binary target_col '{target_col}' must hold only 0 and 1.")

        # Compute target distribution baseline
        s_target = self.df[self.target_col].dropna()
        if self.target_type == "binary":
            p1 = float(s_target.mean())
            self.target_dist = min(p1, 1.0 - p1) if (0.0 < p1 < 1.0) else 0.5
        else:
            self.target_dist = 0.5

        # Register schema correlation matrix
        cols_to_use = dimensions
        if cols_to_use is None:
            cols_to_use = [c for c in df.columns if c != self.target_col]
        else:
            cols_to_use = [c for c in cols_to_use if c in df.columns]

        self.dimensions = cols_to_use
        if cols_to_use:
            r_schema = compute_schema_correlation_matrix(self.df, columns=cols_to_use)
            _register_schema_once(self.ledger, self.session_id, r_schema, self.target_col)

    def test_slice(
        self,
        mask: Union[pd.Series, np.ndarray],
        slice_name: str,
        dimensions_used: Optional[List[str]] = None,
        stratum_mask: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Evaluates a 2-group contrast (mask vs ~mask) against multi-testing noise gates.

        Parameters
        ----------
        mask : pd.Series or np.ndarray
            Boolean mask where True denotes membership in the candidate slice.
        slice_name : str
            Descriptive label or predicate for the candidate slice.
        dimensions_used : Optional[List[str]]
            Schema dimensions referenced by this slice for M_eff schema association.
        stratum_mask : Optional[pd.Series or np.ndarray]
            Optional outer baseline stratum mask (e.g. A/B experiment variant).
        """
        with self.lock:
            mask_arr = np.asarray(mask, dtype=bool)
            if stratum_mask is not None:
                strat_arr = np.asarray(stratum_mask, dtype=bool)
                active_mask = strat_arr
                mask_sub = mask_arr[active_mask]
                y_sub = self.df[self.target_col].values[active_mask]
                stratum_key = "STRATUM"
            else:
                mask_sub = mask_arr
                y_sub = self.df[self.target_col].values
                stratum_key = "ALL"

            n_slice = int(np.sum(mask_sub))
            n_rest = int(len(mask_sub) - n_slice)
            n_total = int(len(mask_sub))
            min_cell = min(n_slice, n_rest)
            small_cell = bool(min_cell < self.min_cell_count)

            # Determine dimensions used
            dims_used = dimensions_used
            if dims_used is None and self.dimensions:
                dims_used = [d for d in self.dimensions if re.search(rf"\b{re.escape(d)}\b", slice_name, re.IGNORECASE)]
                if not dims_used:
                    dims_used = None

            m_step = len(self.audit_log) + 1

            if self.target_type == "binary":
                sum_slice = float(np.sum(y_sub[mask_sub])) if n_slice > 0 else 0.0
                sum_rest = float(np.sum(y_sub[~mask_sub])) if n_rest > 0 else 0.0
                cont_table = np.array([
                    [max(0.0, n_rest - sum_rest), sum_rest],
                    [max(0.0, n_slice - sum_slice), sum_slice],
                ], dtype=np.int64)

                gate_res = self.ledger.evaluate_feature_or_slice(
                    contingency_counts=cont_table,
                    alpha=self.alpha,
                    session_id=self.session_id,
                    feature_name=slice_name,
                    slice_description=slice_name,
                    query_dimensions=dims_used,
                    stratum_key=stratum_key,
                    discount_correlation=self.discount_correlation,
                    budget_from_lifetime=True,
                )
            else:
                # Continuous target
                y_slice = y_sub[mask_sub]
                y_rest = y_sub[~mask_sub]
                mean_slice = float(np.mean(y_slice)) if n_slice > 0 else 0.0
                mean_rest = float(np.mean(y_rest)) if n_rest > 0 else 0.0
                std_slice = float(np.std(y_slice, ddof=1)) if n_slice > 1 else 0.0
                std_rest = float(np.std(y_rest, ddof=1)) if n_rest > 1 else 0.0

                gate_res = self.ledger.evaluate_continuous_group_aggregation(
                    group_counts=[n_rest, n_slice],
                    group_means=[mean_rest, mean_slice],
                    group_stds=[std_rest, std_slice],
                    alpha=self.alpha,
                    session_id=self.session_id,
                    feature_name=slice_name,
                    slice_description=slice_name,
                    query_dimensions=dims_used,
                    stratum_key=stratum_key,
                    discount_correlation=self.discount_correlation,
                    budget_from_lifetime=True,
                )

            online_verdict = gate_res["verdict"]
            if small_cell:
                online_verdict = "REJECT_SMALL_SAMPLE"

            telemetry = {
                "turn": m_step,
                "slice_name": slice_name,
                "n_slice": n_slice,
                "n_rest": n_rest,
                "n_total": n_total,
                "sample_size": n_total,
                "nrows": n_total,
                "min_cell": min_cell,
                "min_cell_count": min_cell,
                "small_cell": small_cell,
                "observed_rig": float(gate_res.get("observed_rig", 0.0)),
                "online_verdict": online_verdict,
                "verdict": online_verdict,
                "session_final_verdict": online_verdict,
                "bonferroni_significance_gate": float(gate_res.get("bonferroni_significance_gate", 0.0)),
                "evt_expected_noise_max": float(gate_res.get("evt_expected_noise_max", 0.0)),
                "M_raw": int(gate_res.get("cumulative_session_tests_M", m_step)),
                "M_eff": float(gate_res.get("cumulative_effective_tests_M_eff", float(m_step))),
                "redundancy_ratio": float(gate_res.get("redundancy_ratio", 1.0)),
                "degrees_of_freedom": int(gate_res.get("degrees_of_freedom_k", 1)),
                "df": int(gate_res.get("degrees_of_freedom_k", 1)),
                "target_distribution": float(gate_res.get("minority_class_fraction_p", self.target_dist)) if self.target_type == "binary" else 0.5,
                "dimensions_used": dims_used,
                "agent_directive": gate_res.get("agent_directive", ""),
            }
            self.audit_log.append(telemetry)
            return telemetry

    def audit_last_query(self) -> Optional[Dict[str, Any]]:
        """Returns the audit entry for the most recent evaluated slice."""
        with self.lock:
            return self.audit_log[-1] if self.audit_log else None

    def evaluate_slice(
        self,
        mask: Union[pd.Series, np.ndarray],
        slice_name: str,
        dimensions_used: Optional[List[str]] = None,
        stratum_mask: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Alias for test_slice."""
        return self.test_slice(
            mask=mask,
            slice_name=slice_name,
            dimensions_used=dimensions_used,
            stratum_mask=stratum_mask,
        )

    def get_verified_discoveries(
        self, require_final_gate: bool = True
    ) -> List[Dict[str, Any]]:
        """Returns all slice discoveries passing verification.

        Parameters
        ----------
        require_final_gate : bool, default True
            If True, re-verifies all candidate slices against the final session M_eff.
        """
        with self.lock:
            m_final, m_eff_final = _final_budget(self.ledger, self.session_id, self.discount_correlation)

            verified: List[Dict[str, Any]] = []
            for entry in self.audit_log:
                nrows = int(entry.get("nrows", entry.get("n_total", 1000)))
                k_df = int(entry.get("degrees_of_freedom", entry.get("df", 1)))
                obs_rig = float(entry.get("observed_rig", 0.0))
                small_cell = bool(entry.get("small_cell", False))
                dist = entry.get("target_distribution", self.target_dist)

                estimator = FeatureNoiseThreshold(
                    nrows=nrows,
                    target_distribution=dist,
                    df=k_df,
                )
                tau_sig_final = float(estimator.analytical_threshold(
                    effective_features_evaluated=m_eff_final, alpha=self.alpha
                ))
                tau_evt_final = float(estimator.evt_expected_max(
                    effective_features_evaluated=m_eff_final
                ))

                if small_cell:
                    final_verdict = "REJECT_SMALL_SAMPLE"
                elif obs_rig >= tau_sig_final:
                    final_verdict = "VERIFIED_SIGNAL"
                elif obs_rig >= tau_evt_final:
                    final_verdict = "BORDERLINE_WARNING"
                else:
                    final_verdict = "REJECT_SPURIOUS_NOISE"

                entry["session_final_verdict"] = final_verdict
                entry["tau_sig_final"] = tau_sig_final
                entry["tau_evt_final"] = tau_evt_final
                entry["final_M_raw"] = m_final
                entry["final_M_eff"] = m_eff_final

                qualified = (final_verdict == "VERIFIED_SIGNAL") if require_final_gate else (entry.get("online_verdict") == "VERIFIED_SIGNAL")
                if qualified:
                    verified.append(entry)

            return verified

    def get_budget_status(self) -> Dict[str, Any]:
        """Returns the current hypothesis testing budget status and discovery counts."""
        with self.lock:
            session = self.ledger.get_or_create_session(session_id=self.session_id)
            m_raw = max(session.cumulative_hypotheses_M, session.lifetime_tests)
            reset = session.cumulative_hypotheses_M < session.lifetime_tests
            m_eff = session.cumulative_effective_M if (not reset and self.discount_correlation and session.cumulative_effective_M >= 1.0) else float(max(1, m_raw))
            n_online = sum(1 for e in self.audit_log if e.get("online_verdict") == "VERIFIED_SIGNAL")
            n_session = len(self.get_verified_discoveries(require_final_gate=True))

            return {
                "M_raw": int(m_raw),
                "M_eff": float(m_eff),
                "n_online_verified": int(n_online),
                "n_session_verified": int(n_session),
                "redundancy_ratio": float(session.redundancy_ratio),
                "mean_abs_correlation": float(session.mean_abs_correlation),
            }
