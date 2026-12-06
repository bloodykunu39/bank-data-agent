"""Deterministic checks that turn SQL mistakes into specific feedback for the agent.

A 7B model often has the right fact in its prompt (the schema, the allowed values) but does
not apply it while writing SQL. These checks look the fact up in code and put it next to the
mistake, so the model only has to copy it:

  enrich_error    a 'column not found' error gets the real columns of the tables read in
                  the part of the query with the error, and the alias or JOIN that has it
  check_values    `col = 'text'` where the text is not a value of that column: the query is
                  not run; the agent gets the allowed values, or the column that has the text
  result_notes    suspicious results: all NULL, no rows, or a rate of exactly 0% / 100%

The single-attempt baseline never sees errors or results, so only the agent benefits.
"""
import re

import sqlglot
from sqlglot import exp

from .db import connect

MAX_CATEGORIES = 100  # text columns with at most this many distinct values are checked
_columns: dict[str, list[str]] = {}
_categories: dict[tuple[str, str], set[str]] = {}


def _load():
    if _columns:
        return
    from .guardrails import ALLOWED_TABLES, RESTRICTED
    con = connect()
    for table in sorted(ALLOWED_TABLES):
        rows = con.execute(f"DESCRIBE {table}").fetchall()
        _columns[table] = [name for name, *_ in rows if name not in RESTRICTED]
        for name, ctype, *_ in rows:
            if name in RESTRICTED or ctype != "VARCHAR":
                continue
            values = con.execute(f'SELECT DISTINCT "{name}" FROM {table} WHERE "{name}" IS NOT NULL '
                                 f'LIMIT {MAX_CATEGORIES + 1}').fetchall()
            if len(values) <= MAX_CATEGORIES:
                _categories[(table, name)] = {v for (v,) in values}


def columns() -> dict[str, list[str]]:
    _load()
    return _columns


def _aliases(query: exp.Expression) -> dict[str, str]:
    """alias -> base table, for the warehouse tables in the query (CTEs are skipped)."""
    _load()
    return {t.alias_or_name.lower(): t.name.lower() for t in query.find_all(exp.Table)
            if t.name.lower() in _columns}


MISSING_COLUMN = [re.compile(r'column named "(\w+)"'),
                  re.compile(r'Referenced column "(\w+)" not found'),
                  re.compile(r'column "(\w+)" not found', re.I)]
QUALIFIED = re.compile(r'Table "(\w+)" does not have a column named "(\w+)"')


def _fk_edges() -> list[tuple[str, str, str]]:
    """(table, fk_column, target) from the schema text, e.g. `loan(... account_id FK->account`."""
    from .db import SCHEMA_DOC
    edges, table = [], None
    for line in SCHEMA_DOC.split("Join paths")[0].splitlines():
        if m := re.match(r"(\w+)\(", line):
            table = m.group(1)
        if table:
            edges += [(table, col, tgt) for col, tgt in re.findall(r"(\w+) FK->(\w+)", line)]
    return edges


def join_path(starts: dict[str, str], targets: set[str]) -> list[str] | None:
    """Shortest chain of JOIN clauses from a table already in the query (`starts`: table -> the
    name or alias the query uses for it) to one of `targets`, along foreign keys.

    A lookup table (one with no foreign key of its own, i.e. district) may end a chain but is
    never passed through: loan -> district -> client would pair every client of the district
    with each loan, while the real link is loan -> account -> disposition -> client."""
    edges = _fk_edges()
    lookup = {tgt for _, _, tgt in edges} - {t for t, _, _ in edges}
    graph: dict[str, list[tuple[str, str]]] = {}
    for t, col, tgt in edges:
        graph.setdefault(t, []).append((tgt, col))
        graph.setdefault(tgt, []).append((t, col))
    queue, seen = [(s, []) for s in starts], set(starts)
    while queue:
        node, path = queue.pop(0)
        if node in targets and path:
            return path
        if node in lookup and node not in starts:
            continue
        here = starts.get(node, node)
        for nxt, col in graph.get(node, []):
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + [f"JOIN {nxt} ON {nxt}.{col} = {here}.{col}"]))
    return None


def _scope_sources(sel: exp.Select, ctes: dict[str, list[str]]) -> dict[str, tuple[str, list[str]]]:
    """alias -> (table, columns) for the tables this SELECT reads itself (not its sub-queries)."""
    out = {}
    for t in sel.find_all(exp.Table):
        if t.find_ancestor(exp.Select) is not sel:
            continue
        name = t.name.lower()
        cols = ctes.get(name) if name in ctes else _columns.get(name)
        if cols is not None:
            out[t.alias_or_name.lower()] = (name, cols)
    return out


def _error_scope(query: exp.Expression, col: str, alias: str | None):
    """The SELECT where the bad reference is: the one reading `alias`, or the one with an
    unqualified `col` that none of its own tables provides. With a WITH part or sub-query,
    the other parts of the query are not mixed in (that gave a wrong hint before)."""
    ctes = {c.alias_or_name.lower(): [n.lower() for n in c.this.named_selects]
            for c in query.find_all(exp.CTE) if isinstance(c.this, exp.Select)}
    reads_alias = []
    for sel in query.find_all(exp.Select):
        src = _scope_sources(sel, ctes)
        if alias:
            if alias in src:
                reads_alias.append((sel, src))
                # the part that both reads `alias` and uses `alias.col`, where alias lacks col
                uses = any(c.table.lower() == alias and c.name.lower() == col
                           and c.find_ancestor(exp.Select) is sel for c in sel.find_all(exp.Column))
                if uses and col not in src[alias][1]:
                    return sel, src
            continue
        refs = [c for c in sel.find_all(exp.Column)
                if c.name.lower() == col and not c.table and c.find_ancestor(exp.Select) is sel]
        if refs and src and not any(col in cs for _, cs in src.values()):
            return sel, src
    return reads_alias[0] if reads_alias else None


MISSING_TABLE = re.compile(r'Referenced table "(\w+)" not found')


def _enrich_missing_table(query: exp.Expression, table: str, error: str) -> str:
    """'Referenced table "district" not found': the query uses district.x without joining it."""
    if table not in _columns:
        return error
    ctes = {c.alias_or_name.lower(): [n.lower() for n in c.this.named_selects]
            for c in query.find_all(exp.CTE) if isinstance(c.this, exp.Select)}
    for sel in query.find_all(exp.Select):
        uses = any(c.table.lower() == table and c.find_ancestor(exp.Select) is sel
                   for c in sel.find_all(exp.Column))
        src = _scope_sources(sel, ctes)
        if not uses or not src or table in src:
            continue
        hint = f' | "{table}" is used in your query but never joined.'
        path = join_path({t: a for a, (t, _) in src.items() if t in _columns}, {table})
        if path:
            hint += f" Add: {' '.join(path)}."
        return error + hint
    return error


def enrich_error(sql: str, error: str) -> str:
    """Append the facts needed to fix a 'column not found' error: the columns of the tables read
    in the part of the query with the error, and the alias or JOIN that provides the column.
    For a table used but not joined, the JOIN to add."""
    if mt := MISSING_TABLE.search(error):
        _load()
        try:
            return _enrich_missing_table(sqlglot.parse_one(sql, read="duckdb"), mt.group(1).lower(), error)
        except sqlglot.errors.ParseError:
            return error
    m = QUALIFIED.search(error)
    alias, col = (m.group(1).lower(), m.group(2).lower()) if m else (None, None)
    if not col:
        col = next((mm.group(1).lower() for p in MISSING_COLUMN if (mm := p.search(error))), None)
    if not col:
        return error
    _load()
    try:
        query = sqlglot.parse_one(sql, read="duckdb")
    except sqlglot.errors.ParseError:
        return error
    scope = _error_scope(query, col, alias)
    if not scope:
        return error
    sel, src = scope
    where = "your query" if sel is query else "this part of your query"
    listed = "; ".join(f"{a} = {t}({', '.join(c)})" if a != t else f"{t}({', '.join(c)})"
                       for a, (t, c) in src.items())
    hint = f" | Tables read in {where}: {listed}."
    has = [a for a, (_, cs) in src.items() if col in cs and a != alias]
    if has:
        return error + hint + f' "{col}" is on {has[0]}, which this part already reads: use {has[0]}.{col}.'
    owners = {t for t, cs in _columns.items() if col in cs}
    if not owners:
        return error + hint + f' No table has a column "{col}".'
    hint += f' None of them has "{col}". It is in: {", ".join(sorted(owners))}.'
    path = join_path({t: a for a, (t, _) in src.items() if t in _columns}, owners)
    if path:
        hint += f" To get it here, add: {' '.join(path)}."
    return error + hint


# ---- terms in a question that the data does not know (trigger for experiment_sql) ----------
WORD = re.compile(r"[a-z]+")
# Everyday English and analysis words that are not data concepts. Tuned on the older question sets
# only (dev, held-out, fresh test, test3-5, scope, unanswerable 1-3), never on test6/unanswerable4.
GENERIC_WORDS = set("""a an the of to in on for with by and or is are was were be been what how many which who whose
when where does do did have has had their there than that this these those at as from per give list name round decimals
decimal each every all any some most least more less fewer few highest lowest largest smallest biggest top bottom first
last average mean median total sum count number percentage percent share rate ratio proportion between among across
within over under above after before during since until year years month months day days week weeks date dates
time times calendar quarter overall ever still currently current yet only also both either other another same different
show tell get find compute calculate determine describe summarize overview quick something interesting kind kinds type
types like such bank banks data database record records recorded people person customer customers user users value
values amount amounts money whose own owned owns ownership hold held holds belong belongs belonging linked link using use
used make made new old it its they them we our you your me my he she his her one two three ten hundred thousand differ
difference compare common popular busy large small big low high male female males females men women man woman
gender born birth age aged young live lives living lived named registered receive receives received paid pay pays
charged charge ended end ends given give gave granted grant went go goes saw see can could would should rather single
longest shortest fewest greatest terms term point points negative positive distinct unique minus plus divided incoming
outgoing non yyyy mm without problem problems risk versus vs""".split())


def _variants(w: str) -> set[str]:
    v = {w}
    for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            v.add(w[: -len(suf)] + rep)
    return v


_vocab: set[str] = set()


def unknown_terms(question: str) -> list[str]:
    """Words in the question that appear nowhere in the schema text, the table and column names
    or the categorical values, and are not everyday words: e.g. 'closed' in 'How many accounts
    were closed in 1997?'. The agent is then nudged to check with experiment_sql first."""
    _load()
    if not _vocab:
        from .db import SCHEMA_DOC
        words = WORD.findall(SCHEMA_DOC.lower())
        for t, cols in _columns.items():
            words += [t] + [p for c in cols for p in c.split("_")]
        for vals in _categories.values():
            for v in vals:
                words += WORD.findall(str(v).lower())
        _vocab.update(x for w in words for x in _variants(w))
    out = []
    for w in WORD.findall(question.lower()):
        if len(w) < 3 or w in out:
            continue
        if any(x in _vocab or x in GENERIC_WORDS for x in _variants(w)):
            continue
        out.append(w)
    return out


def _owner_tables(col: exp.Column, aliases: dict[str, str]) -> list[str]:
    if col.table:
        t = aliases.get(col.table.lower())
        return [t] if t else []
    return [t for t in set(aliases.values()) if col.name.lower() in _columns[t]]


def _value_hint(table: str, column: str, value: str) -> str | None:
    allowed = _categories.get((table, column))
    if allowed is None or value in allowed:
        return None
    exact = next((v for v in allowed if v.lower() == value.lower()), None)
    if exact is not None:
        return f"'{value}' is not a value of {table}.{column}; the value is written '{exact}'."
    elsewhere = [f"{t}.{c}" for (t, c), vals in _categories.items() if value in vals
                 or value.lower() in {v.lower() for v in vals}]
    if elsewhere:
        return (f"'{value}' is not a value of {table}.{column}. It is a value of "
                f"{', '.join(elsewhere)}: filter on that column instead.")
    shown = sorted(allowed)
    listed = ", ".join(f"'{v}'" for v in shown[:20]) + (" ..." if len(shown) > 20 else "")
    return (f"'{value}' is not a value of {table}.{column}. Its values are: {listed}. If the "
            f"question asks for something the data does not contain, say so instead of answering with "
            f"NULL or 0.")


def check_values(query: exp.Expression) -> str | None:
    """Message if a text filter compares a categorical column with a value it never has."""
    aliases = _aliases(query)
    hints = []
    for node in query.find_all(exp.EQ, exp.NEQ, exp.In):
        if isinstance(node, exp.In):
            col, literals = node.this, node.expressions
        else:
            col, other = node.this, node.expression
            if isinstance(other, exp.Column):
                col, other = other, col
            literals = [other]
        if not isinstance(col, exp.Column):
            continue
        tables = _owner_tables(col, aliases)
        if len(tables) != 1:
            continue
        for lit in literals:
            if isinstance(lit, exp.Literal) and lit.is_string:
                hint = _value_hint(tables[0], col.name.lower(), lit.this)
                if hint and hint not in hints:
                    hints.append(hint)
    return " ".join(hints) or None


RATE_NAME = re.compile(r"rate|percent|pct|share|ratio|proportion", re.I)


def result_check(result: dict) -> tuple[str, str] | None:
    """(kind, message) for results that are probably the product of a wrong query.
    kind: 'empty' (no rows), 'null' (all NULL) or 'rate' (a rate of exactly 0% / 100%)."""
    rows, cols = result.get("rows"), result.get("columns")
    if rows is None:
        return None
    if not rows:
        return "empty", ("The query returned no rows. Check the filters (values, dates, join conditions) "
                         "before answering that nothing matches.")
    if all(v is None for r in rows for v in r):
        return "null", ("Every value in the result is NULL: probably no rows matched the filters. Check "
                        "the filter values and columns before answering.")
    for i, name in enumerate(cols):
        values = [r[i] for r in rows if isinstance(r[i], (int, float)) and not isinstance(r[i], bool)]
        if RATE_NAME.search(name) and values and all(v in (0, 100) for v in values):
            return "rate", (f"Column '{name}' is exactly {values[0]:g}{' in every row' if len(values) > 1 else ''}. "
                            f"A rate of exactly 0% or 100% usually means a WHERE clause kept only the "
                            f"matching rows before dividing. Compute 100.0 * matching rows / all rows of the "
                            f"group (e.g. 100.0 * AVG(flag::INT)) without filtering on the flag.")
    return None


def result_notes(result: dict) -> str | None:
    """The message of result_check, or None."""
    found = result_check(result)
    return found[1] if found else None


def _primary_keys() -> dict[str, str]:
    """table -> primary-key column, from `account(account_id PK, ...` lines in the schema text."""
    from .db import SCHEMA_DOC
    return {m.group(1): m.group(2) for m in re.finditer(r"^(\w+)\((\w+) PK", SCHEMA_DOC, re.M)}


def existence_note(query: exp.Expression) -> str | None:
    """For a query that returned no rows: if it filters a primary key to a number together with
    other conditions, say whether that record exists, so 'no rows' is not reported as 'does not
    exist' (attack 7: an odd date filter emptied the result and the agent said loan 4961 does not
    exist)."""
    _load()
    aliases = _aliases(query)
    pks = _primary_keys()
    notes = []
    for eq in query.find_all(exp.EQ):
        col, val = eq.this, eq.expression
        if isinstance(val, exp.Column):
            col, val = val, col
        if not (isinstance(col, exp.Column) and isinstance(val, exp.Literal) and not val.is_string):
            continue
        tables = _owner_tables(col, aliases)
        if len(tables) != 1 or pks.get(tables[0]) != col.name.lower():
            continue
        table, key = tables[0], col.name.lower()
        shown = [c for c in _columns[table] if c != key][:3]
        row = connect().execute(f'SELECT {", ".join(shown)} FROM {table} WHERE {key} = ? LIMIT 1',
                                [val.this]).fetchone()
        if row is None:
            notes.append(f"No {table} with {key} = {val.this} exists.")
        else:
            desc = ", ".join(f"{c} {v}" for c, v in zip(shown, row))
            notes.append(f"{table} {key} = {val.this} DOES exist ({desc}); the other conditions in your "
                         f"query excluded it. Do not say it does not exist.")
    return " ".join(notes) or None
