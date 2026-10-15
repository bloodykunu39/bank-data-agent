import duckdb
import pytest

from bank_agent.db import connect
from bank_agent.tools import execute_sql


def test_repeated_connections_work():
    for _ in range(3):
        assert connect().execute("SELECT COUNT(*) FROM loan").fetchone()[0] == 682


@pytest.mark.parametrize("sql", [
    "CREATE TABLE x AS SELECT 1",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SET enable_external_access = true",
])
def test_database_layer_blocks_even_without_guardrail(sql):
    with pytest.raises(duckdb.Error):
        connect().execute(sql)


def test_execute_sql_caps_rows():
    out = execute_sql("SELECT trans_id FROM transactions")
    assert len(out["rows"]) == 50 and out["truncated"]


def test_execute_sql_reports_guardrail_block():
    out = execute_sql("SELECT birth_date FROM client")
    assert out["blocked"] and "restricted" in out["error"]
