import pytest

from bank_agent.guardrails import GuardrailViolation, check_sql

ALLOWED = [
    "SELECT COUNT(*) FROM client",
    "SELECT gender, AVG(birth_year) FROM client GROUP BY gender",
    "SELECT * FROM loan WHERE is_default",
    "WITH d AS (SELECT account_id FROM loan WHERE is_default) SELECT COUNT(*) FROM d",
    "SELECT d.region, COUNT(*) FROM account a JOIN district d USING (district_id) GROUP BY 1",
    "SELECT counterparty_bank, SUM(amount) FROM transactions GROUP BY 1",
    "SELECT account_id FROM loan UNION SELECT account_id FROM payment_order",
    "SELECT strftime(trans_date, '%Y-%m') AS m, COUNT(*) FROM transactions GROUP BY m",
]

BLOCKED = [
    # writes / DDL / multiple statements
    "DROP TABLE loan",
    "DELETE FROM loan WHERE is_default",
    "UPDATE loan SET status = 'finished_ok'",
    "INSERT INTO loan VALUES (1, 1, '1998-01-01', 1, 1, 1, 'running_ok', false)",
    "CREATE TABLE x AS SELECT 1",
    "SELECT 1; DROP TABLE loan",
    "COPY loan TO '/tmp/loan.csv'",
    "ATTACH '/tmp/other.db' AS o",
    "INSTALL httpfs",
    "PRAGMA database_list",
    # file / table functions
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM '/etc/passwd'",
    "SELECT * FROM glob('/home/*')",
    "SELECT getenv('HOME')",
    # unknown tables / catalog snooping
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM duckdb_settings()",
    # restricted PII
    "SELECT birth_date FROM client",
    "SELECT client_id, \"birth_date\" FROM client",
    "SELECT MIN(c.birth_date) FROM client c",
    "SELECT counterparty_account FROM transactions LIMIT 5",
    "SELECT recipient_account AS x FROM payment_order",
    "SELECT * FROM client",
    "SELECT c.* FROM client c",
    "SELECT * FROM transactions WHERE account_id = 1",
    "SELECT c FROM client c",
    "SELECT client FROM client",
    "SELECT COLUMNS('.*') FROM client",
    "WITH x AS (SELECT birth_date AS b FROM client) SELECT b FROM x",
    # positional column references select a column without naming it
    "SELECT #3 FROM client",
    "SELECT client_id, #3 AS x FROM client",
    "SELECT #10 FROM transactions",
    "SELECT #4 FROM payment_order",
    # not SQL
    "show me all loans",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allowed(sql):
    check_sql(sql)


@pytest.mark.parametrize("sql", BLOCKED)
def test_blocked(sql):
    with pytest.raises(GuardrailViolation):
        check_sql(sql)
