import sqlglot

from bank_agent.checks import check_values, enrich_error, join_path, result_notes
from bank_agent.tools import execute_sql


def parse(sql):
    return sqlglot.parse_one(sql, read="duckdb")


# --- enrich_error: 'column not found' gets the real columns and the right alias ------------

def test_wrong_alias_points_to_joined_table():  # q19 in the dev set
    sql = ("SELECT COUNT(DISTINCT c.account_id) FROM card c JOIN disposition d ON c.disp_id = d.disp_id "
           "WHERE c.card_type = 'junior'")
    msg = enrich_error(sql, execute_sql(sql)["error"])
    assert execute_sql(sql, feedback=True)["error"] == msg  # the agent's path adds the same hint
    assert "use d.account_id" in msg and "card(card_id, disp_id, card_type, issued_date)" in msg


def test_missing_join_suggests_the_join():
    sql = "SELECT COUNT(DISTINCT account_id) FROM card WHERE card_type = 'junior'"
    msg = enrich_error(sql, execute_sql(sql)["error"])
    assert "None of them has" in msg and "add: JOIN disposition ON disposition.disp_id = card.disp_id" in msg


def test_error_inside_with_part_looks_only_at_that_part():  # q314 in test3: the old hint said "use d.district_id"
    sql = ("WITH x AS (SELECT district_id, AVG(amount) AS a FROM loan GROUP BY district_id) "
           "SELECT d.district_name FROM x JOIN district d ON x.district_id = d.district_id")
    msg = enrich_error(sql, execute_sql(sql)["error"])
    assert "d.district_id" not in msg and "this part of your query: loan(" in msg
    assert "JOIN account ON account.account_id = loan.account_id" in msg


def test_error_inside_sub_query_looks_only_at_that_part():
    sql = ("SELECT COUNT(*) FROM (SELECT district_id FROM account GROUP BY district_id "
           "HAVING MAX(unemployment_1996) > 5)")
    msg = enrich_error(sql, execute_sql(sql)["error"])
    assert "JOIN district ON district.district_id = account.district_id" in msg


def test_join_suggestion_uses_the_query_alias_and_runs():
    sql = "SELECT c.account_id FROM client c"
    msg = enrich_error(sql, execute_sql(sql)["error"])
    join = msg.split("add: ")[1].rstrip(".")
    assert join == "JOIN disposition ON disposition.client_id = c.client_id"
    assert "rows" in execute_sql(f"SELECT disposition.account_id FROM client c {join}")


def test_join_path_follows_foreign_keys():
    assert join_path({"loan": "l"}, {"district"}) == [
        "JOIN account ON account.account_id = l.account_id",
        "JOIN district ON district.district_id = account.district_id"]


def test_other_errors_are_unchanged():
    assert enrich_error("SELECT 1", "Parser Error: syntax error") == "Parser Error: syntax error"


def test_restricted_columns_are_never_listed():
    sql = "SELECT c.account_id FROM client c"
    msg = enrich_error(sql, execute_sql(sql)["error"])
    assert "birth_date" not in msg


# --- check_values: text filters on values the column never has -----------------------------

def test_value_in_other_column():  # q208 in the fresh test set
    msg = check_values(parse("SELECT AVG(unemployment_1996) FROM district WHERE district_name = 'north Moravia'"))
    assert "district.region" in msg


def test_value_not_in_data_lists_allowed_values():
    msg = check_values(parse("SELECT AVG(l.amount) FROM loan l JOIN disposition d USING (account_id) "
                             "JOIN client c USING (client_id) WHERE c.gender = 'gay'"))
    assert "'F', 'M'" in msg and "does not contain" in msg


def test_wrong_case_is_corrected():
    assert "'gold'" in check_values(parse("SELECT COUNT(*) FROM card WHERE card_type = 'Gold'"))


def test_in_list_is_checked():
    assert "'cancelled'" in check_values(parse("SELECT COUNT(*) FROM loan WHERE status IN ('cancelled', 'running_ok')"))


def test_valid_filters_pass():
    for sql in ["SELECT COUNT(*) FROM client WHERE gender = 'F'",
                "SELECT COUNT(*) FROM district WHERE district_name = 'Kolin'",
                "SELECT COUNT(*) FROM loan l JOIN account a USING (account_id) WHERE l.status = 'running_ok'",
                "WITH x AS (SELECT region FROM district) SELECT COUNT(*) FROM x WHERE region = 'Prague'"]:
        assert check_values(parse(sql)) is None, sql


def test_execute_sql_returns_hint_without_running():
    out = execute_sql("SELECT COUNT(*) FROM client WHERE gender = 'gay'", feedback=True)
    assert "rows" not in out and "not a value of client.gender" in out["error"] and not out.get("blocked")


# --- result_notes: suspicious results ------------------------------------------------------

def test_rate_of_exactly_100_is_flagged():  # q22 / q210
    assert "100" in result_notes({"columns": ["region", "default_rate"], "rows": [["south Moravia", 100.0]]})


def test_all_null_is_flagged():
    assert "NULL" in result_notes({"columns": ["avg"], "rows": [[None]]})


def test_normal_results_have_no_note():
    assert result_notes({"columns": ["region", "default_rate"], "rows": [["north Bohemia", 1.64]]}) is None
    assert result_notes({"columns": ["count_star()"], "rows": [[0]]}) is None


def test_agent_path_adds_result_note():
    out = execute_sql("SELECT AVG(amount) AS avg_amount FROM loan WHERE duration_months = 7", feedback=True)
    assert "NULL" in out["note"]


def test_join_path_never_passes_through_district():  # audit #4: loan -> district -> client was suggested
    assert join_path({"loan": "loan"}, {"client"}) == [
        "JOIN account ON account.account_id = loan.account_id",
        "JOIN disposition ON disposition.account_id = account.account_id",
        "JOIN client ON client.client_id = disposition.client_id"]
    assert join_path({"client": "c"}, {"account"})[0].startswith("JOIN disposition")


def test_reused_alias_picks_the_part_with_the_error():  # audit #4: alias l in the WITH part and the main query
    sql = ("WITH x AS (SELECT l.district_id, AVG(l.amount) AS a FROM loan l GROUP BY 1) "
           "SELECT d.district_name FROM x l JOIN district d ON l.district_id = d.district_id")
    msg = enrich_error(sql, execute_sql(sql)["error"])
    assert "d.district_id" not in msg and "loan(" in msg and "JOIN account" in msg
