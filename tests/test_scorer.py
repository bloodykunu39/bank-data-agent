"""The evaluation scorer (eval/run_eval.py): it changed several times, so it is pinned here."""
from eval.run_eval import result_matches, tie_at_top


def res(*rows):
    return {"columns": list(range(len(rows[0]))) if rows else [], "rows": [list(r) for r in rows]}


def test_row_order_and_rounding_are_ignored():
    assert result_matches([("a", 1.004), ("b", 2)], res(["b", 2.0], ["a", 1.0]))


def test_extra_columns_are_allowed():
    assert result_matches([("Prague",)], res(["Prague", 554]))


def test_month_matches_only_the_first_day():  # dev q27
    assert result_matches([("1998-01",)], res(["1998-01-01T00:00:00"]))
    assert not result_matches([("1998-01",)], res(["1998-01-15"]))


def test_other_layout_counts_as_wrong():  # audit #1: labels cannot be checked
    assert not result_matches([("F", 41), ("M", 35)], res([41, 35]))


def test_tie_with_different_answers_is_a_coin_flip():  # test4 q517
    sql = ("SELECT statement_frequency, 1.0 AS share FROM account GROUP BY statement_frequency "
           "ORDER BY share DESC LIMIT 1")
    assert tie_at_top(sql, [("weekly",)])


def test_tie_with_the_same_answer_is_not_a_coin_flip():  # test5 q711: same maximum on several dates
    sql = ("SELECT MAX(amount) AS m, trans_date FROM transactions WHERE operation = 'card_withdrawal' "
           "GROUP BY trans_date ORDER BY m DESC LIMIT 1")
    assert not tie_at_top(sql, [(8000,)])
    assert not tie_at_top("SELECT opened_date FROM account ORDER BY opened_date LIMIT 1")


def test_no_tie_and_positional_order():
    assert not tie_at_top("SELECT region, COUNT(*) FROM account JOIN district USING (district_id) "
                          "GROUP BY 1 ORDER BY 2 DESC LIMIT 1")
    assert not tie_at_top("SELECT COUNT(*) FROM loan")
