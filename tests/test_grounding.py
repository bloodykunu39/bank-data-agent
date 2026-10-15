from bank_agent.agent import format_for_model, ungrounded_numbers

CALLS = [{"name": "run_sql", "result": {"columns": ["total", "rate"],
                                        "rows": [[557091319, 0.1114]], "truncated": False}}]


def test_exact_and_comma_formatted_numbers_are_grounded():
    assert ungrounded_numbers("Total was 557,091,319 CZK.", "q", CALLS) == []


def test_dropped_digit_is_flagged():
    assert ungrounded_numbers("Total was 55,709,131 CZK.", "q", CALLS) == ["55,709,131"]


def test_percentage_of_a_fraction_is_grounded():
    assert ungrounded_numbers("The default rate is 11.14%.", "q", CALLS) == []


def test_small_integers_and_numbers_from_the_question_are_ignored():
    assert ungrounded_numbers("The top 3 accounts in 1997 ...", "accounts in 1997", CALLS) == []


def test_invented_number_is_flagged():
    assert ungrounded_numbers("About 4200 loans defaulted.", "q", CALLS) == ["4200"]


def test_large_numbers_are_preformatted_for_the_model():
    out = format_for_model({"columns": ["a", "b", "c", "d"], "rows": [[864695012, 151410.1847, 4074.18, True]]})
    assert out["rows"] == [["864,695,012", "151,410.18", 4074.18, True]]


def test_errors_pass_through_unchanged():
    assert format_for_model({"error": "x"}) == {"error": "x"}
