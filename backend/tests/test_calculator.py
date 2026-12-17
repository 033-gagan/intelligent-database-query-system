import pytest

from app.services.calculator import CalculationError, evaluate_expression


def test_calculator_basic_and_financial_functions():
    assert evaluate_expression("1500 - 1200") == 300.0
    assert evaluate_expression("pct_change(1200, 1500)") == 25.0
    assert evaluate_expression("cagr(100, 121, 2)") == 10.0
    assert evaluate_expression("avg([10, 20, 30])") == 20.0
    assert evaluate_expression("round(1.23456, 2)") == 1.23
    assert evaluate_expression("round(1.6, 0)") == 2.0
    assert evaluate_expression("sum(10, 20, 30)") == 60.0
    assert evaluate_expression("min(5, 2, 9)") == 2.0
    assert evaluate_expression("max(5, 2, 9)") == 9.0
    assert evaluate_expression("(rev_q2 - rev_q1) / rev_q1 * 100", {"rev_q1": 1200, "rev_q2": 1500}) == 25.0


def test_calculator_blocks_division_by_zero_and_unsafe_code():
    with pytest.raises(CalculationError):
        evaluate_expression("10 / 0")

    with pytest.raises(CalculationError):
        evaluate_expression("round(1.23, 1.5)")

    with pytest.raises(CalculationError):
        evaluate_expression("__import__('os').system('echo hacked')")

    with pytest.raises(CalculationError):
        evaluate_expression("(lambda x: x)(5)")
