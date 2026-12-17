import ast
import math
import operator
from typing import Any


class CalculationError(ValueError):
    """Raised when a mathematical expression cannot be safely evaluated."""


_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def pct_change(old_value: float, new_value: float) -> float:
    """Percentage change from old_value to new_value."""
    if old_value == 0:
        raise CalculationError("Cannot compute percentage change when old_value is zero.")
    return ((new_value - old_value) / old_value) * 100.0


def cagr(start_value: float, end_value: float, periods: float) -> float:
    """Compound annual growth rate (%) across periods."""
    if start_value <= 0 or end_value < 0 or periods <= 0:
        raise CalculationError("CAGR requires positive start_value, non-negative end_value, and periods > 0.")
    return ((end_value / start_value) ** (1.0 / periods) - 1.0) * 100.0


def _safe_round(value: float, ndigits: float = 0) -> float:
    """Round value to ndigits decimal places, validating integer precision."""
    if int(ndigits) != ndigits:
        raise CalculationError("round() precision must be an integer.")
    n = int(ndigits)
    return float(round(value)) if n == 0 else float(round(value, n))


def _coerce_seq(values: tuple[Any, ...]) -> list[float]:
    if len(values) == 1 and isinstance(values[0], (list, tuple)):
        seq = list(values[0])
    else:
        seq = list(values)
    if not seq:
        raise CalculationError("Aggregation function requires at least one value.")
    return [float(x) for x in seq]


def avg(*values: float) -> float:
    seq = _coerce_seq(values)
    return sum(seq) / len(seq)


def _safe_sum(*values: float) -> float:
    return sum(_coerce_seq(values))


def _safe_min(*values: float) -> float:
    return min(_coerce_seq(values))


def _safe_max(*values: float) -> float:
    return max(_coerce_seq(values))


_SAFE_FUNCS = {
    "abs": abs,
    "round": _safe_round,
    "min": _safe_min,
    "max": _safe_max,
    "sum": _safe_sum,
    "avg": avg,
    "sqrt": math.sqrt,
    "pct_change": pct_change,
    "cagr": cagr,
}


def _eval_node(node: ast.AST, variables: dict[str, float]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise CalculationError(f"Unsupported constant: {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in variables:
            return float(variables[node.id])
        raise CalculationError(f"Unknown variable: {node.id}")
    if isinstance(node, ast.List):
        return [_eval_node(elt, variables) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(elt, variables) for elt in node.elts)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand, variables))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left, variables)
        right = _eval_node(node.right, variables)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalculationError("Division by zero.")
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise CalculationError("Exponent magnitude exceeds safe limit.")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise CalculationError("Unsupported function call.")
        if node.keywords:
            raise CalculationError("Keyword arguments are not supported in expressions.")
        args = [_eval_node(arg, variables) for arg in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    raise CalculationError(f"Unsupported syntax in expression: {type(node).__name__}")


def evaluate_expression(
    expression: str,
    variables: dict[str, float] | None = None,
    precision: int = 4,
) -> float:
    """Safely evaluate a mathematical expression using AST whitelisting."""
    if not expression or not expression.strip():
        raise CalculationError("Expression cannot be empty.")
    safe_vars: dict[str, float] = {}
    for k, v in (variables or {}).items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise CalculationError(f"Variable '{k}' must be numeric.")
        safe_vars[k] = float(v)

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"Invalid mathematical syntax: {exc.msg}") from exc

    result = _eval_node(tree, safe_vars)
    if not isinstance(result, (int, float)):
        raise CalculationError("Expression did not evaluate to a scalar number.")
    if math.isnan(result) or math.isinf(result):
        raise CalculationError("Result is not a finite number.")
    return round(float(result), precision)
