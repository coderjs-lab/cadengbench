"""Optional Z3 encoding for the safe relation DSL.

Z3 is never imported at package import time.  This keeps the base parametric
contract library usable in dataset-construction environments without an SMT
installation while exposing a precise ``unavailable`` result to callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import importlib
from typing import Any, Mapping

from .relations import (
    BinaryExpression,
    BinaryOperator,
    Comparison,
    ComparisonOperator,
    Expression,
    Literal,
    Relation,
    UnaryExpression,
    UnaryOperator,
    VariableRef,
)
from .units import (
    Quantity,
    UnitError,
    canonical_unit_for,
    coerce_quantity,
    dimension_of,
)


@dataclass(frozen=True)
class Z3Availability:
    available: bool
    reason: str | None = None


class Z3CheckStatus(str, Enum):
    HOLDS = "holds"
    COUNTEREXAMPLE = "counterexample"
    UNKNOWN = "unknown"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


@dataclass(frozen=True)
class Z3CheckResult:
    status: Z3CheckStatus
    availability: Z3Availability
    counterexample: Mapping[str, str] | None = None
    reason: str | None = None

    @property
    def proved(self) -> bool:
        return self.status is Z3CheckStatus.HOLDS


@dataclass(frozen=True)
class Z3Interval:
    """A closed solver interval for a variable in its declared unit."""

    lower: Quantity | None = None
    upper: Quantity | None = None

    def __post_init__(self) -> None:
        if self.lower is not None and self.upper is not None:
            if self.lower.dimension != self.upper.dimension:
                raise UnitError("Z3 interval bounds must have the same dimension")
            if self.lower.canonical().value > self.upper.canonical().value:
                raise UnitError("Z3 interval lower bound exceeds upper bound")


def z3_availability() -> Z3Availability:
    try:
        importlib.import_module("z3")
    except ImportError:
        return Z3Availability(False, "z3-solver is not installed")
    except Exception as exc:  # pragma: no cover - defensive import boundary
        return Z3Availability(False, f"z3 import failed: {type(exc).__name__}: {exc}")
    return Z3Availability(True)


def check_relation_for_counterexample(
    relation: Relation,
    *,
    intervals: Mapping[VariableRef, Z3Interval] | None = None,
    fixed_values: Mapping[VariableRef, Quantity | float | int] | None = None,
) -> Z3CheckResult:
    """Check whether the relation has a counterexample under given bounds.

    An ``holds`` result means the negated relation is unsatisfiable under the
    exact supplied bounds.  It does not infer anything about a wider or
    continuous parameter space that was not encoded.
    """

    availability = z3_availability()
    if not availability.available:
        return Z3CheckResult(
            Z3CheckStatus.UNAVAILABLE, availability, reason=availability.reason
        )

    try:
        z3 = importlib.import_module("z3")
        variables: dict[VariableRef, Any] = {}
        condition = _encode_comparison(z3, relation.comparison, variables)
        solver = z3.Solver()
        for reference, interval in (intervals or {}).items():
            variable = variables.setdefault(reference, z3.Real(reference.token))
            _add_interval_constraints(z3, solver, variable, reference, interval)
        for reference, value in (fixed_values or {}).items():
            variable = variables.setdefault(reference, z3.Real(reference.token))
            quantity = coerce_quantity(value, reference.unit).canonical()
            solver.add(
                variable * _scale_for(reference.unit) == _z3_real(z3, quantity.value)
            )
        solver.add(z3.Not(condition))
        result = solver.check()
        if result == z3.unsat:
            return Z3CheckResult(Z3CheckStatus.HOLDS, availability)
        if result == z3.sat:
            model = solver.model()
            counterexample = {
                reference.token: str(model.eval(variable, model_completion=True))
                for reference, variable in sorted(
                    variables.items(), key=lambda pair: pair[0].token
                )
            }
            return Z3CheckResult(
                Z3CheckStatus.COUNTEREXAMPLE, availability, counterexample
            )
        return Z3CheckResult(Z3CheckStatus.UNKNOWN, availability, reason=str(result))
    except (UnitError, TypeError, ValueError) as exc:
        return Z3CheckResult(Z3CheckStatus.ERROR, availability, reason=str(exc))
    except Exception as exc:  # pragma: no cover - solver implementation boundary
        return Z3CheckResult(
            Z3CheckStatus.ERROR,
            availability,
            reason=f"Z3 encoding failed: {type(exc).__name__}: {exc}",
        )


def _z3_real(z3: Any, value: float) -> Any:
    """Use a decimal string instead of binary float conversion in Z3."""

    return z3.RealVal(format(value, ".17g"))


def _scale_for(unit: str) -> Any:
    canonical = Quantity(1.0, unit).canonical()
    return canonical.value


def _add_interval_constraints(
    z3: Any,
    solver: Any,
    variable: Any,
    reference: VariableRef,
    interval: Z3Interval,
) -> None:
    if interval.lower is not None:
        lower = interval.lower.in_unit(reference.unit)
        solver.add(variable >= _z3_real(z3, lower.value))
    if interval.upper is not None:
        upper = interval.upper.in_unit(reference.unit)
        solver.add(variable <= _z3_real(z3, upper.value))


def _encode_expression(
    z3: Any, expression: Expression, variables: dict[VariableRef, Any]
) -> Any:
    if isinstance(expression, Literal):
        return _z3_real(z3, expression.value.canonical().value)
    if isinstance(expression, VariableRef):
        variable = variables.setdefault(expression, z3.Real(expression.token))
        return variable * _z3_real(z3, _scale_for(expression.unit))
    if isinstance(expression, UnaryExpression):
        operand = _encode_expression(z3, expression.operand, variables)
        if expression.operator is UnaryOperator.NEGATE:
            return -operand
        raise ValueError(f"unsupported unary operator: {expression.operator}")
    if isinstance(expression, BinaryExpression):
        _validate_expression_dimensions(expression)
        left = _encode_expression(z3, expression.left, variables)
        right = _encode_expression(z3, expression.right, variables)
        if expression.operator is BinaryOperator.ADD:
            return left + right
        if expression.operator is BinaryOperator.SUBTRACT:
            return left - right
        if expression.operator is BinaryOperator.MULTIPLY:
            return left * right
        if expression.operator is BinaryOperator.DIVIDE:
            return left / right
        raise ValueError(f"unsupported binary operator: {expression.operator}")
    raise TypeError(f"unsupported expression type: {type(expression).__name__}")


def _encode_comparison(
    z3: Any, comparison: Comparison, variables: dict[VariableRef, Any]
) -> Any:
    _validate_expression_dimensions(comparison.left)
    _validate_expression_dimensions(comparison.right)
    left_unit = _expression_unit(comparison.left)
    right_unit = _expression_unit(comparison.right)
    if dimension_of(left_unit) != dimension_of(right_unit):
        raise UnitError("comparison operands have incompatible dimensions")
    left = _encode_expression(z3, comparison.left, variables)
    right = _encode_expression(z3, comparison.right, variables)
    allowance = 0.0
    if comparison.tolerance is not None:
        # Relative tolerances depend on a symbolic reference and therefore are
        # deliberately rejected from SMT encoding rather than approximated.
        if comparison.tolerance.relative is not None:
            raise UnitError("relative tolerance is not Z3 encodable")
        assert comparison.tolerance.absolute is not None
        allowance = comparison.tolerance.absolute.in_unit(
            canonical_unit_for(left_unit)
        ).value
    tolerance = _z3_real(z3, allowance)
    if comparison.operator is ComparisonOperator.EQUAL:
        return z3.Abs(left - right) <= tolerance
    if comparison.operator is ComparisonOperator.NOT_EQUAL:
        return z3.Abs(left - right) > tolerance
    if comparison.operator is ComparisonOperator.LESS_THAN:
        return left < right
    if comparison.operator is ComparisonOperator.GREATER_THAN:
        return left > right
    if comparison.operator is ComparisonOperator.LESS_EQUAL:
        return left <= right + tolerance
    if comparison.operator is ComparisonOperator.GREATER_EQUAL:
        return left >= right - tolerance
    raise ValueError(f"unsupported comparison operator: {comparison.operator}")


def _expression_unit(expression: Expression) -> str:
    if isinstance(expression, VariableRef):
        return expression.unit
    if isinstance(expression, Literal):
        return expression.value.unit
    if isinstance(expression, UnaryExpression):
        return _expression_unit(expression.operand)
    if isinstance(expression, BinaryExpression):
        left = _expression_unit(expression.left)
        right = _expression_unit(expression.right)
        left_dimension = dimension_of(left)
        right_dimension = dimension_of(right)
        if expression.operator in {BinaryOperator.ADD, BinaryOperator.SUBTRACT}:
            if left_dimension != right_dimension:
                raise UnitError("addition and subtraction require matching dimensions")
            return left
        if expression.operator is BinaryOperator.MULTIPLY:
            if left_dimension == "dimensionless":
                return right
            if right_dimension == "dimensionless":
                return left
            raise UnitError("multiplication of dimensional values is not Z3 encodable")
        if expression.operator is BinaryOperator.DIVIDE:
            if right_dimension == "dimensionless":
                return left
            if left_dimension == right_dimension:
                return "1"
            raise UnitError("division resulting in a compound unit is not Z3 encodable")
    raise TypeError(f"unsupported expression type: {type(expression).__name__}")


def _validate_expression_dimensions(expression: Expression) -> None:
    _expression_unit(expression)
