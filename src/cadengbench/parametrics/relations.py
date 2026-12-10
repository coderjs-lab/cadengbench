"""Safe expression-tree relation DSL and deterministic evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, TypeAlias

from .units import (
    Quantity,
    Tolerance,
    UnitError,
    add_quantities,
    coerce_quantity,
    divide_quantities,
    multiply_quantities,
    subtract_quantities,
)


class ValueSource(str, Enum):
    PARAMETER = "parameter"
    GEOMETRY = "geometry"


class ValueState(str, Enum):
    CURRENT = "current"
    BASELINE = "baseline"


@dataclass(frozen=True)
class VariableRef:
    """A typed reference into an explicit parameter or geometry map."""

    key: str
    unit: str = "1"
    source: ValueSource = ValueSource.PARAMETER
    state: ValueState = ValueState.CURRENT

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError("variable reference key must not be empty")
        # Quantity construction validates the unit without admitting a value.
        Quantity(0.0, self.unit)

    @property
    def token(self) -> str:
        return f"{self.state.value}:{self.source.value}:{self.key}"


@dataclass(frozen=True)
class Literal:
    value: Quantity


class UnaryOperator(str, Enum):
    NEGATE = "negate"


@dataclass(frozen=True)
class UnaryExpression:
    operator: UnaryOperator
    operand: "Expression"


class BinaryOperator(str, Enum):
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"


@dataclass(frozen=True)
class BinaryExpression:
    operator: BinaryOperator
    left: "Expression"
    right: "Expression"


Expression: TypeAlias = VariableRef | Literal | UnaryExpression | BinaryExpression


@dataclass(frozen=True)
class EvaluationContext:
    """Typed source maps used by relation and predicate evaluation.

    Plain numeric map values are interpreted in the unit declared by their
    ``VariableRef``.  Supplying a ``Quantity`` is preferred when source units
    are not already canonical.
    """

    parameters: Mapping[str, Quantity | float | int]
    geometry: Mapping[str, Quantity | float | int] = field(default_factory=dict)
    baseline_parameters: Mapping[str, Quantity | float | int] = field(default_factory=dict)
    baseline_geometry: Mapping[str, Quantity | float | int] = field(default_factory=dict)

    def resolve(self, reference: VariableRef) -> Quantity:
        if reference.state is ValueState.CURRENT:
            source_map = (
                self.parameters
                if reference.source is ValueSource.PARAMETER
                else self.geometry
            )
        else:
            source_map = (
                self.baseline_parameters
                if reference.source is ValueSource.PARAMETER
                else self.baseline_geometry
            )
        try:
            return coerce_quantity(source_map[reference.key], reference.unit)
        except KeyError as exc:
            raise KeyError(f"missing {reference.token}") from exc


class ExpressionStatus(str, Enum):
    VALUE = "value"
    MISSING = "missing"
    ERROR = "error"


@dataclass(frozen=True)
class ExpressionResult:
    status: ExpressionStatus
    value: Quantity | None
    reason: str | None = None

    @property
    def available(self) -> bool:
        return self.status is ExpressionStatus.VALUE and self.value is not None


def evaluate_expression(expression: Expression, context: EvaluationContext) -> ExpressionResult:
    """Evaluate an expression tree without executing arbitrary code."""

    try:
        return ExpressionResult(ExpressionStatus.VALUE, _evaluate_expression(expression, context))
    except KeyError as exc:
        return ExpressionResult(ExpressionStatus.MISSING, None, str(exc))
    except (UnitError, TypeError, ValueError) as exc:
        return ExpressionResult(ExpressionStatus.ERROR, None, str(exc))


def _evaluate_expression(expression: Expression, context: EvaluationContext) -> Quantity:
    if isinstance(expression, VariableRef):
        return context.resolve(expression)
    if isinstance(expression, Literal):
        return expression.value
    if isinstance(expression, UnaryExpression):
        operand = _evaluate_expression(expression.operand, context)
        if expression.operator is UnaryOperator.NEGATE:
            return Quantity(-operand.value, operand.unit)
        raise ValueError(f"unsupported unary operator: {expression.operator}")
    if isinstance(expression, BinaryExpression):
        left = _evaluate_expression(expression.left, context)
        right = _evaluate_expression(expression.right, context)
        if expression.operator is BinaryOperator.ADD:
            return add_quantities(left, right)
        if expression.operator is BinaryOperator.SUBTRACT:
            return subtract_quantities(left, right)
        if expression.operator is BinaryOperator.MULTIPLY:
            return multiply_quantities(left, right)
        if expression.operator is BinaryOperator.DIVIDE:
            return divide_quantities(left, right)
        raise ValueError(f"unsupported binary operator: {expression.operator}")
    raise TypeError(f"unsupported expression type: {type(expression).__name__}")


class ComparisonOperator(str, Enum):
    EQUAL = "equal"
    NOT_EQUAL = "not_equal"
    LESS_THAN = "less_than"
    LESS_EQUAL = "less_equal"
    GREATER_THAN = "greater_than"
    GREATER_EQUAL = "greater_equal"


@dataclass(frozen=True)
class Comparison:
    left: Expression
    operator: ComparisonOperator
    right: Expression
    tolerance: Tolerance | None = None


@dataclass(frozen=True)
class Relation:
    relation_id: str
    comparison: Comparison
    hard: bool = True

    def __post_init__(self) -> None:
        if not self.relation_id.strip():
            raise ValueError("relation_id must not be empty")


class RelationStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    MISSING = "missing"
    ERROR = "error"


@dataclass(frozen=True)
class RelationResult:
    relation_id: str
    status: RelationStatus
    left: Quantity | None = None
    right: Quantity | None = None
    reason: str | None = None

    @property
    def passed(self) -> bool:
        return self.status is RelationStatus.PASS


def evaluate_relation(relation: Relation, context: EvaluationContext) -> RelationResult:
    left = evaluate_expression(relation.comparison.left, context)
    right = evaluate_expression(relation.comparison.right, context)
    if left.status is ExpressionStatus.MISSING or right.status is ExpressionStatus.MISSING:
        return RelationResult(
            relation.relation_id,
            RelationStatus.MISSING,
            left.value,
            right.value,
            left.reason or right.reason,
        )
    if not left.available or not right.available:
        return RelationResult(
            relation.relation_id,
            RelationStatus.ERROR,
            left.value,
            right.value,
            left.reason or right.reason,
        )
    try:
        passed = _compare(left.value, relation.comparison, right.value)
    except UnitError as exc:
        return RelationResult(relation.relation_id, RelationStatus.ERROR, left.value, right.value, str(exc))
    return RelationResult(
        relation.relation_id,
        RelationStatus.PASS if passed else RelationStatus.FAIL,
        left.value,
        right.value,
    )


def _compare(left: Quantity, comparison: Comparison, right: Quantity) -> bool:
    right_in_left = right.in_unit(left.unit)
    tolerance = comparison.tolerance
    allowance = tolerance.allowance(left).value if tolerance else 0.0
    if comparison.operator is ComparisonOperator.EQUAL:
        return abs(left.value - right_in_left.value) <= allowance
    if comparison.operator is ComparisonOperator.NOT_EQUAL:
        return abs(left.value - right_in_left.value) > allowance
    if comparison.operator is ComparisonOperator.LESS_THAN:
        return left.value < right_in_left.value
    if comparison.operator is ComparisonOperator.GREATER_THAN:
        return left.value > right_in_left.value
    if comparison.operator is ComparisonOperator.LESS_EQUAL:
        return left.value <= right_in_left.value + allowance
    if comparison.operator is ComparisonOperator.GREATER_EQUAL:
        return left.value + allowance >= right_in_left.value
    raise UnitError(f"unsupported comparison operator: {comparison.operator}")


def expression_variables(expression: Expression) -> tuple[VariableRef, ...]:
    if isinstance(expression, VariableRef):
        return (expression,)
    if isinstance(expression, Literal):
        return ()
    if isinstance(expression, UnaryExpression):
        return expression_variables(expression.operand)
    if isinstance(expression, BinaryExpression):
        return expression_variables(expression.left) + expression_variables(expression.right)
    raise TypeError(f"unsupported expression type: {type(expression).__name__}")


def relation_variables(relation: Relation) -> tuple[VariableRef, ...]:
    return expression_variables(relation.comparison.left) + expression_variables(
        relation.comparison.right
    )
