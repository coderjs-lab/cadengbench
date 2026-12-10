"""Strict JSON adapters for the parametric relation library."""

from __future__ import annotations

from typing import Any, Mapping

from cadengbench.parametrics.relations import (
    BinaryExpression,
    BinaryOperator,
    Comparison,
    ComparisonOperator,
    Expression,
    Literal,
    Relation,
    UnaryExpression,
    UnaryOperator,
    ValueSource,
    ValueState,
    VariableRef,
)
from cadengbench.parametrics.units import Quantity, Tolerance


def quantity_from_json(value: Mapping[str, Any]) -> Quantity:
    if not isinstance(value, Mapping):
        raise ValueError("quantity must be an object")
    return Quantity(float(value["value"]), str(value["unit"]))


def quantity_to_json(value: Quantity) -> dict[str, Any]:
    return {"value": value.value, "unit": value.unit}


def variable_from_json(value: Mapping[str, Any]) -> VariableRef:
    return VariableRef(
        key=str(value["key"]),
        unit=str(value.get("unit", "1")),
        source=ValueSource(str(value.get("source", "parameter"))),
        state=ValueState(str(value.get("state", "current"))),
    )


def variable_to_json(value: VariableRef, *, include_node_type: bool = True) -> dict[str, Any]:
    result = {
        "key": value.key,
        "unit": value.unit,
        "source": value.source.value,
        "state": value.state.value,
    }
    if include_node_type:
        result = {"node_type": "variable", **result}
    return result


def expression_from_json(value: Mapping[str, Any]) -> Expression:
    if not isinstance(value, Mapping):
        raise ValueError("expression must be an object")
    node_type = value.get("node_type")
    if node_type == "variable":
        return variable_from_json(value)
    if node_type == "literal":
        return Literal(Quantity(float(value["value"]), str(value["unit"])))
    if node_type == "unary":
        return UnaryExpression(
            UnaryOperator(str(value["operator"])),
            expression_from_json(_mapping(value["operand"], "operand")),
        )
    if node_type == "binary":
        return BinaryExpression(
            BinaryOperator(str(value["operator"])),
            expression_from_json(_mapping(value["left"], "left")),
            expression_from_json(_mapping(value["right"], "right")),
        )
    raise ValueError(f"unsupported expression node_type: {node_type!r}")


def expression_to_json(value: Expression) -> dict[str, Any]:
    if isinstance(value, VariableRef):
        return variable_to_json(value)
    if isinstance(value, Literal):
        return {
            "node_type": "literal",
            "value": value.value.value,
            "unit": value.value.unit,
        }
    if isinstance(value, UnaryExpression):
        return {
            "node_type": "unary",
            "operator": value.operator.value,
            "operand": expression_to_json(value.operand),
        }
    if isinstance(value, BinaryExpression):
        return {
            "node_type": "binary",
            "operator": value.operator.value,
            "left": expression_to_json(value.left),
            "right": expression_to_json(value.right),
        }
    raise TypeError(f"unsupported expression: {type(value).__name__}")


def relation_from_json(value: Mapping[str, Any]) -> Relation:
    comparison = _mapping(value["comparison"], "comparison")
    tolerance_value = comparison.get("tolerance")
    tolerance = None
    if tolerance_value is not None:
        tolerance_record = _mapping(tolerance_value, "tolerance")
        if tolerance_record["kind"] == "absolute":
            tolerance = Tolerance(
                absolute=Quantity(
                    float(tolerance_record["value"]), str(tolerance_record["unit"])
                )
            )
        elif tolerance_record["kind"] == "relative":
            tolerance = Tolerance(relative=float(tolerance_record["value"]))
        else:
            raise ValueError("unsupported tolerance kind")
    return Relation(
        relation_id=str(value["relation_id"]),
        comparison=Comparison(
            left=expression_from_json(_mapping(comparison["left"], "left")),
            operator=ComparisonOperator(str(comparison["operator"])),
            right=expression_from_json(_mapping(comparison["right"], "right")),
            tolerance=tolerance,
        ),
        hard=bool(value.get("hard", True)),
    )


def relation_to_json(
    value: Relation,
    *,
    relation_kind: str,
    authority: str,
) -> dict[str, Any]:
    tolerance = value.comparison.tolerance
    tolerance_json = None
    if tolerance is not None:
        if tolerance.absolute is not None:
            tolerance_json = {
                "kind": "absolute",
                "value": tolerance.absolute.value,
                "unit": tolerance.absolute.unit,
            }
        elif tolerance.relative is not None:
            tolerance_json = {
                "kind": "relative",
                "value": tolerance.relative,
                "unit": "1",
            }
    return {
        "relation_id": value.relation_id,
        "relation_kind": relation_kind,
        "comparison": {
            "left": expression_to_json(value.comparison.left),
            "operator": value.comparison.operator.value,
            "right": expression_to_json(value.comparison.right),
            "tolerance": tolerance_json,
        },
        "hard": value.hard,
        "authority": authority,
    }


def values_to_json(values: Mapping[str, Quantity | float | int]) -> dict[str, Any]:
    return {
        key: quantity_to_json(value) if isinstance(value, Quantity) else value
        for key, value in sorted(values.items())
    }


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value
