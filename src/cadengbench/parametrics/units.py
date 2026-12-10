"""Small, explicit unit system for relation contracts.

The library supports only units that it can normalize deterministically.  It
does not accept compound or inferred units because a contract must fail closed
rather than silently reinterpret dimensional values.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


class UnitError(ValueError):
    """Raised when a value cannot be converted or compared safely."""


@dataclass(frozen=True)
class _UnitDefinition:
    dimension: str
    scale_to_base: float


_UNITS: dict[str, _UnitDefinition] = {
    "1": _UnitDefinition("dimensionless", 1.0),
    "dimensionless": _UnitDefinition("dimensionless", 1.0),
    "mm": _UnitDefinition("length", 1.0),
    "cm": _UnitDefinition("length", 10.0),
    "m": _UnitDefinition("length", 1000.0),
    "um": _UnitDefinition("length", 0.001),
    "in": _UnitDefinition("length", 25.4),
    "ft": _UnitDefinition("length", 304.8),
    "rad": _UnitDefinition("angle", 1.0),
    "deg": _UnitDefinition("angle", math.pi / 180.0),
}


def unit_definition(unit: str) -> _UnitDefinition:
    try:
        return _UNITS[unit]
    except KeyError as exc:
        raise UnitError(f"unsupported unit: {unit!r}") from exc


def dimension_of(unit: str) -> str:
    return unit_definition(unit).dimension


def canonical_unit_for(unit: str) -> str:
    dimension = dimension_of(unit)
    return {"dimensionless": "1", "length": "mm", "angle": "rad"}[dimension]


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str = "1"

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.value)):
            raise UnitError("quantity value must be finite")
        unit_definition(self.unit)

    @property
    def dimension(self) -> str:
        return dimension_of(self.unit)

    def in_unit(self, unit: str) -> "Quantity":
        return convert_quantity(self, unit)

    def canonical(self) -> "Quantity":
        return self.in_unit(canonical_unit_for(self.unit))


def convert_quantity(quantity: Quantity, unit: str) -> Quantity:
    source = unit_definition(quantity.unit)
    destination = unit_definition(unit)
    if source.dimension != destination.dimension:
        raise UnitError(
            f"cannot convert {quantity.unit!r} ({source.dimension}) to "
            f"{unit!r} ({destination.dimension})"
        )
    return Quantity(quantity.value * source.scale_to_base / destination.scale_to_base, unit)


def coerce_quantity(value: Quantity | float | int, unit: str) -> Quantity:
    if isinstance(value, Quantity):
        return value.in_unit(unit)
    if isinstance(value, bool):
        raise UnitError("boolean values are not quantities")
    return Quantity(float(value), unit)


def add_quantities(left: Quantity, right: Quantity, *, unit: str | None = None) -> Quantity:
    target_unit = unit or left.unit
    return Quantity(left.in_unit(target_unit).value + right.in_unit(target_unit).value, target_unit)


def subtract_quantities(left: Quantity, right: Quantity, *, unit: str | None = None) -> Quantity:
    target_unit = unit or left.unit
    return Quantity(left.in_unit(target_unit).value - right.in_unit(target_unit).value, target_unit)


def multiply_quantities(left: Quantity, right: Quantity) -> Quantity:
    if left.dimension == "dimensionless":
        return Quantity(left.value * right.value, right.unit)
    if right.dimension == "dimensionless":
        return Quantity(left.value * right.value, left.unit)
    raise UnitError("multiplication of two dimensional quantities is unsupported")


def divide_quantities(left: Quantity, right: Quantity) -> Quantity:
    if right.value == 0:
        raise UnitError("division by zero")
    if right.dimension == "dimensionless":
        return Quantity(left.value / right.value, left.unit)
    if left.dimension == right.dimension:
        return Quantity(left.canonical().value / right.canonical().value, "1")
    raise UnitError("division resulting in a compound unit is unsupported")


@dataclass(frozen=True)
class Tolerance:
    """Absolute and/or relative comparison tolerance.

    Relative tolerance is a unitless non-negative fraction.  When both are
    set, the larger bound applies, making the policy deterministic.
    """

    absolute: Quantity | None = None
    relative: float | None = None

    def __post_init__(self) -> None:
        if self.absolute is None and self.relative is None:
            raise UnitError("tolerance needs an absolute or relative component")
        if self.absolute is not None and self.absolute.value < 0:
            raise UnitError("absolute tolerance must be non-negative")
        if self.relative is not None:
            if not math.isfinite(float(self.relative)) or self.relative < 0:
                raise UnitError("relative tolerance must be finite and non-negative")

    def allowance(self, reference: Quantity) -> Quantity:
        allowances: list[float] = []
        if self.absolute is not None:
            allowances.append(self.absolute.in_unit(reference.unit).value)
        if self.relative is not None:
            allowances.append(abs(reference.value) * self.relative)
        return Quantity(max(allowances), reference.unit)

    def allows_equal(self, left: Quantity, right: Quantity) -> bool:
        right_in_left = right.in_unit(left.unit)
        return abs(left.value - right_in_left.value) <= self.allowance(left).value
