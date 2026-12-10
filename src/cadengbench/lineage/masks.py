"""PIL-based palette, hash, and visible-label coverage audits."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from PIL import Image


Color = tuple[int, int, int] | tuple[int, int, int, int]


def _color(value: Any) -> Color:
    if not isinstance(value, (list, tuple)) or len(value) not in {3, 4}:
        raise ValueError("mask colors must be RGB or RGBA sequences")
    if any(isinstance(item, bool) or not isinstance(item, int) or not 0 <= item <= 255 for item in value):
        raise ValueError("mask color channels must be integers in [0, 255]")
    return tuple(value)  # type: ignore[return-value]


def normalize_palette(palette: Mapping[str, Any] | Mapping[Color, str]) -> dict[str, Color]:
    """Normalize either ``label -> color`` or ``color -> label`` palette input."""

    result: dict[str, Color] = {}
    for key, value in palette.items():
        if isinstance(key, str):
            label, color = key, _color(value)
        else:
            color, label = _color(key), value
            if not isinstance(label, str) or not label:
                raise ValueError("palette labels must be non-empty strings")
        if label in result and result[label] != color:
            raise ValueError(f"palette label has multiple colors: {label}")
        result[label] = color
    return dict(sorted(result.items()))


def _palette_hash(palette: Mapping[str, Color]) -> str:
    encoded = json.dumps(
        {label: list(color) for label, color in sorted(palette.items())},
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _rgba(color: Color) -> tuple[int, int, int, int]:
    return (*color, 255) if len(color) == 3 else color


def classify_blank_mask(
    *,
    has_visible_label: bool,
    expected_labels: set[str],
    applicability: str,
) -> str:
    """Classify a blank mask explicitly as ``not_applicable`` or ``unresolved``."""

    if has_visible_label:
        return "available"
    if applicability == "not_applicable" or not expected_labels and applicability == "declared_empty":
        return "not_applicable"
    if applicability not in {"applicable", "unknown", "not_applicable", "declared_empty"}:
        raise ValueError(f"unsupported mask applicability: {applicability}")
    return "unresolved"


def audit_mask_coverage(
    image: Image.Image | str | Path,
    *,
    palette: Mapping[str, Any] | Mapping[Color, str],
    expected_labels: set[str] | list[str] | tuple[str, ...],
    background: Color = (0, 0, 0, 0),
    applicability: str = "applicable",
) -> dict[str, Any]:
    """Audit visible label coverage and preserve exact image/palette identity."""

    normalized_palette = normalize_palette(palette)
    expected = sorted(set(expected_labels))
    unknown_expected = sorted(set(expected) - set(normalized_palette))
    opened_here = not isinstance(image, Image.Image)
    source_name = str(image) if opened_here else None
    if opened_here:
        with Image.open(image) as opened:
            return _audit_open_image(
                opened, normalized_palette, expected, unknown_expected, background, applicability, source_name
            )
    return _audit_open_image(
        image, normalized_palette, expected, unknown_expected, background, applicability, source_name
    )


def _audit_open_image(
    image: Image.Image,
    palette: dict[str, Color],
    expected: list[str],
    unknown_expected: list[str],
    background: Color,
    applicability: str,
    source_name: str | None,
) -> dict[str, Any]:
    converted = image.convert("RGBA")
    pixels = list(converted.getdata())
    counts = Counter(pixels)
    color_to_label = {_rgba(color): label for label, color in palette.items()}
    background_color = _color(background)
    if len(background_color) == 3:
        background_rgba = (*background_color, 255)
    else:
        background_rgba = background_color
    label_counts = {
        label: counts[_rgba(color)] if _rgba(color) != background_rgba else 0
        for label, color in palette.items()
    }
    visible_labels = sorted(label for label, count in label_counts.items() if count > 0)
    known_visible = set(visible_labels) & set(expected)
    has_visible_label = bool(visible_labels)
    blank_classification = classify_blank_mask(
        has_visible_label=has_visible_label,
        expected_labels=set(expected),
        applicability=applicability,
    )
    observed_colors = [list(color) for color in sorted(counts)]
    unknown_colors = [
        list(color)
        for color in sorted(color for color in counts if color not in color_to_label)
    ]
    pixel_bytes = converted.tobytes()
    return {
        "status": blank_classification,
        "blank_classification": blank_classification if not has_visible_label else None,
        "source": source_name,
        "mode": image.mode,
        "size": list(image.size),
        "image_sha256": hashlib.sha256(pixel_bytes).hexdigest(),
        "palette_hash": _palette_hash(palette),
        "palette": {label: list(color) for label, color in palette.items()},
        "expected_labels": expected,
        "visible_labels": visible_labels,
        "covered_expected_labels": sorted(known_visible),
        "missing_expected_labels": sorted(set(expected) - known_visible),
        "unknown_expected_labels": unknown_expected,
        "observed_colors": observed_colors,
        "unknown_colors": unknown_colors,
        "label_pixel_counts": dict(sorted(label_counts.items())),
        "background": list(background_rgba),
        "coverage": len(known_visible) / len(expected) if expected else None,
        "visible_label_coverage": len(known_visible) / len(expected) if expected else None,
        "mask_sha256": hashlib.sha256(pixel_bytes).hexdigest(),
        "visible_pixel_count": sum(label_counts.values()),
        "total_pixel_count": len(pixels),
    }
