"""Canonical multiview, exact B-Rep HLR, and grounding-mask rendering."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import ItemConfig, PipelineConfig
from .io import read_json, relative_posix, sha256_file, sha256_json, write_json, write_text
from .item import available, artifact_pointer, load_item, save_item


RENDERER_VERSION = "cadengbench-p.occt-hlr-pil-v2"
SVG_NS = "http://www.w3.org/2000/svg"
EXACT_HLR_MAX_BSPLINE_EDGES = 50
CORE_VIEWS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "rear": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "iso_front_right_top": ((1.0, -1.0, 1.0), (0.0, 0.0, 1.0)),
    "iso_rear_left_top": ((-1.0, 1.0, 1.0), (0.0, 0.0, 1.0)),
}


def _unit(value: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(value))
    if length <= 1e-12:
        raise ValueError("Cannot normalize zero vector")
    return value / length


def _camera_basis(
    camera_direction: tuple[float, float, float], up_hint: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera = _unit(np.asarray(camera_direction, dtype=float))
    look = -camera
    up_hint_array = _unit(np.asarray(up_hint, dtype=float))
    right = _unit(np.cross(look, up_hint_array))
    up = _unit(np.cross(right, look))
    return camera, right, up


def _shape_mesh(shape: Any, tolerance: float) -> dict[str, Any]:
    triangles: list[np.ndarray] = []
    face_indices: list[int] = []
    for face_index, face in enumerate(shape.Faces()):
        vertices_raw, triangles_raw = face.tessellate(tolerance)
        vertices = np.asarray(
            [[float(vertex.x), float(vertex.y), float(vertex.z)] for vertex in vertices_raw],
            dtype=float,
        )
        for triangle in triangles_raw:
            triangles.append(vertices[np.asarray(triangle, dtype=int)])
            face_indices.append(face_index)
    if not triangles:
        raise RuntimeError("B-Rep tessellation produced no triangles")
    return {
        "triangles": np.asarray(triangles, dtype=float),
        "face_indices": np.asarray(face_indices, dtype=int),
    }


def _project(
    triangles: np.ndarray,
    camera_direction: tuple[float, float, float],
    up_hint: tuple[float, float, float],
    size: int,
    occupancy: float,
) -> dict[str, Any]:
    camera, right, up = _camera_basis(camera_direction, up_hint)
    points = triangles.reshape(-1, 3)
    center = (points.min(axis=0) + points.max(axis=0)) / 2.0
    centered = triangles - center
    projected = np.stack([centered @ right, centered @ up], axis=-1)
    minimum = projected.reshape(-1, 2).min(axis=0)
    maximum = projected.reshape(-1, 2).max(axis=0)
    extent = np.maximum(maximum - minimum, 1e-9)
    span = float(max(extent))
    pixel_scale = (size * occupancy) / span
    projected_center = (minimum + maximum) / 2.0
    pixels = np.empty_like(projected)
    pixels[..., 0] = (projected[..., 0] - projected_center[0]) * pixel_scale + size / 2.0
    pixels[..., 1] = size / 2.0 - (projected[..., 1] - projected_center[1]) * pixel_scale
    depth = centered.mean(axis=1) @ camera
    normals = np.cross(
        triangles[:, 1, :] - triangles[:, 0, :],
        triangles[:, 2, :] - triangles[:, 0, :],
    )
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals[valid] /= lengths[valid, None]
    world_to_camera = [
        [*right.tolist(), -float(np.dot(right, center))],
        [*up.tolist(), -float(np.dot(up, center))],
        [*camera.tolist(), -float(np.dot(camera, center))],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return {
        "pixels": pixels,
        "depth": depth,
        "normals": normals,
        "camera": camera,
        "right": right,
        "up": up,
        "center": center,
        "orthographic_scale": span / occupancy,
        "pixel_scale": pixel_scale,
        "world_to_camera": world_to_camera,
        "plane_center": np.asarray(
            [float(np.dot(center, right)), float(np.dot(center, up))]
        )
        + projected_center,
    }


def _color_for_id(value: str) -> tuple[int, int, int]:
    digest = bytes.fromhex(sha256_json(value))
    return (32 + digest[0] % 192, 32 + digest[1] % 192, 32 + digest[2] % 192)


def _save_raster_modes(
    mesh: dict[str, Any],
    projection: dict[str, Any],
    face_id_map: dict[int, str],
    feature_by_face: dict[str, str],
    target_dir: Path,
    view_id: str,
    size: int,
) -> tuple[dict[str, Path], dict[str, Any]]:
    target_dir.mkdir(parents=True, exist_ok=True)
    face_palette: dict[str, tuple[int, int, int]] = {}
    feature_palette: dict[str, tuple[int, int, int]] = {}
    paths = {
        "shaded": target_dir / f"{view_id}.shaded.png",
        "silhouette_mask": target_dir / f"{view_id}.silhouette.png",
        "face_id_mask": target_dir / f"{view_id}.face_ids.png",
        "feature_id_mask": target_dir / f"{view_id}.feature_ids.png",
    }
    triangle_face_colors = []
    triangle_feature_colors = []
    for raw_face_index in mesh["face_indices"]:
        face_id = face_id_map[int(raw_face_index)]
        triangle_face_colors.append(face_palette.setdefault(face_id, _color_for_id(face_id)))
        feature_id = feature_by_face.get(face_id)
        if feature_id:
            triangle_feature_colors.append(
                feature_palette.setdefault(feature_id, _color_for_id(feature_id))
            )
        else:
            triangle_feature_colors.append((0, 0, 0))
    _vtk_render(
        mesh["triangles"], projection, paths["shaded"], size, mode="shaded"
    )
    _vtk_render(
        mesh["triangles"], projection, paths["silhouette_mask"], size, mode="silhouette"
    )
    _vtk_render(
        mesh["triangles"],
        projection,
        paths["face_id_mask"],
        size,
        mode="cell_colors",
        cell_colors=triangle_face_colors,
    )
    _vtk_render(
        mesh["triangles"],
        projection,
        paths["feature_id_mask"],
        size,
        mode="cell_colors",
        cell_colors=triangle_feature_colors,
    )
    with Image.open(paths["silhouette_mask"]) as image:
        silhouette = image.convert("L")
    with Image.open(paths["face_id_mask"]) as image:
        face_mask = image.convert("RGB")
    with Image.open(paths["feature_id_mask"]) as image:
        feature_mask = image.convert("RGB")
    visible_face_counts: Counter[str] = Counter()
    reverse_face_palette = {color: face_id for face_id, color in face_palette.items()}
    for count, color in face_mask.getcolors(maxcolors=size * size) or []:
        face_id = reverse_face_palette.get(color)
        if face_id:
            visible_face_counts[face_id] += count
    visible_feature_counts: Counter[str] = Counter()
    reverse_feature_palette = {color: feature_id for feature_id, color in feature_palette.items()}
    for count, color in feature_mask.getcolors(maxcolors=size * size) or []:
        feature_id = reverse_feature_palette.get(color)
        if feature_id:
            visible_feature_counts[feature_id] += count
    occupied = silhouette.getbbox()
    occupied_pixels = sum(count for count, value in silhouette.getcolors() or [] if value != 0)
    quality = {
        "nonblank": occupied is not None and occupied_pixels > 0,
        "occupied_pixel_fraction": round(occupied_pixels / float(size * size), 6),
        "cropped": bool(
            occupied
            and (occupied[0] <= 1 or occupied[1] <= 1 or occupied[2] >= size - 1 or occupied[3] >= size - 1)
        ),
        "visible_face_pixel_counts": dict(sorted(visible_face_counts.items())),
        "visible_feature_pixel_counts": dict(sorted(visible_feature_counts.items())),
        "face_palette": {key: list(value) for key, value in sorted(face_palette.items())},
        "feature_palette": {key: list(value) for key, value in sorted(feature_palette.items())},
        "raster_backend": "VTK_z_buffer_cell_scalar_masks",
    }
    return paths, quality


def _vtk_render(
    triangles: np.ndarray,
    projection: dict[str, Any],
    path: Path,
    size: int,
    *,
    mode: str,
    cell_colors: list[tuple[int, int, int]] | None = None,
) -> None:
    """Render triangles with a real z-buffer and exact per-cell mask colors."""

    import vtk

    points = vtk.vtkPoints()
    cells = vtk.vtkCellArray()
    for triangle in triangles:
        point_ids = []
        for point in triangle:
            point_ids.append(points.InsertNextPoint(*(float(value) for value in point)))
        cell = vtk.vtkTriangle()
        for index, point_id in enumerate(point_ids):
            cell.GetPointIds().SetId(index, point_id)
        cells.InsertNextCell(cell)
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cells)
    mapper_input: Any = polydata
    if mode == "shaded":
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(polydata)
        normals.ComputeCellNormalsOn()
        normals.ComputePointNormalsOff()
        normals.SplittingOff()
        normals.Update()
        mapper_input = normals.GetOutput()
    elif mode == "cell_colors":
        if cell_colors is None or len(cell_colors) != len(triangles):
            raise ValueError("Cell-color raster pass requires one RGB value per triangle")
        colors = vtk.vtkUnsignedCharArray()
        colors.SetName("mask_rgb")
        colors.SetNumberOfComponents(3)
        for color in cell_colors:
            colors.InsertNextTuple3(*color)
        polydata.GetCellData().SetScalars(colors)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(mapper_input)
    if mode == "cell_colors":
        mapper.SetScalarModeToUseCellData()
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
    else:
        mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    property_value = actor.GetProperty()
    if mode == "shaded":
        property_value.SetColor(0.41, 0.60, 0.70)
        property_value.SetAmbient(0.35)
        property_value.SetDiffuse(0.65)
        property_value.SetSpecular(0.08)
        property_value.SetInterpolationToFlat()
    elif mode == "silhouette":
        property_value.SetColor(1.0, 1.0, 1.0)
        property_value.LightingOff()
    else:
        property_value.LightingOff()
        property_value.SetInterpolationToFlat()

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0) if mode == "shaded" else renderer.SetBackground(0.0, 0.0, 0.0)
    renderer.SetUseFXAA(False)
    renderer.AddActor(actor)
    camera = vtk.vtkCamera()
    center = projection["center"]
    camera_direction = projection["camera"]
    points_array = triangles.reshape(-1, 3)
    diagonal = max(float(np.linalg.norm(points_array.max(axis=0) - points_array.min(axis=0))), 1.0)
    distance = diagonal * 4.0
    camera.SetPosition(*(center + camera_direction * distance))
    camera.SetFocalPoint(*center)
    camera.SetViewUp(*projection["up"])
    camera.ParallelProjectionOn()
    camera.SetParallelScale(float(projection["orthographic_scale"]) / 2.0)
    camera.SetClippingRange(max(0.01, distance - diagonal * 2.0), distance + diagonal * 2.0)
    renderer.SetActiveCamera(camera)
    if mode == "shaded":
        light = vtk.vtkLight()
        light.SetLightTypeToSceneLight()
        light_direction = _unit(np.asarray([0.35, -0.45, 1.0], dtype=float))
        light.SetPosition(*(center + light_direction * distance))
        light.SetFocalPoint(*center)
        light.SetIntensity(0.9)
        renderer.AddLight(light)
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(0)
    window.SetAlphaBitPlanes(0)
    window.SetSize(size, size)
    window.AddRenderer(renderer)
    window.Render()
    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.SetInputBufferTypeToRGB()
    capture.ReadFrontBufferOff()
    capture.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputConnection(capture.GetOutputPort())
    writer.Write()
    window.Finalize()


def _save_hlr(
    shape: Any,
    direction: tuple[float, float, float],
    right: np.ndarray,
    plane_center: np.ndarray,
    pixel_scale: float,
    size: int,
    target_dir: Path,
    view_id: str,
    *,
    backend: str,
) -> dict[str, Path]:
    if backend == "exact_occt_brep_hlr":
        visible_svg_text, full_svg_text = _exact_hlr_svgs(
            shape, direction, right, plane_center, pixel_scale, size
        )
    elif backend == "occt_polygonal_hlr":
        visible_svg_text, full_svg_text = _polygonal_hlr_svgs(
            shape, direction, right, plane_center, pixel_scale, size
        )
    else:
        raise ValueError(f"Unsupported HLR backend: {backend}")
    paths = {
        "exact_visible_lines_svg": target_dir / f"{view_id}.hlr_visible.svg",
        "exact_visible_lines_png": target_dir / f"{view_id}.hlr_visible.png",
        "exact_visible_hidden_lines_svg": target_dir / f"{view_id}.hlr_visible_hidden.svg",
        "exact_visible_hidden_lines_png": target_dir / f"{view_id}.hlr_visible_hidden.png",
    }
    write_text(paths["exact_visible_lines_svg"], visible_svg_text)
    write_text(paths["exact_visible_hidden_lines_svg"], full_svg_text)
    _svg_to_png(visible_svg_text, paths["exact_visible_lines_png"], size)
    _svg_to_png(full_svg_text, paths["exact_visible_hidden_lines_png"], size)
    return paths


def _svg_to_png(svg: str, output: Path, size: int) -> None:
    """Rasterize an inspection copy without changing the authoritative SVG."""

    try:
        from PyQt5.QtCore import QByteArray
        from PyQt5.QtGui import QColor, QImage, QPainter
        from PyQt5.QtSvg import QSvgRenderer

        image = QImage(size, size, QImage.Format_ARGB32)
        image.fill(QColor("white"))
        renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        if not renderer.isValid():
            raise RuntimeError("Qt rejected generated HLR SVG")
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()
        if not image.save(str(output), "PNG"):
            raise RuntimeError(f"Qt failed to write {output}")
        return
    except ImportError:
        pass
    try:
        import cairosvg

        cairosvg.svg2png(
            bytestring=svg.encode("utf-8"),
            write_to=str(output),
            output_width=size,
            output_height=size,
        )
    except (ImportError, OSError) as exc:
        raise RuntimeError("PyQt5 or a working CairoSVG installation is required for SVG previews") from exc


def _exact_hlr_svg(
    shape: Any,
    direction: tuple[float, float, float],
    right: np.ndarray,
    plane_center: np.ndarray,
    pixel_scale: float,
    size: int,
    *,
    include_hidden: bool,
) -> str:
    """Run exact OCCT B-Rep HLR and serialize one line-visibility mode."""

    layer_paths = _exact_hlr_layer_paths(shape, direction, right)
    return _serialize_hlr_svg(
        layer_paths,
        plane_center,
        pixel_scale,
        size,
        include_hidden=include_hidden,
    )


def _exact_hlr_svgs(
    shape: Any,
    direction: tuple[float, float, float],
    right: np.ndarray,
    plane_center: np.ndarray,
    pixel_scale: float,
    size: int,
) -> tuple[str, str]:
    """Run exact HLR once and serialize visible-only and full line drawings."""

    layer_paths = _exact_hlr_layer_paths(shape, direction, right)
    visible = _serialize_hlr_svg(
        layer_paths,
        plane_center,
        pixel_scale,
        size,
        include_hidden=False,
    )
    visible_hidden = _serialize_hlr_svg(
        layer_paths,
        plane_center,
        pixel_scale,
        size,
        include_hidden=True,
    )
    return visible, visible_hidden


def _polygonal_hlr_svgs(
    shape: Any,
    direction: tuple[float, float, float],
    right: np.ndarray,
    plane_center: np.ndarray,
    pixel_scale: float,
    size: int,
) -> tuple[str, str]:
    """Serialize bounded OCCT polygonal HLR for spline-heavy outliers."""

    layer_paths = _polygonal_hlr_layer_paths(shape, direction, right)
    visible = _serialize_hlr_svg(
        layer_paths,
        plane_center,
        pixel_scale,
        size,
        include_hidden=False,
    )
    visible_hidden = _serialize_hlr_svg(
        layer_paths,
        plane_center,
        pixel_scale,
        size,
        include_hidden=True,
    )
    return visible, visible_hidden


def _exact_hlr_layer_paths(
    shape: Any,
    direction: tuple[float, float, float],
    right: np.ndarray,
) -> dict[str, list[str]]:
    """Compute exact OCCT B-Rep HLR layers with the raster camera basis."""

    from cadquery.occ_impl.exporters import getSVG

    globals_value = getSVG.__globals__
    HLRBRep_Algo = globals_value["HLRBRep_Algo"]
    HLRAlgo_Projector = globals_value["HLRAlgo_Projector"]
    HLRBRep_HLRToShape = globals_value["HLRBRep_HLRToShape"]
    gp_Ax2 = globals_value["gp_Ax2"]
    gp_Dir = globals_value["gp_Dir"]
    gp_Pnt = globals_value["gp_Pnt"]
    BRepLib = globals_value["BRepLib"]
    Shape = globals_value["Shape"]
    tolerance = globals_value["TOLERANCE"]
    get_paths = globals_value["getPaths"]

    algorithm = HLRBRep_Algo()
    algorithm.Add(shape.wrapped)
    axes = gp_Ax2(
        gp_Pnt(),
        gp_Dir(*(float(value) for value in direction)),
        gp_Dir(*(float(value) for value in right)),
    )
    algorithm.Projector(HLRAlgo_Projector(axes))
    algorithm.Update()
    algorithm.Hide()
    result = HLRBRep_HLRToShape(algorithm)

    layer_methods = {
        "visible-sharp": result.VCompound,
        "visible-smooth": result.Rg1LineVCompound,
        "visible-sewn": result.RgNLineVCompound,
        "visible-outline": result.OutLineVCompound,
        "hidden-sharp": result.HCompound,
        "hidden-smooth": result.Rg1LineHCompound,
        "hidden-sewn": result.RgNLineHCompound,
        "hidden-outline": result.OutLineHCompound,
    }
    layer_paths: dict[str, list[str]] = {}
    for layer_id, method in layer_methods.items():
        wrapped = method()
        if wrapped.IsNull():
            layer_paths[layer_id] = []
            continue
        BRepLib.BuildCurves3d_s(wrapped, tolerance)
        cadquery_shape = Shape(wrapped)
        if layer_id.startswith("hidden"):
            hidden_paths, _ = get_paths([], [cadquery_shape])
            layer_paths[layer_id] = hidden_paths
        else:
            _, visible_paths = get_paths([cadquery_shape], [])
            layer_paths[layer_id] = visible_paths

    return layer_paths


def _polygonal_hlr_layer_paths(
    shape: Any,
    direction: tuple[float, float, float],
    right: np.ndarray,
) -> dict[str, list[str]]:
    """Compute OCCT PolyHLR layers from the shape's existing triangulation."""

    from cadquery.occ_impl.exporters import getSVG
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.HLRBRep import HLRBRep_PolyAlgo, HLRBRep_PolyHLRToShape

    globals_value = getSVG.__globals__
    HLRAlgo_Projector = globals_value["HLRAlgo_Projector"]
    gp_Ax2 = globals_value["gp_Ax2"]
    gp_Dir = globals_value["gp_Dir"]
    gp_Pnt = globals_value["gp_Pnt"]
    BRepLib = globals_value["BRepLib"]
    Shape = globals_value["Shape"]
    tolerance = globals_value["TOLERANCE"]
    get_paths = globals_value["getPaths"]

    bbox = shape.BoundingBox()
    diagonal = math.sqrt(bbox.xlen**2 + bbox.ylen**2 + bbox.zlen**2)
    deflection = max(diagonal / 500.0, 0.03)
    BRepTools.Clean_s(shape.wrapped, True)
    mesher = BRepMesh_IncrementalMesh(
        shape.wrapped,
        deflection,
        False,
        0.5,
        True,
    )
    mesher.Perform()
    if not mesher.IsDone():
        raise RuntimeError("OCCT failed to triangulate shape for polygonal HLR")

    algorithm = HLRBRep_PolyAlgo()
    algorithm.Load(shape.wrapped)
    axes = gp_Ax2(
        gp_Pnt(),
        gp_Dir(*(float(value) for value in direction)),
        gp_Dir(*(float(value) for value in right)),
    )
    algorithm.Projector(HLRAlgo_Projector(axes))
    algorithm.Update()
    result = HLRBRep_PolyHLRToShape()
    result.Update(algorithm)

    layer_methods = {
        "visible-sharp": result.VCompound,
        "visible-smooth": result.Rg1LineVCompound,
        "visible-sewn": result.RgNLineVCompound,
        "visible-outline": result.OutLineVCompound,
        "hidden-sharp": result.HCompound,
        "hidden-smooth": result.Rg1LineHCompound,
        "hidden-sewn": result.RgNLineHCompound,
        "hidden-outline": result.OutLineHCompound,
    }
    layer_paths: dict[str, list[str]] = {}
    for layer_id, method in layer_methods.items():
        wrapped = method()
        if wrapped.IsNull():
            layer_paths[layer_id] = []
            continue
        BRepLib.BuildCurves3d_s(wrapped, tolerance)
        cadquery_shape = Shape(wrapped)
        if layer_id.startswith("hidden"):
            hidden_paths, _ = get_paths([], [cadquery_shape])
            layer_paths[layer_id] = hidden_paths
        else:
            _, visible_paths = get_paths([cadquery_shape], [])
            layer_paths[layer_id] = visible_paths

    return layer_paths


def _hlr_backend(facts: dict[str, Any], rendering_config: dict[str, Any]) -> str:
    """Select a deterministic bounded backend for pathological spline topology."""

    threshold = int(
        rendering_config.get(
            "exact_hlr_max_bspline_edge_count",
            EXACT_HLR_MAX_BSPLINE_EDGES,
        )
    )
    bspline_edges = int((facts.get("edge_type_counts") or {}).get("BSPLINE", 0))
    if bspline_edges > threshold:
        return "occt_polygonal_hlr"
    return "exact_occt_brep_hlr"


def _serialize_hlr_svg(
    layer_paths: dict[str, list[str]],
    plane_center: np.ndarray,
    pixel_scale: float,
    size: int,
    *,
    include_hidden: bool,
) -> str:
    scale = float(pixel_scale)
    stroke_width = 0.85 / scale
    x_translate = size / (2.0 * scale) - float(plane_center[0])
    y_translate = -size / (2.0 * scale) - float(plane_center[1])
    groups = []
    for layer_id, paths in layer_paths.items():
        if layer_id.startswith("hidden") and not include_hidden:
            continue
        style = 'stroke="#8a949d" stroke-dasharray="{0},{0}"'.format(
            4.0 * stroke_width
        ) if layer_id.startswith("hidden") else 'stroke="#17212b"'
        path_text = "\n".join(f'      <path d="{path_value}" />' for path_value in paths)
        groups.append(f'    <g id="{layer_id}" {style}>\n{path_text}\n    </g>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}">\n'
        f'  <g id="hlr-root" transform="scale({scale},-{scale}) '
        f'translate({x_translate},{y_translate})" stroke-width="{stroke_width}" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round">\n'
        + "\n".join(groups)
        + "\n  </g>\n</svg>\n"
    )


def _asset(path: Path, config: PipelineConfig) -> dict[str, Any]:
    record = artifact_pointer(path, config)
    if path.suffix.lower() == ".png":
        with Image.open(path) as image:
            record["width_px"], record["height_px"] = image.size
    return record


def _sheet(
    cells: list[tuple[str, Path]], target: Path, *, columns: int, cell_size: int = 512
) -> None:
    rows = math.ceil(len(cells) / columns)
    label_height = 38
    image = Image.new("RGB", (columns * cell_size, rows * (cell_size + label_height)), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    for index, (label, path) in enumerate(cells):
        column = index % columns
        row = index // columns
        with Image.open(path) as source:
            source = source.convert("RGB")
            source.thumbnail((cell_size - 24, cell_size - 24), Image.Resampling.LANCZOS)
            x = column * cell_size + (cell_size - source.width) // 2
            y = row * (cell_size + label_height) + (cell_size - source.height) // 2
            image.paste(source, (x, y))
        draw.text(
            (column * cell_size + 12, row * (cell_size + label_height) + cell_size + 6),
            label,
            fill=(25, 31, 36),
            font=font,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG", optimize=False)


def _svg_sheet(
    cells: list[tuple[str, Path]], target: Path, *, columns: int, cell_size: int = 512
) -> None:
    """Compose exact per-view SVG trees without rasterizing HLR semantics."""

    ET.register_namespace("", SVG_NS)
    rows = math.ceil(len(cells) / columns)
    label_height = 38
    width = columns * cell_size
    height = rows * (cell_size + label_height)
    root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
            "data-line-semantics": "exact-occt-visible-and-hidden",
        },
    )
    ET.SubElement(
        root,
        f"{{{SVG_NS}}}rect",
        {"x": "0", "y": "0", "width": str(width), "height": str(height), "fill": "white"},
    )
    for index, (label, path) in enumerate(cells):
        column = index % columns
        row = index // columns
        source_root = ET.parse(path).getroot()
        nested = ET.SubElement(
            root,
            f"{{{SVG_NS}}}svg",
            {
                "id": f"view-{label.lower()}",
                "x": str(column * cell_size),
                "y": str(row * (cell_size + label_height)),
                "width": str(cell_size),
                "height": str(cell_size),
                "viewBox": source_root.attrib.get("viewBox", "0 0 1024 1024"),
                "preserveAspectRatio": "xMidYMid meet",
            },
        )
        for child in list(source_root):
            nested.append(deepcopy(child))
        label_element = ET.SubElement(
            root,
            f"{{{SVG_NS}}}text",
            {
                "x": str(column * cell_size + 12),
                "y": str(row * (cell_size + label_height) + cell_size + 26),
                "fill": "#191f24",
                "font-family": "sans-serif",
                "font-size": "20",
            },
        )
        label_element.text = label
    ET.indent(root, space="  ")
    target.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(target, encoding="utf-8", xml_declaration=True)


def _orbit_views(elevation_degrees: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    views = {}
    elevation = math.radians(elevation_degrees)
    for azimuth_degrees in range(0, 360, 45):
        azimuth = math.radians(azimuth_degrees)
        direction = (
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        )
        views[f"orbit_{azimuth_degrees:03d}"] = (direction, (0.0, 0.0, 1.0))
    views["orbit_top"] = CORE_VIEWS["top"]
    views["orbit_bottom"] = CORE_VIEWS["bottom"]
    return views


def render_item(config: PipelineConfig, item: ItemConfig) -> list[Path]:
    import cadquery as cq

    item_root = config.output_root / "items" / item.item_id
    step_path = item_root / "source" / item.canonical_step
    package = load_item(config, item)
    annotation_package = package["multimodal_annotation_package"]
    fact_path = config.repo_root / annotation_package["deterministic_fact_packet"]["artifact"]["path"]
    grounding_path = config.repo_root / annotation_package["feature_grounding"]["artifact"]["path"]
    facts = read_json(fact_path)
    grounding = read_json(grounding_path)
    shape = cq.importers.importStep(str(step_path)).val()
    size = int(config.rendering.get("image_size", 1024))
    occupancy = float(config.rendering.get("target_occupancy_fraction", 0.82))
    bbox = shape.BoundingBox()
    tolerance = max(math.sqrt(bbox.xlen**2 + bbox.ylen**2 + bbox.zlen**2) / 500.0, 0.03)
    mesh = _shape_mesh(shape, tolerance)
    face_id_map = {int(key): value for key, value in facts["raw_face_index_map"].items()}
    feature_by_face = {}
    for feature in grounding["features"]:
        for face_id in feature.get("face_ids") or []:
            feature_by_face[face_id] = feature["feature_id"]
    visual_root = item_root / "visuals" / "v2"
    core_root = visual_root / "core"
    orbit_root = visual_root / "vlm_orbit"
    view_records = []
    output_paths: list[Path] = []
    geometry_hash = sha256_file(step_path)
    hlr_backend = _hlr_backend(facts, config.rendering)
    view_projection_map: dict[str, Any] = {}
    for view_id, (direction, up_hint) in CORE_VIEWS.items():
        projection = _project(mesh["triangles"], direction, up_hint, size, occupancy)
        raster_paths, quality = _save_raster_modes(
            mesh, projection, face_id_map, feature_by_face, core_root, view_id, size
        )
        hlr_paths = _save_hlr(
            shape,
            direction,
            projection["right"],
            projection["plane_center"],
            projection["pixel_scale"],
            size,
            core_root,
            view_id,
            backend=hlr_backend,
        )
        render_modes = {key: _asset(path, config) for key, path in {**raster_paths, **hlr_paths}.items()}
        output_paths.extend(raster_paths.values())
        output_paths.extend(hlr_paths.values())
        visible_face_ids = sorted(quality.pop("visible_face_pixel_counts"))
        visible_feature_ids = sorted(quality.pop("visible_feature_pixel_counts"))
        visible_counts = {
            "faces": quality.pop("face_palette"),
            "features": quality.pop("feature_palette"),
        }
        record = {
            "view_id": view_id,
            "view_role": "core",
            "projection": "orthographic",
            "camera_position_direction": [round(float(value), 8) for value in projection["camera"]],
            "look_direction": [round(float(-value), 8) for value in projection["camera"]],
            "up_vector": [round(float(value), 8) for value in projection["up"]],
            "right_vector": [round(float(value), 8) for value in projection["right"]],
            "world_to_camera": [
                [round(float(value), 8) for value in row] for row in projection["world_to_camera"]
            ],
            "orthographic_scale": round(float(projection["orthographic_scale"]), 8),
            "near_far": [
                round(float(projection["depth"].min()), 8),
                round(float(projection["depth"].max()), 8),
            ],
            "canvas_size": [size, size],
            "target_occupancy_fraction": occupancy,
            "render_modes": {
                **render_modes,
                "depth": {"availability": "unsupported"},
                "surface_normals": {"availability": "unsupported"},
            },
            "visible_face_ids": visible_face_ids,
            "visible_feature_ids": visible_feature_ids,
            "visibility_metadata": visible_counts,
            "geometry_artifact_hash": geometry_hash,
            "quality_checks": quality,
        }
        view_records.append(record)
        view_projection_map[view_id] = {
            "visible_face_ids": visible_face_ids,
            "visible_feature_ids": visible_feature_ids,
        }

    elevation = float(config.rendering.get("orbit_elevation_degrees", 25.0))
    orbit_records = []
    orbit_cells = []
    for view_id, (direction, up_hint) in _orbit_views(elevation).items():
        projection = _project(mesh["triangles"], direction, up_hint, size, occupancy)
        raster_paths, quality = _save_raster_modes(
            mesh, projection, face_id_map, feature_by_face, orbit_root, view_id, size
        )
        # Only shaded orbit frames are retained; masks are generated for quality then removed from the manifest.
        shaded_path = raster_paths["shaded"]
        output_paths.append(shaded_path)
        for key in ("silhouette_mask", "face_id_mask", "feature_id_mask"):
            raster_paths[key].unlink()
        orbit_cells.append((view_id, shaded_path))
        orbit_records.append(
            {
                "view_id": view_id,
                "projection": "orthographic",
                "camera_position_direction": [round(float(value), 8) for value in projection["camera"]],
                "up_vector": [round(float(value), 8) for value in projection["up"]],
                "world_to_camera": [
                    [round(float(value), 8) for value in row]
                    for row in projection["world_to_camera"]
                ],
                "shaded": _asset(shaded_path, config),
                "quality_checks": quality,
            }
        )

    engineering_sheet = visual_root / "engineering_4view_visible_hidden.png"
    engineering_sheet_svg = visual_root / "engineering_4view_visible_hidden.svg"
    core_by_id = {record["view_id"]: record for record in view_records}
    _sheet(
        [
            ("Isometric", config.repo_root / core_by_id["iso_front_right_top"]["render_modes"]["exact_visible_hidden_lines_png"]["path"]),
            ("Top", config.repo_root / core_by_id["top"]["render_modes"]["exact_visible_hidden_lines_png"]["path"]),
            ("Front", config.repo_root / core_by_id["front"]["render_modes"]["exact_visible_hidden_lines_png"]["path"]),
            ("Right", config.repo_root / core_by_id["right"]["render_modes"]["exact_visible_hidden_lines_png"]["path"]),
        ],
        engineering_sheet,
        columns=2,
    )
    _svg_sheet(
        [
            ("Isometric", config.repo_root / core_by_id["iso_front_right_top"]["render_modes"]["exact_visible_hidden_lines_svg"]["path"]),
            ("Top", config.repo_root / core_by_id["top"]["render_modes"]["exact_visible_hidden_lines_svg"]["path"]),
            ("Front", config.repo_root / core_by_id["front"]["render_modes"]["exact_visible_hidden_lines_svg"]["path"]),
            ("Right", config.repo_root / core_by_id["right"]["render_modes"]["exact_visible_hidden_lines_svg"]["path"]),
        ],
        engineering_sheet_svg,
        columns=2,
    )
    orbit_sheet = visual_root / "vlm_orbit_contact_sheet.png"
    _sheet(orbit_cells, orbit_sheet, columns=5, cell_size=320)
    output_paths.extend([engineering_sheet, engineering_sheet_svg, orbit_sheet])
    manifest = {
        "manifest_version": "cadengbench-p.visual-manifest.v1",
        "item_id": item.item_id,
        "renderer_version": RENDERER_VERSION,
        "geometry_artifact": _asset(step_path, config),
        "canonical_frame_ref": "/multimodal_annotation_package/canonical_frame",
        "render_policy": {
            "projection": "orthographic",
            "background": "white",
            "texture": "none",
            "lighting": "fixed_world_direction",
            "tessellation_tolerance": round(tolerance, 8),
            "exact_line_method": (
                "OpenCASCADE_HLR_via_CadQuery_getSVG"
                if hlr_backend == "exact_occt_brep_hlr"
                else "OpenCASCADE_PolyHLR_fallback"
            ),
            "source_axes_preserved": True,
        },
        "core_views": view_records,
        "vlm_view_bundle": {
            "orbit_elevation_degrees": elevation,
            "views": orbit_records,
            "contact_sheet": _asset(orbit_sheet, config),
        },
        "engineering_sheet": {
            "raster": _asset(engineering_sheet, config),
            "vector": _asset(engineering_sheet_svg, config),
            "view_ids": ["iso_front_right_top", "top", "front", "right"],
            "line_semantics": (
                "exact_occt_visible_and_hidden"
                if hlr_backend == "exact_occt_brep_hlr"
                else "occt_polygonal_visible_and_hidden"
            ),
        },
        "quality_summary": {
            "all_core_nonblank": all(record["quality_checks"]["nonblank"] for record in view_records),
            "all_core_uncropped": all(not record["quality_checks"]["cropped"] for record in view_records),
            "geometry_hash_consistent": all(
                record["geometry_artifact_hash"] == geometry_hash for record in view_records
            ),
        },
    }
    manifest_path = visual_root / "visual_manifest.json"
    write_json(manifest_path, manifest)
    output_paths.append(manifest_path)

    grounding["view_projection_map"] = view_projection_map
    for feature in grounding["features"]:
        feature["visible_in_views"] = sorted(
            view_id
            for view_id, projection_map in view_projection_map.items()
            if feature["feature_id"] in projection_map["visible_feature_ids"]
        )
    write_json(grounding_path, grounding)
    output_paths.append(grounding_path)
    package = load_item(config, item)
    annotation_package = package["multimodal_annotation_package"]
    annotation_package["visual_asset_manifest"] = available(
        manifest, "D1_deterministic_geometry", [relative_posix(step_path, config.repo_root)]
    )
    annotation_package["visual_asset_manifest"]["artifact"] = artifact_pointer(manifest_path, config)
    annotation_package["feature_grounding"] = available(
        grounding, "D1_deterministic_geometry", [relative_posix(grounding_path, config.repo_root)]
    )
    annotation_package["feature_grounding"]["artifact"] = artifact_pointer(grounding_path, config)
    item_json = save_item(config, item, package)
    output_paths.append(item_json)
    return output_paths
