"""
Headless Blender QA & 4-angle renderer for We3DAnything.

Usage (single file or folder of .glb/.obj files):
    blender --background --python blender_tools/inspect_and_render.py -- \
        --input data/outputs/meshes \
        --output data/outputs/blender_qa \
        --resolution 512 \
        --samples 16
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []

    parser = argparse.ArgumentParser(description="Inspect and render 3D meshes in headless Blender.")
    parser.add_argument("--input", type=Path, required=True, help="Path to a .glb/.obj file or a folder of meshes.")
    parser.add_argument("--output", type=Path, required=True, help="Output folder for PNG renders and blender_qa.csv.")
    parser.add_argument("--resolution", type=int, default=512, help="Per-view render resolution (default: 512).")
    parser.add_argument("--samples", type=int, default=16, help="Cycles CPU samples per view (default: 16).")
    parser.add_argument("--elevation", type=float, default=22.0, help="Camera elevation angle in degrees (default: 22).")
    parser.add_argument("--distance", type=float, default=3.0, help="Camera distance from normalized unit object.")
    parser.add_argument("--keep-individual", action="store_true", help="Keep individual angle PNGs alongside 2x2 grid.")
    parser.add_argument(
        "--engine",
        type=str,
        choices=["CYCLES", "EEVEE"],
        default="CYCLES",
        help="Render engine. CYCLES (CPU) is safest for headless laptops.",
    )
    return parser.parse_args(argv)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_mesh_file(filepath: Path) -> list[bpy.types.Object]:
    ext = filepath.suffix.lower()
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(filepath))
        else:
            bpy.ops.import_scene.obj(filepath=str(filepath))
    else:
        raise ValueError(f"Unsupported mesh format: {ext}")

    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def ensure_renderable_material(obj: bpy.types.Object) -> None:
    """Ensure untextured or vertex-color-only meshes render cleanly in Cycles/EEVEE."""
    mesh = obj.data
    if len(mesh.materials) > 0:
        return

    mat = bpy.data.materials.new(name=f"{obj.name}_AutoMat")
    if mat.node_tree is None:
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    if bsdf is not None:
        bsdf.inputs["Roughness"].default_value = 0.65
        if len(mesh.color_attributes) > 0:
            attr_node = nodes.new(type="ShaderNodeAttribute")
            attr_node.attribute_name = mesh.color_attributes[0].name
            links.new(attr_node.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            # Neutral clay fallback for untextured shape models (e.g., Hunyuan3D shape-only)
            bsdf.inputs["Base Color"].default_value = (0.72, 0.72, 0.74, 1.0)

    mesh.materials.append(mat)


def inspect_meshes(mesh_objs: list[bpy.types.Object]) -> dict:
    """Measure raw polycount, world bounding box, UV/color flags, and manifold integrity."""
    total_verts = 0
    total_faces = 0
    total_tris = 0
    non_manifold_edges = 0
    boundary_edges = 0
    loose_verts = 0
    has_uvs = False
    has_vertex_colors = False

    min_corner = Vector((float("inf"), float("inf"), float("inf")))
    max_corner = Vector((float("-inf"), float("-inf"), float("-inf")))

    depsgraph = bpy.context.evaluated_depsgraph_get()

    for obj in mesh_objs:
        mesh = obj.data
        total_verts += len(mesh.vertices)
        total_faces += len(mesh.polygons)
        total_tris += sum(max(len(p.vertices) - 2, 1) for p in mesh.polygons)

        if len(mesh.uv_layers) > 0:
            has_uvs = True
        if len(mesh.color_attributes) > 0:
            has_vertex_colors = True

        # World-space bounding box
        eval_obj = obj.evaluated_get(depsgraph)
        for corner in eval_obj.bound_box:
            world_pt = eval_obj.matrix_world @ Vector(corner)
            min_corner.x = min(min_corner.x, world_pt.x)
            min_corner.y = min(min_corner.y, world_pt.y)
            min_corner.z = min(min_corner.z, world_pt.z)
            max_corner.x = max(max_corner.x, world_pt.x)
            max_corner.y = max(max_corner.y, world_pt.y)
            max_corner.z = max(max_corner.z, world_pt.z)

        # Topology & manifold checks via bmesh
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()

        non_manifold_edges += sum(1 for e in bm.edges if not e.is_manifold)
        boundary_edges += sum(1 for e in bm.edges if e.is_boundary)
        loose_verts += sum(1 for v in bm.verts if len(v.link_edges) == 0)
        bm.free()

    dims = max_corner - min_corner
    center = (min_corner + max_corner) * 0.5

    return {
        "mesh_objects": len(mesh_objs),
        "vertices": total_verts,
        "faces": total_faces,
        "triangles": total_tris,
        "bbox_x": round(dims.x, 4),
        "bbox_y": round(dims.y, 4),
        "bbox_z": round(dims.z, 4),
        "non_manifold_edges": non_manifold_edges,
        "boundary_edges": boundary_edges,
        "loose_verts": loose_verts,
        "is_watertight": (total_faces > 0 and non_manifold_edges == 0 and boundary_edges == 0),
        "has_uvs": has_uvs,
        "has_vertex_colors": has_vertex_colors,
        "_center": center,
        "_max_dim": max(dims.x, dims.y, dims.z, 1e-6),
    }


def normalize_for_render(mesh_objs: list[bpy.types.Object], center: Vector, max_dim: float) -> None:
    """Center imported objects at origin and scale max dimension to 2.0 units for consistent framing."""
    pivot = bpy.data.objects.new("NormalizePivot", None)
    bpy.context.scene.collection.objects.link(pivot)
    pivot.location = center

    # Parent root objects (those without a parent) to the pivot
    roots = set()
    for obj in mesh_objs:
        root = obj
        while root.parent is not None:
            root = root.parent
        roots.add(root)

    for root in roots:
        mat_world = root.matrix_world.copy()
        root.parent = pivot
        root.matrix_parent_inverse = pivot.matrix_world.inverted()
        root.matrix_world = mat_world

    scale_factor = 2.0 / max_dim
    pivot.scale = (scale_factor, scale_factor, scale_factor)
    pivot.location = (0.0, 0.0, 0.0)


def setup_render_environment(engine: str, resolution: int, samples: int) -> bpy.types.Object:
    scene = bpy.context.scene

    # Configure render engine with Blender 4.x / 5.x compatibility
    if engine == "EEVEE":
        available = {e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items}
        scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in available else "BLENDER_EEVEE"
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_denoising = False

    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    # Neutral light-gray studio world
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.42, 0.42, 0.45, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    # 3-point soft directional lights
    light_specs = [
        ("KeyLight", (4.0, -4.0, 5.0), 2.2),
        ("FillLight", (-4.0, -3.0, 2.5), 1.0),
        ("RimLight", (0.0, 5.0, 4.0), 1.4),
    ]
    for name, loc, energy in light_specs:
        light_data = bpy.data.lights.new(name=name, type="SUN")
        light_data.energy = energy
        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        scene.collection.objects.link(light_obj)
        light_obj.location = Vector(loc)
        direction = Vector((0.0, 0.0, 0.0)) - light_obj.location
        light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # Camera
    cam_data = bpy.data.cameras.new("QACamera")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("QACamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def render_four_angles(
    cam_obj: bpy.types.Object,
    stem: str,
    out_dir: Path,
    distance: float,
    elevation_deg: float,
    keep_individual: bool,
) -> Path:
    """Render Front (0), Right (90), Back (180), Left (270) and stitch into a 2x2 PNG grid."""
    scene = bpy.context.scene
    elev_rad = math.radians(elevation_deg)
    horiz_dist = distance * math.cos(elev_rad)
    z_height = distance * math.sin(elev_rad)

    angles = [
        ("front", 0.0),
        ("right", 90.0),
        ("back", 180.0),
        ("left", 270.0),
    ]

    view_paths: list[Path] = []
    for label, azim_deg in angles:
        # 0 deg places camera on -Y looking toward +Y (standard Blender front view)
        azim_rad = math.radians(azim_deg)
        x = horiz_dist * math.sin(azim_rad)
        y = -horiz_dist * math.cos(azim_rad)

        cam_obj.location = Vector((x, y, z_height))
        direction = Vector((0.0, 0.0, 0.0)) - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

        view_path = out_dir / f"{stem}_{label}.png"
        scene.render.filepath = str(view_path)
        bpy.ops.render.render(write_still=True)
        view_paths.append(view_path)

    # Stitch into a 2x2 grid (Top: Front | Right, Bottom: Back | Left)
    arrays = []
    for p in view_paths:
        img = bpy.data.images.load(str(p))
        w, h = img.size[0], img.size[1]
        arr = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        arrays.append(arr.reshape((h, w, 4)))
        bpy.data.images.remove(img)

    h, w, _ = arrays[0].shape
    grid = np.zeros((h * 2, w * 2, 4), dtype=np.float32)
    # Blender pixel arrays are bottom-to-top
    grid[h : 2 * h, 0:w, :] = arrays[0]      # Top-left: Front
    grid[h : 2 * h, w : 2 * w, :] = arrays[1]  # Top-right: Right
    grid[0:h, 0:w, :] = arrays[2]            # Bottom-left: Back
    grid[0:h, w : 2 * w, :] = arrays[3]      # Bottom-right: Left

    grid_path = out_dir / f"{stem}_4view.png"
    grid_img = bpy.data.images.new(f"{stem}_4view", width=w * 2, height=h * 2, alpha=True)
    grid_img.pixels.foreach_set(grid.ravel())
    grid_img.filepath_raw = str(grid_path)
    grid_img.file_format = "PNG"
    grid_img.save()
    bpy.data.images.remove(grid_img)

    if not keep_individual:
        for p in view_paths:
            p.unlink(missing_ok=True)

    return grid_path


def collect_mesh_files(input_path: Path) -> list[Path]:
    valid_exts = {".glb", ".gltf", ".obj"}
    if input_path.is_file():
        return [input_path]
    return sorted(p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in valid_exts)


def main() -> None:
    args = parse_args()
    mesh_files = collect_mesh_files(args.input)
    if not mesh_files:
        raise SystemExit(f"No .glb/.gltf/.obj files found at: {args.input}")

    renders_dir = args.output / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "blender_qa.csv"

    rows = []
    for idx, mesh_path in enumerate(mesh_files, start=1):
        rel_file = mesh_path.name if args.input.is_file() else str(mesh_path.relative_to(args.input))
        render_stem = (
            mesh_path.stem
            if (args.input.is_file() or mesh_path.parent == args.input)
            else "_".join(mesh_path.relative_to(args.input).with_suffix("").parts)
        )
        print(f"\n[{idx}/{len(mesh_files)}] Inspecting & rendering: {rel_file}")
        reset_scene()

        mesh_objs = import_mesh_file(mesh_path)
        if not mesh_objs:
            print(f"  WARNING: No mesh geometry found in {rel_file}, skipping.")
            continue

        for obj in mesh_objs:
            ensure_renderable_material(obj)

        stats = inspect_meshes(mesh_objs)
        center = stats.pop("_center")
        max_dim = stats.pop("_max_dim")

        normalize_for_render(mesh_objs, center=center, max_dim=max_dim)
        cam_obj = setup_render_environment(
            engine=args.engine,
            resolution=args.resolution,
            samples=args.samples,
        )
        grid_path = render_four_angles(
            cam_obj=cam_obj,
            stem=render_stem,
            out_dir=renders_dir,
            distance=args.distance,
            elevation_deg=args.elevation,
            keep_individual=args.keep_individual,
        )

        row = {
            "file": rel_file,
            **stats,
            "render_grid": grid_path.name,
        }
        rows.append(row)

        print(
            f"  Tris: {stats['triangles']:,} | "
            f"BBox: ({stats['bbox_x']}, {stats['bbox_y']}, {stats['bbox_z']}) | "
            f"Non-manifold: {stats['non_manifold_edges']} | "
            f"Watertight: {stats['is_watertight']} | "
            f"Grid: {grid_path.name}"
        )

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nQA report saved to: {csv_path}")


if __name__ == "__main__":
    main()
