"""
Assemble per-object .glb meshes into a 3D scene using layout.json.

Usage (Fedora Linux):
    blender --background --python blender_tools/assemble_scene.py -- \
        --scene-dir data/outputs/scenes/still-life-james-peale \
        --depth-near 2.0 \
        --depth-far 4.5
"""

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []

    parser = argparse.ArgumentParser(description="Assemble multi-object 3D scene from layout.json in Blender.")
    parser.add_argument("--scene-dir", type=Path, required=True, help="Folder containing layout.json and meshes/.")
    parser.add_argument("--depth-near", type=float, default=2.0, help="World distance for nearest object (rel_depth=0).")
    parser.add_argument("--depth-far", type=float, default=4.5, help="World distance for farthest object (rel_depth=1).")
    parser.add_argument("--focal-factor", type=float, default=1.0, help="Virtual pinhole focal length = factor * max(W, H).")
    parser.add_argument("--render-res", type=int, default=768)
    return parser.parse_args(argv)


def import_and_merge_instance(glb_path: Path, obj_name: str) -> bpy.types.Object | None:
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported = [o for o in bpy.context.scene.objects if o not in before]
    added_meshes = [o for o in imported if o.type == "MESH"]
    helper_objs = [o for o in imported if o.type != "MESH"]

    if not added_meshes:
        for helper in helper_objs:
            bpy.data.objects.remove(helper, do_unlink=True)
        return None

    # Unparent mesh objects while keeping world transforms, then remove helper Empty nodes
    bpy.ops.object.select_all(action="DESELECT")
    for o in added_meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = added_meshes[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")

    for helper in helper_objs:
        bpy.data.objects.remove(helper, do_unlink=True)

    # Join sub-meshes of this single instance into one clean editable object
    bpy.ops.object.select_all(action="DESELECT")
    for o in added_meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = added_meshes[0]
    if len(added_meshes) > 1:
        bpy.ops.object.join()

    obj = bpy.context.view_layer.objects.active
    obj.name = obj_name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")

    # Enable smooth shading so glTF export preserves shared vertices & manifold watertightness
    for poly in obj.data.polygons:
        poly.use_smooth = True

    # Apply vertex-color or neutral clay material if untextured
    if len(obj.data.materials) == 0:
        mat = bpy.data.materials.new(name=f"{obj_name}_Clay")
        if mat.node_tree is None:
            mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Roughness"].default_value = 0.65
            if len(obj.data.color_attributes) > 0:
                attr_node = nodes.new(type="ShaderNodeAttribute")
                attr_node.attribute_name = obj.data.color_attributes[0].name
                links.new(attr_node.outputs["Color"], bsdf.inputs["Base Color"])
            else:
                bsdf.inputs["Base Color"].default_value = (0.74, 0.74, 0.76, 1.0)
        obj.data.materials.append(mat)

    bpy.context.view_layer.update()
    return obj


def main() -> None:
    args = parse_args()
    layout_path = args.scene_dir / "layout.json"
    if not layout_path.is_file():
        raise SystemExit(f"Layout file not found: {layout_path}")

    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    img_w = float(layout["image_width"])
    img_h = float(layout["image_height"])
    if img_w <= 0 or img_h <= 0:
        raise SystemExit(f"Invalid image dimensions in {layout_path}: ({img_w}, {img_h})")
    f_px = args.focal_factor * max(img_w, img_h)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    placed_objects = []
    for item in layout.get("objects", []):
        glb_path = args.scene_dir / item["mesh_glb"]
        if not glb_path.is_file():
            print(f"WARNING: Missing mesh {glb_path}, skipping.")
            continue

        obj = import_and_merge_instance(glb_path, item["id"])
        if obj is None:
            continue

        # Pinhole back-projection from 2D bbox center + relative depth
        cx_px = item["center_norm"][0] * img_w
        cy_px = item["center_norm"][1] * img_h
        w_px = item["size_norm"][0] * img_w
        h_px = item["size_norm"][1] * img_h

        depth = args.depth_near + float(item["rel_depth"]) * (args.depth_far - args.depth_near)
        world_x = ((cx_px - img_w * 0.5) / f_px) * depth
        world_y = depth
        world_z = -((cy_px - img_h * 0.5) / f_px) * depth

        # Match mesh's largest visual dimension to its projected 2D size at `depth`
        target_extent = (max(w_px, h_px) / f_px) * depth
        curr_max = max(obj.dimensions.x, obj.dimensions.y, obj.dimensions.z, 1e-6)
        scale = target_extent / curr_max

        obj.scale = (scale, scale, scale)
        obj.location = (world_x, world_y, world_z)
        placed_objects.append(obj)
        print(f"Placed {obj.name:24s} at ({world_x:+.2f}, {world_y:+.2f}, {world_z:+.2f}) | scale={scale:.3f}")

    if not placed_objects:
        raise SystemExit(f"No valid object meshes found to assemble in {args.scene_dir}")

    bpy.context.view_layer.update()

    # Export combined .glb (keeps every object as a separate node, before adding lights/camera)
    out_glb = args.scene_dir / "assembled_scene.glb"
    bpy.ops.export_scene.gltf(filepath=str(out_glb), export_format="GLB")

    # Set up matching front camera + studio lighting for preview & .blend
    cam_data = bpy.data.cameras.new("SceneCamera")
    cam_data.lens = 36.0 * args.focal_factor
    cam_obj = bpy.data.objects.new("SceneCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.0, 0.0, 0.0))
    cam_obj.rotation_euler = Vector((0.0, 1.0, 0.0)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.42, 0.42, 0.45, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    for name, loc, energy in [("Key", (3.0, -2.0, 4.0), 2.5), ("Fill", (-3.0, -1.0, 2.0), 1.2)]:
        ld = bpy.data.lights.new(name=name, type="SUN")
        ld.energy = energy
        lo = bpy.data.objects.new(name=name, object_data=ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector((0.0, 3.0, 0.0)) - lo.location).to_track_quat("-Z", "Y").to_euler()

    # Configure Cycles CPU & source-matching aspect ratio before saving .blend and rendering preview
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.render.resolution_x = args.render_res
    scene.render.resolution_y = max(1, int(round(args.render_res * (img_h / img_w))))
    scene.render.filepath = str(args.scene_dir / "assembled_preview.png")

    out_blend = args.scene_dir / "assembled_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    bpy.ops.render.render(write_still=True)

    print(f"\nAssembled {len(placed_objects)} object(s):")
    print(f"  GLB     : {out_glb}")
    print(f"  Blend   : {out_blend}")
    print(f"  Preview : {scene.render.filepath}")


if __name__ == "__main__":
    main()
