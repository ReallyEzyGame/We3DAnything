"""Lightweight, faithful Blender (bpy, bmesh, mathutils) test stubs for headless unit testing."""

from __future__ import annotations

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
from PIL import Image


class FakeEuler:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (FakeVector, tuple, list)):
            vals = tuple(other)
            return len(vals) == 3 and (self.x, self.y, self.z) == (
                float(vals[0]),
                float(vals[1]),
                float(vals[2]),
            )
        return NotImplemented

    def __repr__(self) -> str:
        return f"FakeVector(({self.x}, {self.y}, {self.z}))"


class FakeQuat:
    def __init__(self, direction: "FakeVector") -> None:
        self.direction = direction

    def to_euler(self) -> FakeEuler:
        return FakeEuler(self.direction.x, self.direction.y, self.direction.z)


class FakeVector:
    def __init__(self, coords=(0.0, 0.0, 0.0)) -> None:
        self.x = float(coords[0])
        self.y = float(coords[1])
        self.z = float(coords[2])

    def __sub__(self, other: "FakeVector") -> "FakeVector":
        return FakeVector((self.x - other.x, self.y - other.y, self.z - other.z))

    def __add__(self, other: "FakeVector") -> "FakeVector":
        return FakeVector((self.x + other.x, self.y + other.y, self.z + other.z))

    def __mul__(self, scalar: float) -> "FakeVector":
        return FakeVector((self.x * scalar, self.y * scalar, self.z * scalar))

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (FakeVector, tuple, list)):
            vals = tuple(other)
            return len(vals) == 3 and (self.x, self.y, self.z) == (
                float(vals[0]),
                float(vals[1]),
                float(vals[2]),
            )
        return NotImplemented

    def __repr__(self) -> str:
        return f"FakeVector(({self.x}, {self.y}, {self.z}))"

    def to_track_quat(self, track_axis: str, up_axis: str) -> FakeQuat:
        return FakeQuat(self)


class FakeMatrix:
    def __init__(self, mat: np.ndarray | None = None) -> None:
        self._mat = np.eye(4, dtype=np.float64) if mat is None else np.array(mat, dtype=np.float64)

    @classmethod
    def translation(cls, offset=(0.0, 0.0, 0.0)) -> "FakeMatrix":
        m = np.eye(4, dtype=np.float64)
        m[:3, 3] = [float(offset[0]), float(offset[1]), float(offset[2])]
        return cls(m)

    def copy(self) -> "FakeMatrix":
        return FakeMatrix(self._mat.copy())

    def inverted(self) -> "FakeMatrix":
        return FakeMatrix(np.linalg.inv(self._mat))

    def __matmul__(self, vec: FakeVector) -> FakeVector:
        v = np.array([vec.x, vec.y, vec.z, 1.0], dtype=np.float64)
        res = self._mat @ v
        return FakeVector((res[0], res[1], res[2]))


class FakeSocket:
    def __init__(self, name: str, default_value=None) -> None:
        self.name = name
        self.default_value = default_value


class FakeNode:
    def __init__(
        self,
        node_type: str,
        inputs: dict[str, FakeSocket] | None = None,
        outputs: dict[str, FakeSocket] | None = None,
    ) -> None:
        self.type = node_type
        self.inputs = inputs or {}
        self.outputs = outputs or {}
        self.attribute_name = ""


class FakeNodeCollection:
    def __init__(self, initial: dict[str, FakeNode] | None = None) -> None:
        self._by_name = dict(initial or {})
        self.created: list[FakeNode] = []

    def get(self, name: str):
        return self._by_name.get(name)

    def new(self, type: str) -> FakeNode:
        node = FakeNode(type, outputs={"Color": FakeSocket("Color")})
        self.created.append(node)
        return node


class FakeLinks:
    def __init__(self) -> None:
        self.connections: list[tuple[FakeSocket, FakeSocket]] = []

    def new(self, output_socket: FakeSocket, input_socket: FakeSocket) -> None:
        self.connections.append((output_socket, input_socket))


class FakeMaterial:
    def __init__(self, name: str) -> None:
        self.name = name
        self.use_nodes = True
        bsdf = FakeNode(
            "BSDF_PRINCIPLED",
            inputs={
                "Roughness": FakeSocket("Roughness", 0.5),
                "Base Color": FakeSocket("Base Color", (0.8, 0.8, 0.8, 1.0)),
            },
        )
        self.node_tree = SimpleNamespace(
            nodes=FakeNodeCollection({"Principled BSDF": bsdf}),
            links=FakeLinks(),
        )


class FakeWorld:
    def __init__(self, name: str) -> None:
        self.name = name
        self.use_nodes = True
        bg = FakeNode(
            "BACKGROUND",
            inputs={
                "Color": FakeSocket("Color", (0.0, 0.0, 0.0, 1.0)),
                "Strength": FakeSocket("Strength", 1.0),
            },
        )
        self.node_tree = SimpleNamespace(nodes=FakeNodeCollection({"Background": bg}))


class FakeMeshData:
    def __init__(
        self,
        num_verts: int = 8,
        polygons: list[int] | None = None,
        uv_layers: list[str] | None = None,
        color_attributes: list[str] | None = None,
        materials: list | None = None,
        edges: list[tuple[bool, bool]] | None = None,
        loose_verts: int = 0,
    ) -> None:
        self.vertices = [object()] * num_verts
        poly_sizes = polygons if polygons is not None else [3, 3, 4]
        self.polygons = [
            SimpleNamespace(vertices=list(range(sz)), use_smooth=False) for sz in poly_sizes
        ]
        self.uv_layers = list(uv_layers or [])
        self.color_attributes = [SimpleNamespace(name=n) for n in (color_attributes or [])]
        self.materials = list(materials or [])
        # Each edge entry: (is_manifold, is_boundary)
        self._edges = list(edges if edges is not None else [(True, False)] * 12)
        self._loose_verts = loose_verts


class FakeObject:
    def __init__(
        self,
        name: str,
        object_data=None,
        obj_type: str = "EMPTY",
        bound_box: list[tuple[float, float, float]] | None = None,
        matrix_world: FakeMatrix | None = None,
        parent: "FakeObject | None" = None,
    ) -> None:
        self.name = name
        self.data = object_data
        self.type = obj_type
        self._location = FakeVector((0.0, 0.0, 0.0))
        self._scale = FakeVector((1.0, 1.0, 1.0))
        self.rotation_euler = FakeEuler(0.0, 0.0, 0.0)
        self.parent = parent
        self.selected = False
        self.matrix_world = matrix_world or FakeMatrix()
        self.matrix_parent_inverse = FakeMatrix()
        self.bound_box = (
            bound_box
            if bound_box is not None
            else [
                (-1.0, -1.0, -1.0),
                (-1.0, -1.0, 1.0),
                (-1.0, 1.0, -1.0),
                (-1.0, 1.0, 1.0),
                (1.0, -1.0, -1.0),
                (1.0, -1.0, 1.0),
                (1.0, 1.0, -1.0),
                (1.0, 1.0, 1.0),
            ]
        )

    def select_set(self, selected: bool) -> None:
        self.selected = bool(selected)

    @property
    def location(self) -> FakeVector:
        return self._location

    @location.setter
    def location(self, val) -> None:
        self._location = val if isinstance(val, FakeVector) else FakeVector(tuple(val))

    @property
    def scale(self) -> FakeVector:
        return self._scale

    @scale.setter
    def scale(self, val) -> None:
        self._scale = val if isinstance(val, FakeVector) else FakeVector(tuple(val))

    @property
    def dimensions(self) -> FakeVector:
        if not self.bound_box:
            return FakeVector((0.0, 0.0, 0.0))
        xs = [pt[0] for pt in self.bound_box]
        ys = [pt[1] for pt in self.bound_box]
        zs = [pt[2] for pt in self.bound_box]
        sx, sy, sz = tuple(self.scale)
        return FakeVector(
            (
                (max(xs) - min(xs)) * abs(sx),
                (max(ys) - min(ys)) * abs(sy),
                (max(zs) - min(zs)) * abs(sz),
            )
        )

    def evaluated_get(self, depsgraph):
        return self


class _FakePixelBuffer:
    def __init__(self, data: np.ndarray) -> None:
        self._data = data

    def foreach_get(self, out_arr: np.ndarray) -> None:
        out_arr[:] = self._data.ravel()

    def foreach_set(self, in_arr: np.ndarray) -> None:
        self._data[:] = np.asarray(in_arr, dtype=np.float32).reshape(self._data.shape)


class FakeBlenderImage:
    def __init__(self, name: str, width: int, height: int, data: np.ndarray | None = None) -> None:
        self.name = name
        self.size = (width, height)
        arr = np.zeros((height, width, 4), dtype=np.float32) if data is None else data.astype(np.float32)
        self.pixels = _FakePixelBuffer(arr)
        self.filepath_raw = ""
        self.file_format = "PNG"

    def save(self) -> None:
        # Convert bottom-to-top float32 RGBA back to top-to-bottom uint8 PNG
        rgba_top_down = np.flipud(self.pixels._data)
        uint8_arr = np.clip(np.round(rgba_top_down * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(uint8_arr, mode="RGBA").save(self.filepath_raw)


class FakeBMeshList(list):
    def ensure_lookup_table(self) -> None:
        pass


class FakeBMesh:
    def __init__(self) -> None:
        self.edges = FakeBMeshList()
        self.verts = FakeBMeshList()
        self.freed = False

    def from_mesh(self, mesh: FakeMeshData) -> None:
        self.edges = FakeBMeshList(
            SimpleNamespace(is_manifold=m, is_boundary=b) for m, b in mesh._edges
        )
        connected_count = max(0, len(mesh.vertices) - mesh._loose_verts)
        verts = [SimpleNamespace(link_edges=[object()]) for _ in range(connected_count)]
        verts.extend(SimpleNamespace(link_edges=[]) for _ in range(mesh._loose_verts))
        self.verts = FakeBMeshList(verts)

    def free(self) -> None:
        self.freed = True


class FakeBlenderState:
    """Self-contained fake Blender runtime injected into sys.modules."""

    def __init__(self, available_engines: tuple[str, ...] = ("CYCLES", "BLENDER_EEVEE_NEXT")) -> None:
        self.available_engines = available_engines
        self.render_colors: list[tuple[int, int, int, int]] = [
            (255, 0, 0, 255),    # front: red
            (0, 255, 0, 255),    # right: green
            (0, 0, 255, 255),    # back: blue
            (255, 255, 0, 255),  # left: yellow
        ]
        self.render_calls: list[dict] = []
        self.import_calls: list[tuple[str, str]] = []
        self.export_gltf_calls: list[dict] = []
        self.saved_blend_calls: list[dict] = []
        self.reset_calls: int = 0
        self.view_layer_updates: int = 0
        self.on_import = None  # optional callback(fmt, filepath) -> list[FakeObject]
        self.created_objects: list[FakeObject] = []
        self.removed_objects: list[str] = []
        self.created_lights: list[SimpleNamespace] = []
        self.created_cameras: list[SimpleNamespace] = []
        self.created_materials: list[FakeMaterial] = []
        self.removed_images: list[str] = []
        self._init_scene()

    def _init_scene(self) -> None:
        self.scene_objects: list[FakeObject] = []
        self.view_layer = SimpleNamespace(
            objects=SimpleNamespace(active=None),
            update=self._update_view_layer,
        )
        enum_items = [SimpleNamespace(identifier=e) for e in self.available_engines]
        self.scene = SimpleNamespace(
            objects=self.scene_objects,
            collection=SimpleNamespace(objects=SimpleNamespace(link=self.scene_objects.append)),
            render=SimpleNamespace(
                engine="CYCLES",
                resolution_x=512,
                resolution_y=512,
                resolution_percentage=100,
                filepath="",
                image_settings=SimpleNamespace(file_format="PNG", color_mode="RGBA"),
                bl_rna=SimpleNamespace(properties={"engine": SimpleNamespace(enum_items=enum_items)}),
            ),
            cycles=SimpleNamespace(device="CPU", samples=16, use_denoising=True),
            world=None,
            camera=None,
        )

    def _update_view_layer(self) -> None:
        self.view_layer_updates += 1

    def build_modules(self) -> dict[str, ModuleType]:
        state = self

        # mathutils
        mathutils_mod = ModuleType("mathutils")
        mathutils_mod.Vector = FakeVector
        mathutils_mod.Matrix = FakeMatrix

        # bmesh
        bmesh_mod = ModuleType("bmesh")
        bmesh_mod.new = FakeBMesh

        # bpy
        bpy_mod = ModuleType("bpy")
        bpy_mod.types = SimpleNamespace(Object=FakeObject)

        def read_factory_settings(use_empty: bool = True) -> None:
            state.reset_calls += 1
            state._init_scene()
            bpy_mod.context.scene = state.scene
            bpy_mod.context.view_layer = state.view_layer

        def save_as_mainfile(filepath: str) -> None:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            Path(filepath).write_bytes(b"BLENDER-v502")
            state.saved_blend_calls.append(
                {
                    "filepath": filepath,
                    "engine": state.scene.render.engine,
                    "resolution": (state.scene.render.resolution_x, state.scene.render.resolution_y),
                }
            )

        def _do_import(fmt: str, filepath: str) -> None:
            state.import_calls.append((fmt, filepath))
            if state.on_import is not None:
                imported = state.on_import(fmt, filepath)
                for obj in imported:
                    state.scene_objects.append(obj)

        def export_gltf(filepath: str, export_format: str = "GLB", **kwargs) -> None:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            Path(filepath).write_bytes(b"glTF\x02\x00\x00\x00\x0c\x00\x00\x00")
            state.export_gltf_calls.append(
                {
                    "filepath": filepath,
                    "export_format": export_format,
                    "scene_objects": [o.name for o in state.scene_objects],
                    "kwargs": kwargs,
                }
            )

        def select_all(action: str = "DESELECT") -> None:
            flag = action == "SELECT"
            for obj in state.scene_objects:
                obj.selected = flag

        def parent_clear(type: str = "CLEAR") -> None:
            for obj in state.scene_objects:
                if obj.selected:
                    obj.parent = None

        def join_objects() -> None:
            active = state.view_layer.objects.active
            if active is None:
                return
            others = [o for o in state.scene_objects if o.selected and o is not active and o.type == "MESH"]
            for other in others:
                active.data.vertices.extend(other.data.vertices)
                active.data.polygons.extend(other.data.polygons)
                state.scene_objects.remove(other)

        def transform_apply(location: bool = False, rotation: bool = False, scale: bool = False) -> None:
            for obj in state.scene_objects:
                if obj.selected:
                    if location:
                        obj.location = FakeVector((0.0, 0.0, 0.0))
                    if rotation:
                        obj.rotation_euler = FakeEuler(0.0, 0.0, 0.0)
                    if scale:
                        obj.scale = FakeVector((1.0, 1.0, 1.0))

        def origin_set(type: str = "ORIGIN_GEOMETRY", center: str = "MEDIAN") -> None:
            pass

        def render_fn(write_still: bool = True) -> None:
            idx = len(state.render_calls)
            color = state.render_colors[idx % len(state.render_colors)]
            cam = state.scene.camera
            state.render_calls.append(
                {
                    "filepath": state.scene.render.filepath,
                    "write_still": write_still,
                    "cam_location": (cam.location.x, cam.location.y, cam.location.z) if cam else None,
                }
            )
            w = state.scene.render.resolution_x
            h = state.scene.render.resolution_y
            img = Image.new("RGBA", (w, h), color=color)
            Path(state.scene.render.filepath).parent.mkdir(parents=True, exist_ok=True)
            img.save(state.scene.render.filepath)

        def new_object(name: str, object_data=None) -> FakeObject:
            obj_type = "EMPTY"
            if isinstance(object_data, FakeMeshData):
                obj_type = "MESH"
            elif isinstance(object_data, SimpleNamespace) and getattr(object_data, "_kind", None) == "LIGHT":
                obj_type = "LIGHT"
            elif isinstance(object_data, SimpleNamespace) and getattr(object_data, "_kind", None) == "CAMERA":
                obj_type = "CAMERA"
            obj = FakeObject(name=name, object_data=object_data, obj_type=obj_type)
            state.created_objects.append(obj)
            return obj

        def remove_object(obj: FakeObject, do_unlink: bool = True) -> None:
            state.removed_objects.append(obj.name)
            if obj in state.scene_objects:
                state.scene_objects.remove(obj)

        def new_light(name: str, type: str = "SUN") -> SimpleNamespace:
            light = SimpleNamespace(name=name, type=type, energy=1.0, _kind="LIGHT")
            state.created_lights.append(light)
            return light

        def new_camera(name: str) -> SimpleNamespace:
            cam = SimpleNamespace(name=name, lens=35.0, _kind="CAMERA")
            state.created_cameras.append(cam)
            return cam

        def new_material(name: str) -> FakeMaterial:
            mat = FakeMaterial(name)
            state.created_materials.append(mat)
            return mat

        def load_image(path: str) -> FakeBlenderImage:
            with Image.open(path) as opened:
                pil = opened.convert("RGBA")
                w, h = pil.width, pil.height
                arr = np.asarray(pil, dtype=np.float32) / 255.0
            # Blender stores images bottom-to-top
            arr_bottom_up = np.flipud(arr)
            return FakeBlenderImage(Path(path).name, w, h, arr_bottom_up)

        def new_image(name: str, width: int, height: int, alpha: bool = True) -> FakeBlenderImage:
            return FakeBlenderImage(name, width, height)

        def remove_image(img: FakeBlenderImage) -> None:
            state.removed_images.append(img.name)

        bpy_mod.ops = SimpleNamespace(
            wm=SimpleNamespace(
                read_factory_settings=read_factory_settings,
                obj_import=lambda filepath: _do_import("wm.obj_import", filepath),
                save_as_mainfile=save_as_mainfile,
            ),
            import_scene=SimpleNamespace(
                gltf=lambda filepath: _do_import("import_scene.gltf", filepath),
                obj=lambda filepath: _do_import("import_scene.obj", filepath),
            ),
            export_scene=SimpleNamespace(gltf=export_gltf),
            object=SimpleNamespace(
                select_all=select_all,
                parent_clear=parent_clear,
                join=join_objects,
                transform_apply=transform_apply,
                origin_set=origin_set,
            ),
            render=SimpleNamespace(render=render_fn),
        )
        bpy_mod.context = SimpleNamespace(
            scene=state.scene,
            view_layer=state.view_layer,
            evaluated_depsgraph_get=lambda: SimpleNamespace(),
        )
        bpy_mod.data = SimpleNamespace(
            materials=SimpleNamespace(new=new_material),
            objects=SimpleNamespace(new=new_object, remove=remove_object),
            worlds=SimpleNamespace(new=FakeWorld),
            lights=SimpleNamespace(new=new_light),
            cameras=SimpleNamespace(new=new_camera),
            images=SimpleNamespace(load=load_image, new=new_image, remove=remove_image),
        )

        return {"bpy": bpy_mod, "bmesh": bmesh_mod, "mathutils": mathutils_mod}


@contextmanager
def _load_blender_script(
    script_filename: str,
    module_name: str,
    available_engines: tuple[str, ...] = ("CYCLES", "BLENDER_EEVEE_NEXT"),
):
    project_root = Path(__file__).resolve().parents[1]
    script_path = project_root / "blender_tools" / script_filename

    state = FakeBlenderState(available_engines=available_engines)
    fake_mods = state.build_modules()

    saved = {k: sys.modules.get(k) for k in fake_mods}
    sys.modules.update(fake_mods)
    try:
        spec = importlib.util.spec_from_file_location(module_name, script_path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        yield module, state
    finally:
        for k, orig in saved.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig


@contextmanager
def load_inspect_and_render(
    available_engines: tuple[str, ...] = ("CYCLES", "BLENDER_EEVEE_NEXT"),
):
    """Load blender_tools/inspect_and_render.py against an isolated FakeBlenderState."""
    with _load_blender_script(
        "inspect_and_render.py",
        "inspect_and_render_tested",
        available_engines=available_engines,
    ) as loaded:
        yield loaded


@contextmanager
def load_assemble_scene(
    available_engines: tuple[str, ...] = ("CYCLES", "BLENDER_EEVEE_NEXT"),
):
    """Load blender_tools/assemble_scene.py against an isolated FakeBlenderState."""
    with _load_blender_script(
        "assemble_scene.py",
        "assemble_scene_tested",
        available_engines=available_engines,
    ) as loaded:
        yield loaded
