# We3DAnything — Project-Wide Code Review & Bug Fix Report

**Date:** 2026-12-28  
**Branch Reviewed:** `pipeline/v1.1` (v3.0 Split-and-Assemble Multi-Object Pipeline)  
**Scope:** Full repository audit covering `src/`, `script/`, `blender_tools/`, `notebooks/`, `docs/`, `benchmarks/`, `requirements.txt`, and `tests/`.

---

## Executive Summary

During the migration from the single-mesh v1.0/v2.0 pipeline to the v3.0 **Split-and-Assemble** architecture (`Grounding DINO + SAM + Depth Anything V2` $\rightarrow$ `Hunyuan3D-2` $\rightarrow$ `Blender Scene Assembly & QA`), several cross-stage data contract mismatches, silent runtime bugs, Blender glTF topology regressions, notebook syntax errors, and stale documentation/tests remained in the codebase.

All **19 issues** identified across **10 components** have been resolved and verified locally against Python 3.14 static compilation, a **54-test** unit & subprocess integration suite, and live headless **Blender 5.2.6 LTS** execution.

| Severity | Count | Key Impact Prevented |
| :--- | :---: | :--- |
| **Critical** | 5 | 100% benchmark failure rate, `csv.DictWriter` crash, 6× glTF vertex explosion & false non-watertight QA, Colab notebook `IndentationError` & missing git branch |
| **High** | 6 | Stage 1/2 `layout.json` & debug filename contract violations, `AutoImageProcessor` crash without `torchvision`, T4 VRAM leaks between Stage 1 sub-models, parent-Empty transform corruption in Blender assembly |
| **Medium** | 8 | Unsafe `/` characters in detected labels, zero-mask continuation into Depth/Stage 2, off-by-one bbox normalization, 0-face mesh false watertightness, nested QA filename collisions, outdated TripoSR docs & v1.0 test suite |

---

## Detailed Findings & Fixes by Module

### 1. Stage 1 Instance Extraction & Layout (`src/stage1_extract.py`)

1. **Debug image filename contract mismatch (High)**
   * **Problem:** Saved `{image_path.stem}_instances_overlay.png` and `{image_path.stem}_depth.png`, whereas both `GEMINI.md` (§4 Data Contracts) and `notebooks/collab_runner.ipynb` (Cell 4) expect `scene_instances_overlay.png` and `depth_preview.png`, causing `FileNotFoundError` during Colab visual verification.
   * **Fix:** Standardized outputs to `out_dir / "scene_instances_overlay.png"` and `out_dir / "depth_preview.png"`.

2. **`AutoImageProcessor` hard dependency on `torchvision` (High)**
   * **Problem:** `AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")` resolves to a `DummyObject` raising `ImportError: AutoImageProcessor requires the Torchvision library` on environments where `torch` is installed without `torchvision` (which is not listed in `requirements.txt`).
   * **Fix:** Switched to `DPTImageProcessor.from_pretrained(...)`, which works with `torchvision` when present and seamlessly falls back to `DPTImageProcessorPil` when absent.

3. **Missing `gc.collect()` between GPU sub-models (High)**
   * **Problem:** `del` and `torch.cuda.empty_cache()` were called after Grounding DINO, SAM, and Depth Anything V2 without `gc.collect()`. Cyclic references in PyTorch/HuggingFace modules prevented T4 VRAM from being freed before loading the next model.
   * **Fix:** Added `gc.collect()` immediately before `torch.cuda.empty_cache()` across all three sub-model teardowns per `GEMINI.md` §4.

4. **Silent 0-instance continuation after `deduplicate_instances` (Medium)**
   * **Problem:** If raw detections existed (`len(boxes) > 0`) but all masks were smaller than `min_area_ratio` (`0.002`), Stage 1 still ran Depth Anything V2 and wrote `"objects": []` to `layout.json`, causing Stage 2 to load Hunyuan3D-2 for zero objects.
   * **Fix:** Added validation for `max_objects >= 1` and raised a `RuntimeError` immediately after `deduplicate_instances` if `instances` is empty.

5. **Unsafe path characters & `None` fallback in detected labels (Medium)**
   * **Problem:** `detections.get("text_labels", detections.get("labels", []))` returned `None` when `"text_labels"` was present with value `None`, and `.replace(" ", "_")` left `/` or punctuation in compound labels (e.g., `"cup / mug"` $\rightarrow$ `instances/obj_00_cup_/_mug_rgba.png`), raising `FileNotFoundError`.
   * **Fix:** Added `sanitize_label()` (`[^a-z0-9]+` $\rightarrow$ `_`) and explicit `None`-safe label fallback.

6. **Off-by-one pixel span in `center_norm` and `size_norm` (Medium)**
   * **Problem:** `x0, x1 = xs.min(), xs.max()` are inclusive pixel coordinates, so `(x1 - x0) / img_w` underestimated width/height by 1 pixel (collapsing 1-px spans to `0.0` scale) and shifted centers by `-0.5` px.
   * **Fix:** Updated `size_norm` to `(x1 - x0 + 1) / img_w` (and `y`) and `center_norm` to `((x0 + x1 + 1) * 0.5) / img_w` (and `y`).

7. **Empty prompt normalization & missing `--foreground-ratio` CLI flag (Low)**
   * **Problem:** `normalize_prompt(" , . ")` returned `"."` instead of failing fast before model loading, and `run_decompose`'s `foreground_ratio` parameter was unreachable from the CLI.
   * **Fix:** Rejected empty/punctuation-only prompts with `ValueError`, validated `image_path.is_file()` up front, closed PIL handles via context managers, and exposed `--foreground-ratio` in `argparse`.

---

### 2. Stage 2 Batch 3D Generation (`src/stage2_3d_modeling.py`) & Orchestrator (`src/run_pipeline.py`)

8. **Missing per-object metric write-back to `layout.json` (High)**
   * **Problem:** `GEMINI.md` (§4 Data Contracts) specifies that Stage 2 must write per-object metrics (`faces`, `runtime_sec`) back into `layout.json`, but `stage2_3d_modeling.py` never updated or saved `layout.json`.
   * **Fix:** Persisted `vertices`, `faces`, and `runtime_sec` back into each object entry in `layout.json` after each mesh export (preserving completed metrics even if a Colab session times out mid-batch).

9. **Input validation & T4 OOM tuning flag forwarding (Medium)**
   * **Problem:** `stage2_3d_modeling.py` lacked validation for missing `layout.json`, empty `objects`, missing `cutout_rgba` files, and unclear `hy3dgen` import failures; `run_pipeline.py` did not forward `--num-chunks`, `--seed`, `--text-threshold`, or `--foreground-ratio`, preventing `--num-chunks` tuning for high `--octree-resolution` (`384`) runs on 16 GB T4 GPUs.
   * **Fix:** Added explicit file/import validation and forwarded `--text-threshold`, `--foreground-ratio`, `--num-chunks`, and `--seed` through `src/run_pipeline.py`.

---

### 3. Mask Operations (`src/utils/mask_ops.py`)

10. **Bounds and shape validation in `extract_cutout_rgba` & `save_debug_overlay` (Medium)**
    * **Problem:** `foreground_ratio <= 0` caused `ZeroDivisionError` / negative canvas dimensions, `foreground_ratio > 1.0` produced negative padding slices, and mismatched `(H, W)` mask shapes failed with opaque NumPy broadcast errors.
    * **Fix:** Validated `0.0 < foreground_ratio <= 1.0`, clamped `canvas_size >= max_side`, and enforced `mask.shape == image_hw`.

---

### 4. Automated Benchmark Harness (`script/run_benchmark.py`)

11. **v2.0 single-mesh path check caused 100% benchmark failure on v3.0 outputs (Critical)**
    * **Problem:** `run_benchmark.py` still looked for `out_dir / "meshes" / f"{image_path.stem}.glb"`, whereas `src/run_pipeline.py` writes multi-object scenes to `out_dir / image_path.stem / "layout.json"` and `meshes/obj_XX_<label>.glb`. Every successful pipeline run was marked `FAIL`.
    * **Fix:** Added `inspect_scene_outputs()` to read `<scene_dir>/layout.json`, verify all listed per-instance `.glb` files exist, aggregate scene topology stats (`object_count`, `vertices`, `faces`, `body_count`, `is_watertight`, `bbox_x/y/z`, `file_size_mb`), evaluate multi-object fragmentation (`total_bodies > max(expected_bodies, object_count)`), and support `--skip-existing` cleanly.

12. **`csv.DictWriter` crash when Case 1 fails and a subsequent case passes (Critical)**
    * **Problem:** `base_row` omitted `bbox_x`, `bbox_y`, `bbox_z`, which were added via `base_row.update(stats)` only on `PASS`/`SKIPPED_EXISTS`. Whenever the first case had `MISSING_INPUT` or `FAIL` and a later case passed, `csv.DictWriter(f, fieldnames=list(results[0].keys()))` crashed with `ValueError: dict contains fields not in fieldnames` before writing `benchmark_results.json`.
    * **Fix:** Defined a complete constant `FIELDNAMES` list and pre-populated every column in `base_row`.

---

### 5. Headless Blender Assembly & QA (`blender_tools/assemble_scene.py`, `blender_tools/inspect_and_render.py`)

13. **6× vertex explosion & false non-watertight topology on `assembled_scene.glb` export (Critical)**
    * **Problem:** Verified on live Blender 5.2.6 LTS: raw marching-cubes `.glb` meshes import with flat polygon flags (`use_smooth = False`). Exporting `assembled_scene.glb` via `bpy.ops.export_scene.gltf` with default normals split every flat-shaded triangle into 3 disconnected vertices (e.g., `round_glasses.glb` jumped from `34,671` vertices and `0` non-manifold edges to `206,255` vertices, `206,276` boundary/non-manifold edges, and `is_watertight = False`).
    * **Fix:** Enabled smooth polygon shading (`poly.use_smooth = True`) on imported instance meshes prior to export, preserving 1:1 vertex counts, smooth normals, and `0` non-manifold edges (`is_watertight = True`) across assembly and QA.

14. **Orphan glTF parent `EMPTY` nodes & `.blend` saved before render configuration (High)**
    * **Problem:** `import_and_merge_instance` left imported meshes parented to glTF root `EMPTY` nodes (corrupting world-space `obj.location` placement and leaving helper nodes in `assembled_scene.glb`). Additionally, `save_as_mainfile` ran *before* configuring `CYCLES` CPU and source-matching `resolution_x / resolution_y`, and `mat.use_nodes = True` / `world.use_nodes = True` triggered Blender 5.2 `DeprecationWarning`s.
    * **Fix:** Unparented meshes with `CLEAR_KEEP_TRANSFORM`, deleted non-mesh helper nodes, wired vertex `color_attributes` when available, guarded `if mat.node_tree is None: mat.use_nodes = True` and `if world.node_tree is None: world.use_nodes = True`, updated `view_layer`, moved `save_as_mainfile` after render configuration, and exited cleanly if `layout.json` is missing or zero objects are placed.

15. **Empty 0-face mesh marked watertight & nested directory filename collisions in `inspect_and_render.py` (Medium)**
    * **Problem:** `non_manifold_edges == 0 and boundary_edges == 0` evaluated `is_watertight = True` on degenerate 0-face meshes; recursive directory scans (`rglob`) overwrote `<stem>_4view.png` when multiple scene subfolders contained identically named `obj_00_<label>.glb` files; `open(csv_path, ...)` lacked `encoding="utf-8"`.
    * **Fix:** Required `total_faces > 0` for `is_watertight`, disambiguated nested subdirectory filenames while preserving flat-folder naming, guarded `world.node_tree is None`, and added `encoding="utf-8"`.

---

### 6. Colab Notebook, Documentation & Test Suite (`notebooks/`, `docs/`, `tests/`)

16. **`IndentationError` and dual execution in `notebooks/collab_runner.ipynb` Cell 3 (Critical)**
    * **Problem:** Line 71 (`"  !python script/run_benchmark.py ..."`) had a 2-space leading indent inside a top-level code cell (raising `IndentationError: unexpected indent` in IPython/Colab) and ran both single-scene inference and the benchmark back-to-back.
    * **Fix:** Separated single-scene inference and optional benchmark execution into distinct, unindented cells.

17. **Non-existent git branch `pipeline/v1.2` in `notebooks/collab_runner.ipynb` Cell 1 (Critical)**
    * **Problem:** `git clone -b pipeline/v1.2` referenced a branch that does not exist on `origin` (`main`, `pipeline/v1.0`, `pipeline/v1.1`).
    * **Fix:** Updated clone target to `pipeline/v1.1` and corrected Cell 4 plot title from `"2. Metric Depth Map"` to `"2. Relative Depth Map"`.

18. **Outdated TripoSR documentation & broken Markdown links in `docs/PIPELINE_GUIDE.md` (Medium)**
    * **Problem:** Still documented deleted `src/stage2_triposr.py`, removed flags (`--triposr-dir`, `--chunk-size`, `--mc-resolution`), prohibited packages (`torchmcubes`, `rembg[cpu]`), and contained literal `[https://...](https://...)` Markdown link syntax inside bash commands.
    * **Fix:** Rewrote `docs/PIPELINE_GUIDE.md` for the v3.0 Split-and-Assemble workflow (`stage1_extract.py`, `stage2_3d_modeling.py`, `run_benchmark.py`, `assemble_scene.py`, and `inspect_and_render.py`).

19. **Broken v1.0 test suite & missing v3.0 test coverage (`tests/`) (Medium)**
    * **Problem:** 12 of 50 tests failed/errored because tests still imported deleted `stage2_triposr`, called removed `stage1_extract.run_extraction`, passed `--triposr-dir`, and expected `merge_masks` to plug large hollow rings (contradicting `GEMINI.md` Rule #5). Neither `assemble_scene.py` nor `run_benchmark.py` had unit tests.
    * **Fix:** Removed `tests/test_stage2_triposr.py`, updated `test_mask_ops.py`, `test_stage1_extract.py`, `test_run_pipeline.py`, `test_inspect_and_render.py`, and `test_pipeline_integration.py`, extended `tests/blender_stub.py`, and added `tests/test_stage2_3d_modeling.py`, `tests/test_assemble_scene.py`, and `tests/test_run_benchmark.py`.

---

## Verification Summary

All local verification layers passed cleanly:

1. **Static Compilation Check:**
   ```bash
   python3 -m py_compile src/*.py src/utils/*.py script/*.py blender_tools/*.py tests/*.py
   ```
2. **Unit & End-to-End Subprocess Integration Suite:**
   * `python3 -m unittest discover -s tests` — **54/54 tests passing** (covering `mask_ops`, `stage1_extract`, `stage2_3d_modeling`, `run_pipeline`, `run_benchmark`, `assemble_scene`, `inspect_and_render`, and full multi-process integration).
3. **Notebook & Manifest AST Validation:**
   * All 5 cells in `notebooks/collab_runner.ipynb` and all 5 stress cases in `benchmarks/manifest.json` parsed without error.
4. **Live Headless Blender 5.2.6 LTS Multi-Object Assembly & QA Roundtrip:**
   * Assembled `round_glasses.glb` (`34,671` verts) + `Melonpult2009HD.glb` (`110,529` verts) via `blender_tools/assemble_scene.py` and inspected `assembled_scene.glb` via `blender_tools/inspect_and_render.py`:
     * `mesh_objects = 2`, `vertices = 145,200` (exact 1:1 preservation), `non_manifold_edges = 0`, `is_watertight = True`, and **0** `DeprecationWarning`s.
