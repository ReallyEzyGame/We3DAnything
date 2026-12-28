# GEMINI.md — We3DAnything Coding & Architecture Guide

This repository implements **We3DAnything**, a modular, prompt-guided 2D-to-3D "Split-and-Assemble" pipeline designed for a split **Cloud GPU (Google Colab T4) + Local CPU (Fedora Linux / Blender CLI)** workflow.

Follow every constraint below when proposing, editing, or refactoring code.

---

## 1. Execution Environment & Hardware Constraints

* **Cloud Inference (`src/`):** Runs on a single free **Google Colab T4 GPU (16 GB VRAM, ~12 GB System RAM)**.
  * Never assume >12 GB usable VRAM or >10 GB free system RAM.
  * Avoid dependencies that require fragile C++/CUDA extension builds on Colab unless explicitly requested.
* **Local QA & Assembly (`blender_tools/`):** Runs headlessly on **Fedora Linux** using the `blender --background --python ...` CLI.
  * Default to **Cycles CPU** (`scene.cycles.device = "CPU"`) for headless rendering so scripts never crash on Wayland/X11/OpenGL contexts.

---

## 2. Repository Structure & Strict Boundaries

Keep responsibilities strictly separated—never mix evaluation tooling into core pipeline code:

```text
we3danything/
├── src/                        # Core inference pipeline ONLY
│   ├── stage1_extract.py       # Per-instance Grounding DINO + SAM + Depth Anything V2 -> layout.json
│   ├── stage2_3d_modeling.py     # Loads Hunyuan3D-2 once; generates meshes/*.glb from layout.json
│   ├── run_pipeline.py         # Orchestrator launching Stage 1 & Stage 2 as isolated subprocesses
│   └── utils/
│       └── mask_ops.py         # Mask filtering, RGBA cutout extraction, debug overlays
├── script/                     # Evaluation & benchmark harnesses (NOT part of the pipeline)
│   └── run_benchmark.py        # Batch runner over benchmarks/manifest.json + trimesh checks
├── blender_tools/              # Local headless Blender (bpy) scripts ONLY
│   ├── assemble_scene.py       # Imports meshes/*.glb using layout.json -> .blend + .glb
│   └── inspect_and_render.py   # Topology/manifold QA CSV + 2x2 4-angle PNG renders
├── benchmarks/                 # Fixed stress-test manifests (manifest.json)
└── docs/                       # Run guides and evaluation logs (PIPELINE_GUIDE.md)
```

---

## 3. Non-Negotiable Architectural Rules

1. **Isolated Subprocesses Between GPU Stages:**
   * `src/run_pipeline.py` **must** invoke each heavy GPU stage via `subprocess.run([sys.executable, ...], check=True)`.
   * Do not import Stage 1 and Stage 2 models into the same Python process. Letting the OS terminate each stage is how 100% of T4 VRAM is reclaimed.
2. **In-Place Replacement Over File Duplication:**
   * Git branches (`pipeline/v1.0`, `pipeline/v1.1`) preserve historical versions.
   * When upgrading a stage or replacing a model, **overwrite the existing canonical file in place** (e.g., update `src/stage1_extract.py` or `src/stage2_3d_modeling.py`).
   * **Never** create parallel variants like `stage2_batch_*.py` or 2 competing models, codes...
3. **Strict Dependency Pinning:**
   * Keep `transformers==4.57.6` and `huggingface-hub==0.36.2` pinned in `requirements.txt`.
   * Do **not** upgrade to `transformers` v5+, which renames ViT/DINOv2 attention keys and breaks downstream 3D checkpoints.
   * Do **not** re-introduce obsolete dependencies (`torchmcubes`, `rembg`, `onnxruntime`, `tsr`) unless explicitly asked.
4. **Zero-`pip` Blender Scripts:**
   * Files in `blender_tools/` must only import Python standard library modules plus Blender's built-in packages (`bpy`, `bmesh`, `mathutils`, `numpy`).
   * Parse CLI arguments after the `--` separator (`argv[argv.index("--") + 1 :]`).
5. **Preserve Hollow Geometry in Masks:**
   * Never use raw `scipy.ndimage.binary_fill_holes()` on object masks—it plugs hollow openings like eyeglass lenses and mug handles.
   * Always use area-filtered hole filling (`fill_small_holes(..., max_hole_ratio=0.005)` in `src/utils/mask_ops.py`).

---

## 4. Coding Conventions

* **Paths & CLI:** Use `pathlib.Path` everywhere (no raw string path concatenation) and `argparse` with explicit defaults and `type=Path`.
* **GPU Memory Hygiene:**
  * Wrap all inference calls in `with torch.no_grad():`.
  * Load large models **once** per subprocess (e.g., load Hunyuan3D-2 once and loop over `layout.json` objects).
  * Explicitly `del` intermediate models/tensors, call `gc.collect()`, and run `torch.cuda.empty_cache()` between sub-models inside a stage (e.g., Grounding DINO → SAM → Depth Anything V2).
* **Data Contracts:**
  * Stage 1 writes `instances/*_rgba.png`, `scene_instances_overlay.png`, `depth_preview.png`, and `layout.json`.
  * Stage 2 reads `layout.json`, writes `meshes/*.glb`, and updates per-object metrics (`faces`, `runtime_sec`) back into `layout.json`.
  * Coordinates in `layout.json` follow Blender's right-handed world convention: **`+X` right, `+Y` depth into scene, `+Z` up**.
* **Fault Tolerance in Benchmarks:**
  * `script/run_benchmark.py` must catch per-case subprocess failures, save `stdout`/`stderr` to `logs/<case_id>_error.log`, and continue running the rest of the manifest.

---

## 5. Verification & Testing Workflow

Before finalizing changes, verify against the appropriate layer:

* **Syntax & Static Check (Local):**
  ```bash
  python3 -m py_compile src/*.py src/utils/*.py script/*.py blender_tools/*.py
  ```
* **Single-Scene Smoke Test (Colab T4):**
  ```bash
  python src/run_pipeline.py \
      --image /content/drive/MyDrive/We3DAnything/input_images/still-life-james-peale.jpg \
      --prompt "apple. peach. pear. grapes. platter." \
      --out-dir /content/drive/MyDrive/We3DAnything/outputs/scenes \
      --max-objects 6
  ```
* **Targeted Stress-Test Regression (Colab T4):**
  ```bash
  python script/run_benchmark.py \
      --manifest benchmarks/manifest.json \
      --input-dir /content/drive/MyDrive/We3DAnything/input_images \
      --out-dir /content/drive/MyDrive/We3DAnything/benchmarks/v3.0 \
      --only 03_thin_eyeglasses
  ```
* **Local Scene Assembly & 4-View QA (Fedora Linux):**
  ```bash
  blender --background --python blender_tools/assemble_scene.py -- \
      --scene-dir data/outputs/scenes/still-life-james-peale

  blender --background --python blender_tools/inspect_and_render.py -- \
      --input data/outputs/scenes/still-life-james-peale/assembled_scene.glb \
      --output data/outputs/scenes/still-life-james-peale/qa
  ```

---

## 6. Documentation & Git Hygiene

* Whenever you change CLI arguments, output directory layouts, or dependencies, update **`requirements.txt`** and **`docs/PIPELINE_GUIDE.md`** in the same commit.
* Keep commits scoped to one concern (e.g., mask fix, Stage 1 layout change, or Blender assembler refinement) so benchmark diffs remain attributable.