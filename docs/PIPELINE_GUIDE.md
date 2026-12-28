# We3DAnything (v3.0 Split-and-Assemble) — Run & Evaluation Guide

This guide documents how to run the **Prompt-Guided 2D-to-3D Split-and-Assemble** pipeline on a free single-T4 Google Colab GPU and assemble/evaluate the exported 3D scenes locally using headless Blender on Fedora Linux.

---

## Architecture Overview

```text
[Raw Photo + Text Prompt]
        │
        ▼  (Google Colab — T4 GPU, Subprocess 1)
  Stage 1: src/stage1_extract.py
  Grounding DINO + SAM + Depth Anything V2
  -> instances/*_rgba.png + scene_instances_overlay.png + depth_preview.png + layout.json
        │  (OS process exits -> 100% GPU VRAM reclaimed)
        ▼  (Google Colab — T4 GPU, Subprocess 2)
  Stage 2: src/stage2_3d_modeling.py
  Loads Hunyuan3D-2 once -> generates meshes/obj_XX_*.glb + writes metrics into layout.json
        │  (Saved to Google Drive)
        ▼  (Local Machine — Fedora Linux, CPU)
  Scene Assembly: blender_tools/assemble_scene.py
  Pinhole back-projection from layout.json -> assembled_scene.glb + .blend + assembled_preview.png
        │
        ▼  (Local Machine — Fedora Linux, CPU)
  Local QA: blender_tools/inspect_and_render.py
  Headless Blender -> Topology/Manifold Stats (blender_qa.csv) + 2x2 4-View PNGs
```

---

## Prerequisites

### 1. Google Drive Folder Layout
Create the following base directory in Google Drive before running Colab:

```text
MyDrive/We3DAnything/
├── input_images/                   # Place raw test photos here (.jpg, .png, .webp)
├── outputs/
│   └── scenes/
│       └── <image_stem>/           # Automatically populated per scene
│           ├── layout.json
│           ├── scene_instances_overlay.png
│           ├── depth_preview.png
│           ├── instances/          # Per-object RGBA cutouts (*_rgba.png)
│           └── meshes/             # Per-object 3D meshes (obj_XX_*.glb)
└── benchmarks/
    └── v3.0/                       # Populated by script/run_benchmark.py
        ├── benchmark_summary.csv
        ├── benchmark_results.json
        └── logs/                   # Per-case error tracebacks (if any fail)
```

### 2. Local Machine (Fedora Linux)
Install Blender so the `blender` CLI is available in your terminal:

```bash
sudo dnf install blender
which blender && blender --background --version
```

*(If you installed Blender via Flatpak instead, add `alias blender="flatpak run org.blender.Blender"` to your `~/.bashrc` or `~/.zshrc`.)*

---

## Part 1: Running the Pipeline on Google Colab (T4 GPU)

Open `notebooks/collab_runner.ipynb` (or a new Google Colab notebook) and set the hardware accelerator first:
**Runtime → Change runtime type → T4 GPU → Save**.

### Cell 1: Mount Drive & Clone Repositories

```python
from google.colab import drive
drive.mount("/content/drive")

!test -d /content/Hunyuan3D-2/.git || (rm -rf /content/Hunyuan3D-2 && git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git /content/Hunyuan3D-2)
!test -d /content/we3danything/.git || (rm -rf /content/we3danything && git clone -b pipeline/v1.1 --single-branch https://github.com/ReallyEzyGame/We3DAnything.git /content/we3danything)

%cd /content/we3danything
```

### Cell 2: Install Dependencies (Run Once Per Fresh Runtime)
Pins `transformers==4.57.6` and `huggingface-hub==0.36.2` so ViT/DINOv2 checkpoint keys remain compatible with Hunyuan3D-2.

```python
%cd /content/we3danything
!pip install -q --force-reinstall --no-deps "transformers==4.57.6" "huggingface-hub==0.36.2"
!pip install -q -r requirements.txt
```

> **Important:** After Cell 2 completes on a fresh Colab session, click **Runtime → Restart session** (do *not* disconnect/delete runtime) if `transformers` v5 was already imported in the kernel.

### Cell 3: Run the End-to-End Multi-Object Pipeline
Replace `--image` and `--prompt` with your target image and period-separated object nouns.

```python
%cd /content/we3danything

!python src/run_pipeline.py \
    --image /content/drive/MyDrive/We3DAnything/input_images/still-life-james-peale.jpg \
    --prompt "apple. peach. pear. grapes. platter." \
    --out-dir /content/drive/MyDrive/We3DAnything/outputs/scenes \
    --box-threshold 0.22 \
    --max-objects 6 \
    --steps 30 \
    --octree-resolution 256
```

#### Useful Standalone & CLI Options

* **Supported `src/run_pipeline.py` flags:**
  * `--image` / `--prompt` / `--out-dir` *(required)*
  * `--box-threshold` (default `0.25`), `--text-threshold` (default `0.25`), `--iou-threshold` (default `0.60`), `--max-objects` (default `8`), `--foreground-ratio` (default `0.85`)
  * `--hunyuan-dir` (default `/content/Hunyuan3D-2`), `--model-id` (default `tencent/Hunyuan3D-2`), `--subfolder` (optional, e.g. `hunyuan3d-dit-v2-mini`)
  * `--steps` (default `30`), `--octree-resolution` (default `256`), `--num-chunks` (default `20000`), `--seed` (default `42`)

* **Tune Stage 1 only (fast 2D mask & depth iteration without 3D wait):**
  ```python
  !python src/stage1_extract.py \
      --image /content/drive/MyDrive/We3DAnything/input_images/still-life-james-peale.jpg \
      --prompt "apple. peach. pear. grapes. platter." \
      --out-dir /content/drive/MyDrive/We3DAnything/outputs/scenes/still-life-james-peale \
      --box-threshold 0.18 \
      --max-objects 6
  ```

* **Re-run Stage 2 only from an existing `layout.json`:**
  ```python
  !python src/stage2_3d_modeling.py \
      --layout /content/drive/MyDrive/We3DAnything/outputs/scenes/still-life-james-peale/layout.json \
      --hunyuan-dir /content/Hunyuan3D-2 \
      --steps 30 \
      --octree-resolution 384 \
      --num-chunks 8000
  ```

### Cell 4: Visual Sanity Check in Colab
Verify Stage 1 instance separation and depth ordering before syncing `.glb` files.

```python
import matplotlib.pyplot as plt
from PIL import Image

SCENE_DIR = "/content/drive/MyDrive/We3DAnything/outputs/scenes/still-life-james-peale"

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(Image.open(f"{SCENE_DIR}/scene_instances_overlay.png"))
axes[0].set_title("1. Separated Instances")
axes[1].imshow(Image.open(f"{SCENE_DIR}/depth_preview.png"), cmap="inferno")
axes[1].set_title("2. Relative Depth Map")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
```

### Cell 5: Automated Stress-Test Benchmark Suite (Optional)
Runs `benchmarks/manifest.json` with fault tolerance, logging per-case errors to `logs/<case_id>_error.log` and writing `benchmark_summary.csv` + `benchmark_results.json`.

```python
!python script/run_benchmark.py \
    --manifest benchmarks/manifest.json \
    --input-dir /content/drive/MyDrive/We3DAnything/input_images \
    --out-dir /content/drive/MyDrive/We3DAnything/benchmarks/v3.0 \
    --only 03_thin_eyeglasses \
    --octree-resolution 384 \
    --num-chunks 8000 \
    --skip-existing
```

---

## Part 2: Local Scene Assembly & QA (Fedora Linux + Blender)

### 1. Sync Scene Folder from Google Drive
Download the generated scene folder (`MyDrive/We3DAnything/outputs/scenes/still-life-james-peale/`) into `data/outputs/scenes/still-life-james-peale/`.

### 2. Assemble Multi-Object 3D Scene in Headless Blender
Back-projects each instance `.glb` using `layout.json` pinhole coordinates (`+X` right, `+Y` depth, `+Z` up) and exports `assembled_scene.glb`, `assembled_scene.blend`, and `assembled_preview.png`:

```bash
blender --background --python blender_tools/assemble_scene.py -- \
    --scene-dir data/outputs/scenes/still-life-james-peale \
    --depth-near 2.0 \
    --depth-far 4.5
```

### 3. Run Headless Topology QA & 4-Angle Renderer
Inspects either the assembled scene or individual `meshes/*.glb` files, writing `blender_qa.csv` and stitched `2x2` renders (`front`, `right`, `back`, `left`):

```bash
blender --background --python blender_tools/inspect_and_render.py -- \
    --input data/outputs/scenes/still-life-james-peale/assembled_scene.glb \
    --output data/outputs/scenes/still-life-james-peale/qa \
    --resolution 512 \
    --samples 16
```

### 4. View Results from the Terminal
```bash
column -s, -t < data/outputs/scenes/still-life-james-peale/qa/blender_qa.csv
xdg-open data/outputs/scenes/still-life-james-peale/assembled_preview.png
xdg-open data/outputs/scenes/still-life-james-peale/qa/renders/assembled_scene_4view.png
```

---

## Part 3: Troubleshooting Known Issues

| Symptom / Error | Cause | Fix |
| :--- | :--- | :--- |
| `RuntimeError: Missing key(s) in state_dict...` | Colab loaded `transformers` v5, which renamed ViT/DINOv2 attention keys. | Run `!pip install --force-reinstall --no-deps "transformers==4.57.6" "huggingface-hub==0.36.2"` and click **Runtime → Restart session**. |
| `ModuleNotFoundError: No module named 'hy3dgen'` | `/content/Hunyuan3D-2` was not cloned or `--hunyuan-dir` points elsewhere. | Clone `https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git` to `/content/Hunyuan3D-2` or pass `--hunyuan-dir`. |
| `CUDA out of memory` during Stage 2 at `--octree-resolution 384` | High octree resolution increases marching-cubes chunk memory on 16 GB T4. | Lower `--num-chunks` from `20000` to `8000` (or `4000`). |
| Stage 1 misses small or stylized objects | Grounding DINO confidence is below default `0.25` or prompt uses relational sentences. | Use period-separated object nouns (`"apple. platter."`) and lower `--box-threshold` to `0.18`–`0.20`. |
| Hollow openings (eyeglass lenses, mug handles) look plugged | Using unfiltered hole filling on SAM masks. | Keep area-filtered `fill_small_holes(..., max_hole_ratio=0.005)` in `src/utils/mask_ops.py`. |
