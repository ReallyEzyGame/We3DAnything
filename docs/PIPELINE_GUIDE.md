# We3DAnything (`pipeline/v1.0`) — Run & Evaluation Guide

This guide documents how to run the **Prompt-Guided Image-to-3D** pipeline on a free single-T4 Google Colab GPU and evaluate the exported `.glb` meshes locally using headless Blender on Fedora Linux.

---

## Architecture Overview

```text
[Raw Photo + Text Prompt]
        │
        ▼  (Google Colab — T4 GPU, Subprocess 1)
  Stage 1: src/stage1_extract.py
  Grounding DINO + SAM -> Unified Mask -> Cutout PNG (0.5 mid-gray)
        │  (OS process exits -> 100% GPU VRAM reclaimed)
        ▼  (Google Colab — T4 GPU, Subprocess 2)
  Stage 2: src/stage2_triposr.py
  TripoSR -> Marching Cubes -> Blender-ready .glb + metrics.csv
        │  (Saved to Google Drive)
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
├── input_images/          # Place your raw test photos here (.jpg, .png, .webp)
└── outputs/               # Automatically populated by Colab
    ├── cutouts/           # Mask overlays (*_overlay.png) and cutouts (*_cutout_gray.png)
    ├── meshes/            # Exported 3D models (*.glb)
    └── metrics.csv        # Inference runtime, peak VRAM, vertex/face count, file size
```

### 2. Local Machine (Fedora Linux)
Install Blender so the `blender` CLI is available in your terminal:

```bash
# Option A: Fedora repo (recommended — puts `blender` directly in /usr/bin/blender)
sudo dnf install blender

# Verify installation
which blender && blender --background --version
```

*(If you installed Blender via Flatpak instead, add `alias blender="flatpak run org.blender.Blender"` to your `~/.bashrc` or `~/.zshrc`.)*

---

## Part 1: Running the Pipeline on Google Colab (T4 GPU)

Open a new Google Colab notebook and set the hardware accelerator first:
**Runtime → Change runtime type → T4 GPU → Save**.

### Cell 1: Mount Drive & Clone Repositories
Checks for actual source files (`tsr/system.py` and `.git`) so incomplete folders never silently skip cloning, and removes any shadowing `tsr` package.

```python
from google.colab import drive
drive.mount("/content/drive")

# 1. Remove any unrelated 'tsr' package that could shadow TripoSR
!pip uninstall -y tsr

# 2. Clone TripoSR into fast local storage (/content)
!test -f /content/TripoSR/tsr/system.py || (rm -rf /content/TripoSR && git clone [https://github.com/VAST-AI-Research/TripoSR.git](https://github.com/VAST-AI-Research/TripoSR.git) /content/TripoSR)

# 3. Clone We3DAnything (pipeline/v1.0)
!test -d /content/we3danything/.git || (rm -rf /content/we3danything && git clone -b pipeline/v1.0 --single-branch [https://github.com/ReallyEzyGame/We3DAnything.git](https://github.com/ReallyEzyGame/We3DAnything.git) /content/we3danything)

%cd /content/we3danything
!ls -la /content/TripoSR/tsr/system.py
```

### Cell 2: Install Dependencies (Run Once Per Fresh Runtime)
Compiles `torchmcubes` against Colab's active PyTorch and pins `transformers==4.57.6` so TripoSR's `ViTModel` checkpoint keys match.

```python
%cd /content/we3danything

# Build torchmcubes against Colab's PyTorch/CUDA
!pip install -q --upgrade setuptools scikit-build-core pybind11
!pip install -q --no-build-isolation git+[https://github.com/tatsy/torchmcubes.git](https://github.com/tatsy/torchmcubes.git)

# Pin transformers v4 & huggingface-hub 0.36.x + runtime deps
!pip install -q --force-reinstall --no-deps "transformers==4.57.6" "huggingface-hub==0.36.2"
!pip install -q -r requirements.txt
!pip install -q "rembg[cpu]"
```

> **Important:** After Cell 2 completes on a fresh Colab session, click **Runtime → Restart session** (do *not* disconnect/delete runtime) so Python unloads Colab's default `transformers` v5 from memory.

### Cell 3: Run the Full End-to-End Pipeline
Replace `picnic.jpg` and `--prompt` with your target image and lowercase, period-separated object nouns.

```python
%cd /content/we3danything

!python src/run_pipeline.py \
    --image /content/drive/MyDrive/We3DAnything/input_images/picnic.jpg \
    --prompt "picnic blanket. fruits." \
    --out-dir /content/drive/MyDrive/We3DAnything/outputs \
    --triposr-dir /content/TripoSR \
    --box-threshold 0.25 \
    --chunk-size 8192 \
    --mc-resolution 256
```

#### Useful Standalone Commands (For Fast Iteration)

* **Tune Stage 1 only (no 3D wait):** Use this to adjust `--prompt` or `--box-threshold` until the red mask overlay is clean.
  ```python
  !python src/stage1_extract.py \
      --image /content/drive/MyDrive/We3DAnything/input_images/picnic.jpg \
      --prompt "picnic blanket. apple. banana. basket." \
      --out-dir /content/drive/MyDrive/We3DAnything/outputs/cutouts \
      --box-threshold 0.18
  ```
* **Re-run Stage 2 only (skip segmentation):** Useful if you want to compare `--mc-resolution 256` vs. `320` or lower `--chunk-size` to `4096`.
  ```python
  !python src/stage2_triposr.py \
      --input /content/drive/MyDrive/We3DAnything/outputs/cutouts/picnic_cutout_gray.png \
      --output /content/drive/MyDrive/We3DAnything/outputs/meshes/picnic.glb \
      --triposr-dir /content/TripoSR \
      --chunk-size 8192 \
      --mc-resolution 256 \
      --metrics-csv /content/drive/MyDrive/We3DAnything/outputs/metrics.csv
  ```

### Cell 4: Visual Sanity Check in Colab
Verify the Stage 1 mask before downloading `.glb` files. Most 3D distortions trace back to a missed or clipped 2D mask.

```python
import matplotlib.pyplot as plt
from PIL import Image

STEM = "picnic"  # Change to match your input filename without extension
CUTOUT_DIR = "/content/drive/MyDrive/We3DAnything/outputs/cutouts"

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(Image.open(f"{CUTOUT_DIR}/{STEM}_overlay.png"))
axes[0].set_title("1. Detected Mask Overlay")
axes[1].imshow(Image.open(f"{CUTOUT_DIR}/{STEM}_cutout_gray.png"))
axes[1].set_title("2. Mid-Gray Cutout Sent to TripoSR")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
```

---

## Part 2: Local Inspection & Evaluation (Fedora Linux + Blender)

### 1. Sync Outputs from Google Drive
Download the generated files from `MyDrive/We3DAnything/outputs/` into your local repo:
* Place `.glb` files in `data/outputs/meshes/`
* Place `metrics.csv` in `data/outputs/metrics.csv`

### 2. Run Headless Blender QA & 4-Angle Renderer
From your local repository root, run:

```bash
blender --background --python blender_tools/inspect_and_render.py -- \
    --input data/outputs/meshes \
    --output data/outputs/blender_qa \
    --resolution 512 \
    --samples 16
```

*(Add `--keep-individual` if you want separate `front`, `right`, `back`, and `left` PNGs in addition to the stitched `2x2` grid.)*

### 3. View Results from the Terminal
```bash
# Inspect formatted geometry stats
column -s, -t < data/outputs/blender_qa/blender_qa.csv

# Inspect Colab runtime & VRAM logs
column -s, -t < data/outputs/metrics.csv

# Open a 2x2 4-angle comparison grid
xdg-open data/outputs/blender_qa/renders/picnic_4view.png
```

### 4. Interactive Inspection in Blender GUI (Optional)
If a render looks suspicious, open the `.glb` interactively:
1. Launch Blender → **File → Import → glTF 2.0 (.glb/.gltf)**.
2. Press **`Z` → Material Preview** (TripoSR stores colors as vertex colors, which appear flat gray in default Solid view).
3. Press **`Z` → Wireframe** to inspect triangle density and surface artifacts.

---

## Part 3: Pipeline Evaluation Framework

To evaluate `pipeline/v1.0` objectively (and compare against future upgrades like Hunyuan3D-2.0 or spatial prompt parsing), run the exact same **benchmark set** through every version.

### Recommended Starter Benchmark Set (5–10 Images)
| Category | Example Image & Prompt | What It Tests |
| :--- | :--- | :--- |
| **1. Clean Single Object** | Studio chair (`"chair."`) | Baseline geometry & color fidelity |
| **2. Cluttered Scene** | Coffee mug on a messy desk (`"coffee mug."`) | Stage 1 prompt isolation vs. background clutter |
| **3. Thin / Detailed Parts** | Eyeglasses or bicycle (`"eyeglasses."`) | Marching cubes resolution limits & broken geometry |
| **4. Multi-Item Diorama** | Picnic blanket with fruits on grass (`"picnic blanket. fruits."`) | Multi-mask merging, thin surfaces, small object detail |
| **5. Partial Occlusion** | Object partially behind another item | Failure mode analysis for future inpainting work |

### Quantitative Metrics to Track
| Source | Metric | What Good Looks Like |
| :--- | :--- | :--- |
| `metrics.csv` | `runtime_sec` | Under ~15s total for Stage 2 on T4 |
| `metrics.csv` | `peak_vram_gb` | Safely under 14 GB on a 16 GB T4 |
| `metrics.csv` | `file_size_mb` | Raw TripoSR is often 10–30 MB (flag if heavy) |
| `blender_qa.csv` | `triangles` | Baseline reference for later mesh decimation |
| `blender_qa.csv` | `non_manifold_edges` & `is_watertight` | `0` non-manifold edges / `True` watertight |
| `blender_qa.csv` | `bbox_x / bbox_y / bbox_z` | Checks aspect ratio & tilted/sideways orientation |

### Qualitative Visual Scorecard (Score 1–5 per 4-View Grid)
Record a quick 1–5 rating for each test image in your experiment notes:
1. **Mask Accuracy (`*_overlay.png`):** Did Stage 1 capture all target items without grabbing background grass/desk?
2. **Front Fidelity (Top-Left view):** Does the front match the 2D cutout's shape and colors?
3. **Back Hallucination (Bottom-Left view):** Is the unseen back coherent, or flat/smeared/distorted?
4. **Proportions & Orientation (Right/Left views):** Is the object upright and properly proportioned in depth?

---

## Part 4: Troubleshooting Known Issues

| Symptom / Error | Cause | Fix |
| :--- | :--- | :--- |
| `RuntimeError: Missing key(s) in state_dict: "image_tokenizer.model.layers.0.attention.q_proj..."` | Colab loaded `transformers` v5, which renamed `ViTModel` keys. | Run `!pip install --force-reinstall --no-deps "transformers==4.57.6" "huggingface-hub==0.36.2"` and click **Runtime → Restart session**. |
| `ModuleNotFoundError: No module named 'tsr.system'` | `/content/TripoSR` is empty/incomplete, or an unrelated `tsr` package in `dist-packages` is shadowing it. | Run `!pip uninstall -y tsr && rm -rf /content/TripoSR && git clone https://github.com/VAST-AI-Research/TripoSR.git /content/TripoSR`. |
| `No onnxruntime backend found` (`rembg`) | TripoSR's `tsr/utils.py` imports `rembg` on startup even when Stage 2 skips background removal. | Install `!pip install -q "rembg[cpu]"` and keep `rembg[cpu]` in `requirements.txt`. |
| `CUDA out of memory` during Stage 2 | Marching cubes surface extraction spiked VRAM on a complex mesh. | Lower `--chunk-size` from `8192` to `4096` (or `2048`). |
| Stage 1 misses small objects (e.g., individual fruits) | Grounding DINO confidence is below default `0.25` or prompt uses relational phrasing. | Use lowercase period-separated nouns (e.g., `"picnic blanket. apple. banana."`) and lower `--box-threshold` to `0.18`. |
| Model looks solid gray in Blender GUI | Blender defaults to Solid viewport shading, which hides vertex colors. | Press **`Z` → Material Preview** (or render via `inspect_and_render.py`). |