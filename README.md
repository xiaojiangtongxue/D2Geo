# D2Geo: Direction-Guided and Distance-Aware Network for Cross-View Text-to-Satellite Geo-Localization

Official implementation of D2Geo — a cross-view text-to-satellite geo-localization framework that enhances CLIP with a **Directional Spatial Decoder (DSD)** and **GeoSoftInfoNCE** loss for geographic-aware representation learning.

> **Based on code from [CVG-Text](https://github.com/yejy53/CVG-Text) — thanks to the original authors.**

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Step 1: Environment Setup](#step-1-environment-setup)
- [Step 2: Dataset Preparation](#step-2-dataset-preparation)
- [Step 3: Configuration](#step-3-configuration)
- [Step 4: Training](#step-4-training)
- [Step 5: Evaluation](#step-5-evaluation)
- [Step 6: Multi-city Training](#step-6-multi-city-training)
- [Step 7: CVACT-Text Dataset (UTM)](#step-7-cvact-text-dataset-utm)
- [Command-line Arguments Reference](#command-line-arguments-reference)
- [Project Structure](#project-structure)
- [Key Design Decisions](#key-design-decisions)
- [FAQ](#faq)
- [Citation](#citation)
- [License](#license)

---

## Overview

Cross-view geo-localization matches ground-level images/text against satellite imagery. D2Geo addresses two key challenges:

1. **Spatial layout alignment**: The DSD module injects geometric priors to align satellite image patches with directional text descriptions (Left/Front/Right).
2. **Geographic false negatives**: GeoSoftInfoNCE converts hard one-hot labels into soft labels weighted by geographic proximity, respecting Tobler's first law of geography.

## Text Encoding: Global vs. Directional

D2Geo uses a dual-path text encoding strategy:

- **Global text feature** (`txt_g`): Encoded from the **raw original text** (e.g., `"I am at a busy intersection with a wide road running east-west, marked with crosswalks and multiple lanes for vehicles. On the north side stands the modern Salesforce Tower, ...."`). This provides a holistic scene description for the global contrastive loss.
- **Directional text features** (`t_left`, `t_front`, `t_right`): Parsed from the structured text's direction tags. Each direction is encoded independently and paired with the corresponding DSD visual feature.

This design keeps the global CLS representation clean (no directional bias) while letting the DSD module specialize in directional alignment.


## Quick Start

If you already have the dataset prepared and just want to launch training:

```bash
# Install dependencies
pip install -r requirements.txt

# Edit config.yaml with your dataset paths, then:
python train.py \
    --model CLIP-L/14@336 \
    --version NewYork-mixed \
    --batch_size 10 \
    --lr 1e-5 \
    --epochs 40 \
    --dsd \
    --hard_negative \
    --geo_soft
```

---

## Step 1: Environment Setup

### 1.1 Create a conda environment (recommended)

```bash
conda create -n d2geo python=3.9 -y
conda activate d2geo
```

### 1.2 Install PyTorch

Choose the appropriate command for your CUDA version. Example for CUDA 12.1:

```bash
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
```

> **Note**: The project has been tested with `torch==2.4.0+cu121`. Other versions should also work as long as the API is compatible.

### 1.3 Install other dependencies

```bash
pip install -r requirements.txt
```

This will install the exact versions of all required packages:

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | 2.4.0 | Deep learning framework |
| `torchvision` | 0.19.0 | Image transforms |
| `openai-clip` | 1.0.1 | OpenAI CLIP model |
| `open-clip-torch` | 3.3.0 | OpenCLIP models |
| `numpy` | 1.26.4 | Numerical computing |
| `tqdm` | 4.67.3 | Progress bars |
| `pyyaml` | 6.0.3 | YAML config parsing |
| `Pillow` | 11.3.0 | Image loading |
| `tensorboard` | 2.20.0 | Training visualization |
| `transformers` | 4.49.0 | HuggingFace models (BLIP) |

### 1.4 Verify the installation

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

Expected output should show CUDA available: `True`.

---

## Step 2: Dataset Preparation

### 2.1 Download the CVG-Text dataset

The CVG-Text dataset (used in the paper) contains satellite imagery with GPS-embedded filenames and structured text descriptions.

**Dataset link:** [https://huggingface.co/datasets/LHL3341/CVG-Text_full](https://huggingface.co/datasets/LHL3341/CVG-Text_full)

Download it and organize as follows:

```
/path/to/dataset/
├── satellite/
│   ├── NewYork-satellite/
│   │   ├── 40.748,-73.985_streetview.jpg   # GPS embedded in filename
│   │   ├── 40.749,-73.986_streetview.jpg
│   │   └── ...
│   ├── Tokyo-satellite/
│   ├── Brisbane-satellite/
│   ├── NewYork-satellite-photos/            # Narrow-FOV variant
│   ├── Tokyo-satellite-photos/
│   └── Brisbane-satellite-photos/
├── annotation/
│   ├── train.json                           # Original train annotations
│   ├── test.json                            # Original test annotations
│   ├── train_with_geoentity_struct.json     # Structured text (with <LEFT>/<FRONT>/<RIGHT>)
│   └── test_with_geoentity_struct.json
└── checkpoints/                             # Model checkpoints (empty initially)
```

### 2.2 Key filename convention

Filenames must be in the format `lat,lon_<optional_suffix>.jpg`, e.g.:
- `40.748,-73.985.jpg`
- `-33.868,151.209_streetview.jpg`

The latitude and longitude are parsed from the filename and used for:
- **GeoSoftInfoNCE** loss (geographic distance weighting)
- **Hard negative sampling** (geographically close negatives)

### 2.3 Structured text format

The structured annotations follow this format with directional tags:

```json
{
  "40.748,-73.985.jpg": "urban area with high buildings; <LEFT> park with trees; <FRONT> glass skyscraper; <RIGHT> residential block",
  ...
}
```

When DSD is enabled (`--dsd`), the dataset loader automatically switches to the `train_with_geoentity_struct.json` / `test_with_geoentity_struct.json` annotation files.

---

## Step 3: Configuration

Edit `config.yaml` to point to your local paths:

```yaml
# D2Geo Configuration

hf_endpoint: "https://huggingface.co"

custom_paths: []

# Pretrained model paths (optional — leave default to download from HuggingFace)
pretrained_paths:
  openclip_l14: "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"
  openclip_h14: "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
  eva2_clip_b16: ""      # path to local checkpoint or leave empty
  eva2_clip_l14_336: ""  # path to local checkpoint or leave empty
  blip_b: "Salesforce/blip-itm-base-coco"
  blip_l: "Salesforce/blip-itm-large-coco"

# Dataset paths — UPDATE THESE
paths:
  sat_root_dir: "/data/dataset/satellite"
  osm_root_dir: "/data/dataset/osm"
  stv_root_dir: "/data/dataset/streetview"
  trainset_path: "/data/dataset/annotation/train.json"
  testset_path: "/data/dataset/annotation/test.json"
  checkpoint_dir: "/data/checkpoints"
```

> **Important**: The `{version}` placeholder in paths (e.g., `/data/dataset/satellite/{version}-satellite/`) is automatically replaced with the city name (e.g., `NewYork`) at runtime based on the `--version` argument.

---

## Step 4: Training

### 4.1 Single city training (e.g., NewYork-mixed)

The `-mixed` suffix means training on both panorama and narrow-FOV images:

```bash
python train.py \
    --model CLIP-L/14@336 \
    --version NewYork-mixed \
    --batch_size 10 \
    --lr 1e-5 \
    --epochs 40 \
    --dsd \
    --hard_negative \
    --geo_soft \
    --geo_soft_sigma 600.0 \
    --geo_soft_alpha 0.3 \
    --img_type sat \
    --dataset CVG-Text \
    --note d2geo
```

### 4.2 Training without DSD (baseline CLIP)

To run a baseline experiment without the DSD module:

```bash
python train.py \
    --model CLIP-L/14@336 \
    --version NewYork-mixed \
    --batch_size 10 \
    --lr 1e-5 \
    --epochs 40 \
    --img_type sat \
    --dataset CVG-Text
```

> **Note**: When `--dsd` is not specified, structured text labels are **not** loaded, and the model falls back to standard InfoNCE loss (`clip_forward`). GeoSoftInfoNCE and the directional auxiliary loss are only available when DSD is enabled — they require structured text to parse directional tags.

### 4.3 Resume training from a checkpoint

```bash
python train.py --resume
# When prompted, enter the path to the checkpoint file
```

### 4.4 Monitor training with TensorBoard

Training logs are written to `./tflogs/`. Launch TensorBoard to monitor:

```bash
tensorboard --logdir ./tflogs --port 6006
```

Then open `http://localhost:6006` in your browser.

### 4.5 What to expect during training

```
Using device: cuda
Model loaded. Total parameters: 427.62M
Train images: 3456, Test images: 864

||----- ZERO-SHOT EVALUATION -----||
Overall Results:
R@1: 12.34%
R@5: 34.56%
R@10: 45.67%
Avg Deviation: 1.23 km
L@50: 8.90%

Epoch 1/40:   100%|████████| 346/346 [02:15<00:00]
Epoch 1/40: Loss = 3.2145

||----- EVALUATION -----||
Overall Results:
R@1: 38.54%
...
New best model saved: R@1 = 38.54%
```

---

## Step 5: Evaluation

### 5.1 Evaluate a trained checkpoint

```bash
python train.py --resume
# Enter your checkpoint path when prompted
```

The script will:
1. Load the checkpoint
2. Run evaluation on the test set
3. Print metrics

### 5.2 Metrics reported

| Metric | Description |
|--------|-------------|
| **R@1** | Recall@1 — percentage of queries where the correct match is ranked first (within GPS-constrained top-100 candidates) |
| **R@5** | Recall@5 — correct match in top-5 |
| **R@10** | Recall@10 — correct match in top-10 |
| **L@50** | Localization@50m — percentage of queries where top-1 is within 50 meters of ground truth |
| **L@100** | Localization@100m |
| **L@150** | Localization@150m |
| **Deviation** | Average distance (km) between top-1 prediction and ground truth |

---

## Step 6: Multi-city Training

### 6.1 Train on all cities (separate variants)

```bash
python train.py \
    --allcity \
    --model CLIP-L/14@336 \
    --batch_size 10 \
    --lr 1e-5 \
    --epochs 40 \
    --dsd \
    --hard_negative \
    --geo_soft
```

This trains on `NewYork`, `Tokyo`, and `Brisbane` datasets jointly. Evaluation reports per-city metrics and their average.

### 6.2 Train on all cities (mixed variants)

```bash
python train.py \
    --allcitymixed \
    --model CLIP-L/14@336 \
    --batch_size 10 \
    --lr 1e-5 \
    --epochs 40 \
    --dsd \
    --hard_negative \
    --geo_soft
```

This additionally includes both panorama (`-satellite`) and narrow-FOV (`-satellite-photos`) variants for each city.

---

## Step 7: CVACT-Text Dataset (UTM)

D2Geo also supports the **CVACT-Text** dataset, which uses UTM coordinates instead of latitude/longitude.

### 7.1 Dataset link

- **Text annotations:** [https://huggingface.co/datasets/JunHe0915/CVACT-Text](https://huggingface.co/datasets/JunHe0915/CVACT-Text)
- **Images:** from [https://github.com/Liumouliu/OriCNN](https://github.com/Liumouliu/OriCNN)

### 7.2 Key differences from CVG-Text

| Aspect | CVG-Text | CVACT-Text |
|--------|----------|------------|
| Cities | NewYork / Tokyo / Brisbane | Single dataset, no city split |
| Path template | `{version}-satellite` etc. | Hard-coded paths in config |
| `--version` | Required (city name) | Not used |
| Coordinates | Latitude/Longitude (degrees) | UTM (Easting/Northing, meters) |
| Distance metric | Haversine | Euclidean |
| L@K thresholds | 0.05 / 0.1 / 0.15 km | 50 / 100 / 150 m (direct) |
| Sampler coord_type | `latlon` | `utm` |
| Evaluation function | `cal_score` | `cal_score_utm` |
| Config file | `config.yaml` | `CVACT-Text_dataset.yaml` |

### 7.3 Training on CVACT-Text

```bash
python train.py \
    --model CLIP-L/14@336 \
    --batch_size 10 \
    --lr 1e-5 \
    --epochs 40 \
    --dsd \
    --hard_negative \
    --geo_soft \
    --dataset CVACT-Text
```

> **Note**: No `--version` argument is needed for CVACT-Text. The `--version` parameter is ignored when `--dataset CVACT-Text` is set.

The code automatically:
- Uses `CVACT-Text_dataset.yaml` for path configuration
- Switches `GeoHardNegativeSampler` to `coord_type='utm'` (Euclidean distance)
- Uses `cal_score_utm` for evaluation (vectorized UTM distance matrix)

### 7.4 Prepare CVACT-Text dataset config

Create `CVACT-Text_dataset.yaml` with paths pointing to your CVACT-Text data. Unlike CVG-Text, CVACT-Text does not use `{version}` placeholders — all paths are fixed.

Example layout:

```
/path/to/cvact-text/
├── satellite/               # Satellite images with GPS-embedded filenames
├── streetview/              # Ground-level images
├── train.json               # Training annotations
├── test.json                # Test annotations
├── train_with_geoentity_struct.json
└── test_with_geoentity_struct.json
```

---

## Command-line Arguments Reference

### Core arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model` | str | `CLIP-L/14@336` | CLIP backbone: `CLIP-L/14@336`, `openclip-l/14`, `openclip-h/14`, `eva2-clip-l/14@336`, `eva2-clip-b/16`, `blip-b` |
| `--version` | str | `NewYork-mixed` | City version: `NewYork`, `Tokyo`, `Brisbane`, `NewYork-mixed`, etc. |
| `--dataset` | str | `CVG-Text` | Dataset: `CVG-Text` or `CVACT-Text` |
| `--img_type` | str | `sat` | Image type: `sat`, `osm`, `stv` |
| `--lr` | float | `1e-5` | Learning rate for backbone |
| `--batch_size` | int | `10` | Training batch size |
| `--epochs` | int | `40` | Number of training epochs |
| `--expand` | flag | True | Expand text position embedding to 300 tokens |
| `--logging` | flag | True | Enable logging to file |
| `--resume` | flag | False | Resume from checkpoint |
| `--note` | str | `d2geo` | Experiment note for log file naming |

### DSD & structured text

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--dsd` | flag | True | Enable DSD module + structured text labels |

### Hard negative sampling

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--hard_negative` | flag | True | Enable geography-aware hard negative sampling |

### GeoSoftInfoNCE

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--geo_soft` | flag | True | Enable GeoSoftInfoNCE loss |
| `--geo_soft_sigma` | float | `600.0` | Distance decay temperature (meters). Weight ≈ 0.37 at this distance |
| `--geo_soft_alpha` | float | `0.3` | Initial soft label mixing ratio |
| `--geo_soft_alpha_floor` | float | `0.05` | Floor for cosine decay of alpha |

### Multi-city training

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--allcity` | flag | False | Train on all cities jointly |
| `--allcitymixed` | flag | False | Train on all cities with mixed (pano + narrow-FOV) variants |

---

## Project Structure

```
D2Geo/
├── train.py            # Main training script
├── dsd.py              # Directional Spatial Decoder module
├── losses.py           # GeoSoftInfoNCE loss + DSD forward pass
├── evaluate.py         # Evaluation metrics (R@K, L@K, cal_score_utm)
├── dataset.py          # OSMTextImageDataset
├── model_loader.py     # CLIP/OpenCLIP model loading
├── utils.py            # Logging, seeding, GeoHardNegativeSampler, pos-emb utilities
├── config.yaml         # Configuration template
├── requirements.txt    # Exact dependency versions
└── README.md           # This file
```

---

## FAQ

### Q: How do I use a different CLIP backbone?

Pass the model name to `--model`. Supported options:
- `CLIP-L/14@336` — OpenAI CLIP ViT-L/14 @ 336px
- `openclip-l/14` — OpenCLIP ViT-L/14
- `openclip-h/14` — OpenCLIP ViT-H/14
- `eva2-clip-l/14@336` — EVA-02 CLIP ViT-L/14
- `eva2-clip-b/16` — EVA-02 CLIP ViT-B/16
- `blip-b` — BLIP base

### Q: What if I don't have structured text annotations?

Structured text annotations (with `<LEFT>`, `<FRONT>`, `<RIGHT>` tags) for both CVG-Text and CVACT-Text are already provided in the `struct_annotation/` folder within this project:

```
struct_annotation/
├── CVG-Text/
│   ├── NewYork/
│   ├── NewYork-photos/
│   ├── Tokyo/
│   ├── Tokyo-photos/
│   ├── Brisbane/
│   └── Brisbane-photos/
└── CVACT-Text/
    ├── train_with_geoentity_struct.json
    └── test_with_geoentity_struct.json
```

To use them, set `trainset_path` and `testset_path` in `config.yaml` (or `CVACT-Text_dataset.yaml`) to point to the corresponding `train_with_geoentity_struct.json` / `test_with_geoentity_struct.json` files for each city under `struct_annotation/`. When DSD is enabled (`--dsd`), the code will use these annotations automatically.

If you prefer not to use directional information at all, disable DSD by omitting the `--dsd` flag. The model falls back to standard CLIP training with regular text annotations and standard InfoNCE loss (`clip_forward`). Note that **GeoSoftInfoNCE requires DSD** and is unavailable in this mode. Hard negative sampling, however, remains available independently of DSD.

---

## Citation

If you find this code useful for your research, please cite the original CVG-Text work:

```bibtex
@inproceedings{ye2025cross,
  title={Where am i? cross-view geo-localization with natural language descriptions},
  author={Ye, Junyan and Lin, Honglin and Ou, Leyan and Chen, Dairong and Wang, Zihao and Zhu, Qi and He, Conghui and Li, Weijia},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={5890--5900},
  year={2025}
}
```

---

## License

This project is released under the MIT License.

## Acknowledgments

This code is built upon [CVG-Text](https://github.com/yejy53/CVG-Text). We thank the original authors for making their code publicly available.
