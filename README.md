# 🎬 ActionVision - Human Detection + Action Recognition

Production-ready pipeline for **Behavior Detection** integrating **YOLOv8** (Human Detection) and **MMAction2** (Action Recognition). Supports up to **710 action classes** with SOTA models.

![MMAction2](https://img.shields.io/badge/MMAction2-OpenMMLab-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![Python](https://img.shields.io/badge/Python-3.8+-green)
![License](https://img.shields.io/badge/License-MIT-green)

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 **Action Recognition** | Recognize human actions from video inputs |
| 👤 **Human Detection** | Detect multiple persons using YOLOv8 |
| 📦 **Visualization** | Bounding boxes + action label overlays |
| 🎬 **Video Output** | Export processed video with rich visualization |
| 🚀 **Multi-Model** | Supports SlowFast, VideoMAE, and UniFormerV2 (SOTA) |

## 📊 Supported Models

| Model | Classes | Accuracy (K400) | Size | Speed |
|-------|---------|-----------------|------|-------|
| SlowFast R50 | 400 | 76.8% | 140MB | Fast |
| VideoMAE ViT-Large | 400 | 85.3% | 600MB | Medium |
| **UniFormerV2-L/14@336** | **710** | **SOTA** | 1.4GB | Slow |

## 🚀 Quick Start

### 1. Installation

```bash
cd ActionVision

# Install dependencies
pip install -U openmim ultralytics
mim install mmengine "mmcv>=2.0.0,<2.2.0" "mmdet>=3.0.0"

# Clone & Install MMAction2
git clone https://github.com/open-mmlab/mmaction2.git
cd mmaction2 && pip install -v -e . && cd ..

# Install additional requirements
pip install -r requirements.txt
pip install "numpy<2" "opencv-python<4.10"
```

### 2. Download Models

```bash
# SlowFast (76.8% accuracy, 140MB) - default
python3 download_model.py

# VideoMAE (85.3% accuracy, 600MB)
python3 download_videomae.py

# UniFormerV2 (SOTA, 710 classes, 1.4GB) - Recommended
python3 download_uniformerv2.py
```

### 3. Run Inference

```bash
# Default: UniFormerV2 (SOTA, 710 classes)
python3 inference_with_detection.py --video your_video.mp4 --output result.mp4

# Choose a different model
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --model videomae
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --model slowfast
```

## 🎮 Detailed Usage

### Main Pipeline (Human Detection + Action Recognition)

```bash
# Basic usage
python3 inference_with_detection.py --video video.mp4 --output result.mp4

# With JSON output
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --output-json result.json

# Custom detection threshold
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --det-score-thr 0.6

# Show Top-K actions
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --topk 10

# Run on CPU
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --device cpu
```

### Basic Pipeline (Action Recognition Only)

```bash
python3 inference.py --video video.mp4 --output-json result.json
```

## 📁 Project Structure

```
ActionVision/
├── inference_with_detection.py  # 🎯 Main Pipeline (Human + Action)
├── inference.py                 # Action recognition only script
├── download_model.py            # Downloader for SlowFast
├── download_videomae.py         # Downloader for VideoMAE  
├── download_uniformerv2.py      # Downloader for UniFormerV2
├── configs/                     # Model configurations
├── checkpoints/                 # Model weights
├── demo_videos/                 # Demo videos
├── outputs/                     # Inference outputs
├── mmaction2/                   # MMAction2 framework source
├── kinetics710_labels.txt       # 710 action classes list
└── LICENSE                      # MIT License
```

## 📊 Sample Output

```
=================================================================
   🎬 Human Detection + Action Recognition Pipeline
   Model: UniFormerV2-L/14@336 (710 classes, Accuracy: SOTA)
=================================================================

🎮 GPU: NVIDIA GeForce RTX 4070 SUPER
✓ Models loaded successfully!

🎬 Processing video: demo_videos/fight.mp4
   📐 Resolution: 2160x3840
   🎞️  FPS: 30.0
   📊 Total frames: 422

✓ Main action: fencing (sport) (66.0%)

📊 Top-5 Actions:
--------------------------------------------------
   1. fencing (sport)     ███████████████████░░░  66.0%
   2. climbing a rope     ██████░░░░░░░░░░░░░░░░  20.9%
   3. clean and jerk      ░░░░░░░░░░░░░░░░░░░░░░   2.3%
   4. battle rope training░░░░░░░░░░░░░░░░░░░░░░   2.0%
   5. carrying weight     ░░░░░░░░░░░░░░░░░░░░░░   1.8%
--------------------------------------------------

✓ Video saved: outputs/fight.mp4
✓ Processed 422 frames
✓ Average persons detected: 2.0
```

## 🔧 Troubleshooting

| Error | Solution |
|-----|-----------|
| CUDA out of memory | Use `--device cpu` |
| Model not found | Run `download_*.py` scripts |
| Video decoding error | `sudo apt install ffmpeg` |

## 📝 Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--video` | Path to input video | Required |
| `--output` | Path to output video | Required |
| `--model` | `slowfast`, `videomae`, `uniformerv2` | `uniformerv2` |
| `--device` | `cuda:0` or `cpu` | Auto-detect |
| `--det-score-thr` | Human detection confidence threshold | `0.5` |
| `--topk` | Number of top actions to display | `5` |
| `--output-json` | Path to save results as JSON | None |

## 🙏 Credits

- [MMAction2](https://github.com/open-mmlab/mmaction2) - OpenMMLab
- [YOLOv8](https://github.com/ultralytics/ultralytics) - Ultralytics
- [UniFormerV2](https://github.com/OpenGVLab/UniFormerV2) - OpenGVLab
