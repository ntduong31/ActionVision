# 🎬 ActionVision - Human Detection + Action Recognition

Pipeline **nhận dạng hành vi + phát hiện người** sử dụng **YOLOv8** và **MMAction2**. Hỗ trợ đến **710 loại hành động** với model SOTA.

![MMAction2](https://img.shields.io/badge/MMAction2-OpenMMLab-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![Python](https://img.shields.io/badge/Python-3.8+-green)
![License](https://img.shields.io/badge/License-MIT-green)

## ✨ Tính Năng

| Tính năng | Mô tả |
|-----------|-------|
| 🎯 **Action Recognition** | Nhận dạng hành động từ video |
| 👤 **Human Detection** | Phát hiện người với YOLOv8 |
| 📦 **Bounding Box** | Vẽ bbox + action label overlay |
| 🎬 **Video Output** | Xuất video kết quả với visualization |
| 🚀 **3 Models** | SlowFast, VideoMAE, UniFormerV2 (SOTA) |

## 📊 Models Hỗ Trợ

| Model | Classes | Accuracy | Size | Speed |
|-------|---------|----------|------|-------|
| SlowFast R50 | 400 | 76.8% | 140MB | Nhanh |
| VideoMAE ViT-Large | 400 | 85.3% | 600MB | Trung bình |
| **UniFormerV2-L/14@336** | **710** | **SOTA** | 1.4GB | Chậm |

## 🚀 Quick Start

### 1. Cài đặt

```bash
cd ActionVision

# Cài dependencies
pip install -U openmim ultralytics
mim install mmengine "mmcv>=2.0.0,<2.2.0" "mmdet>=3.0.0"

# Clone MMAction2
git clone https://github.com/open-mmlab/mmaction2.git
cd mmaction2 && pip install -v -e . && cd ..

# Cài thêm
pip install -r requirements.txt
pip install "numpy<2" "opencv-python<4.10"
```

### 2. Tải Models

```bash
# SlowFast (76.8% accuracy, 140MB) - default
python3 download_model.py

# VideoMAE (85.3% accuracy, 600MB)
python3 download_videomae.py

# UniFormerV2 (SOTA, 710 classes, 1.4GB) - khuyên dùng
python3 download_uniformerv2.py
```

### 3. Chạy Inference

```bash
# Mặc định: UniFormerV2 (SOTA, 710 classes)
python3 inference_with_detection.py --video your_video.mp4 --output result.mp4

# Chọn model khác
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --model videomae
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --model slowfast
```

## 🎮 Sử Dụng Chi Tiết

### Pipeline Chính (Human Detection + Action Recognition)

```bash
# Cơ bản
python3 inference_with_detection.py --video video.mp4 --output result.mp4

# Với JSON output
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --output-json result.json

# Tùy chọn detection threshold
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --det-score-thr 0.6

# Top-k actions
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --topk 10

# Chạy trên CPU
python3 inference_with_detection.py --video video.mp4 --output result.mp4 --device cpu
```

### Pipeline Cơ Bản (Chỉ Action Recognition)

```bash
python3 inference.py --video video.mp4 --output-json result.json
```

## 📁 Cấu Trúc Project

```
ActionVision/
├── inference_with_detection.py  # 🎯 Pipeline chính (Human + Action)
├── inference.py                 # Action recognition only
├── download_model.py            # Tải SlowFast
├── download_videomae.py         # Tải VideoMAE  
├── download_uniformerv2.py      # Tải UniFormerV2
├── configs/                     # Model configs
├── checkpoints/                 # Model weights
├── demo_videos/                 # Videos demo
├── outputs/                     # Kết quả
├── mmaction2/                   # MMAction2 framework
├── kinetics710_labels.txt       # 710 action labels
└── LICENSE                      # MIT License
```

## 📊 Output Mẫu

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

| Lỗi | Giải pháp |
|-----|-----------|
| CUDA out of memory | `--device cpu` |
| Model not found | Chạy `download_*.py` |
| Video không decode | `sudo apt install ffmpeg` |

## 📝 Arguments

| Argument | Mô tả | Default |
|----------|-------|---------|
| `--video` | Đường dẫn video input | Required |
| `--output` | Đường dẫn video output | Required |
| `--model` | `slowfast`, `videomae`, `uniformerv2` | `uniformerv2` |
| `--device` | `cuda:0` hoặc `cpu` | Auto-detect |
| `--det-score-thr` | Ngưỡng detection | `0.5` |
| `--topk` | Số lượng top actions | `5` |
| `--output-json` | Đường dẫn JSON output | None |

## 🙏 Credits

- [MMAction2](https://github.com/open-mmlab/mmaction2) - OpenMMLab
- [YOLOv8](https://github.com/ultralytics/ultralytics) - Ultralytics
- [UniFormerV2](https://github.com/OpenGVLab/UniFormerV2) - OpenGVLab
