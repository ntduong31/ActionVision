#!/bin/bash
# =============================================================================
# Script Cài Đặt Môi Trường cho MMAction2 Behavior Detection
# =============================================================================
# Script này tự động:
# 1. Phát hiện GPU (CUDA) hoặc CPU
# 2. Tạo conda environment
# 3. Cài đặt PyTorch với version phù hợp
# 4. Cài đặt mmengine, mmcv, mmaction2 qua MIM
# 5. Verify cài đặt
# =============================================================================

set -e  # Dừng nếu có lỗi

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
ENV_NAME="behavior_detection"
PYTHON_VERSION="3.9"

echo -e "${BLUE}"
echo "============================================================"
echo "   MMAction2 Behavior Detection - Cài Đặt Môi Trường"
echo "============================================================"
echo -e "${NC}"

# =============================================================================
# Bước 1: Kiểm tra conda
# =============================================================================
echo -e "${YELLOW}[1/7] Kiểm tra conda...${NC}"
if ! command -v conda &> /dev/null; then
    echo -e "${RED}❌ Conda chưa được cài đặt. Vui lòng cài đặt Anaconda/Miniconda trước.${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Conda đã được cài đặt${NC}"

# =============================================================================
# Bước 2: Phát hiện GPU
# =============================================================================
echo -e "${YELLOW}[2/7] Phát hiện GPU...${NC}"

if command -v nvidia-smi &> /dev/null; then
    CUDA_AVAILABLE=true
    CUDA_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d'.' -f1)
    GPU_NAME=$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader | head -1)
    echo -e "${GREEN}✓ GPU được phát hiện: ${GPU_NAME}${NC}"
    echo -e "${GREEN}  CUDA Driver Version: ${CUDA_VERSION}${NC}"
else
    CUDA_AVAILABLE=false
    echo -e "${YELLOW}⚠ Không phát hiện GPU NVIDIA. Sẽ cài đặt phiên bản CPU.${NC}"
fi

# =============================================================================
# Bước 3: Tạo conda environment
# =============================================================================
echo -e "${YELLOW}[3/7] Tạo conda environment '${ENV_NAME}'...${NC}"

# Xóa environment cũ nếu có
if conda env list | grep -q "^${ENV_NAME} "; then
    echo -e "${YELLOW}  Xóa environment cũ...${NC}"
    conda env remove -n ${ENV_NAME} -y
fi

conda create -n ${ENV_NAME} python=${PYTHON_VERSION} -y
echo -e "${GREEN}✓ Đã tạo environment '${ENV_NAME}' với Python ${PYTHON_VERSION}${NC}"

# =============================================================================
# Bước 4: Cài đặt PyTorch
# =============================================================================
echo -e "${YELLOW}[4/7] Cài đặt PyTorch...${NC}"

# Activate environment in subshell
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ${ENV_NAME}

if [ "$CUDA_AVAILABLE" = true ]; then
    echo -e "${BLUE}  Cài đặt PyTorch với CUDA support...${NC}"
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
else
    echo -e "${BLUE}  Cài đặt PyTorch (CPU only)...${NC}"
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

# Verify PyTorch
echo -e "${BLUE}  Kiểm tra PyTorch...${NC}"
python -c "import torch; print(f'  PyTorch version: {torch.__version__}'); print(f'  CUDA available: {torch.cuda.is_available()}')"
echo -e "${GREEN}✓ PyTorch đã cài đặt thành công${NC}"

# =============================================================================
# Bước 5: Cài đặt OpenMMLab packages
# =============================================================================
echo -e "${YELLOW}[5/7] Cài đặt OpenMMLab packages...${NC}"

# Cài đặt openmim
echo -e "${BLUE}  Cài đặt openmim...${NC}"
pip install -U openmim

# Cài đặt mmengine
echo -e "${BLUE}  Cài đặt mmengine...${NC}"
mim install mmengine

# Cài đặt mmcv
echo -e "${BLUE}  Cài đặt mmcv...${NC}"
mim install "mmcv>=2.0.0"

echo -e "${GREEN}✓ OpenMMLab packages đã cài đặt thành công${NC}"

# =============================================================================
# Bước 6: Cài đặt MMAction2
# =============================================================================
echo -e "${YELLOW}[6/7] Cài đặt MMAction2...${NC}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Clone MMAction2 nếu chưa có
if [ ! -d "${SCRIPT_DIR}/mmaction2" ]; then
    echo -e "${BLUE}  Clone MMAction2 repository...${NC}"
    cd ${SCRIPT_DIR}
    git clone https://github.com/open-mmlab/mmaction2.git
fi

# Cài đặt MMAction2
echo -e "${BLUE}  Cài đặt MMAction2...${NC}"
cd ${SCRIPT_DIR}/mmaction2
pip install -v -e .
cd ${SCRIPT_DIR}

echo -e "${GREEN}✓ MMAction2 đã cài đặt thành công${NC}"

# =============================================================================
# Bước 7: Cài đặt dependencies khác và verify
# =============================================================================
echo -e "${YELLOW}[7/7] Cài đặt dependencies và verify...${NC}"

# Cài đặt requirements
pip install -r requirements.txt

# Verify imports
echo -e "${BLUE}  Verify imports...${NC}"
python -c "
import sys
try:
    import torch
    print(f'  ✓ torch: {torch.__version__}')
except ImportError as e:
    print(f'  ✗ torch: {e}')
    sys.exit(1)

try:
    import mmengine
    print(f'  ✓ mmengine: {mmengine.__version__}')
except ImportError as e:
    print(f'  ✗ mmengine: {e}')
    sys.exit(1)

try:
    import mmcv
    print(f'  ✓ mmcv: {mmcv.__version__}')
except ImportError as e:
    print(f'  ✗ mmcv: {e}')
    sys.exit(1)

try:
    from mmaction.apis import init_recognizer, inference_recognizer
    print(f'  ✓ mmaction: APIs imported successfully')
except ImportError as e:
    print(f'  ✗ mmaction: {e}')
    sys.exit(1)

print()
print('Tất cả imports thành công!')
"

echo ""
echo -e "${GREEN}============================================================${NC}"
echo -e "${GREEN}   ✅ CÀI ĐẶT HOÀN TẤT!${NC}"
echo -e "${GREEN}============================================================${NC}"
echo ""
echo -e "Để sử dụng, chạy các lệnh sau:"
echo -e "  ${BLUE}conda activate ${ENV_NAME}${NC}"
echo -e "  ${BLUE}python download_model.py${NC}"
echo -e "  ${BLUE}python download_demo_video.py${NC}"
echo -e "  ${BLUE}python inference.py --video demo_videos/demo.mp4${NC}"
echo ""
