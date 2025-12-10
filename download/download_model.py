"""
Script Tải Pretrained Model cho Behavior Detection
Tải SlowFast pretrained model từ OpenMMLab Model Zoo
"""

import os
import sys
import hashlib
import argparse
from pathlib import Path
from typing import Optional

# Configuration
MODEL_CONFIG = {
    'name': 'SlowFast R50 8x8',
    'config_url': 'https://raw.githubusercontent.com/open-mmlab/mmaction2/main/configs/recognition/slowfast/slowfast_r50_8xb8-8x8x1-256e_kinetics400-rgb.py',
    'checkpoint_url': 'https://download.openmmlab.com/mmaction/v1.0/recognition/slowfast/slowfast_r50_8xb8-8x8x1-256e_kinetics400-rgb/slowfast_r50_8xb8-8x8x1-256e_kinetics400-rgb_20220818-1cb6dfc8.pth',
    'checkpoint_md5': '1cb6dfc8',  # Last 8 chars of filename
    'config_local': 'configs/slowfast_inference.py',
    'checkpoint_local': 'checkpoints/slowfast_r50_kinetics400.pth'
}

# Alternative models (backup)
ALTERNATIVE_MODELS = [
    {
        'name': 'TSN R50',
        'config_url': 'https://raw.githubusercontent.com/open-mmlab/mmaction2/main/configs/recognition/tsn/tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb.py',
        'checkpoint_url': 'https://download.openmmlab.com/mmaction/v2.0/recognition/tsn/tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb/tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb_20220906-cd10898e.pth',
    },
    {
        'name': 'I3D R50',
        'config_url': 'https://raw.githubusercontent.com/open-mmlab/mmaction2/main/configs/recognition/i3d/i3d_imagenet-pretrained-r50_8xb8-32x2x1-100e_kinetics400-rgb.py',
        'checkpoint_url': 'https://download.openmmlab.com/mmaction/v2.0/recognition/i3d/i3d_imagenet-pretrained-r50_8xb8-32x2x1-100e_kinetics400-rgb/i3d_imagenet-pretrained-r50_8xb8-32x2x1-100e_kinetics400-rgb_20220812-e213c223.pth',
    }
]


def download_file(url: str, save_path: str, desc: str = "Downloading") -> bool:
    """
    Tải file từ URL với progress bar.
    
    Args:
        url: URL nguồn
        save_path: Đường dẫn lưu file
        desc: Mô tả hiển thị
        
    Returns:
        True nếu thành công
    """
    try:
        import requests
        from tqdm import tqdm
    except ImportError:
        print("Cài đặt dependencies cần thiết...")
        os.system("pip install requests tqdm -q")
        import requests
        from tqdm import tqdm
    
    # Tạo thư mục nếu chưa có
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(save_path, 'wb') as f:
            with tqdm(
                total=total_size,
                unit='iB',
                unit_scale=True,
                desc=desc,
                ncols=80
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        
        return True
    except Exception as e:
        print(f"❌ Lỗi tải file: {e}")
        if os.path.exists(save_path):
            os.remove(save_path)
        return False


def verify_checkpoint(filepath: str) -> bool:
    """
    Kiểm tra checkpoint có hợp lệ không.
    
    Args:
        filepath: Đường dẫn đến checkpoint
        
    Returns:
        True nếu hợp lệ
    """
    try:
        import torch
        checkpoint = torch.load(filepath, map_location='cpu')
        
        # Kiểm tra có state_dict không
        if 'state_dict' in checkpoint or 'model' in checkpoint:
            print("✓ Checkpoint hợp lệ")
            return True
        
        # Một số checkpoint lưu trực tiếp state_dict
        if isinstance(checkpoint, dict) and len(checkpoint) > 0:
            print("✓ Checkpoint hợp lệ (raw state_dict)")
            return True
        
        print("⚠ Checkpoint có thể không đúng format")
        return True  # Vẫn tiếp tục
        
    except Exception as e:
        print(f"❌ Lỗi verify checkpoint: {e}")
        return False


def download_config(config: dict) -> Optional[str]:
    """
    Tải config file.
    
    Args:
        config: Config dict
        
    Returns:
        Đường dẫn config local nếu thành công
    """
    script_dir = Path(__file__).parent
    config_path = script_dir / config['config_local']
    
    print(f"\n📄 Tải config file...")
    print(f"   URL: {config['config_url']}")
    
    if config_path.exists():
        print(f"✓ Config đã tồn tại: {config_path}")
        return str(config_path)
    
    if download_file(config['config_url'], str(config_path), "Config"):
        print(f"✓ Đã tải config: {config_path}")
        return str(config_path)
    
    return None


def download_checkpoint(config: dict) -> Optional[str]:
    """
    Tải checkpoint file.
    
    Args:
        config: Config dict
        
    Returns:
        Đường dẫn checkpoint local nếu thành công
    """
    script_dir = Path(__file__).parent
    checkpoint_path = script_dir / config['checkpoint_local']
    
    print(f"\n🧠 Tải pretrained model...")
    print(f"   URL: {config['checkpoint_url']}")
    
    if checkpoint_path.exists():
        print(f"✓ Checkpoint đã tồn tại: {checkpoint_path}")
        if verify_checkpoint(str(checkpoint_path)):
            return str(checkpoint_path)
        else:
            print("  Xóa checkpoint cũ và tải lại...")
            os.remove(str(checkpoint_path))
    
    if download_file(config['checkpoint_url'], str(checkpoint_path), "Checkpoint"):
        if verify_checkpoint(str(checkpoint_path)):
            print(f"✓ Đã tải checkpoint: {checkpoint_path}")
            return str(checkpoint_path)
    
    return None


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Tải pretrained model cho Behavior Detection'
    )
    parser.add_argument(
        '--model', 
        type=str, 
        default='slowfast',
        choices=['slowfast', 'tsn', 'i3d'],
        help='Loại model (default: slowfast)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Tải lại ngay cả khi file đã tồn tại'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("   MMAction2 Behavior Detection - Tải Pretrained Model")
    print("=" * 60)
    
    # Chọn config
    if args.model == 'slowfast':
        config = MODEL_CONFIG
    elif args.model == 'tsn':
        config = ALTERNATIVE_MODELS[0]
        config['config_local'] = 'configs/tsn_inference.py'
        config['checkpoint_local'] = 'checkpoints/tsn_r50_kinetics400.pth'
    elif args.model == 'i3d':
        config = ALTERNATIVE_MODELS[1]
        config['config_local'] = 'configs/i3d_inference.py'
        config['checkpoint_local'] = 'checkpoints/i3d_r50_kinetics400.pth'
    
    print(f"\n📌 Model: {config['name']}")
    
    # Xóa file cũ nếu force
    if args.force:
        script_dir = Path(__file__).parent
        for path in [config['config_local'], config['checkpoint_local']]:
            full_path = script_dir / path
            if full_path.exists():
                os.remove(str(full_path))
                print(f"  Đã xóa: {full_path}")
    
    # Tải config
    config_path = download_config(config)
    if not config_path:
        print("❌ Không thể tải config file!")
        sys.exit(1)
    
    # Tải checkpoint
    checkpoint_path = download_checkpoint(config)
    if not checkpoint_path:
        print("❌ Không thể tải checkpoint!")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("   ✅ TẢI MODEL HOÀN TẤT!")
    print("=" * 60)
    print(f"\n📁 Files:")
    print(f"   Config:     {config_path}")
    print(f"   Checkpoint: {checkpoint_path}")
    print(f"\n💡 Tiếp theo, chạy:")
    print(f"   python download_demo_video.py")
    print(f"   python inference.py --video demo_videos/demo.mp4")
    print()


if __name__ == '__main__':
    main()
