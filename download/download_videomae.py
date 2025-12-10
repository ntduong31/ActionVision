"""
Script Tải Model VideoMAE - Accuracy cao hơn
VideoMAE ViT-Large: 85.3% top-1 accuracy (vs SlowFast 76.8%)
"""

import os
import sys
from pathlib import Path

def download_file(url: str, save_path: str, desc: str = "Downloading") -> bool:
    """Tải file từ URL với progress bar."""
    try:
        import requests
        from tqdm import tqdm
    except ImportError:
        os.system("pip install requests tqdm -q")
        import requests
        from tqdm import tqdm
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(save_path, 'wb') as f:
            with tqdm(total=total_size, unit='iB', unit_scale=True, desc=desc, ncols=80) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        if os.path.exists(save_path):
            os.remove(save_path)
        return False


def main():
    """Download VideoMAE Large model."""
    print("=" * 60)
    print("   📥 Tải VideoMAE ViT-Large Model")
    print("   Accuracy: 85.3% (cao hơn SlowFast 76.8%)")
    print("=" * 60)
    
    script_dir = Path(__file__).parent
    checkpoint_dir = script_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    
    # VideoMAE ViT-Large checkpoint
    checkpoint_url = 'https://download.openmmlab.com/mmaction/v1.0/recognition/videomae/vit-large-p16_videomae-k400-pre_16x4x1_kinetics-400_20221013-229dbb03.pth'
    checkpoint_path = checkpoint_dir / 'videomae_vit_large_kinetics400.pth'
    
    print(f"\n🧠 Model: VideoMAE ViT-Large")
    print(f"📊 Top-1 Accuracy: 85.3%")
    print(f"📊 Top-5 Accuracy: 96.7%")
    print(f"📦 Size: ~1.2GB")
    
    if checkpoint_path.exists():
        print(f"\n✓ Checkpoint đã tồn tại: {checkpoint_path}")
        print("  Sử dụng --force để tải lại")
        return
    
    print(f"\n⏳ Đang tải checkpoint...")
    if download_file(checkpoint_url, str(checkpoint_path), "VideoMAE-Large"):
        print(f"\n✓ Đã tải: {checkpoint_path}")
        print("\n💡 Sử dụng với:")
        print("   python3 inference_with_detection.py --model videomae --video video.mp4 --output result.mp4")
    else:
        print("\n❌ Tải thất bại!")
        sys.exit(1)


if __name__ == '__main__':
    main()
