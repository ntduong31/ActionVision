"""
Script Tải Model UniFormerV2 - Model SOTA với 710 classes
UniFormerV2-L/14@336 + Kinetics-710: Accuracy cao nhất, 710 action classes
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
    """Download UniFormerV2 Large model with Kinetics-710."""
    print("=" * 65)
    print("   📥 Tải UniFormerV2-L/14@336 + Kinetics-710 Model")
    print("   SOTA Model: 710 action classes!")
    print("=" * 65)
    
    script_dir = Path(__file__).parent
    checkpoint_dir = script_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    
    # UniFormerV2-L/14@336 with Kinetics-710 checkpoint
    checkpoint_url = 'https://download.openmmlab.com/mmaction/v1.0/recognition/uniformerv2/kinetics710/uniformerv2-large-p14-res336_clip-pre_u8_kinetics710-rgb_20230612-d723ddc1.pth'
    checkpoint_path = checkpoint_dir / 'uniformerv2_large_kinetics710.pth'
    
    print(f"\n🧠 Model: UniFormerV2-L/14@336")
    print(f"📊 Dataset: Kinetics-710 (710 action classes)")
    print(f"📊 Pretrain: CLIP")
    print(f"📦 Size: ~1.4GB")
    print(f"⚡ Resolution: 336x336")
    
    if checkpoint_path.exists():
        print(f"\n✓ Checkpoint đã tồn tại: {checkpoint_path}")
        print("  Sử dụng --force để tải lại")
        
        if len(sys.argv) > 1 and sys.argv[1] == '--force':
            os.remove(checkpoint_path)
        else:
            return
    
    print(f"\n⏳ Đang tải checkpoint (~1.4GB)...")
    if download_file(checkpoint_url, str(checkpoint_path), "UniFormerV2-L"):
        print(f"\n✓ Đã tải: {checkpoint_path}")
        print("\n💡 Sử dụng với:")
        print("   python3 inference_with_detection.py --model uniformerv2 --video video.mp4 --output result.mp4")
    else:
        print("\n❌ Tải thất bại!")
        sys.exit(1)


if __name__ == '__main__':
    main()
