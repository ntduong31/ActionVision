"""
Script Tải Video Demo cho Behavior Detection
Tải video hợp pháp từ nguồn công cộng để test inference
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Optional

# Video sources - Royalty-free videos
DEMO_VIDEOS = [
    {
        'name': 'demo.mp4',
        'description': 'Người chạy bộ (running action)',
        'url': 'https://sample-videos.com/video321/mp4/720/big_buck_bunny_720p_1mb.mp4',
        'backup_urls': [
            'http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerBlazes.mp4',
            'http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerEscapes.mp4',
        ],
        'size_mb': 1
    },
    {
        'name': 'action_sample.mp4',
        'description': 'Video hành động mẫu',
        'url': 'http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ElephantsDream.mp4',
        'backup_urls': [],
        'size_mb': 10
    }
]


def download_file(url: str, save_path: str, desc: str = "Downloading") -> bool:
    """
    Tải file từ URL với progress bar.
    """
    try:
        import requests
        from tqdm import tqdm
    except ImportError:
        print("Cài đặt dependencies cần thiết...")
        os.system("pip install requests tqdm -q")
        import requests
        from tqdm import tqdm
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    try:
        response = requests.get(url, stream=True, timeout=60)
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
        print(f"❌ Lỗi tải: {e}")
        if os.path.exists(save_path):
            os.remove(save_path)
        return False


def verify_video(filepath: str) -> bool:
    """
    Kiểm tra video có hợp lệ không.
    """
    try:
        import cv2
        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            return False
        
        # Đọc một frame để kiểm tra
        ret, frame = cap.read()
        cap.release()
        
        if ret and frame is not None:
            print(f"  ✓ Video hợp lệ: {frame.shape[1]}x{frame.shape[0]}")
            return True
        return False
    except Exception as e:
        print(f"  ⚠ Lỗi verify: {e}")
        return False


def download_video_with_fallback(video_info: dict, save_dir: Path) -> Optional[str]:
    """
    Tải video với fallback URLs.
    """
    save_path = save_dir / video_info['name']
    
    # Kiểm tra nếu đã tồn tại
    if save_path.exists() and verify_video(str(save_path)):
        print(f"✓ Video đã tồn tại: {save_path}")
        return str(save_path)
    
    # Thử URL chính
    urls_to_try = [video_info['url']] + video_info.get('backup_urls', [])
    
    for i, url in enumerate(urls_to_try):
        source = "URL chính" if i == 0 else f"Backup {i}"
        print(f"\n  Thử {source}: {url[:60]}...")
        
        if download_file(url, str(save_path), video_info['name']):
            if verify_video(str(save_path)):
                return str(save_path)
            else:
                os.remove(str(save_path))
                print("  ⚠ Video không hợp lệ, thử nguồn khác...")
    
    return None


def create_sample_video(save_path: str, duration: int = 5) -> bool:
    """
    Tạo video mẫu nếu không tải được từ Internet.
    Video này có animation đơn giản để test pipeline.
    """
    try:
        import cv2
        import numpy as np
        
        print("\n📹 Tạo video mẫu...")
        
        width, height = 640, 480
        fps = 30
        total_frames = duration * fps
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
        
        for i in range(total_frames):
            # Tạo frame với animation
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Background gradient
            for y in range(height):
                color_val = int(50 + (y / height) * 100)
                frame[y, :] = [color_val, color_val // 2, 100]
            
            # Moving circle (simulate person)
            t = i / fps
            center_x = int(width * 0.3 + (width * 0.4) * np.sin(t * 2))
            center_y = int(height * 0.5 + (height * 0.2) * np.sin(t * 3))
            
            cv2.circle(frame, (center_x, center_y - 50), 30, (255, 200, 150), -1)  # Head
            cv2.line(frame, (center_x, center_y - 20), (center_x, center_y + 50), (255, 200, 150), 10)  # Body
            
            # Arms animation
            arm_angle = np.sin(t * 5) * 0.5
            arm_x1 = int(center_x + 40 * np.cos(arm_angle))
            arm_y1 = int(center_y + 40 * np.sin(arm_angle))
            arm_x2 = int(center_x - 40 * np.cos(arm_angle))
            arm_y2 = int(center_y - 40 * np.sin(arm_angle))
            cv2.line(frame, (center_x, center_y), (arm_x1, arm_y1), (255, 200, 150), 8)
            cv2.line(frame, (center_x, center_y), (arm_x2, arm_y2), (255, 200, 150), 8)
            
            # Legs animation
            leg_angle = np.sin(t * 5) * 0.3
            cv2.line(frame, (center_x, center_y + 50), 
                    (center_x + int(30 * np.sin(leg_angle)), center_y + 100), (255, 200, 150), 8)
            cv2.line(frame, (center_x, center_y + 50), 
                    (center_x - int(30 * np.sin(leg_angle)), center_y + 100), (255, 200, 150), 8)
            
            # Text
            cv2.putText(frame, "Demo Video for Behavior Detection", 
                       (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Frame: {i+1}/{total_frames}", 
                       (50, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            out.write(frame)
        
        out.release()
        print(f"✓ Đã tạo video mẫu: {save_path}")
        return True
        
    except Exception as e:
        print(f"❌ Lỗi tạo video: {e}")
        return False


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Tải video demo cho Behavior Detection'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Tải tất cả video demo'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Tải lại ngay cả khi file đã tồn tại'
    )
    parser.add_argument(
        '--create-sample',
        action='store_true',
        help='Tạo video mẫu thay vì tải từ Internet'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("   MMAction2 Behavior Detection - Tải Video Demo")
    print("=" * 60)
    
    script_dir = Path(__file__).parent
    demo_dir = script_dir / 'demo_videos'
    demo_dir.mkdir(exist_ok=True)
    
    # Nếu chỉ tạo sample video
    if args.create_sample:
        save_path = demo_dir / 'demo.mp4'
        if create_sample_video(str(save_path)):
            print("\n✅ Đã tạo video mẫu!")
            print(f"   Path: {save_path}")
        return
    
    # Xóa files cũ nếu force
    if args.force:
        for video in DEMO_VIDEOS if args.all else [DEMO_VIDEOS[0]]:
            path = demo_dir / video['name']
            if path.exists():
                os.remove(str(path))
                print(f"  Đã xóa: {path}")
    
    # Tải videos
    videos_to_download = DEMO_VIDEOS if args.all else [DEMO_VIDEOS[0]]
    downloaded = []
    
    for video in videos_to_download:
        print(f"\n📹 {video['name']}: {video['description']}")
        
        result = download_video_with_fallback(video, demo_dir)
        if result:
            downloaded.append(result)
        else:
            print(f"  ⚠ Không thể tải {video['name']}, tạo video mẫu...")
            save_path = demo_dir / video['name']
            if create_sample_video(str(save_path)):
                downloaded.append(str(save_path))
    
    print("\n" + "=" * 60)
    if downloaded:
        print("   ✅ TẢI VIDEO HOÀN TẤT!")
        print("=" * 60)
        print("\n📁 Videos đã tải:")
        for path in downloaded:
            print(f"   {path}")
        print(f"\n💡 Tiếp theo, chạy:")
        print(f"   python inference.py --video demo_videos/demo.mp4")
    else:
        print("   ❌ KHÔNG THỂ TẢI VIDEO!")
        print("=" * 60)
        print("\n💡 Thử tạo video mẫu:")
        print(f"   python download_demo_video.py --create-sample")
    print()


if __name__ == '__main__':
    main()
