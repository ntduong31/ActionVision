"""
Video Utilities cho Behavior Detection
Cung cấp các hàm xử lý video cho inference pipeline
"""

import os
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any


def get_video_info(video_path: str) -> Dict[str, Any]:
    """
    Lấy thông tin về video.
    
    Args:
        video_path: Đường dẫn đến video
        
    Returns:
        Dict chứa thông tin video
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video không tồn tại: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Không thể mở video: {video_path}")
    
    info = {
        'path': video_path,
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 0
    }
    
    cap.release()
    return info


def load_video_frames(
    video_path: str,
    num_frames: int = 8,
    start_frame: int = 0,
    end_frame: Optional[int] = None
) -> np.ndarray:
    """
    Load frames từ video với uniform sampling.
    
    Args:
        video_path: Đường dẫn đến video
        num_frames: Số frames cần sample
        start_frame: Frame bắt đầu
        end_frame: Frame kết thúc (None = đến hết video)
        
    Returns:
        numpy array shape (num_frames, H, W, C)
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video không tồn tại: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Không thể mở video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if end_frame is None:
        end_frame = total_frames
    
    end_frame = min(end_frame, total_frames)
    
    # Tính indices cho uniform sampling
    frame_indices = np.linspace(start_frame, end_frame - 1, num_frames, dtype=int)
    
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        else:
            # Nếu không đọc được, sử dụng frame trước đó
            if frames:
                frames.append(frames[-1].copy())
            else:
                # Tạo black frame
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frames.append(np.zeros((height, width, 3), dtype=np.uint8))
    
    cap.release()
    return np.array(frames)


def create_output_video(
    video_path: str,
    output_path: str,
    predictions: List[Tuple[str, float]],
    fps: Optional[float] = None
) -> str:
    """
    Tạo video output với overlay prediction labels.
    
    Args:
        video_path: Đường dẫn video input
        output_path: Đường dẫn video output
        predictions: List các (action_name, score) tuples
        fps: FPS cho output video (None = giữ nguyên)
        
    Returns:
        Đường dẫn đến video output
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video không tồn tại: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Không thể mở video: {video_path}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Tạo output directory nếu chưa có
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Vẽ overlay predictions
        frame = draw_predictions_overlay(frame, predictions)
        
        out.write(frame)
        frame_count += 1
    
    cap.release()
    out.release()
    
    print(f"✓ Đã tạo video output: {output_path} ({frame_count} frames)")
    return output_path


def draw_predictions_overlay(
    frame: np.ndarray,
    predictions: List[Tuple[str, float]],
    max_display: int = 5
) -> np.ndarray:
    """
    Vẽ overlay predictions lên frame.
    
    Args:
        frame: Frame ảnh (BGR)
        predictions: List các (action_name, score) tuples
        max_display: Số prediction tối đa hiển thị
        
    Returns:
        Frame với overlay
    """
    frame = frame.copy()
    height, width = frame.shape[:2]
    
    # Vẽ background box
    box_height = 40 + min(len(predictions), max_display) * 30
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (400, box_height), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    
    # Vẽ title
    cv2.putText(frame, "Behavior Detection", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Vẽ predictions
    for i, (action, score) in enumerate(predictions[:max_display]):
        y = 65 + i * 30
        # Action name
        text = f"{i+1}. {action}"
        cv2.putText(frame, text, (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Score bar
        bar_width = int(score * 150)
        cv2.rectangle(frame, (200, y - 15), (200 + bar_width, y - 5), 
                      (0, 255, 0), -1)
        
        # Score text
        cv2.putText(frame, f"{score*100:.1f}%", (360, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame


def sample_frames_uniform(video_path: str, num_clips: int = 8, clip_len: int = 8) -> Dict[str, Any]:
    """
    Sample frames theo cách SlowFast sử dụng.
    
    Args:
        video_path: Đường dẫn video
        num_clips: Số clips (thường là 8 cho SlowFast)
        clip_len: Số frames mỗi clip
        
    Returns:
        Dict với thông tin sampling
    """
    info = get_video_info(video_path)
    total_frames = info['frame_count']
    
    # Tính frame indices
    total_needed = num_clips * clip_len
    
    if total_frames >= total_needed:
        # Đủ frames, sample đều
        indices = np.linspace(0, total_frames - 1, total_needed, dtype=int)
    else:
        # Không đủ frames, lặp lại
        indices = np.arange(total_frames)
        while len(indices) < total_needed:
            indices = np.concatenate([indices, np.arange(total_frames)])
        indices = indices[:total_needed]
    
    return {
        'video_path': video_path,
        'total_frames': total_frames,
        'sample_indices': indices.tolist(),
        'num_clips': num_clips,
        'clip_len': clip_len
    }
