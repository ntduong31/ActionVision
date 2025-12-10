"""
Pipeline Inference với Human Detection và Action Recognition
Sử dụng YOLOv8 cho Human Detection + SlowFast cho Action Recognition
Vẽ bounding box cho người và hiển thị tên hành động
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

MMACTION2_PATH = PROJECT_ROOT / 'mmaction2'
if MMACTION2_PATH.exists():
    sys.path.insert(0, str(MMACTION2_PATH))

# Clean sys.path để tránh conflict
sys.path = [p for p in sys.path if '/AI/Test' not in p]

import torch


def load_kinetics710_labels() -> List[str]:
    """Load Kinetics-710 class labels từ file."""
    label_file = PROJECT_ROOT / 'kinetics710_labels.txt'
    if label_file.exists():
        with open(label_file, 'r') as f:
            labels = [line.strip() for line in f if line.strip()]
        return labels
    else:
        # Fallback: tải từ mmaction2
        label_file = PROJECT_ROOT / 'mmaction2' / 'tools' / 'data' / 'kinetics710' / 'label_map_k710.txt'
        if label_file.exists():
            with open(label_file, 'r') as f:
                labels = [line.strip() for line in f if line.strip()]
            return labels
    return []


def load_kinetics_labels(num_classes: int = 400) -> List[str]:
    """
    Load Kinetics class labels.
    
    Args:
        num_classes: 400 hoặc 710
        
    Returns:
        List of action class names
    """
    if num_classes == 710:
        labels = load_kinetics710_labels()
        if labels:
            return labels
        # Fallback to 400 if 710 not available
        print("⚠️ Kinetics-710 labels không tìm thấy, sử dụng Kinetics-400")
    
    # Kinetics-400 labels
    KINETICS_LABELS = [
        "abseiling", "air drumming", "answering questions", "applauding", "applying cream",
        "archery", "arm wrestling", "arranging flowers", "assembling computer", "auctioning",
        "baby waking up", "baking cookies", "balloon blowing", "bandaging", "barbequing",
        "bartending", "beatboxing", "bee keeping", "belly dancing", "bench pressing",
        "bending back", "bending metal", "biking through snow", "blasting sand", "blowing glass",
        "blowing leaves", "blowing nose", "blowing out candles", "bobsledding", "bookbinding",
        "bouncing on trampoline", "bowling", "braiding hair", "breading or breadcrumbing",
        "breakdancing", "brush painting", "brushing hair", "brushing teeth", "building cabinet",
        "building shed", "bungee jumping", "busking", "canoeing or kayaking", "capoeira",
        "carrying baby", "cartwheeling", "carving pumpkin", "catching fish", "catching or throwing baseball",
        "catching or throwing frisbee", "catching or throwing softball", "celebrating", "changing oil",
        "changing wheel", "checking tires", "cheerleading", "chopping wood", "clapping", "clay pottery making",
        "clean and jerk", "cleaning floor", "cleaning gutters", "cleaning pool", "cleaning shoes",
        "cleaning toilet", "cleaning windows", "climbing a rope", "climbing ladder", "climbing tree",
        "contact juggling", "cooking chicken", "cooking egg", "cooking on campfire", "cooking sausages",
        "counting money", "country line dancing", "cracking neck", "crawling baby", "crossing river",
        "crying", "curling hair", "cutting nails", "cutting pineapple", "cutting watermelon",
        "dancing ballet", "dancing charleston", "dancing gangnam style", "dancing macarena",
        "decorating the christmas tree", "digging", "dining", "disc golfing", "diving cliff",
        "dodgeball", "doing aerobics", "doing laundry", "doing nails", "drawing", "dribbling basketball",
        "drinking", "drinking beer", "drinking shots", "driving car", "driving tractor",
        "drop kicking", "drumming fingers", "dunking basketball", "dying hair", "eating burger",
        "eating cake", "eating carrots", "eating chips", "eating doughnuts", "eating hotdog",
        "eating ice cream", "eating spaghetti", "eating watermelon", "egg hunting", "exercising arm",
        "exercising with an exercise ball", "extinguishing fire", "faceplanting", "feeding birds",
        "feeding fish", "feeding goats", "filling eyebrows", "finger snapping", "fixing hair",
        "flipping pancake", "flying kite", "folding clothes", "folding napkins", "folding paper",
        "front raises", "frying vegetables", "garbage collecting", "gargling", "getting a haircut",
        "getting a tattoo", "giving or receiving award", "golf chipping", "golf driving", "golf putting",
        "grinding meat", "grooming dog", "grooming horse", "gymnastics tumbling", "hammer throw",
        "headbanging", "headbutting", "high jump", "high kick", "hitting baseball", "hockey stop",
        "holding snake", "hopscotch", "hoverboarding", "hugging", "hula hooping", "hurdling",
        "hurling (sport)", "ice climbing", "ice fishing", "ice skating", "ironing", "javelin throw",
        "jetskiing", "jogging", "juggling balls", "juggling fire", "juggling soccer ball", "jumping into pool",
        "jumpstyle dancing", "kicking field goal", "kicking soccer ball", "kissing", "kitesurfing",
        "knitting", "krumping", "laughing", "laying bricks", "long jump", "lunge", "making a cake",
        "making a sandwich", "making bed", "making jewelry", "making pizza", "making snowman",
        "making sushi", "making tea", "marching", "massaging back", "massaging feet", "massaging legs",
        "massaging person's head", "milking cow", "mopping floor", "mowing lawn", "news anchoring",
        "opening bottle", "opening present", "paragliding", "parasailing", "parkour", 
        "passing American football (in game)", "passing American football (not in game)", 
        "peeling apples", "peeling potatoes", "petting animal (not cat)", "petting cat", 
        "picking fruit", "planting trees", "plastering", "playing accordion", "playing badminton",
        "playing bagpipes", "playing basketball", "playing bass guitar", "playing cards", "playing cello",
        "playing chess", "playing clarinet", "playing controller", "playing cricket", "playing cymbals",
        "playing didgeridoo", "playing drums", "playing flute", "playing guitar", "playing harmonica",
        "playing harp", "playing ice hockey", "playing keyboard", "playing kickball", "playing monopoly",
        "playing organ", "playing paintball", "playing piano", "playing poker", "playing recorder",
        "playing saxophone", "playing squash or racquetball", "playing tennis", "playing trombone",
        "playing trumpet", "playing ukulele", "playing violin", "playing volleyball", "playing xylophone",
        "pole vault", "presenting weather forecast", "pull ups", "pumping fist", "pumping gas",
        "punching bag", "punching person (boxing)", "push up", "pushing car", "pushing cart",
        "pushing wheelchair", "reading book", "reading newspaper", "recording music", "riding a bike",
        "riding camel", "riding elephant", "riding mechanical bull", "riding mountain bike", "riding mule",
        "riding or walking with horse", "riding scooter", "riding unicycle", "ripping paper", "robot dancing",
        "rock climbing", "rock scissors paper", "roller skating", "running on treadmill", "sailing",
        "salsa dancing", "sanding floor", "scrambling eggs", "scuba diving", "setting table",
        "shaking hands", "shaking head", "sharpening knives", "sharpening pencil", "shaving head",
        "shaving legs", "shearing sheep", "shining shoes", "shooting basketball", "shooting goal (soccer)",
        "shot put", "shoveling snow", "shredding paper", "shuffling cards", "side kick", 
        "sign language interpreting", "singing", "situp", "skateboarding", "ski jumping", 
        "skiing (not slalom or crosscountry)", "skiing crosscountry", "skiing slalom", "skipping rope", 
        "skydiving", "slacklining", "slapping", "sled dog racing", "smoking", "smoking hookah", 
        "snatch weight lifting", "sneezing", "sniffing", "snorkeling", "snowboarding", "snowkiting", 
        "snowmobiling", "somersaulting", "spinning poi", "spray painting", "springboard diving", 
        "squat", "sticking tongue out", "stomping grapes", "stretching arm", "stretching leg", 
        "strumming guitar", "surfing crowd", "surfing water", "sweeping floor", "swimming backstroke", 
        "swimming breast stroke", "swimming butterfly stroke", "swing dancing", "swinging legs", 
        "swinging on something", "sword fighting", "tai chi", "taking a shower", "tango dancing", 
        "tap dancing", "tapping guitar", "tapping pen", "tasting beer", "tasting food", "tasting wine", 
        "testifying", "texting", "throwing axe", "throwing ball", "throwing discus", "tickling", 
        "tobogganing", "tossing coin", "tossing salad", "training dog", "trapezing", 
        "trimming or shaving beard", "trimming trees", "triple jump", "tying bow tie", 
        "tying knot (not on a bow)", "tying shoe laces", "unboxing", "unloading truck", 
        "using computer", "using remote controller (not gaming)", "using segway", "vault", 
        "waiting in line", "walking the dog", "washing dishes", "washing feet", "washing hair", 
        "washing hands", "water skiing", "water sliding", "watering plants", "waxing back", 
        "waxing chest", "waxing eyebrows", "waxing legs", "weaving basket", "welding", "whistling", 
        "windsurfing", "wrapping present", "wrestling", "writing", "yawning", "yoga", "zumba"
    ]
    return KINETICS_LABELS


class HumanActionDetector:
    """
    Pipeline kết hợp YOLOv8 Human Detection + Action Recognition.
    Hỗ trợ SlowFast, VideoMAE, và UniFormerV2 models.
    """
    
    def __init__(
        self,
        action_config: str,
        action_checkpoint: str,
        device: str = 'cuda:0',
        det_score_thr: float = 0.5,
        yolo_model: str = 'yolov8n.pt',
        num_classes: int = 400,
        model_name: str = 'SlowFast'
    ):
        """
        Khởi tạo detector và action recognizer.
        
        Args:
            action_config: Config path cho action recognizer
            action_checkpoint: Checkpoint path cho action recognizer
            device: Device để chạy ('cuda:0' hoặc 'cpu')
            det_score_thr: Ngưỡng confidence cho detection
            yolo_model: YOLO model name (yolov8n.pt, yolov8s.pt, etc.)
            num_classes: Số lượng classes (400 hoặc 710)
            model_name: Tên model để hiển thị
        """
        self.device = device
        self.det_score_thr = det_score_thr
        self.num_classes = num_classes
        self.labels = load_kinetics_labels(num_classes)
        
        print("⏳ Đang load YOLOv8 Human Detector...")
        self._init_yolo_detector(yolo_model)
        
        print(f"⏳ Đang load {model_name} Action Recognizer...")
        self._init_action_recognizer(action_config, action_checkpoint)
        
        print("✓ Models loaded successfully!")
    
    def _init_yolo_detector(self, model_name: str):
        """Khởi tạo YOLO detector."""
        from ultralytics import YOLO
        
        self.yolo = YOLO(model_name)
        # COCO class 0 = person
        self.person_class_id = 0
    
    def _init_action_recognizer(self, config: str, checkpoint: str):
        """Khởi tạo action recognizer."""
        from mmaction.apis import init_recognizer
        
        self.recognizer = init_recognizer(config, checkpoint, device=self.device)
    
    def detect_humans(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Phát hiện người trong frame sử dụng YOLOv8.
        
        Args:
            frame: Frame ảnh BGR
            
        Returns:
            List of (x1, y1, x2, y2, score) tuples
        """
        # Run YOLO inference
        results = self.yolo(frame, verbose=False, classes=[self.person_class_id])
        
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Get coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                
                if conf >= self.det_score_thr:
                    detections.append((int(x1), int(y1), int(x2), int(y2), conf))
        
        return detections
    
    def recognize_action(self, video_path: str) -> Tuple[str, float]:
        """
        Nhận dạng hành động từ video.
        
        Args:
            video_path: Đường dẫn video
            
        Returns:
            (action_name, confidence_score)
        """
        from mmaction.apis import inference_recognizer
        
        result = inference_recognizer(self.recognizer, video_path)
        
        if hasattr(result, 'pred_score'):
            scores = result.pred_score.cpu().numpy()
        elif hasattr(result, 'pred_scores'):
            scores = result.pred_scores.item.cpu().numpy()
        else:
            return ("unknown", 0.0)
        
        top_idx = scores.argmax()
        action = self.labels[top_idx] if top_idx < len(self.labels) else f"class_{top_idx}"
        confidence = float(scores[top_idx])
        
        return action, confidence
    
    def get_top_actions(self, video_path: str, topk: int = 3) -> List[Tuple[str, float]]:
        """
        Lấy top-k hành động từ video.
        """
        from mmaction.apis import inference_recognizer
        
        result = inference_recognizer(self.recognizer, video_path)
        
        if hasattr(result, 'pred_score'):
            scores = result.pred_score.cpu().numpy()
        else:
            return [("unknown", 0.0)]
        
        top_indices = scores.argsort()[::-1][:topk]
        actions = []
        for idx in top_indices:
            action = self.labels[idx] if idx < len(self.labels) else f"class_{idx}"
            actions.append((action, float(scores[idx])))
        
        return actions


def draw_bbox_with_action(
    frame: np.ndarray,
    detections: List[Tuple[int, int, int, int, float]],
    action: str,
    action_score: float,
    top_actions: Optional[List[Tuple[str, float]]] = None
) -> np.ndarray:
    """
    Vẽ bounding box và tên hành động lên frame.
    
    Args:
        frame: Frame ảnh BGR
        detections: List các detection (x1, y1, x2, y2, score)
        action: Tên hành động chính
        action_score: Confidence score của hành động
        top_actions: Top-k actions để hiển thị
        
    Returns:
        Frame đã vẽ
    """
    frame = frame.copy()
    height, width = frame.shape[:2]
    
    # Colors - gradient based on confidence
    def get_bbox_color(score):
        # Green to Yellow to Red based on score
        if score > 0.7:
            return (0, 255, 0)  # Green
        elif score > 0.4:
            return (0, 255, 255)  # Yellow
        else:
            return (0, 165, 255)  # Orange
    
    text_bg_color = (0, 0, 0)  # Black
    action_color = (0, 255, 255)  # Yellow/Cyan
    
    # Draw bounding boxes cho mỗi người
    for i, (x1, y1, x2, y2, score) in enumerate(detections):
        bbox_color = get_bbox_color(score)
        
        # Vẽ bbox với rounded corners effect
        cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 3)
        
        # Vẽ corner accents
        corner_len = min(20, (x2-x1)//4, (y2-y1)//4)
        # Top-left
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), bbox_color, 5)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), bbox_color, 5)
        # Top-right
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), bbox_color, 5)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), bbox_color, 5)
        # Bottom-left
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), bbox_color, 5)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), bbox_color, 5)
        # Bottom-right
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), bbox_color, 5)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), bbox_color, 5)
        
        # Tạo label với action (truncate if too long)
        action_display = action[:30] + "..." if len(action) > 30 else action
        label = f"{action_display} ({action_score*100:.1f}%)"
        
        # Tính kích thước text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        
        # Vẽ background cho text (phía trên bbox)
        label_y = y1 - 10 if y1 - 10 > text_height + 10 else y1 + text_height + 20
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x1, label_y - text_height - 8),
            (x1 + text_width + 16, label_y + 8),
            text_bg_color,
            -1
        )
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Vẽ action text
        cv2.putText(frame, label, (x1 + 8, label_y), font, font_scale, action_color, thickness)
        
        # Vẽ person ID và detection score
        id_label = f"Person #{i+1}"
        cv2.putText(frame, id_label, (x1 + 5, y2 - 8), font, 0.4, (255, 255, 255), 1)
    
    # Vẽ panel thông tin ở góc trên trái
    if top_actions:
        panel_width = 380
        panel_height = 50 + len(top_actions) * 35
        panel_x = 10
        panel_y = 10
        
        # Background panel với transparency
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), 
                     (30, 30, 30), -1)
        frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), 
                     (100, 100, 100), 2)
        
        # Title
        cv2.putText(frame, "🎬 Action Recognition", (panel_x + 15, panel_y + 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        
        # Divider line
        cv2.line(frame, (panel_x + 10, panel_y + 40), (panel_x + panel_width - 10, panel_y + 40), 
                (100, 100, 100), 1)
        
        # Actions list
        for i, (act, score) in enumerate(top_actions):
            y = panel_y + 65 + i * 30
            
            # Truncate long action names
            act_display = act[:28] + "..." if len(act) > 28 else act
            
            # Rank number
            rank_color = (0, 255, 255) if i == 0 else (180, 180, 180)
            cv2.putText(frame, f"{i+1}.", (panel_x + 15, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, rank_color, 1)
            
            # Action name
            cv2.putText(frame, act_display, (panel_x + 40, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Score bar
            bar_x = panel_x + 260
            bar_width = 80
            bar_height = 12
            filled_width = int(bar_width * score)
            
            # Background bar
            cv2.rectangle(frame, (bar_x, y - 10), (bar_x + bar_width, y - 10 + bar_height), 
                         (60, 60, 60), -1)
            # Filled bar
            bar_color = (0, 255, 0) if i == 0 else (100, 200, 100)
            cv2.rectangle(frame, (bar_x, y - 10), (bar_x + filled_width, y - 10 + bar_height), 
                         bar_color, -1)
            
            # Score text
            cv2.putText(frame, f"{score*100:.0f}%", (bar_x + bar_width + 5, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    # Người detected count ở góc dưới
    count_text = f"👤 Detected: {len(detections)} person(s)"
    cv2.putText(frame, count_text, (10, height - 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame


def process_video(
    input_video: str,
    output_video: str,
    detector: HumanActionDetector,
    detect_interval: int = 3,
    topk_actions: int = 5
) -> Dict[str, Any]:
    """
    Xử lý video với human detection và action recognition.
    
    Args:
        input_video: Đường dẫn video input
        output_video: Đường dẫn video output
        detector: HumanActionDetector instance
        detect_interval: Chạy detection mỗi N frames
        topk_actions: Số lượng top actions hiển thị
        
    Returns:
        Dict chứa kết quả
    """
    print(f"\n🎬 Processing video: {input_video}")
    
    # Mở video
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise ValueError(f"Không thể mở video: {input_video}")
    
    # Lấy thông tin video
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"   📐 Resolution: {width}x{height}")
    print(f"   🎞️  FPS: {fps:.1f}")
    print(f"   📊 Total frames: {total_frames}")
    print(f"   ⏱️  Duration: {total_frames/fps:.1f}s")
    
    # Tạo output directory
    os.makedirs(os.path.dirname(output_video) if os.path.dirname(output_video) else '.', exist_ok=True)
    
    # Tạo video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # Nhận dạng action trước (toàn bộ video)
    print("\n⏳ Nhận dạng hành động từ video...")
    start_time = time.time()
    top_actions = detector.get_top_actions(input_video, topk_actions)
    main_action, main_score = top_actions[0]
    action_time = time.time() - start_time
    print(f"✓ Main action: {main_action} ({main_score*100:.1f}%)")
    print(f"  Inference time: {action_time:.2f}s")
    
    # Process frames
    print("\n⏳ Xử lý và render video...")
    frame_count = 0
    current_detections = []
    detection_count_history = []
    
    from tqdm import tqdm
    pbar = tqdm(total=total_frames, desc="Rendering", unit="frames")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Chạy detection mỗi N frames để tăng tốc
        if frame_count % detect_interval == 0:
            current_detections = detector.detect_humans(frame)
            detection_count_history.append(len(current_detections))
        
        # Vẽ bbox và action
        output_frame = draw_bbox_with_action(
            frame, 
            current_detections, 
            main_action, 
            main_score,
            top_actions
        )
        
        # Ghi frame
        out.write(output_frame)
        frame_count += 1
        pbar.update(1)
    
    pbar.close()
    cap.release()
    out.release()
    
    # Statistics
    avg_persons = np.mean(detection_count_history) if detection_count_history else 0
    max_persons = max(detection_count_history) if detection_count_history else 0
    
    print(f"\n✓ Video saved: {output_video}")
    print(f"✓ Processed {frame_count} frames")
    print(f"✓ Average persons detected: {avg_persons:.1f}")
    print(f"✓ Max persons in frame: {max_persons}")
    
    return {
        'input_video': input_video,
        'output_video': output_video,
        'main_action': main_action,
        'main_score': main_score,
        'top_actions': top_actions,
        'total_frames': frame_count,
        'action_inference_time': action_time,
        'avg_persons_detected': avg_persons,
        'max_persons_detected': max_persons
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Human Detection + Action Recognition Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python3 inference_with_detection.py --video demo_videos/demo.mp4 --output outputs/result.mp4
  python3 inference_with_detection.py --video video.mp4 --output result.mp4 --model videomae
  python3 inference_with_detection.py --video video.mp4 --output result.mp4 --device cpu
        """
    )
    
    parser.add_argument('--video', type=str, required=True, help='Đường dẫn video input')
    parser.add_argument('--output', type=str, required=True, help='Đường dẫn video output')
    parser.add_argument('--model', type=str, default='uniformerv2', 
                       choices=['slowfast', 'videomae', 'uniformerv2'],
                       help='Model: slowfast (400 classes, 76.8%%), videomae (400 classes, 85.3%%), uniformerv2 (710 classes, SOTA). Default: uniformerv2')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda:0, cpu)')
    parser.add_argument('--det-score-thr', type=float, default=0.5, help='Detection score threshold')
    parser.add_argument('--detect-interval', type=int, default=3, help='Chạy detection mỗi N frames')
    parser.add_argument('--topk', type=int, default=5, help='Số lượng top actions hiển thị')
    parser.add_argument('--yolo-model', type=str, default='yolov8n.pt', 
                       help='YOLO model (yolov8n.pt, yolov8s.pt, yolov8m.pt)')
    parser.add_argument('--output-json', type=str, help='Đường dẫn lưu kết quả JSON')
    
    args = parser.parse_args()
    
    # Select model config and checkpoint
    if args.model == 'uniformerv2':
        model_name = "UniFormerV2-L/14@336"
        accuracy = "SOTA"
        num_classes = 710
        # Use custom config with test_pipeline
        action_config = str(PROJECT_ROOT / 'configs' / 'uniformerv2_large_k710_inference.py')
        action_checkpoint = str(PROJECT_ROOT / 'checkpoints' / 'uniformerv2_large_kinetics710.pth')
        
        if not os.path.exists(action_checkpoint):
            print(f"⚠️ UniFormerV2 checkpoint chưa được tải!")
            print(f"   Chạy: python3 download_uniformerv2.py")
            print(f"   Hoặc sử dụng: --model videomae")
            sys.exit(1)
    elif args.model == 'videomae':
        model_name = "VideoMAE ViT-Large"
        accuracy = "85.3%"
        num_classes = 400
        action_config = str(PROJECT_ROOT / 'mmaction2' / 'configs' / 'recognition' / 'videomae' / 
                           'vit-large-p16_videomae-k400-pre_16x4x1_kinetics-400.py')
        action_checkpoint = str(PROJECT_ROOT / 'checkpoints' / 'videomae_vit_large_kinetics400.pth')
        
        if not os.path.exists(action_checkpoint):
            print(f"⚠️ VideoMAE checkpoint chưa được tải!")
            print(f"   Chạy: python3 download_videomae.py")
            print(f"   Hoặc sử dụng: --model slowfast")
            sys.exit(1)
    else:  # slowfast
        model_name = "SlowFast R50"
        accuracy = "76.8%"
        num_classes = 400
        action_config = str(PROJECT_ROOT / 'mmaction2' / 'configs' / 'recognition' / 'slowfast' / 
                           'slowfast_r50_8xb8-8x8x1-256e_kinetics400-rgb.py')
        action_checkpoint = str(PROJECT_ROOT / 'checkpoints' / 'slowfast_r50_kinetics400.pth')
    
    print("\n" + "=" * 65)
    print("   🎬 Human Detection + Action Recognition Pipeline")
    print(f"   Model: {model_name} ({num_classes} classes, Accuracy: {accuracy})")
    print("=" * 65)
    
    # Validate input
    if not os.path.exists(args.video):
        print(f"❌ Video không tồn tại: {args.video}")
        sys.exit(1)
    
    # Get device
    if args.device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        if torch.cuda.is_available():
            print(f"\n🎮 GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("\n💻 Using CPU (may be slow)")
    else:
        device = args.device
    
    try:
        # Initialize detector
        detector = HumanActionDetector(
            action_config=action_config,
            action_checkpoint=action_checkpoint,
            device=device,
            det_score_thr=args.det_score_thr,
            yolo_model=args.yolo_model,
            num_classes=num_classes,
            model_name=model_name
        )
        
        # Process video
        results = process_video(
            input_video=args.video,
            output_video=args.output,
            detector=detector,
            detect_interval=args.detect_interval,
            topk_actions=args.topk
        )
        
        # Print results
        print("\n" + "=" * 65)
        print("   🎯 KẾT QUẢ INFERENCE")
        print("=" * 65)
        print(f"\n📹 Input:  {results['input_video']}")
        print(f"📹 Output: {results['output_video']}")
        print(f"\n🎬 Main Action: {results['main_action']} ({results['main_score']*100:.1f}%)")
        print(f"\n📊 Top-{args.topk} Actions:")
        print("-" * 50)
        for i, (action, score) in enumerate(results['top_actions'], 1):
            bar_len = int(score * 30)
            bar = "█" * bar_len + "░" * (30 - bar_len)
            print(f"   {i}. {action[:35]:<35} {bar} {score*100:5.1f}%")
        print("-" * 50)
        
        # Save JSON if requested
        if args.output_json:
            output_data = {
                'input_video': results['input_video'],
                'output_video': results['output_video'],
                'main_action': results['main_action'],
                'main_score': results['main_score'],
                'top_actions': [{'action': a, 'score': s} for a, s in results['top_actions']],
                'total_frames': results['total_frames'],
                'avg_persons_detected': results['avg_persons_detected'],
                'max_persons_detected': results['max_persons_detected']
            }
            
            os.makedirs(os.path.dirname(args.output_json) if os.path.dirname(args.output_json) else '.', exist_ok=True)
            with open(args.output_json, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            print(f"\n💾 JSON saved: {args.output_json}")
        
        print("\n" + "=" * 65)
        print("   ✅ HOÀN THÀNH!")
        print("=" * 65 + "\n")
        
    except Exception as e:
        print(f"\n❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
