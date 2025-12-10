"""
Pipeline Inference cho Behavior Detection
Sử dụng MMAction2 với SlowFast model pretrained
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Kiểm tra nếu mmaction2 subfolder exists, add to path
MMACTION2_PATH = PROJECT_ROOT / 'mmaction2'
if MMACTION2_PATH.exists():
    sys.path.insert(0, str(MMACTION2_PATH))

# Clean sys.path để tránh conflict với các project khác
# Loại bỏ các path chứa mmdet cũ từ projects khác
sys.path = [p for p in sys.path if '/AI/Test' not in p]


def check_installation() -> bool:
    """
    Kiểm tra cài đặt MMAction2 và dependencies.
    """
    print("=" * 60)
    print("   Kiểm Tra Cài Đặt")
    print("=" * 60)
    
    checks_passed = True
    
    # Check PyTorch
    try:
        import torch
        cuda_status = "✓ CUDA available" if torch.cuda.is_available() else "CPU mode"
        print(f"✓ PyTorch: {torch.__version__} ({cuda_status})")
    except ImportError:
        print("✗ PyTorch: NOT INSTALLED")
        checks_passed = False
    
    # Check mmengine
    try:
        import mmengine
        print(f"✓ mmengine: {mmengine.__version__}")
    except ImportError:
        print("✗ mmengine: NOT INSTALLED")
        checks_passed = False
    
    # Check mmcv
    try:
        import mmcv
        print(f"✓ mmcv: {mmcv.__version__}")
    except ImportError:
        print("✗ mmcv: NOT INSTALLED")
        checks_passed = False
    
    # Check mmaction
    try:
        from mmaction.apis import init_recognizer, inference_recognizer
        print("✓ mmaction: APIs imported successfully")
    except ImportError as e:
        print(f"✗ mmaction: {e}")
        checks_passed = False
    
    # Check files
    config_path = PROJECT_ROOT / 'configs' / 'slowfast_inference.py'
    checkpoint_path = PROJECT_ROOT / 'checkpoints' / 'slowfast_r50_kinetics400.pth'
    
    print(f"\n{'✓' if config_path.exists() else '✗'} Config: {config_path}")
    print(f"{'✓' if checkpoint_path.exists() else '✗'} Checkpoint: {checkpoint_path}")
    
    if not config_path.exists() or not checkpoint_path.exists():
        checks_passed = False
    
    print("\n" + "=" * 60)
    if checks_passed:
        print("   ✅ TẤT CẢ KIỂM TRA ĐẠT!")
    else:
        print("   ❌ CÓ LỖI! Chạy các lệnh sau để sửa:")
        print("      python download_model.py")
    print("=" * 60)
    
    return checks_passed


def get_device(device: Optional[str] = None) -> str:
    """
    Xác định device để chạy inference.
    
    Args:
        device: Device chỉ định (cuda:0, cpu, hoặc None để auto)
        
    Returns:
        Device string
    """
    if device is not None:
        return device
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"🎮 GPU detected: {gpu_name}")
            return 'cuda:0'
    except:
        pass
    
    print("💻 Using CPU")
    return 'cpu'


def load_kinetics_labels() -> List[str]:
    """
    Load Kinetics-400 class labels.
    
    Returns:
        List of 400 action class names
    """
    # Kinetics-400 labels (subset - full list sẽ được load từ model)
    # Đây là fallback nếu không lấy được từ model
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
        "opening bottle", "opening present", "paragliding", "parasailing", "parkour", "passing American football (in game)",
        "passing American football (not in game)", "peeling apples", "peeling potatoes", "petting animal (not cat)",
        "petting cat", "picking fruit", "planting trees", "plastering", "playing accordion", "playing badminton",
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
        "shot put", "shoveling snow", "shredding paper", "shuffling cards", "side kick", "sign language interpreting",
        "singing", "situp", "skateboarding", "ski jumping", "skiing (not slalom or crosscountry)",
        "skiing crosscountry", "skiing slalom", "skipping rope", "skydiving", "slacklining", "slapping",
        "sled dog racing", "smoking", "smoking hookah", "snatch weight lifting", "sneezing", "sniffing",
        "snorkeling", "snowboarding", "snowkiting", "snowmobiling", "somersaulting", "spinning poi",
        "spray painting", "springboard diving", "squat", "sticking tongue out", "stomping grapes",
        "stretching arm", "stretching leg", "strumming guitar", "surfing crowd", "surfing water",
        "sweeping floor", "swimming backstroke", "swimming breast stroke", "swimming butterfly stroke",
        "swing dancing", "swinging legs", "swinging on something", "sword fighting", "tai chi",
        "taking a shower", "tango dancing", "tap dancing", "tapping guitar", "tapping pen",
        "tasting beer", "tasting food", "tasting wine", "testifying", "texting", "throwing axe",
        "throwing ball", "throwing discus", "tickling", "tobogganing", "tossing coin", "tossing salad",
        "training dog", "trapezing", "trimming or shaving beard", "trimming trees", "triple jump",
        "tying bow tie", "tying knot (not on a bow)", "tying shoe laces", "unboxing", "unloading truck",
        "using computer", "using remote controller (not gaming)", "using segway", "vault", "waiting in line",
        "walking the dog", "washing dishes", "washing feet", "washing hair", "washing hands",
        "water skiing", "water sliding", "watering plants", "waxing back", "waxing chest",
        "waxing eyebrows", "waxing legs", "weaving basket", "welding", "whistling", "windsurfing",
        "wrapping present", "wrestling", "writing", "yawning", "yoga", "zumba"
    ]
    return KINETICS_LABELS


def run_inference(
    video_path: str,
    config_path: str,
    checkpoint_path: str,
    device: str = 'cuda:0',
    topk: int = 5
) -> Dict[str, Any]:
    """
    Chạy inference trên video.
    
    Args:
        video_path: Đường dẫn video
        config_path: Đường dẫn config
        checkpoint_path: Đường dẫn checkpoint
        device: Device để chạy
        topk: Số lượng predictions trả về
        
    Returns:
        Dict chứa kết quả inference
    """
    import torch
    from mmaction.apis import init_recognizer, inference_recognizer
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video không tồn tại: {video_path}")
    
    print(f"\n🎬 Video: {video_path}")
    print(f"🔧 Config: {config_path}")
    print(f"🧠 Checkpoint: {checkpoint_path}")
    print(f"💻 Device: {device}")
    
    # Initialize model
    print("\n⏳ Đang load model...")
    start_time = time.time()
    
    model = init_recognizer(config_path, checkpoint_path, device=device)
    
    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.2f}s")
    
    # Run inference
    print("\n⏳ Đang chạy inference...")
    start_time = time.time()
    
    result = inference_recognizer(model, video_path)
    
    inference_time = time.time() - start_time
    print(f"✓ Inference completed in {inference_time:.2f}s")
    
    # Get labels
    labels = load_kinetics_labels()
    
    # Process results
    # MMAction2 trả về ActionDataSample với pred_score
    if hasattr(result, 'pred_score'):
        scores = result.pred_score.cpu().numpy()
    elif hasattr(result, 'pred_scores'):
        scores = result.pred_scores.item.cpu().numpy()
    else:
        # Fallback: try to get from dict
        scores = result.get('pred_scores', result.get('pred_score', None))
        if scores is not None and hasattr(scores, 'cpu'):
            scores = scores.cpu().numpy()
    
    if scores is None:
        print("⚠ Không thể lấy scores từ kết quả")
        print(f"  Result type: {type(result)}")
        print(f"  Result: {result}")
        return {'error': 'Cannot extract scores'}
    
    # Get top-k predictions
    top_indices = scores.argsort()[::-1][:topk]
    predictions = []
    
    for idx in top_indices:
        if idx < len(labels):
            action = labels[idx]
        else:
            action = f"class_{idx}"
        score = float(scores[idx])
        predictions.append((action, score))
    
    return {
        'video': video_path,
        'predictions': predictions,
        'inference_time': inference_time,
        'load_time': load_time,
        'device': device
    }


def print_results(results: Dict[str, Any], topk: int = 5):
    """
    In kết quả ra console.
    """
    print("\n" + "=" * 60)
    print("   🎯 KẾT QUẢ BEHAVIOR DETECTION")
    print("=" * 60)
    print(f"\n📹 Video: {results['video']}")
    print(f"⏱️  Thời gian inference: {results['inference_time']:.2f}s")
    print(f"\n📊 Top-{topk} Predictions:")
    print("-" * 40)
    
    for i, (action, score) in enumerate(results['predictions'][:topk], 1):
        bar_len = int(score * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        print(f"{i}. {action:<25} {bar} {score*100:5.2f}%")
    
    print("-" * 40)


def save_results_json(results: Dict[str, Any], output_path: str):
    """
    Lưu kết quả ra file JSON.
    """
    output_data = {
        'video': results['video'],
        'predictions': [
            {'action': action, 'score': score}
            for action, score in results['predictions']
        ],
        'inference_time': results['inference_time'],
        'device': results['device']
    }
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Kết quả đã lưu: {output_path}")


def create_output_video(
    video_path: str,
    output_path: str,
    predictions: List[Tuple[str, float]]
):
    """
    Tạo video với overlay predictions.
    """
    from utils.video_utils import create_output_video as _create_output_video
    _create_output_video(video_path, output_path, predictions)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Behavior Detection với MMAction2',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python inference.py --video demo_videos/demo.mp4
  python inference.py --video demo_videos/demo.mp4 --device cpu
  python inference.py --video demo_videos/demo.mp4 --output-json outputs/result.json
  python inference.py --check
        """
    )
    
    parser.add_argument(
        '--video',
        type=str,
        help='Đường dẫn đến video input'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=str(PROJECT_ROOT / 'mmaction2' / 'configs' / 'recognition' / 'slowfast' / 'slowfast_r50_8xb8-8x8x1-256e_kinetics400-rgb.py'),
        help='Đường dẫn config file'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=str(PROJECT_ROOT / 'checkpoints' / 'slowfast_r50_kinetics400.pth'),
        help='Đường dẫn checkpoint file'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device (cuda:0, cpu). Auto-detect nếu không chỉ định'
    )
    parser.add_argument(
        '--topk',
        type=int,
        default=5,
        help='Số lượng top predictions hiển thị (default: 5)'
    )
    parser.add_argument(
        '--output-json',
        type=str,
        help='Đường dẫn lưu kết quả JSON'
    )
    parser.add_argument(
        '--output-video',
        type=str,
        help='Đường dẫn lưu video với overlay'
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help='Chỉ kiểm tra cài đặt, không chạy inference'
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("   🎬 MMAction2 Behavior Detection")
    print("=" * 60)
    
    # Check mode
    if args.check:
        check_installation()
        return
    
    # Validate video argument
    if not args.video:
        print("❌ Vui lòng chỉ định video với --video")
        print("   Ví dụ: python inference.py --video demo_videos/demo.mp4")
        print("\n   Hoặc chạy --check để kiểm tra cài đặt:")
        print("   python inference.py --check")
        sys.exit(1)
    
    if not os.path.exists(args.video):
        print(f"❌ Video không tồn tại: {args.video}")
        sys.exit(1)
    
    # Get device
    device = get_device(args.device)
    
    # Check files
    if not os.path.exists(args.config):
        print(f"❌ Config không tồn tại: {args.config}")
        print("   Chạy: python download_model.py")
        sys.exit(1)
    
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint không tồn tại: {args.checkpoint}")
        print("   Chạy: python download_model.py")
        sys.exit(1)
    
    try:
        # Run inference
        results = run_inference(
            video_path=args.video,
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            device=device,
            topk=args.topk
        )
        
        # Print results
        print_results(results, args.topk)
        
        # Save JSON if requested
        if args.output_json:
            save_results_json(results, args.output_json)
        
        # Create output video if requested
        if args.output_video:
            create_output_video(args.video, args.output_video, results['predictions'])
        
        print("\n✅ Hoàn thành!")
        
    except Exception as e:
        print(f"\n❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
