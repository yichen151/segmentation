"""
从检测结果提取物体透视图
根据SAM3检测结果中的边界框，自动计算最优相机参数并提取透视图
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from camera_params import CameraParams
from panorama_utils import (
    equirectangular_to_perspective,
    fit_camera_to_bbox
)


def load_detections(detections_path):
    """
    Load detection results from JSON file.
    
    Args:
        detections_path: path to JSON file
    
    Returns:
        dict with detections data
    """
    with open(detections_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def extract_object_perspective(panorama, bbox_xyxy, target_width, target_height, padding=0):
    """
    Extract perspective view for a single object.
    
    Args:
        panorama: numpy array (H, W, 3), BGR
        bbox_xyxy: [x1, y1, x2, y2] pixel coordinates
        target_width: output width
        target_height: output height
        padding: extra pixels to add around bbox
    
    Returns:
        perspective: numpy array (height, width, 3)
        params: CameraParams with optimized parameters
    """
    pan_h, pan_w = panorama.shape[:2]
    
    # Apply padding if specified
    if padding > 0:
        x1, y1, x2, y2 = bbox_xyxy
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(pan_w, x2 + padding)
        y2 = min(pan_h, y2 + padding)
        bbox_xyxy = [x1, y1, x2, y2]
    
    # Fit camera parameters to bounding box
    params = fit_camera_to_bbox(
        panorama.shape,
        bbox_xyxy,
        target_width=target_width,
        target_height=target_height
    )
    
    # Extract perspective view
    perspective = equirectangular_to_perspective(
        panorama,
        params.yaw,
        params.pitch,
        params.roll,
        params.fov,
        params.width,
        params.height
    )
    
    return perspective, params


def main():
    parser = argparse.ArgumentParser(
        description="从检测结果提取物体透视图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python extract_objects.py --panorama imgs/2.png --detections 2_detections.json
  python extract_objects.py --panorama imgs/2.png --detections 2_detections.json --output-dir extracted/ --width 800 --height 600
        """
    )
    
    parser.add_argument(
        "--panorama",
        type=str,
        required=True,
        help="输入全景图路径"
    )
    
    parser.add_argument(
        "--detections",
        type=str,
        required=True,
        help="检测结果JSON文件路径"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="extracted",
        help="输出目录（默认: extracted/）"
    )
    
    parser.add_argument(
        "--width",
        type=int,
        default=800,
        help="透视图宽度（默认: 800）"
    )
    
    parser.add_argument(
        "--height",
        type=int,
        default=600,
        help="透视图高度（默认: 600）"
    )
    
    parser.add_argument(
        "--padding",
        type=int,
        default=0,
        help="bbox外扩像素（默认: 0）"
    )
    
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="最低置信度阈值（默认: 0.5）"
    )
    
    args = parser.parse_args()
    
    # Check input files
    if not os.path.exists(args.panorama):
        print(f"错误: 全景图文件不存在: {args.panorama}")
        sys.exit(1)
    
    if not os.path.exists(args.detections):
        print(f"错误: 检测结果文件不存在: {args.detections}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 60)
    print("从检测结果提取物体透视图")
    print("=" * 60)
    
    # Load panorama
    print(f"加载全景图: {args.panorama}")
    panorama = cv2.imread(args.panorama)
    if panorama is None:
        print(f"错误: 无法读取全景图: {args.panorama}")
        sys.exit(1)
    print(f"全景图尺寸: {panorama.shape[1]}x{panorama.shape[0]}")
    
    # Load detections
    print(f"加载检测结果: {args.detections}")
    detections_data = load_detections(args.detections)
    detections = detections_data.get("detections", [])
    print(f"检测到 {len(detections)} 个目标")
    
    # Process each detection
    results = []
    for idx, det in enumerate(detections):
        category = det.get("category", "unknown")
        confidence = det.get("confidence", 0.0)
        bbox = det.get("bbox_xyxy", [])
        
        # Skip low confidence detections
        if confidence < args.min_confidence:
            print(f"[{idx}] 跳过 {category} (置信度 {confidence:.2f} < {args.min_confidence})")
            continue
        
        if len(bbox) != 4:
            print(f"[{idx}] 跳过 {category} (无效边界框)")
            continue
        
        print(f"\n[{idx}] 处理 {category} (置信度 {confidence:.2f})")
        print(f"    边界框: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
        
        # Extract perspective view
        perspective, params = extract_object_perspective(
            panorama,
            bbox,
            args.width,
            args.height,
            args.padding
        )
        
        print(f"    相机参数: yaw={params.yaw:.2f}°, pitch={params.pitch:.2f}°, roll={params.roll:.2f}°, fov={params.fov:.2f}°")
        
        # Save perspective image
        output_image = os.path.join(args.output_dir, f"{category}_{idx}.png")
        cv2.imwrite(output_image, perspective)
        print(f"    透视图已保存: {output_image}")
        
        # Save camera parameters
        output_params = os.path.join(args.output_dir, f"{category}_{idx}_params.json")
        params.save_json(output_params, extra={
            "category": category,
            "confidence": confidence,
            "bbox_xyxy": bbox
        })
        print(f"    参数已保存: {output_params}")
        
        results.append({
            "index": idx,
            "category": category,
            "confidence": confidence,
            "bbox_xyxy": bbox,
            "params": params.to_dict(),
            "image_path": output_image,
            "params_path": output_params
        })
    
    # Save summary
    summary_path = os.path.join(args.output_dir, "extraction_summary.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump({
            "panorama": args.panorama,
            "panorama_size": [panorama.shape[1], panorama.shape[0]],
            "output_size": [args.width, args.height],
            "padding": args.padding,
            "min_confidence": args.min_confidence,
            "total_extracted": len(results),
            "results": results
        }, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print(f"完成! 共提取 {len(results)} 个物体透视图")
    print(f"输出目录: {args.output_dir}")
    print(f"汇总信息: {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

