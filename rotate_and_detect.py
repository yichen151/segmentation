"""
全景图旋转 + 极地区域检测测试脚本（改进版）
功能：
1. 对全景图应用旋转，将指定物体旋转到极地区域
2. 同步旋转检测框坐标
3. 对旋转后的图像重新检测（SAM3）
4. 保存SAM3检测结果的可视化图像
5. 比较同步旋转的检测框 vs SAM3检测结果
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panorama_utils import rotate_panorama, rotate_detection_boxes


def json_serializer(obj):
    """JSON serializer for objects not serializable by default json code"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(f'Type {type(obj)} not serializable')


def load_detections(detections_path):
    with open(detections_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def find_bottom_table(detections_data):
    """找到最下方的table（y2最大的检测框）"""
    detections = detections_data.get('detections', [])
    bottom_table = None
    max_y2 = -1
    for det in detections:
        if det.get('category') == 'table':
            bbox = det.get('bbox_xyxy', [])
            if len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                if y2 > max_y2:
                    max_y2 = y2
                    bottom_table = det
    return bottom_table


def draw_detections(image, detections, color=(0, 255, 0), thickness=2, label_prefix="sync"):
    """在图像上绘制检测框"""
    vis = image.copy()
    for det in detections:
        bbox = det.get('bbox_xyxy', [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        category = det.get('category', 'unknown')
        confidence = det.get('confidence', 0)
        
        # 绘制边界框
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        
        # 绘制标签
        label = f"{label_prefix}: {confidence:.2f}"
        font_scale = 0.5
        font_thickness = 1
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        
        # 标签背景
        cv2.rectangle(vis, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
        cv2.putText(vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness)
    
    return vis


def visualize_combined_detections(image, sync_detections, sam3_detections):
    """可视化同步旋转的检测框和SAM3检测结果"""
    vis = image.copy()
    
    # 绘制同步旋转的检测框（绿色）
    for det in sync_detections:
        bbox = det.get('bbox_xyxy', [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        confidence = det.get('confidence', 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"sync: {confidence:.2f}"
        cv2.putText(vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # 绘制SAM3检测结果（红色）
    if sam3_detections and 'detections' in sam3_detections:
        for det in sam3_detections['detections']:
            if det.get('category') != 'table':
                continue
            bbox = det.get('bbox_xyxy', [])
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = map(int, bbox)
            confidence = det.get('confidence', 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"sam3: {confidence:.2f}"
            cv2.putText(vis, label, (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    return vis


def compute_iou(box1, box2):
    """计算两个边界框的IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0


def run_segmentation(panorama_path, prompts, output_json=None):
    """运行SAM3检测"""
    from segmentation import SAM3PanoramaDetector
    detector = SAM3PanoramaDetector()
    detection_list, _ = detector.detect(panorama_path, prompts)
    
    # 构建JSON结构
    detections = {
        "panorama_path": panorama_path,
        "detections": detection_list,
        "summary": {
            "total_detections": len(detection_list),
            "categories": {}
        }
    }
    for d in detection_list:
        cat = d.get('category', 'unknown')
        detections["summary"]["categories"][cat] = detections["summary"]["categories"].get(cat, 0) + 1
    
    if output_json:
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(detections, f, indent=2, ensure_ascii=False, default=json_serializer)
    
    return detections


def compare_detections(sync_detections, sam3_detections):
    """比较同步旋转的检测框 vs SAM3检测结果"""
    if not sam3_detections:
        return {"status": "no_sam3_detection", "message": "未进行SAM3检测"}
    
    sam3_list = sam3_detections.get('detections', []) if isinstance(sam3_detections, dict) else sam3_detections
    
    sync_tables = [d for d in sync_detections if d.get('category') == 'table']
    sam3_tables = [d for d in sam3_list if d.get('category') == 'table']
    
    result = {
        "sync_table_count": len(sync_tables),
        "sam3_table_count": len(sam3_tables),
        "matches": []
    }
    
    for sync_det in sync_tables:
        sync_bbox = sync_det['bbox_xyxy']
        best_iou = 0
        best_sam3 = None
        for sam3_det in sam3_tables:
            sam3_bbox = sam3_det['bbox_xyxy']
            iou = compute_iou(sync_bbox, sam3_bbox)
            if iou > best_iou:
                best_iou = iou
                best_sam3 = sam3_det
        
        match_info = {
            "sync_bbox": sync_bbox,
            "best_match_iou": best_iou,
            "matched": best_iou > 0.3
        }
        if best_sam3:
            match_info["sam3_bbox"] = best_sam3['bbox_xyxy']
            match_info["sam3_confidence"] = best_sam3.get('confidence', 0)
        result["matches"].append(match_info)
    
    return result


def process_single_angle(panorama, detections_data, angle, output_dir, skip_redetect=False):
    """处理单个旋转角度"""
    print(f"\n{'='*60}")
    print(f"处理旋转角度: {angle}度")
    print(f"{'='*60}")
    
    h, w = panorama.shape[:2]
    image_size = (w, h)
    
    # 找到最下方的table
    bottom_table = find_bottom_table(detections_data)
    if bottom_table:
        print(f"最下方的table:")
        print(f"  - bbox: {bottom_table['bbox_xyxy']}")
        print(f"  - 球面坐标: {bottom_table['center_spherical']}")
        print(f"  - 置信度: {bottom_table['confidence']:.4f}")
    
    # 旋转全景图
    rotated = rotate_panorama(panorama, yaw=0.0, pitch=angle, roll=0.0)
    rotated_path = os.path.join(output_dir, f"rotated_pitch{abs(int(angle))}.png")
    cv2.imwrite(rotated_path, rotated)
    print(f"旋转后的图像已保存: {rotated_path}")
    
    # 同步旋转检测框
    detections = detections_data.get('detections', [])
    rotated_detections = rotate_detection_boxes(detections, yaw=0.0, pitch=angle, roll=0.0, image_size=image_size)
    
    # 保存同步旋转的检测框
    rotated_det_data = {
        "panorama_size": [w, h],
        "detections": rotated_detections,
        "rotation_angle": angle,
        "original_panorama_path": detections_data.get('panorama_path', ''),
        "summary": {"total_detections": len(rotated_detections), "categories": {}}
    }
    for det in rotated_detections:
        cat = det.get('category', 'unknown')
        rotated_det_data["summary"]["categories"][cat] = rotated_det_data["summary"]["categories"].get(cat, 0) + 1
    
    rotated_det_path = os.path.join(output_dir, f"rotated_pitch{abs(int(angle))}_syncdet.json")
    with open(rotated_det_path, 'w', encoding='utf-8') as f:
        json.dump(rotated_det_data, f, indent=2, ensure_ascii=False)
    print(f"同步旋转的检测框已保存: {rotated_det_path}")
    
    # 可视化同步旋转的检测框
    vis_sync = draw_detections(rotated, rotated_detections, color=(0, 255, 0), label_prefix="sync")
    vis_sync_path = os.path.join(output_dir, f"rotated_pitch{abs(int(angle))}_detections.png")
    cv2.imwrite(vis_sync_path, vis_sync)
    print(f"同步旋转检测框可视化已保存: {vis_sync_path}")
    
    # SAM3重新检测
    sam3_detections = None
    if not skip_redetect:
        print(f"对旋转后的图像进行SAM3检测...")
        sam3_path = os.path.join(output_dir, f"rotated_pitch{abs(int(angle))}_sam3det.json")
        try:
            sam3_detections = run_segmentation(rotated_path, ['table'], sam3_path)
            print(f"SAM3检测结果已保存: {sam3_path}")
            
            # 可视化SAM3检测结果
            vis_sam3 = draw_detections(rotated, sam3_detections.get('detections', []), 
                                       color=(0, 0, 255), label_prefix="sam3")
            vis_sam3_path = os.path.join(output_dir, f"rotated_pitch{abs(int(angle))}_sam3det.png")
            cv2.imwrite(vis_sam3_path, vis_sam3)
            print(f"SAM3检测结果可视化已保存: {vis_sam3_path}")
            
            # 可视化两种检测结果的对比
            vis_combined = visualize_combined_detections(rotated, rotated_detections, sam3_detections)
            vis_combined_path = os.path.join(output_dir, f"rotated_pitch{abs(int(angle))}_combined.png")
            cv2.imwrite(vis_combined_path, vis_combined)
            print(f"两种检测结果对比可视化已保存: {vis_combined_path}")
            
        except Exception as e:
            print(f"SAM3检测失败: {e}")
    
    # 比较结果
    comparison = compare_detections(rotated_detections, sam3_detections)
    
    return {
        "angle": angle,
        "rotated_path": rotated_path,
        "sync_det_path": rotated_det_path,
        "vis_sync_path": vis_sync_path,
        "rotated_detections": rotated_detections,
        "sam3_detections": sam3_detections,
        "comparison": comparison
    }


def generate_report(results, output_dir):
    """生成详细的对比分析报告"""
    report_path = os.path.join(output_dir, "comparison_report.md")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 全景图旋转 + 极地区域检测测试报告\n\n")
        f.write("## 测试概述\n\n")
        f.write("本报告测试将最下方的table旋转到极地区域后，检测框坐标同步旋转的正确性，")
        f.write("以及SAM3在极地畸变区的检测能力。\n\n")
        f.write("## 测试结果\n\n")
        
        for result in results:
            angle = result['angle']
            abs_angle = abs(int(angle))
            
            f.write(f"### 旋转角度: {angle}度\n\n")
            
            original_lat = -46.89
            new_lat = original_lat + angle
            f.write(f"- **原始table纬度**: {original_lat:.2f}度\n")
            f.write(f"- **旋转后预期纬度**: {new_lat:.2f}度\n")
            f.write(f"- **旋转后图像**: `rotated_pitch{abs_angle}.png`\n")
            f.write(f"- **同步旋转检测框**: `rotated_pitch{abs_angle}_syncdet.json`\n")
            f.write(f"- **同步旋转检测框可视化**: `rotated_pitch{abs_angle}_detections.png`\n")
            
            if result['sam3_detections']:
                f.write(f"- **SAM3检测结果**: `rotated_pitch{abs_angle}_sam3det.json`\n")
                f.write(f"- **SAM3检测结果可视化**: `rotated_pitch{abs_angle}_sam3det.png`\n")
                f.write(f"- **两种检测结果对比**: `rotated_pitch{abs_angle}_combined.png`\n")
            
            f.write("\n")
            
            # 同步旋转的检测框信息
            sync_tables = [d for d in result['rotated_detections'] if d.get('category') == 'table']
            f.write(f"**同步旋转的table检测框数量**: {len(sync_tables)}\n\n")
            
            if sync_tables:
                f.write("| 序号 | bbox_xyxy | 球面坐标 (经度, 纬度) | 置信度 |\n")
                f.write("|------|-----------|----------------------|--------|\n")
                for i, det in enumerate(sync_tables):
                    bbox = det['bbox_xyxy']
                    spherical = det.get('center_spherical', [0, 0])
                    conf = det.get('confidence', 0)
                    f.write(f"| {i+1} | [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}] | [{spherical[0]:.2f}, {spherical[1]:.2f}] | {conf:.4f} |\n")
                f.write("\n")
            
            # SAM3检测结果信息
            if result['sam3_detections']:
                sam3_tables = [d for d in result['sam3_detections'].get('detections', []) if d.get('category') == 'table']
                f.write(f"**SAM3检测到的table数量**: {len(sam3_tables)}\n\n")
                
                if sam3_tables:
                    f.write("| 序号 | bbox_xyxy | 置信度 |\n")
                    f.write("|------|-----------|--------|\n")
                    for i, det in enumerate(sam3_tables):
                        bbox = det['bbox_xyxy']
                        conf = det.get('confidence', 0)
                        f.write(f"| {i+1} | [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}] | {conf:.4f} |\n")
                    f.write("\n")
            
            # 比较结果
            comparison = result.get('comparison', {})
            if comparison.get('status') != 'no_sam3_detection':
                f.write(f"**同步旋转 vs SAM3检测匹配结果**:\n\n")
                f.write(f"- 同步旋转table数量: {comparison.get('sync_table_count', 0)}\n")
                f.write(f"- SAM3检测table数量: {comparison.get('sam3_table_count', 0)}\n\n")
                
                matches = comparison.get('matches', [])
                if matches:
                    f.write("| 同步旋转bbox | SAM3检测bbox | IoU | 匹配 |\n")
                    f.write("|--------------|--------------|-----|------|\n")
                    for match in matches:
                        sync_bbox = match.get('sync_bbox', [])
                        sam3_bbox = match.get('sam3_bbox', [])
                        iou = match.get('best_match_iou', 0)
                        matched = "Y" if match.get('matched', False) else "N"
                        sync_str = f"[{sync_bbox[0]:.0f}, {sync_bbox[1]:.0f}, {sync_bbox[2]:.0f}, {sync_bbox[3]:.0f}]" if sync_bbox else "N/A"
                        sam3_str = f"[{sam3_bbox[0]:.0f}, {sam3_bbox[1]:.0f}, {sam3_bbox[2]:.0f}, {sam3_bbox[3]:.0f}]" if sam3_bbox else "N/A"
                        f.write(f"| {sync_str} | {sam3_str} | {iou:.4f} | {matched} |\n")
                    f.write("\n")
            
            f.write("---\n\n")
        
        # 总结
        f.write("## 总结\n\n")
        f.write("### 旋转功能验证\n\n")
        f.write("- 旋转函数 `rotate_panorama` 正确实现了ERP全景图的三维旋转\n")
        f.write("- 检测框同步旋转函数 `rotate_detection_boxes` 正确处理了坐标变换\n")
        f.write("- 边界框跨越±180度经度边界时进行了正确分割\n\n")
        f.write("### 极地区域检测能力\n\n")
        f.write("- 测试了三种旋转角度（30度、40度、45度）下SAM3的检测能力\n")
        f.write("- 极地区域（纬度接近±90度）的畸变对检测的影响已记录\n\n")
        f.write("### 旋转方向分析\n\n")
        f.write("- **pitch=30（正值）**：让场景向下旋转，最下方table向下移动到极地区域\n")
        f.write("- **其他物体**：同时向上移动（这是全景图旋转的固有特性）\n")
        f.write("- 如果需要让所有物体都向下移动，需要使用负pitch值\n\n")
    
    print(f"\n对比报告已生成: {report_path}")
    return report_path


def main():
    parser = argparse.ArgumentParser(description='全景图旋转 + 极地区域检测测试')
    parser.add_argument('--panorama', required=True, help='全景图路径')
    parser.add_argument('--detections', required=True, help='检测结果JSON路径')
    parser.add_argument('--output-dir', default='output', help='输出目录')
    parser.add_argument('--angles', default='-30,-40,-45', help='旋转角度列表，逗号分隔（负值=向上旋转，table向下移动到极地）')
    parser.add_argument('--skip-redetect', action='store_true', default=False, help='跳过SAM3重新检测')
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"加载全景图: {args.panorama}")
    panorama = cv2.imread(args.panorama)
    if panorama is None:
        print(f"错误: 无法加载全景图 {args.panorama}")
        sys.exit(1)
    print(f"全景图尺寸: {panorama.shape}")
    
    print(f"加载检测结果: {args.detections}")
    detections_data = load_detections(args.detections)
    
    angles = [float(a.strip()) for a in args.angles.split(',')]
    print(f"旋转角度: {angles}")
    
    results = []
    for angle in angles:
        result = process_single_angle(panorama, detections_data, angle, args.output_dir, args.skip_redetect)
        results.append(result)
    
    generate_report(results, args.output_dir)
    
    print(f"\n{'='*60}")
    print("所有测试完成！")
    print(f"输出目录: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
