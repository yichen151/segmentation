"""
全景图SAM3物体检测脚本（增强版 - 支持像素级mask分割）
使用HuggingFace Transformers加载SAM3模型，直接在ERP全景图上运行
输出：每个物体的mask图 + 整图的物体检测框JSON
"""

import os
import sys
import json
import argparse
import numpy as np
from PIL import Image
import torch
import cv2
from pathlib import Path


class SAM3PanoramaDetector:
    """SAM3全景图物体检测器（使用Transformers）"""
    
    # 类别颜色方案 (BGR格式，用于OpenCV)
    COLORS = {
        "car": (0, 0, 255),        # 红色
        "person": (255, 0, 0),     # 蓝色
        "bicycle": (0, 255, 0),    # 绿色
        "motorcycle": (0, 165, 255),  # 橙色
        "bus": (128, 0, 128),      # 紫色
        "truck": (0, 128, 0),      # 深绿
        "chair": (255, 255, 0),    # 青色
        "table": (128, 128, 0),    # 橄榄
        "sofa": (0, 128, 128),     # 棕色
        "door": (0, 200, 200),     # 深青
        "lamp": (200, 200, 0),     # 浅蓝
        "default": (255, 255, 255),  # 白色
    }
    
    def __init__(self, model_path=None, device=None):
        """
        加载SAM3模型
        
        Args:
            model_path: 模型路径，默认使用facebook--sam3目录
            device: 设备，可选 "cuda", "cpu", "auto"
        """
        from transformers import Sam3Processor, Sam3Model
        
        # 检测设备
        if device is None or device == "auto":
            if torch.cuda.is_available():
                try:
                    test_tensor = torch.zeros(1).cuda()
                    del test_tensor
                    self.device = "cuda"
                except Exception:
                    print("警告: CUDA不可用或GPU不兼容，使用CPU")
                    self.device = "cpu"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        print(f"使用设备: {self.device}")
        
        # 默认模型路径
        if model_path is None:
            script_dir = Path(__file__).parent
            model_path = script_dir / "facebook--sam3" / "snapshots" / "master"
        
        print(f"加载模型: {model_path}")
        
        # 加载模型和处理器
        self.model = Sam3Model.from_pretrained(str(model_path)).to(self.device)
        self.processor = Sam3Processor.from_pretrained(str(model_path))
        
        print("模型加载完成")
    
    def detect(self, image_path, text_prompts, threshold=0.5):
        """
        对全景图进行文本提示分割（输出像素级mask）
        
        Args:
            image_path: 全景图路径
            text_prompts: 文本提示列表，如["car", "person", "bicycle"]
            threshold: 置信度阈值
        
        Returns:
            detections: 检测结果列表（含mask和id）
            image_size: 图像尺寸 (width, height)
        """
        # 加载图像
        image = Image.open(image_path).convert("RGB")
        image_size = image.size
        
        print(f"图像尺寸: {image_size}")
        print(f"文本提示: {text_prompts}")
        
        all_detections = []
        
        for prompt in text_prompts:
            print(f"检测类别: {prompt}")
            
            # 使用文本提示
            inputs = self.processor(
                images=image, 
                text=prompt, 
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # 后处理获取实例分割结果（包含像素级mask）
            results = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist()
            )[0]
            
            # 获取结果
            masks = results["masks"]
            boxes = results["boxes"]  # xyxy格式
            scores = results["scores"]
            
            print(f"  检测到 {len(masks)} 个实例")
            
            # 整理结果（每个检测分配唯一id）
            for i in range(len(masks)):
                if scores[i] >= threshold:
                    all_detections.append({
                        "id": len(all_detections),  # 全局唯一编号
                        "category": prompt,
                        "confidence": float(scores[i]),
                        "model_bbox_xyxy": boxes[i].cpu().tolist(),  # 模型原始bbox
                        "bbox_xyxy": boxes[i].cpu().tolist(),  # 初始=模型bbox，save_results中会用mask精确覆盖
                        "mask": masks[i].cpu().numpy(),  # 像素级mask (H, W) bool
                    })
        
        print(f"总计检测到 {len(all_detections)} 个目标")
        return all_detections, image_size


def mask_to_bbox(mask, threshold=0.5):
    """
    从像素级mask导出精确的轴对齐边界框
    
    Args:
        mask: numpy数组 (H, W)，值域 [0, 1]
        threshold: 二值化阈值
    
    Returns:
        bbox_xyxy: [x1, y1, x2, y2] 像素坐标，如果mask为空则返回None
    """
    mask_bool = mask > threshold
    if not np.any(mask_bool):
        return None
    
    # 找到mask像素的边界
    rows = np.any(mask_bool, axis=1)
    cols = np.any(mask_bool, axis=0)
    
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    
    return [float(x_min), float(y_min), float(x_max), float(y_max)]


def bbox_to_spherical(bbox_xyxy, image_width, image_height):
    """
    将边界框中心转换为球面坐标
    
    Args:
        bbox_xyxy: [x1, y1, x2, y2] 全景图像素坐标
        image_width: 全景图宽度
        image_height: 全景图高度
    
    Returns:
        [longitude, latitude] 球面坐标（度）
    """
    x1, y1, x2, y2 = bbox_xyxy
    
    # 计算中心点
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    
    # 像素坐标 → 球面坐标
    # 经度: 0~width 对应 -180°~180°
    longitude = (cx / image_width) * 360 - 180
    
    # 纬度: 0~height 对应 90°~-90°
    latitude = 90 - (cy / image_height) * 180
    
    return [longitude, latitude]


def visualize_results(image, detections, output_path):
    """
    在全景图上可视化检测结果（含mask轮廓和id编号）
    
    Args:
        image: PIL图像
        detections: 检测结果列表
        output_path: 输出图像路径
    """
    # 转换为OpenCV格式
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # 创建mask叠加层
    mask_overlay = img_cv.copy()
    
    for det in detections:
        # 获取颜色
        color = SAM3PanoramaDetector.COLORS.get(
            det["category"], 
            SAM3PanoramaDetector.COLORS["default"]
        )
        
        # 绘制边界框
        x1, y1, x2, y2 = map(int, det["bbox_xyxy"])
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签背景（含id编号）
        det_id = det.get("id", "?")
        label = f'#{det_id} {det["category"]}: {det["confidence"]:.2f}'
        (label_w, label_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(img_cv, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
        
        # 绘制标签文本
        cv2.putText(img_cv, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # 叠加mask（半透明）+ 绘制轮廓
        if det["mask"] is not None:
            mask = det["mask"].astype(np.uint8)
            if mask.shape != img_cv.shape[:2]:
                mask = cv2.resize(mask, (img_cv.shape[1], img_cv.shape[0]))
            
            # 创建彩色mask
            color_mask = np.zeros_like(img_cv)
            color_mask[:] = color
            
            # 应用mask
            mask_bool = mask > 0.5
            mask_overlay[mask_bool] = cv2.addWeighted(
                img_cv[mask_bool], 0.6, 
                color_mask[mask_bool], 0.4, 0
            )
            
            # 绘制mask轮廓线（白色）
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(mask_overlay, contours, -1, (255, 255, 255), 1)
    
    # 混合原图和mask叠加
    result = cv2.addWeighted(img_cv, 0.7, mask_overlay, 0.3, 0)
    
    # 保存结果
    cv2.imwrite(output_path, result)
    print(f"可视化结果已保存: {output_path}")


def save_results(detections, image_size, output_path, panorama_path=None, save_masks=True, masks_dir=None):
    """
    保存检测结果为JSON文件 + 每个物体的mask PNG
    
    Args:
        detections: 检测结果列表（含mask和id）
        image_size: 图像尺寸 (width, height)
        output_path: 输出JSON路径
        panorama_path: 原始全景图路径
        save_masks: 是否保存mask PNG文件
    """
    output_dir = os.path.dirname(output_path) or "."
    
    # 创建 masks/ 子目录
    if masks_dir is None:
        masks_dir = os.path.join(output_dir, "masks")
    if save_masks:
        os.makedirs(masks_dir, exist_ok=True)
    
    # 准备输出数据
    output_data = {
        "panorama_size": list(image_size),
        "detections": [],
        "summary": {
            "total_detections": len(detections),
            "categories": {},
            "masks_saved": save_masks,
        }
    }
    
    if panorama_path:
        output_data["panorama_path"] = str(panorama_path)
    
    # 统计类别
    category_counts = {}
    
    for det in detections:
        # === 从mask像素导出精确bbox ===
        if det["mask"] is not None:
            mask_bbox = mask_to_bbox(det["mask"], threshold=0.5)
            if mask_bbox is not None:
                det["bbox_xyxy"] = mask_bbox
            else:
                # mask为空时回退到模型bbox
                det["bbox_xyxy"] = det["model_bbox_xyxy"]
        else:
            det["bbox_xyxy"] = det["model_bbox_xyxy"]
        
        # === 保存mask为PNG ===
        mask_path_str = None
        if save_masks and det["mask"] is not None:
            mask_filename = f"mask_{det['id']:04d}.png"
            mask_full_path = os.path.join(masks_dir, mask_filename)
            
            # mask转为uint8灰度图（0或255）
            mask_uint8 = (det["mask"].astype(np.uint8)) * 255
            cv2.imwrite(mask_full_path, mask_uint8)
            mask_path_str = f"masks/{mask_filename}"
        
        # 转换球面坐标
        center_spherical = bbox_to_spherical(
            det["bbox_xyxy"], 
            image_size[0], 
            image_size[1]
        )
        
        # 构建检测条目
        detection_entry = {
            "id": det["id"],
            "category": det["category"],
            "confidence": det["confidence"],
            "bbox_xyxy": det["bbox_xyxy"],
            "center_spherical": center_spherical,
        }
        
        if mask_path_str:
            detection_entry["mask_path"] = mask_path_str
        
        output_data["detections"].append(detection_entry)
        
        # 统计
        cat = det["category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1
    
    output_data["summary"]["categories"] = category_counts
    
    # 保存JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"检测结果已保存: {output_path}")
    if save_masks:
        print(f"mask文件已保存: {masks_dir}/")
    print(f"总计: {len(detections)} 个目标")
    print(f"类别分布: {category_counts}")


def main():
    parser = argparse.ArgumentParser(
        description="全景图SAM3物体检测（像素级mask分割）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python segmentation.py --panorama imgs/1.png --prompts car person --visualize output.jpg
  python segmentation.py --panorama imgs/2.png --prompts sofa chair table --output results.json --save-masks
  python segmentation.py --panorama imgs/2.png --prompts table --no-save-masks
        """
    )
    
    parser.add_argument(
        "--panorama", 
        type=str, 
        required=True,
        help="输入全景图路径"
    )
    
    parser.add_argument(
        "--prompts", 
        type=str, 
        nargs="+",
        required=True,
        help="文本提示列表（多个类别）"
    )
    
    parser.add_argument(
        "--output", 
        type=str, 
        default=None,
        help="JSON输出文件路径（默认: {panorama_name}_detections.json）"
    )
    
    parser.add_argument(
        "--visualize", 
        type=str, 
        default=None,
        help="可视化结果图片路径（默认: {panorama_name}_visualized.jpg）"
    )
    
    parser.add_argument(
        "--confidence", 
        type=float, 
        default=0.5,
        help="置信度阈值（默认: 0.5）"
    )
    
    parser.add_argument(
        "--masks-dir",
        type=str,
        default=None,
        help="自定义mask输出目录（默认在output同级masks目录）"
    )
    
    parser.add_argument(
        "--save-masks",
        action="store_true",
        default=True,
        help="保存每个物体的mask PNG文件（默认: True）"
    )
    
    parser.add_argument(
        "--no-save-masks",
        dest="save_masks",
        action="store_false",
        help="不保存mask PNG文件（仅保存JSON和可视化）"
    )
    
    parser.add_argument(
        "--model-path", 
        type=str, 
        default=None,
        help="SAM3模型路径（默认: facebook--sam3/snapshots/master）"
    )
    
    parser.add_argument(
        "--device", 
        type=str, 
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="计算设备（默认: auto）"
    )
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.panorama):
        print(f"错误: 全景图文件不存在: {args.panorama}")
        sys.exit(1)
    
    # 生成默认输出路径
    panorama_name = Path(args.panorama).stem
    
    if args.output is None:
        args.output = f"{panorama_name}_detections.json"
    
    if args.visualize is None:
        args.visualize = f"{panorama_name}_visualized.jpg"
    
    # 确保输出目录存在
    output_dir = os.path.dirname(args.output) or "."
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("全景图SAM3物体检测（像素级mask分割）")
    print("=" * 60)
    
    # 创建检测器
    detector = SAM3PanoramaDetector(model_path=args.model_path, device=args.device)
    
    # 执行检测
    detections, image_size = detector.detect(
        args.panorama, 
        args.prompts, 
        threshold=args.confidence
    )
    
    # 可视化结果
    if detections:
        image = Image.open(args.panorama).convert("RGB")
        visualize_results(image, detections, args.visualize)
    
    # 保存结果（JSON + mask PNG）
    save_results(detections, image_size, args.output, args.panorama, save_masks=args.save_masks, masks_dir=args.masks_dir)
    
    print("=" * 60)
    print("完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()


