# 全景图SAM3物体检测实现计划

## 概述
创建独立的Python脚本，使用SAM3模型对全景图（等距圆柱投影）进行文本提示物体检测。直接在ERP全景图上运行SAM3，输出边界框和分割mask，保存结果以便后续处理。

## 核心思路
**直接在ERP全景图上运行SAM3**，无需将全景图切分为多个透视图。SAM3的输入图像会自动resize到1008×1008，对ERP畸变有一定鲁棒性。

## 实现状态：✅ 已完成

### 已完成功能
1. ✅ SAM3模型加载（使用HuggingFace Transformers）
2. ✅ 文本提示分割（开放词汇）
3. ✅ 边界框和mask输出
4. ✅ 球面坐标转换
5. ✅ 可视化结果绘制
6. ✅ JSON结果保存
7. ✅ 命令行接口

## 依赖安装

```bash
# 在项目虚拟环境中安装
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\pip.exe install transformers
.\.venv\Scripts\pip.exe install opencv-python
```

**注意**：RTX 5060 (Blackwell架构) 需要PyTorch 2.11+cu128

## 使用方法

```bash
# 基本用法
python segmentation.py --panorama imgs/1.png --prompts sofa chair table

# 完整参数
python segmentation.py \
    --panorama path/to/panorama.jpg \
    --prompts car person bicycle \
    --output results.json \
    --visualize output.jpg \
    --confidence 0.5 \
    --device auto
```

### 参数说明
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--panorama` | 输入全景图路径 | 必需 |
| `--prompts` | 文本提示列表 | 必需 |
| `--output` | JSON输出路径 | `{name}_detections.json` |
| `--visualize` | 可视化图片路径 | `{name}_visualized.jpg` |
| `--confidence` | 置信度阈值 | 0.5 |
| `--model-path` | SAM3模型路径 | `facebook--sam3/snapshots/master` |
| `--device` | 计算设备 | auto (cuda/cpu) |

## 测试结果

| 图片 | 检测目标 | 结果 |
|------|----------|------|
| imgs/1.png | sofa, chair, table, lamp | 29个目标 |
| imgs/2.png | sofa, chair, table, lamp, painting | 40个目标 |
| imgs/3.png | sofa, chair, table, lamp | 29个目标 |

## 输出格式

### JSON输出
```json
{
    "panorama_size": [1024, 512],
    "panorama_path": "imgs/1.png",
    "detections": [
        {
            "category": "sofa",
            "confidence": 0.89,
            "bbox_xyxy": [x1, y1, x2, y2],
            "center_spherical": [longitude, latitude]
        }
    ],
    "summary": {
        "total_detections": 29,
        "categories": {"sofa": 5, "chair": 12, "table": 7, "lamp": 5}
    }
}
```

### 坐标说明
- `bbox_xyxy`: 全景图像素坐标 [x1, y1, x2, y2]
- `center_spherical`: 球面坐标 [经度°, 纬度°]
  - 经度: -180° ~ 180°（左→右）
  - 纬度: -90° ~ 90°（下→上）

## 文件结构
```
segmentation/
├── segmentation.py      # 主脚本
├── facebook--sam3/      # SAM3模型文件
├── imgs/                # 测试图片
└── PLAN.md             # 本文档
```

## 后续扩展（未来计划）
1. 交互式点击提示（人工精修流程）
2. 批量处理多个全景图
3. 与现有GUI集成
4. 3D边界框估计
5. 视频全景图物体跟踪
