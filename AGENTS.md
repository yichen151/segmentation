# AGENTS.md - 全景图与透视图转换程序

## 项目概述
全景图（等距圆柱投影）与透视图相互转换的桌面应用程序。支持从全景图中选取区域转换为透视图，以及将编辑后的透视图贴回全景图原位置。集成SAM3物体检测，实现多角度旋转检测与跨边界物体合并。

## 技术栈
- **语言**: Python 3.13.9
- **GUI框架**: PyQt5 5.15.11
- **图像处理**: OpenCV 5.0.0.93
- **数值计算**: NumPy 2.5.2
- **图像IO**: Pillow 12.3.0
- **虚拟环境**: .venv (venv)

## 目录结构
```
segmentation/
├── main.py                 # 程序入口
├── gui.py                  # PyQt5 GUI界面（中文）
├── panorama_utils.py       # 全景图/透视图转换核心算法
├── camera_params.py        # 相机参数类 + JSON序列化
├── segmentation.py         # SAM3全景图物体检测
├── extract_objects.py      # 从检测结果提取透视图
├── rotate_and_detect.py    # 全景图旋转+极地区域检测测试
├── rotate_seg_experiment_v3.py  # 多角度旋转检测实验
├── requirements.txt        # 依赖列表
└── .venv/                  # Python虚拟环境
```

## 核心功能

### 1. 全景图 ↔ 透视图转换
- **equirectangular_to_perspective()**: 从全景图提取透视图
- **perspective_to_equirectangular()**: 将透视图贴回全景图
- **fit_camera_to_bbox()**: 从检测边界框计算相机参数
- 支持实时预览和参数调整

### 2. SAM3物体检测
- **SAM3PanoramaDetector**: 使用SAM3模型进行文本提示物体检测
- 直接在ERP全景图上运行，输出像素级mask
- 输出检测框JSON：含物体编号、bbox、球面坐标、mask路径

### 3. 多角度旋转检测
- **rotate_panorama()**: 旋转整个ERP全景图
- **rotate_mask()**: 使用最近邻插值旋转二值mask
- **rotate_detection_boxes()**: 同步旋转检测框坐标
- 解决极地区域物体检测能力有限的问题

### 4. 跨边界物体合并
- **merge_cross_boundary_objects()**: 合并跨越±180°边界的物体
- 使用yaw180°旋转验证相邻性
- 合并mask和bbox，更新球面坐标

### 5. 检测结果去重
- **deduplicate_detections()**: 基于IoU的新检测去重
- 避免同一物体在不同旋转角度下被重复添加
- IoU阈值：0.3（可调）

## 关键算法

### 旋转矩阵（XYZ顺序）
```
正向旋转（相机→世界）：
1. Pitch绕X轴: [1,0,0; 0,cos,-sin; 0,sin,cos]
2. Yaw绕Y轴:   [cos,0,sin; 0,1,0; -sin,0,cos]
3. Roll绕Z轴:  [cos,-sin,0; sin,cos,0; 0,0,1]
逆旋转（世界→相机）：使用转置矩阵
```

### 跨边界合并流程
1. **快速筛选**: 位于左右边界、纬度相似、高度相似
2. **旋转验证**: yaw180°旋转后检查间距<100px且垂直重叠>50%
3. **执行合并**: 合并mask，创建跨越全宽的bbox

### 多角度检测合并流程
```
原始检测 → 跨边界合并 → 对每个旋转角度:
    旋转全景图 → SAM3检测 → 旋转mask回原始坐标系 → 跨边界合并 → 去重 → 添加新物体
→ 最终结果
```

## 实验验证

### 实验1: Sofa跨边界合并
- 原始4个检测 → 合并后3个（ID:0和ID:1正确合并）
- gap=1px, overlap=0.88
- 合并后bbox: [0, 300, 1024, 440]

### 实验2: Table多角度检测
- 原始3个检测 → 跨边界合并后2个 → 多角度检测后5个
- pitch旋转发现原图未检测到的3个新物体

## 使用方法

### 1. 运行GUI
```bash
.venv\Scripts\python.exe main.py
```

### 2. SAM3物体检测
```bash
.venv\Scripts\python.exe segmentation.py --panorama imgs/1.png --prompts painting
```

### 3. 从检测结果提取透视图
```bash
.venv\Scripts\python.exe extract_objects.py --panorama imgs/2.png --detections 2_detections.json
```

### 4. 多角度旋转检测实验
```bash
# 完整实验（含SAM3重新检测）
.venv\Scripts\python.exe rotate_seg_experiment_v3.py --panorama img.png --detections rotate_seg/sofa/img_detections.json --output-dir rotate_seg/sofa/results --prompt sofa

# 快速验证（跳过重新检测）
.venv\Scripts\python.exe rotate_seg_experiment_v3.py --panorama img.png --detections rotate_seg/sofa/img_detections.json --output-dir rotate_seg/sofa/results --skip-redetect
```

### 5. 全景图旋转测试
```bash
.venv\Scripts\python.exe rotate_and_detect.py --panorama imgs/2.png --detections 2_detections.json --output-dir output_final2
```

## 相机参数说明
| 参数 | 范围 | 说明 |
|------|------|------|
| 偏航角 (yaw) | -180° ~ 180° | 正值向右 |
| 俯仰角 (pitch) | -90° ~ 90° | 正值向上 |
| 翻滚角 (roll) | -180° ~ 180° | 正值顺时针 |
| 视场角 (fov) | 10° ~ 170° | 视野范围 |
| 宽度/高度 | 64 ~ 4096 | 透视图尺寸 |

## 输出文件格式

### 检测结果JSON
```json
{
    "panorama_size": [1024, 512],
    "detections": [
        {
            "id": 0,
            "category": "sofa",
            "confidence": 0.89,
            "bbox_xyxy": [x1, y1, x2, y2],
            "center_spherical": [longitude, latitude],
            "mask_path": "masks/mask_0000.png"
        }
    ]
}
```

### 相机参数JSON
```json
{
    "yaw": 0.0,
    "pitch": 0.0,
    "roll": 0.0,
    "fov": 90.0,
    "width": 800,
    "height": 600,
    "panorama_path": "path/to/panorama.jpg"
}
```

## 关键阈值参数
| 参数 | 默认值 | 说明 |
|------|--------|------|
| edge_threshold_ratio | 0.05 | 边界检测范围（宽度比例） |
| lat_threshold | 20.0° | 纬度差异阈值 |
| height_ratio_threshold | 0.3 | 高度差异比例阈值 |
| gap_threshold | 100px | 旋转后水平间距阈值 |
| overlap_threshold | 0.5 | 旋转后垂直重叠阈值 |
| iou_threshold | 0.3 | IoU去重/合并阈值 |

## 开发历史
| 日期 | 修改内容 |
|------|----------|
| 2026-08-20 | 初始版本：全景图↔透视图转换GUI |
| 2026-08-27 | 新增SAM3物体检测和透视图提取 |
| 2026-08-27 | 新增全景图旋转功能 |
| 2026-08-28 | 新增多角度旋转检测实验 |
| 2026-08-28 | 新增跨边界物体合并算法 |
| 2026-08-28 | 新增检测结果去重机制 |
| 2026-08-28 | 实验验证：Sofa跨边界合并、Table多角度检测 |

## 注意事项
- 全景图应为标准等距圆柱投影（宽高比2:1）
- 大FOV或极端角度可能导致边缘畸变
- 旋转方向：正值pitch将内容向下移动（向极地）
- 检测框应该与图像反向旋转
- SAM3在极地区域的检测能力有限
- 跨越±180°边界的物体会被自动合并
