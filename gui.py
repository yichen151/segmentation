import sys
import os
import numpy as np
import cv2
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QSlider, QPushButton, QFileDialog, QComboBox,
    QSpinBox, QDoubleSpinBox, QGroupBox, QScrollArea, QSizePolicy,
    QMessageBox, QSplitter, QFrame, QGridLayout, QFormLayout
)
from PyQt5.QtCore import Qt, QPoint, QRect, QPointF, pyqtSignal, QTimer, QSize
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont, QPolygonF, QPainterPath

from panorama_utils import (
    equirectangular_to_perspective, perspective_to_equirectangular,
    rect_to_params, params_to_rect
)
from camera_params import CameraParams


class PanoramaView(QLabel):
    """全景图显示组件，带ERP畸变矩形框叠加"""
    params_changed = pyqtSignal()  # 用户拖拽矩形时发射
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #f5f5f5; border: 1px solid #ccc;")
        
        self._pixmap = None
        self._image = None
        self._scale = 1.0
        self._offset = QPoint(0, 0)
        
        # 矩形框状态
        self._polygon = None  # 图像坐标中的 (x, y) 点列表
        self._bounding_rect = None  # 用于命中测试的边界矩形
        
        # 拖拽状态
        self._dragging = False
        self._drag_start = None
        self._drag_offset = None
        
        # 当前参数（用于计算多边形）
        self._yaw = 0.0
        self._pitch = 0.0
        self._roll = 0.0
        self._fov = 90.0
        self._persp_width = 800
        self._persp_height = 600
        
        # 程序更新时阻止信号
        self._block_signals = False
        
    def set_image(self, img_np):
        """从numpy数组设置全景图图像（BGR格式）"""
        self._image = img_np
        h, w = img_np.shape[:2]
        rgb = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimg)
        self._fit_image()
        self.update_polygon()
    
    def _fit_image(self):
        if self._pixmap is None:
            return
        pw = self._pixmap.width()
        ph = self._pixmap.height()
        sw = self.width() - 4
        sh = self.height() - 4
        if pw == 0 or ph == 0:
            return
        self._scale = min(sw / pw, sh / ph)
        self._offset = QPoint(
            int((sw - pw * self._scale) / 2),
            int((sh - ph * self._scale) / 2)
        )
    
    def set_params(self, yaw, pitch, roll, fov, width, height, block_signal=False):
        """更新相机参数并重新计算多边形"""
        self._block_signals = block_signal
        self._yaw = yaw
        self._pitch = pitch
        self._roll = roll
        self._fov = fov
        self._persp_width = width
        self._persp_height = height
        self.update_polygon()
        self._block_signals = False
    
    def update_polygon(self):
        """根据当前参数重新计算多边形"""
        if self._image is None:
            self._polygon = None
            self.update()
            return
        
        self._polygon = params_to_rect(
            self._image.shape,
            self._yaw, self._pitch, self._roll,
            self._fov, self._persp_width, self._persp_height,
            num_samples=40
        )
        
        # 计算边界矩形用于命中测试
        if self._polygon:
            xs = [p[0] for p in self._polygon]
            ys = [p[1] for p in self._polygon]
            self._bounding_rect = (
                min(xs), min(ys),
                max(xs) - min(xs),
                max(ys) - min(ys)
            )
        else:
            self._bounding_rect = None
        
        self.update()
    
    def paintEvent(self, event):
        super().paintEvent(event)
        if self._pixmap is None:
            return
        
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        
        # 绘制缩放后的图像
        sw = int(self._pixmap.width() * self._scale)
        sh = int(self._pixmap.height() * self._scale)
        target = QRect(self._offset.x(), self._offset.y(), sw, sh)
        painter.drawPixmap(target, self._pixmap)
        
        # 绘制ERP畸变多边形
        if self._polygon and len(self._polygon) >= 3:
            # 将图像坐标转换为控件坐标
            widget_points = []
            for px, py in self._polygon:
                wx = int(px * self._scale) + self._offset.x()
                wy = int(py * self._scale) + self._offset.y()
                widget_points.append(QPointF(wx, wy))
            
            # 处理环绕（如果多边形跨越全景图边缘）
            segments = []
            current_segment = [widget_points[0]]
            
            for i in range(1, len(widget_points)):
                dx = widget_points[i].x() - widget_points[i-1].x()
                
                # 如果跳跃超过图像宽度的一半，则是环绕
                if abs(dx) > sw * 0.4:
                    segments.append(current_segment)
                    current_segment = [widget_points[i]]
                else:
                    current_segment.append(widget_points[i])
            
            segments.append(current_segment)
            
            # 绘制每个线段
            path = QPainterPath()
            for segment in segments:
                if len(segment) < 2:
                    continue
                path.moveTo(segment[0])
                for i in range(1, len(segment)):
                    path.lineTo(segment[i])
                path.closeSubpath()
            
            # 填充半透明颜色
            fill_color = QColor(0, 200, 0, 40)
            painter.fillPath(path, fill_color)
            
            # 绘制边框
            pen = QPen(QColor(0, 255, 0), 2, Qt.SolidLine)
            painter.setPen(pen)
            painter.drawPath(path)
            
            # 绘制中心十字标记
            center_img_x = (self._yaw / 360.0 + 0.5) * self._image.shape[1]
            center_img_y = (0.5 - self._pitch / 180.0) * self._image.shape[0]
            cx = int(center_img_x * self._scale) + self._offset.x()
            cy = int(center_img_y * self._scale) + self._offset.y()
            
            pen.setColor(QColor(255, 255, 0))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.drawLine(cx - 8, cy, cx + 8, cy)
            painter.drawLine(cx, cy - 8, cx, cy + 8)
        
        painter.end()
    
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_image()
        self.update()
    
    def mousePressEvent(self, event):
        if self._pixmap is None or self._bounding_rect is None:
            return
        
        if event.button() == Qt.LeftButton:
            # 检查点击是否在边界矩形内
            img_x = (event.pos().x() - self._offset.x()) / self._scale
            img_y = (event.pos().y() - self._offset.y()) / self._scale
            
            bx, by, bw, bh = self._bounding_rect
            if bx <= img_x <= bx + bw and by <= img_y <= by + bh:
                self._dragging = True
                self._drag_start = event.pos()
                # 存储相对于中心的偏移
                center_img_x = (self._yaw / 360.0 + 0.5) * self._image.shape[1]
                center_img_y = (0.5 - self._pitch / 180.0) * self._image.shape[0]
                center_wx = center_img_x * self._scale + self._offset.x()
                center_wy = center_img_y * self._scale + self._offset.y()
                self._drag_offset = QPointF(
                    event.pos().x() - center_wx,
                    event.pos().y() - center_wy
                )
    
    def mouseMoveEvent(self, event):
        if self._dragging and self._drag_start:
            # 计算新的中心位置
            new_center_wx = event.pos().x() - self._drag_offset.x()
            new_center_wy = event.pos().y() - self._drag_offset.y()
            
            # 转换为图像坐标
            new_center_img_x = (new_center_wx - self._offset.x()) / self._scale
            new_center_img_y = (new_center_wy - self._offset.y()) / self._scale
            
            # 转换为yaw/pitch
            pan_h, pan_w = self._image.shape[:2]
            new_yaw = (new_center_img_x / pan_w - 0.5) * 360.0
            new_pitch = (0.5 - new_center_img_y / pan_h) * 180.0
            
            # 限制pitch范围
            new_pitch = max(-89.0, min(89.0, new_pitch))
            
            # 将yaw规范化到 [-180, 180]
            while new_yaw > 180:
                new_yaw -= 360
            while new_yaw < -180:
                new_yaw += 360
            
            if not self._block_signals:
                self._yaw = new_yaw
                self._pitch = new_pitch
                self.update_polygon()
                self.params_changed.emit()
    
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = False
            self._drag_start = None
            self._drag_offset = None


class PerspectiveView(QLabel):
    """透视图预览组件"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #f0f0f0; border: 1px solid #ccc;")
        self.setText("透视图预览")
        self._image = None
    
    def set_image(self, img_np):
        """显示numpy数组作为透视图预览"""
        if img_np is None:
            self.clear()
            self.setText("无预览")
            return
        self._image = img_np
        h, w = img_np.shape[:2]
        rgb = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled)
    
    def get_image(self):
        return self._image


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("全景图 - 透视图转换器")
        self.setMinimumSize(1200, 700)
        
        self._panorama = None
        self._perspective = None
        self._panorama_path = None
        
        self._init_ui()
        self._connect_signals()
        
        # 应用初始字体缩放
        self._update_font_scale()
    
    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # 左侧：全景图视图
        left_panel = QVBoxLayout()
        left_panel.setSpacing(5)
        
        lbl_pano = QLabel("全景图视图（拖拽矩形框调整区域）")
        lbl_pano.setStyleSheet("font-weight: bold; color: #333;")
        left_panel.addWidget(lbl_pano)
        
        self.pano_view = PanoramaView()
        left_panel.addWidget(self.pano_view, stretch=1)
        
        self.btn_open_pano = QPushButton("打开全景图")
        self.btn_open_pano.setMinimumHeight(35)
        left_panel.addWidget(self.btn_open_pano)
        
        # 右侧：透视图预览 + 控件
        right_panel = QVBoxLayout()
        right_panel.setSpacing(5)
        
        lbl_persp = QLabel("透视图预览")
        lbl_persp.setStyleSheet("font-weight: bold; color: #333;")
        right_panel.addWidget(lbl_persp)
        
        self.persp_view = PerspectiveView()
        right_panel.addWidget(self.persp_view, stretch=1)
        
        # 相机参数组
        param_group = QGroupBox("相机参数")
        param_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ccc;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        param_layout = QGridLayout(param_group)
        param_layout.setSpacing(8)
        
        # 偏航角
        param_layout.addWidget(QLabel("偏航角:"), 0, 0)
        self.slider_yaw = QSlider(Qt.Horizontal)
        self.slider_yaw.setRange(-1800, 1800)
        self.slider_yaw.setValue(0)
        param_layout.addWidget(self.slider_yaw, 0, 1)
        self.spin_yaw = QDoubleSpinBox()
        self.spin_yaw.setRange(-180.0, 180.0)
        self.spin_yaw.setValue(0.0)
        self.spin_yaw.setDecimals(1)
        self.spin_yaw.setSingleStep(1.0)
        self.spin_yaw.setMinimumWidth(70)
        param_layout.addWidget(self.spin_yaw, 0, 2)
        
        # 俯仰角
        param_layout.addWidget(QLabel("俯仰角:"), 1, 0)
        self.slider_pitch = QSlider(Qt.Horizontal)
        self.slider_pitch.setRange(-900, 900)
        self.slider_pitch.setValue(0)
        param_layout.addWidget(self.slider_pitch, 1, 1)
        self.spin_pitch = QDoubleSpinBox()
        self.spin_pitch.setRange(-90.0, 90.0)
        self.spin_pitch.setValue(0.0)
        self.spin_pitch.setDecimals(1)
        self.spin_pitch.setSingleStep(1.0)
        self.spin_pitch.setMinimumWidth(70)
        param_layout.addWidget(self.spin_pitch, 1, 2)
        
        # 翻滚角
        param_layout.addWidget(QLabel("翻滚角:"), 2, 0)
        self.slider_roll = QSlider(Qt.Horizontal)
        self.slider_roll.setRange(-1800, 1800)
        self.slider_roll.setValue(0)
        param_layout.addWidget(self.slider_roll, 2, 1)
        self.spin_roll = QDoubleSpinBox()
        self.spin_roll.setRange(-180.0, 180.0)
        self.spin_roll.setValue(0.0)
        self.spin_roll.setDecimals(1)
        self.spin_roll.setSingleStep(1.0)
        self.spin_roll.setMinimumWidth(70)
        param_layout.addWidget(self.spin_roll, 2, 2)
        
        # 视场角
        param_layout.addWidget(QLabel("视场角:"), 3, 0)
        self.slider_fov = QSlider(Qt.Horizontal)
        self.slider_fov.setRange(100, 1700)
        self.slider_fov.setValue(900)
        param_layout.addWidget(self.slider_fov, 3, 1)
        self.spin_fov = QDoubleSpinBox()
        self.spin_fov.setRange(10.0, 170.0)
        self.spin_fov.setValue(90.0)
        self.spin_fov.setDecimals(1)
        self.spin_fov.setSingleStep(5.0)
        self.spin_fov.setMinimumWidth(70)
        param_layout.addWidget(self.spin_fov, 3, 2)
        
        # 宽度/高度
        param_layout.addWidget(QLabel("宽度:"), 4, 0)
        self.spin_width = QSpinBox()
        self.spin_width.setRange(64, 4096)
        self.spin_width.setValue(800)
        param_layout.addWidget(self.spin_width, 4, 1)
        
        param_layout.addWidget(QLabel("高度:"), 5, 0)
        self.spin_height = QSpinBox()
        self.spin_height.setRange(64, 4096)
        self.spin_height.setValue(600)
        param_layout.addWidget(self.spin_height, 5, 1)
        
        right_panel.addWidget(param_group)
        
        # 保存/加载按钮组
        save_load_group = QGroupBox("文件操作")
        save_load_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ccc;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        save_load_layout = QGridLayout(save_load_group)
        save_load_layout.setSpacing(8)
        
        self.btn_save_persp = QPushButton("保存透视图")
        self.btn_save_persp.setMinimumHeight(35)
        self.btn_save_persp.setStyleSheet("background-color: #4CAF50; color: white;")
        save_load_layout.addWidget(self.btn_save_persp, 0, 0)
        
        self.btn_save_params = QPushButton("保存参数")
        self.btn_save_params.setMinimumHeight(35)
        self.btn_save_params.setStyleSheet("background-color: #2196F3; color: white;")
        save_load_layout.addWidget(self.btn_save_params, 0, 1)
        
        self.btn_load_params = QPushButton("加载参数")
        self.btn_load_params.setMinimumHeight(35)
        self.btn_load_params.setStyleSheet("background-color: #9C27B0; color: white;")
        save_load_layout.addWidget(self.btn_load_params, 0, 2)
        
        right_panel.addWidget(save_load_group)
        
        # 贴回全景图组
        paste_group = QGroupBox("贴回全景图")
        paste_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ccc;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        paste_layout = QVBoxLayout(paste_group)
        paste_layout.setSpacing(8)
        
        paste_hint = QLabel("1. 保存并编辑透视图\n2. 在下方选择编辑后的图片\n3. 选择混合模式并点击贴回")
        paste_hint.setStyleSheet("color: #666; font-size: 11px;")
        paste_hint.setWordWrap(True)
        paste_layout.addWidget(paste_hint)
        
        paste_btn_layout = QHBoxLayout()
        paste_btn_layout.setSpacing(8)
        
        self.btn_paste_back = QPushButton("选择并贴回")
        self.btn_paste_back.setMinimumHeight(40)
        self.btn_paste_back.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold;")
        paste_btn_layout.addWidget(self.btn_paste_back)
        
        self.combo_blend = QComboBox()
        self.combo_blend.addItems(["直接覆盖", "羽化混合"])
        self.combo_blend.setMinimumHeight(40)
        paste_btn_layout.addWidget(self.combo_blend)
        
        paste_layout.addLayout(paste_btn_layout)
        
        right_panel.addWidget(paste_group)
        
        # 状态栏
        self.statusBar().showMessage("就绪。请打开全景图开始操作。")
        
        # 组装主布局
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        right_widget = QWidget()
        right_widget.setLayout(right_panel)
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([700, 500])
        
        main_layout.addWidget(splitter)
        
        # 防抖定时器
        self._preview_timer = QTimer()
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(100)
    
    def _connect_signals(self):
        self.btn_open_pano.clicked.connect(self._open_panorama)
        self.btn_save_persp.clicked.connect(self._save_perspective)
        self.btn_save_params.clicked.connect(self._save_params)
        self.btn_load_params.clicked.connect(self._load_params)
        self.btn_paste_back.clicked.connect(self._paste_back)
        
        self.slider_yaw.valueChanged.connect(self._on_slider_yaw)
        self.slider_pitch.valueChanged.connect(self._on_slider_pitch)
        self.slider_roll.valueChanged.connect(self._on_slider_roll)
        self.slider_fov.valueChanged.connect(self._on_slider_fov)
        
        self.spin_yaw.valueChanged.connect(self._on_spin_yaw)
        self.spin_pitch.valueChanged.connect(self._on_spin_pitch)
        self.spin_roll.valueChanged.connect(self._on_spin_roll)
        self.spin_fov.valueChanged.connect(self._on_spin_fov)
        self.spin_width.valueChanged.connect(self._schedule_preview)
        self.spin_height.valueChanged.connect(self._schedule_preview)
        
        # 全景图视图拖拽 -> 更新参数
        self.pano_view.params_changed.connect(self._on_pano_params_changed)
        
        self._preview_timer.timeout.connect(self._update_preview)
    
    def _update_font_scale(self):
        """根据窗口大小更新字体"""
        width = self.width()
        scale = max(0.8, min(1.2, width / 1200))
        
        font = QFont()
        font.setPointSize(int(10 * scale))
        self.setFont(font)
    
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_font_scale()
    
    # --- 滑块/数值框同步 ---
    def _on_slider_yaw(self, val):
        self.spin_yaw.blockSignals(True)
        self.spin_yaw.setValue(val / 10.0)
        self.spin_yaw.blockSignals(False)
        self._update_pano_rect()
        self._schedule_preview()
    
    def _on_spin_yaw(self, val):
        self.slider_yaw.blockSignals(True)
        self.slider_yaw.setValue(int(val * 10))
        self.slider_yaw.blockSignals(False)
        self._update_pano_rect()
        self._schedule_preview()
    
    def _on_slider_pitch(self, val):
        self.spin_pitch.blockSignals(True)
        self.spin_pitch.setValue(val / 10.0)
        self.spin_pitch.blockSignals(False)
        self._update_pano_rect()
        self._schedule_preview()
    
    def _on_spin_pitch(self, val):
        self.slider_pitch.blockSignals(True)
        self.slider_pitch.setValue(int(val * 10))
        self.slider_pitch.blockSignals(False)
        self._update_pano_rect()
        self._schedule_preview()
    
    def _on_slider_roll(self, val):
        self.spin_roll.blockSignals(True)
        self.spin_roll.setValue(val / 10.0)
        self.spin_roll.blockSignals(False)
        self._update_pano_rect()
        self._schedule_preview()
    
    def _on_spin_roll(self, val):
        self.slider_roll.blockSignals(True)
        self.slider_roll.setValue(int(val * 10))
        self.slider_roll.blockSignals(False)
        self._update_pano_rect()
        self._schedule_preview()
    
    def _on_slider_fov(self, val):
        self.spin_fov.blockSignals(True)
        self.spin_fov.setValue(val / 10.0)
        self.spin_fov.blockSignals(False)
        self._update_pano_rect()
        self._schedule_preview()
    
    def _on_spin_fov(self, val):
        self.slider_fov.blockSignals(True)
        self.slider_fov.setValue(int(val * 10))
        self.slider_fov.blockSignals(False)
        self._update_pano_rect()
        self._schedule_preview()
    
    def _on_pano_params_changed(self):
        """用户在全景图中拖拽矩形时更新滑块"""
        self.spin_yaw.setValue(self.pano_view._yaw)
        self.spin_pitch.setValue(self.pano_view._pitch)
        self._schedule_preview()
    
    def _update_pano_rect(self):
        """从当前参数更新全景图中的多边形"""
        self.pano_view.set_params(
            self.spin_yaw.value(),
            self.spin_pitch.value(),
            self.spin_roll.value(),
            self.spin_fov.value(),
            self.spin_width.value(),
            self.spin_height.value(),
            block_signal=True
        )
    
    def _schedule_preview(self):
        self._preview_timer.start()
    
    def _get_params(self):
        return CameraParams(
            yaw=self.spin_yaw.value(),
            pitch=self.spin_pitch.value(),
            roll=self.spin_roll.value(),
            fov=self.spin_fov.value(),
            width=self.spin_width.value(),
            height=self.spin_height.value()
        )
    
    def _update_preview(self):
        if self._panorama is None:
            return
        
        params = self._get_params()
        
        self.statusBar().showMessage("正在生成预览...")
        QApplication.processEvents()
        
        try:
            persp = equirectangular_to_perspective(
                self._panorama, params.yaw, params.pitch, params.roll,
                params.fov, params.width, params.height
            )
            self._perspective = persp
            self.persp_view.set_image(persp)
            self.statusBar().showMessage(
                f"预览: 偏航={params.yaw:.1f}°, 俯仰={params.pitch:.1f}°, "
                f"翻滚={params.roll:.1f}°, 视场={params.fov:.1f}°, "
                f"尺寸={params.width}x{params.height}"
            )
        except Exception as e:
            self.statusBar().showMessage(f"错误: {e}")
    
    # --- 文件操作 ---
    def _open_panorama(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开全景图", "",
            "图片 (*.png *.jpg *.jpeg *.bmp *.tiff *.tif);;所有文件 (*)"
        )
        if not path:
            return
        
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.critical(self, "错误", f"无法加载图像:\n{path}")
            return
        
        self._panorama = img
        self._panorama_path = path
        self.pano_view.set_image(img)
        self.statusBar().showMessage(f"已加载全景图: {path} ({img.shape[1]}x{img.shape[0]})")
        self._update_pano_rect()
        self._schedule_preview()
    
    def _save_perspective(self):
        if self._perspective is None:
            QMessageBox.warning(self, "警告", "没有可保存的透视图。")
            return
        
        path, _ = QFileDialog.getSaveFileName(
            self, "保存透视图", "",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;所有文件 (*)"
        )
        if not path:
            return
        
        cv2.imwrite(path, self._perspective)
        self.statusBar().showMessage(f"已保存透视图: {path}")
    
    def _save_params(self):
        params = self._get_params()
        
        path, _ = QFileDialog.getSaveFileName(
            self, "保存参数", "",
            "JSON (*.json);;所有文件 (*)"
        )
        if not path:
            return
        
        extra = {}
        if self._panorama_path:
            extra['panorama_path'] = self._panorama_path
        
        params.save_json(path, extra=extra)
        self.statusBar().showMessage(f"已保存参数: {path}")
    
    def _load_params(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "加载参数", "",
            "JSON (*.json);;所有文件 (*)"
        )
        if not path:
            return
        
        try:
            params, extra = CameraParams.load_json(path)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载参数失败:\n{e}")
            return
        
        # 更新界面
        self.spin_yaw.setValue(params.yaw)
        self.spin_pitch.setValue(params.pitch)
        self.spin_roll.setValue(params.roll)
        self.spin_fov.setValue(params.fov)
        self.spin_width.setValue(params.width)
        self.spin_height.setValue(params.height)
        
        # 如果存在路径则自动加载全景图
        if 'panorama_path' in extra and self._panorama is None:
            pano_path = extra['panorama_path']
            if os.path.exists(pano_path):
                img = cv2.imread(pano_path, cv2.IMREAD_COLOR)
                if img is not None:
                    self._panorama = img
                    self._panorama_path = pano_path
                    self.pano_view.set_image(img)
        
        self.statusBar().showMessage(f"已加载参数: {path}")
        self._update_pano_rect()
        self._schedule_preview()
    
    def _paste_back(self):
        if self._panorama is None:
            QMessageBox.warning(self, "警告", "未加载全景图。")
            return
        
        # 选择编辑后的透视图
        persp_path, _ = QFileDialog.getOpenFileName(
            self, "选择编辑后的透视图", "",
            "图片 (*.png *.jpg *.jpeg *.bmp *.tiff *.tif);;所有文件 (*)"
        )
        if not persp_path:
            return
        
        persp_img = cv2.imread(persp_path, cv2.IMREAD_COLOR)
        if persp_img is None:
            QMessageBox.critical(self, "错误", f"无法加载图像:\n{persp_path}")
            return
        
        params = self._get_params()
        blend_mode = "feather" if self.combo_blend.currentIndex() == 1 else "overwrite"
        
        self.statusBar().showMessage("正在贴回...这可能需要一些时间。")
        QApplication.processEvents()
        
        try:
            result = perspective_to_equirectangular(
                persp_img, self._panorama,
                params.yaw, params.pitch, params.roll, params.fov,
                blend_mode=blend_mode
            )
        except Exception as e:
            QMessageBox.critical(self, "错误", f"贴回失败:\n{e}")
            return
        
        # 保存结果
        save_path, _ = QFileDialog.getSaveFileName(
            self, "保存结果全景图", "",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;所有文件 (*)"
        )
        if not save_path:
            return
        
        cv2.imwrite(save_path, result)
        self.statusBar().showMessage(f"已贴回并保存: {save_path}")
        
        # 可选：重新加载
        reply = QMessageBox.question(
            self, "重新加载", "将结果作为当前全景图重新加载？",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self._panorama = result
            self._panorama_path = save_path
            self.pano_view.set_image(result)
            self._update_pano_rect()
            self._schedule_preview()


def run_gui():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    # 浅色/白色主题
    from PyQt5.QtGui import QPalette, QColor
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(245, 245, 245))
    palette.setColor(QPalette.WindowText, QColor(33, 33, 33))
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.AlternateBase, QColor(245, 245, 245))
    palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 255))
    palette.setColor(QPalette.ToolTipText, QColor(33, 33, 33))
    palette.setColor(QPalette.Text, QColor(33, 33, 33))
    palette.setColor(QPalette.Button, QColor(240, 240, 240))
    palette.setColor(QPalette.ButtonText, QColor(33, 33, 33))
    palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)
    
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    run_gui()
