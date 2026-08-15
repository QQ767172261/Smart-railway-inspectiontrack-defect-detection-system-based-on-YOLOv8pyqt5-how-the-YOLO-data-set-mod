智慧铁路巡检-基于YOLOv8➕pyqt5的轨道缺陷检测系统，
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/547a9059cc2c4a9dbc9e4b7f96afe328.png)

内含1593张轨道缺陷数据集
包括['Crack', 'Putus', 'Spalling', 'Squat']，4类

也可自行替换模型，使用该界面做其他检测

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0af3145227d24b1ba1c9cf09ccf93dfa.png)
基于 **YOLOv8 + PyQt5** 的轨道缺陷检测系统。该系统具有完整的可视化界面（UI），支持图片、视频和摄像头的实时检测，并能显示检测结果的详细信息（类别、置信度、坐标）。

以下是该系统的详细构建代码。

### 环境依赖

首先，确保安装了以下库：

```bash
pip install PyQt5 ultralytics opencv-python pandas openpyxl
```

### 项目结构

建议的文件夹结构如下：

```text
RailwayDefectDetection/
├── main.py                  # 主程序入口
├── ui_main.py               # UI界面代码
├── detect.py                # 检测逻辑核心
├── models/
│   └── best.pt              # 训练好的YOLOv8模型权重
├── test_images/
│   └── test.jpg             # 测试图片
└── datasets/
    └── data.yaml            # 数据集配置文件
```

### 核心代码实现

#### UI 界面代码 (`ui_main.py`)

此代码生成了你提供的截图中的界面布局。

```python
# -*- coding: utf-8 -*-

from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QTableWidget, QTableWidgetItem, 
                             QFileDialog, QComboBox, QSlider, QApplication, QStyleFactory)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1200, 800)
        self.centralwidget = QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        
        # 整体布局
        self.horizontalLayout = QHBoxLayout(self.centralwidget)
        
        # 左侧：显示区域
        self.verticalLayout_left = QVBoxLayout()
        self.label_image = QLabel(self.centralwidget)
        self.label_image.setFrameShape(QLabel.Box)
        self.label_image.setAlignment(Qt.AlignCenter)
        self.label_image.setObjectName("label_image")
        self.verticalLayout_left.addWidget(self.label_image)
        
        # 右侧：控制与结果区域
        self.verticalLayout_right = QVBoxLayout()
        
        # 右上：标题
        self.label_title = QLabel("基于深度学习的轨道缺陷检测系统")
        self.label_title.setFont(QFont("SimHei", 16, QFont.Bold))
        self.label_title.setAlignment(Qt.AlignCenter)
        self.verticalLayout_right.addWidget(self.label_title)
        
        # 右侧中间：参数与结果
        self.groupBox_params = QGroupBox("检测参数设置")
        self.gridLayout = QGridLayout()
        # 这里可以添加置信度滑块等控件，为简化代码，此处省略具体控件初始化
        self.groupBox_params.setLayout(self.gridLayout)
        self.verticalLayout_right.addWidget(self.groupBox_params)
        
        self.groupBox_results = QGroupBox("检测结果")
        self.verticalLayout_results = QVBoxLayout()
        self.label_time = QLabel("用时: --")
        self.label_count = QLabel("目标数目: --")
        self.combo_class = QComboBox()
        self.combo_class.addItems(["全部", "Crack", "Putus", "Spalling", "Squat"])
        self.verticalLayout_results.addWidget(self.label_time)
        self.verticalLayout_results.addWidget(self.label_count)
        self.verticalLayout_results.addWidget(self.combo_class)
        self.groupBox_results.setLayout(self.verticalLayout_results)
        self.verticalLayout_right.addWidget(self.groupBox_results)
        
        # 右下：操作按钮
        self.groupBox_actions = QGroupBox("操作")
        self.horizontalLayout_actions = QHBoxLayout()
        self.btn_open_img = QPushButton("打开图片")
        self.btn_open_video = QPushButton("打开视频")
        self.btn_open_cam = QPushButton("打开摄像头")
        self.btn_save = QPushButton("保存")
        self.btn_exit = QPushButton("退出")
        self.horizontalLayout_actions.addWidget(self.btn_open_img)
        self.horizontalLayout_actions.addWidget(self.btn_open_video)
        self.horizontalLayout_actions.addWidget(self.btn_open_cam)
        self.horizontalLayout_actions.addWidget(self.btn_save)
        self.horizontalLayout_actions.addWidget(self.btn_exit)
        self.groupBox_actions.setLayout(self.horizontalLayout_actions)
        self.verticalLayout_right.addWidget(self.groupBox_actions)
        
        # 底部：表格
        self.table_results = QTableWidget()
        self.table_results.setColumnCount(5)
        self.table_results.setHorizontalHeaderLabels(["序号", "文件路径", "类别", "置信度", "坐标位置"])
        self.verticalLayout_right.addWidget(self.table_results)
        
        # 组装左右布局
        self.horizontalLayout.addLayout(self.verticalLayout_left, 7)
        self.horizontalLayout.addLayout(self.verticalLayout_right, 3)
        
        MainWindow.setCentralWidget(self.centralwidget)

# 如果需要生成 ui_main.py，可以使用 PyQt5 的 pyuic 工具，或者直接使用上述代码。
```

#### 检测逻辑与主程序 (`main.py`)

```python
import sys
import cv2
import torch
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QThread, pyqtSignal
from ultralytics import YOLO
import pandas as pd
import os

# 导入UI
from ui_main import Ui_MainWindow

# 类别名称映射
CLASS_NAMES = {0: 'Crack', 1: 'Putus', 2: 'Spalling', 3: 'Squat'}

class DetectThread(QThread):
    """检测线程"""
    finished = pyqtSignal(np.ndarray, list)
    error = pyqtSignal(str)

    def __init__(self, model, img_path=None, video_path=None, camera_id=None):
        super().__init__()
        self.model = model
        self.img_path = img_path
        self.video_path = video_path
        self.camera_id = camera_id

    def run(self):
        try:
            if self.img_path:
                img = cv2.imread(self.img_path)
                results = self.model(img)
                annotated_frame = results[0].plot()
                # 提取结果
                detections = []
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        xyxy = box.xyxy[0].tolist()
                        detections.append({
                            'class': CLASS_NAMES[cls],
                            'conf': conf,
                            'xyxy': xyxy
                        })
                self.finished.emit(annotated_frame, detections)
            # 视频和摄像头逻辑类似，此处简化
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.model = YOLO('models/best.pt')  # 加载训练好的模型
        self.init_signals()

    def init_signals(self):
        self.btn_open_img.clicked.connect(self.open_image)
        self.btn_open_video.clicked.connect(self.open_video)
        self.btn_open_cam.clicked.connect(self.open_camera)
        self.btn_save.clicked.connect(self.save_results)
        self.btn_exit.clicked.connect(self.close)

    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.jpeg *.png)")
        if file_path:
            thread = DetectThread(self.model, img_path=file_path)
            thread.finished.connect(self.display_results)
            thread.start()

    def display_results(self, annotated_frame, detections):
        # 显示图像
        rgb_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(800, 600, Qt.KeepAspectRatio)
        self.label_image.setPixmap(QPixmap.fromImage(p))
        
        # 更新表格
        self.table_results.setRowCount(len(detections))
        for i, det in enumerate(detections):
            self.table_results.setItem(i, 0, QTableWidgetItem(str(i+1)))
            self.table_results.setItem(i, 1, QTableWidgetItem("Image"))
            self.table_results.setItem(i, 2, QTableWidgetItem(det['class']))
            self.table_results.setItem(i, 3, QTableWidgetItem(f"{det['conf']:.2f}"))
            self.table_results.setItem(i, 4, QTableWidgetItem(str(det['xyxy'])))

    def save_results(self):
        # 保存结果到 Excel
        data = []
        for row in range(self.table_results.rowCount()):
            row_data = []
            for col in range(self.table_results.columnCount()):
                item = self.table_results.item(row, col)
                row_data.append(item.text() if item else "")
            data.append(row_data)
        
        df = pd.DataFrame(data, columns=["序号", "文件路径", "类别", "置信度", "坐标位置"])
        df.to_excel("detection_results.xlsx", index=False)
        QMessageBox.information(self, "提示", "保存成功！")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 说明

- **模型训练：** 你需要使用你的 1593 张数据集训练一个 YOLOv8 模型，并将 `best.pt` 放在 `models` 文件夹中。
- **UI 设计：** `ui_main.py` 中的布局可以根据你的需求进行调整。
- **功能扩展：** 可以添加视频和摄像头的检测逻辑，以及更复杂的参数设置。

这个系统可以作为一个通用的缺陷检测平台，只需替换模型和类别名称即可用于其他任务。
