<div align="center">

# ROS Bottle Detection

**面向饮料瓶检测任务的上游视觉实现：用 YOLOv8n、Faster R-CNN 和 gpt-6.2-sol 三种后端，统一输出像素坐标六元组。**

<sub>ROS 1 · Python 3.8 · OpenCV · Ultralytics · TorchVision · gpt-6.2-sol</sub>

<br>

![ROS](https://img.shields.io/badge/ROS-1-22314E?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.8-3776AB?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square)
![YOLOv8n](https://img.shields.io/badge/YOLOv8n-custom--trained-00BFFF?style=flat-square)
![Faster R-CNN](https://img.shields.io/badge/Faster%20R--CNN-ResNet--50%20%2B%20FPN-B31B1B?style=flat-square)
![VLM](https://img.shields.io/badge/gpt--6.2--sol-multimodal-6A5ACD?style=flat-square)

</div>

---

## 项目定位

> **本项目是上游视觉实现。**
>
> 仓库负责：模型加载、目标检测、结果解析、类别映射、结果可视化和统一接口输出。
>
> 本仓库的内容和文档只到检测接口输出为止。

---

## 检测演示

下面两段动图都从原始实验录像截取，只展示检测窗口和检测结果。

<table>
<tr>
<td width="50%" align="center">
<img src="docs/media/preview/preview_yolov8n_detection.gif" width="100%" alt="YOLOv8n 检测">
<br><sub><b>YOLOv8n · 检测</b><br>单阶段检测结果与目标框</sub>
</td>
<td width="50%" align="center">
<img src="docs/media/preview/preview_fasterrcnn_detection.gif" width="100%" alt="Faster R-CNN 检测">
<br><sub><b>Faster R-CNN · 检测</b><br>两阶段检测结果进入同一可视化窗口</sub>
</td>
</tr>
</table>

完整检测视频放在 [`docs/media/video/`](docs/media/video/)，媒体来源和文件对照见 [`docs/MEDIA_INDEX.md`](docs/MEDIA_INDEX.md)。

---

## 目录

- [一、项目概览](#一项目概览)
- [二、上游数据流](#二上游数据流)
- [三、统一检测接口](#三统一检测接口)
- [四、YOLOv8n 与 Faster R-CNN](#四yolov8n-与-faster-r-cnn)
- [五、YOLOv8n 自训练记录](#五yolov8n-自训练记录)
- [六、gpt-6.2-sol API 分支](#六gpt-62-sol-api-分支)
- [七、使用与验证](#七使用与验证)
- [八、仓库说明](#八仓库说明)
- [媒体索引](docs/MEDIA_INDEX.md)
- [检测运行手册](docs/RUNBOOK.md)
- [验证记录](docs/VALIDATION.md)

---

## 一、项目概览

本仓库把视觉检测封装成三个固定接口：`load_model()`、`detect()`、`draw()`。三种检测路径最终都输出相同格式的结果，便于被上层程序按统一方式读取。

| 路径 | 检测方式 | 模型/接口 | 输出 |
| :--- | :--- | :--- | :--- |
| YOLOv8n | 单阶段检测 | `yolov8n_ours.pt` | 类别、置信度、像素 XYWH |
| Faster R-CNN | 两阶段检测 | `fasterrcnn_resnet50_fpn_coco_ours.pt` | 类别、置信度、像素 XYWH |
| gpt-6.2-sol | 多模态 API | OpenAI 兼容 `/v1/chat/completions` | JSON 解析后转为像素 XYWH |

统一输出格式：

```text
(class_id, confidence, center_x, center_y, width, height)
```

其中，`class_id` 是类别表下标，其余坐标均为原图像素值，不是归一化坐标。

<details>
<summary><b>视觉环境</b></summary>

| 项目 | 配置 |
| :--- | :--- |
| 运行环境 | Python 3.8、OpenCV、ROS 1（可选，用于话题集成） |
| 输入图像 | 1280 × 720 彩色图像 |
| 本地检测 | Ultralytics YOLOv8n、TorchVision Faster R-CNN（ResNet-50 + FPN） |
| 云端检测 | gpt-6.2-sol OpenAI 兼容接口 |

</details>

### 仓库结构

```text
ros-service-robot-bottle-grasping/
├── ROS/src/
│   ├── student_detector.py                 # load_model / detect / draw
│   └── env.example                         # API 与模型路径环境变量模板
├── training/                               # YOLOv8n 训练配置、曲线和样例
├── docs/
│   ├── RUNBOOK.md
│   ├── VALIDATION.md
│   ├── MEDIA_INDEX.md
│   ├── THIRD_PARTY.md
│   └── media/                              # 检测 GIF、截图、压缩视频
└── README.md
```

---

## 二、上游数据流

```mermaid
flowchart LR
    A["相机图像<br/>BGR / 1280×720"] --> B["load_model()<br/>选择检测后端"]
    B --> C["detect()<br/>YOLOv8n / Faster R-CNN / API"]
    C --> D["统一六元组<br/>class_id, conf, cx, cy, w, h"]
    D --> E["draw()<br/>检测框与中心点"]
```

接口输出到此为止；下游如何使用检测结果，不属于本仓库的代码和文档范围。

---

## 三、统一检测接口

`ROS/src/student_detector.py` 保持三个函数名不变：

```python
from student_detector import load_model, detect, draw

model = load_model()
detections = detect(model, cv_image)
annotated = draw(cv_image, detections)
```

`detect()` 返回 `list[tuple]`：

```python
(class_id, confidence, center_x, center_y, width, height)
```

实现按后端类型分派：

- `"yolo"`：调用 Ultralytics `YOLO.predict()`，把 `box.xywh` 转成六元组；
- `"fasterrcnn"`：把 BGR 转 RGB、HWC 转 CHW、归一化到 0~1，再把 `xyxy` 转成中心点和宽高；
- `"llm"`：请求多模态接口，解析 JSON 并还原到原图坐标。

`draw()` 只依赖六元组，不直接依赖模型对象，因此本地模型和 API 分支共用同一套可视化逻辑。

---

## 四、YOLOv8n 与 Faster R-CNN

### 4.1 YOLOv8n

YOLOv8n 是单阶段检测模型，一次前向推理直接输出类别和边界框。实验使用自行训练的 `yolov8n_ours.pt`，推理尺寸读取权重中的 `imgsz`，默认为 640。

![YOLOv8n 结构示意](docs/media/figures/01_yolov8n_structure.png)

### 4.2 Faster R-CNN

Faster R-CNN 使用 TorchVision 的 ResNet-50 + FPN 结构：RPN 先生成候选区域，RoI 检测头再完成分类和边界框回归。程序先过滤低分预测和背景类别，把 COCO `category_id` 映射为连续类别下标，再把 `x1, y1, x2, y2` 换算为中心点和宽高。

![Faster R-CNN 结构示意](docs/media/figures/02_fasterrcnn_structure.png)

### 4.3 两个后端的差异

| 对比项 | YOLOv8n | Faster R-CNN |
| :--- | :--- | :--- |
| 检测结构 | 单阶段，密集预测 | 两阶段，RPN + RoI 检测头 |
| 特征提取 | YOLOv8 骨干与多尺度融合 | ResNet-50 + FPN |
| 输入处理 | BGR 图像，模型内部处理 | BGR→RGB、HWC→CHW、0~1 归一化 |
| 原始输出 | 类别、置信度、中心点/宽高 | 类别、置信度、左上/右下坐标 |
| 后处理 | 置信度过滤 + NMS | 内部 NMS + 置信度过滤 + 类别映射 |
| 统一结果 | 像素 XYWH 六元组 | 像素 XYWH 六元组 |

结果界面中的分数是单帧置信度，不是整体准确率；项目没有用几张截图替代统一的模型评估。

---

## 五、YOLOv8n 自训练记录

训练数据来自实验场景，共 113 张图像，按 `session_a`、`session_b` 两个采集组划分，避免同一段视频的相邻帧同时落入训练和验证：

| 项目 | 数值 |
| :--- | ---: |
| 训练集 | 90 张 |
| 验证集 | 23 张 |
| 类别数 | 6 |
| 输入尺寸 | 640 × 640 |
| Batch size | 8 |
| Epochs | 100 |
| 优化器 | AdamW，lr0 = 0.001 |
| 验证集 Precision | 0.961 |
| 验证集 Recall | 0.981 |
| 验证集 mAP50 | 0.991 |
| 验证集 mAP50-95 | 0.848 |

六个类别为 `lays / water / cola / cookie / orange juice / sprite`。验证集汇总指标来自训练终端记录；本次实验的目标是验证检测接口，没有把单帧检测分数当作整体准确率。

![训练损失曲线](docs/media/training/03_loss_curves.png)

![验证集 mAP 曲线](docs/media/training/04_val_map.png)

训练配置、`results.csv`、混淆矩阵和其他曲线见 [`training/`](training/)。

> 数据集和 `best.pt` 权重不随仓库提交。仓库保留可复核的训练配置、终端记录、曲线和小样本图；这些文件不包含模型 checkpoint。

---

## 六、gpt-6.2-sol API 分支

API 分支把当前相机图像缩放并编码后发送给多模态模型，让模型返回 `found / label / bbox / confidence / reason` 的 JSON，再把框还原到原图，转换成和本地模型相同的六元组。

![gpt-6.2-sol 检测流程](docs/media/figures/04_gpt62sol_pipeline.png)

实现要点：

- 图像最长边限制到 960 px，JPEG 质量 85；
- 请求超时 15 s，温度 0.0，最大 token 300；
- 云端请求在后台线程执行，主线程使用缓存结果保持连续输出；
- 场景变化或结果过期时后台刷新，网络失败时保留上一有效框；
- API Token 只从环境变量读取，不写入代码、日志或仓库。

运行前设置：

```bash
export DETECTION_MODE=llm
export LLM_BASE_URL="https://your-endpoint.example/v1"
export LLM_API_KEY="replace-with-your-key"
export LLM_MODEL="gpt-6.2-sol"
```

`student_detector.py` 默认使用 `llm` 模式；如果要切回本地模型，可设置 `DETECTION_MODE=local`。环境变量模板见 `ROS/src/env.example`，该文件只含占位符，不包含真实 Token。

---

## 七、使用与验证

### 7.1 依赖

```bash
python3 -m pip install ultralytics torch torchvision opencv-python numpy
```

ROS 1 只在使用 `/yolo/target_object_name` 集成时可选安装，检测接口本身不依赖 ROS 运动控制。

### 7.2 放置模型

```text
yolov8n_ours.pt
fasterrcnn_resnet50_fpn_coco_ours.pt
```

权重不随仓库发布。可以用 `WP_YOLO_MODEL_PATH` 指定绝对路径，或把权重放在 `student_detector.py` 同级的 `models/` 目录。

### 7.3 最小调用示例

```bash
PYTHONPATH=ROS/src python3 - <<'PY'
import cv2
from student_detector import load_model, detect, draw

image = cv2.imread("test.jpg")
model = load_model()
detections = detect(model, image)
annotated = draw(image, detections)
cv2.imwrite("annotated.jpg", annotated)
print(detections)
PY
```

### 7.4 验证

- Python 语法检查通过；
- 训练指标来自 `training/training_terminal_summary.txt`；
- 检测画面来自原始录像，单帧置信度只作显示记录；
- 更详细的接口参数和环境变量见 [`docs/RUNBOOK.md`](docs/RUNBOOK.md)，结果记录见 [`docs/VALIDATION.md`](docs/VALIDATION.md)。

---

## 八、仓库说明

- **代码范围**：`student_detector.py` 三个接口、训练记录、检测文档和检测媒体。
- **范围边界**：只覆盖上游视觉检测，不延伸到后续执行控制。
- **不包含**：模型 checkpoint、完整训练数据集和实验报告源文件（报告包含个人信息）。
- **第三方**：Ultralytics、TorchVision、OpenCV 和基础消息包的说明见 [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md)。

## 媒体索引

检测 GIF、截图、压缩视频的来源与处理方式见 [`docs/MEDIA_INDEX.md`](docs/MEDIA_INDEX.md)。
