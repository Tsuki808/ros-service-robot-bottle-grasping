# 上游检测运行手册

本手册只覆盖 `student_detector.py` 的模型加载、检测调用和结果输出。

## 1. 环境检查

```bash
python3 --version
python3 -c "import cv2, numpy; print(cv2.__version__, numpy.__version__)"
```

安装 Python 依赖：

```bash
python3 -m pip install --upgrade ultralytics torch torchvision opencv-python numpy
```

ROS 1 只在需要发布 `/yolo/target_object_name` 时使用；检测接口本身可以独立运行。

## 2. 放置接口文件

`student_detector.py` 是本仓库提供的核心文件。可以把它放在自己的 Python 项目中，或复制到已有机器人工作区的 `yolo/scripts/` 目录：

```bash
cp /path/to/ros-service-robot-bottle-grasping/ROS/src/student_detector.py \
   /path/to/your_project/student_detector.py
```

检测接口本身不包含 ROS 包源码。

## 3. 模型文件

支持两个本地权重文件名：

```text
yolov8n_ours.pt
fasterrcnn_resnet50_fpn_coco_ours.pt
```

权重不随仓库发布。可以设置：

```bash
export WP_YOLO_MODEL_PATH="/absolute/path/to/yolov8n_ours.pt"
```

或把权重放在 `student_detector.py` 同级的 `models/` 目录。

## 4. 视觉模式

### 4.1 本地 YOLOv8n

```bash
export DETECTION_MODE=local
export WP_YOLO_MODEL_PATH="/absolute/path/to/yolov8n_ours.pt"
```

### 4.2 本地 Faster R-CNN

```bash
export DETECTION_MODE=local
export WP_YOLO_MODEL_PATH="/absolute/path/to/fasterrcnn_resnet50_fpn_coco_ours.pt"
```

### 4.3 gpt-6.2-sol API

API Token 不写入仓库和文件，只在运行环境中提供：

```bash
export DETECTION_MODE=llm
export LLM_BASE_URL="https://your-endpoint.example/v1"
export LLM_API_KEY="replace-with-your-key"
export LLM_MODEL="gpt-6.2-sol"
```

## 5. 最小调用

```bash
PYTHONPATH=/path/to/repo/ROS/src python3 - <<'PY'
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

返回格式：

```text
(class_id, confidence, center_x, center_y, width, height)
```

坐标单位是原图像素，不是 0~1 归一化值。

## 6. 检查顺序

1. 检查模型路径是否存在；
2. 检查 `DETECTION_MODE` 与权重类型是否匹配；
3. 检查输入图像是否为 OpenCV BGR；
4. 检查检测结果中的 `class_id`、置信度和框坐标；
5. API 模式下检查 `status`、响应 JSON、`found` 和 `label` 字段。

示例：

```bash
python3 - <<'PY'
import cv2
from student_detector import load_model, detect

image = cv2.imread("test.jpg")
print("image", image.shape if image is not None else None)
model = load_model()
print(detect(model, image)[:5])
PY
```

## 7. 常见问题

| 现象 | 检查 |
| :--- | :--- |
| 模型加载失败 | 检查权重路径、文件名和 ultralytics / torch 版本 |
| 检测结果为空 | 检查置信度阈值、图像尺寸和模型类别 |
| 类别名不匹配 | 检查类别表与 `cola` 的映射 |
| 坐标异常 | 检查是否误把归一化坐标当成像素坐标 |
| API 分支无目标 | 检查 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` 和 JSON 解析 |
| 请求延迟过高 | 检查图像最长边、JPEG 质量和网络状态 |

## 8. 范围说明

本仓库只负责上游视觉检测，文档内容到检测输出为止。
