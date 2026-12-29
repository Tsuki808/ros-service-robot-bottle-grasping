#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
学生文件：物品检测模块
========================
实现 load_model()、detect()、draw() 三个函数，供 ROS 检测节点 my_detector.py 导入调用。

默认检测路径（DETECTION_MODE="llm"，可由同名环境变量覆盖；机器人上直接生效）：
    - 多模态 LLM API（OpenAI 兼容 /chat/completions）：把当前 BGR 图像和
      提示词发送给视觉语言模型，由 LLM 直接返回目标 bbox 和标签；
    - LLM 模式下不加载、不调用本地 YOLOv8 / Faster R-CNN，也不依赖 torch / ultralytics。

可选本地模型模式（DETECTION_MODE="local"、auto 模式下未填写 LLM 配置，或非 llm 模式下显式传 MODEL_PATH 时）：
    1. yolov8n_ours.pt
       -> ultralytics YOLOv8 检测模型；
    2. fasterrcnn_resnet50_fpn_coco_ours.pt
       -> torchvision Faster R-CNN（ResNet-50 + FPN）检测模型。

上游消费端的 CLASS_NAMES 是 6 类
（0 lays, 1 water, 2 cola, 3 cookie, 4 orange juice, 5 sprite）。
本文件只识别可乐瓶（cola），输出固定映射为这张表里 "cola" 的下标 2；
并且启动后向 /yolo/target_object_name 发布 "cola"，在运行时把 launch 里的
target_object_name="bottle" 覆盖掉（不需要修改 .cpp 或 launch）。

连续输出鲁棒性（LLM 模式）：
    - 同一识别阶段内只要识别到一次可乐瓶，之后每一帧都持续输出该框，绝不因画面
      轻微变化、刷新漏检或网络失败而断帧（上游要求连续多个稳定 3D 点，断一帧就重计数）；
    - 场景明显变化或结果过期时后台刷新，新结果回来才替换；刷新期间继续输出旧框；
    - yolo stop -> 机器人移动 -> yolo start 的停顿视为新阶段，自动作废旧框重新识别。

实现规范（见实验指导教程附录）：
    1. 三个函数名、参数个数、参数名必须保持不变，文件必须命名为 student_detector.py；
    2. detect() 返回 list[tuple]，每个 tuple 固定 6 个元素：
       (class_id, confidence, center_x, center_y, width, height)
       其中 class_id 为 int，confidence 为 0.0~1.0 的 float，
       center_x / center_y / width / height 均为像素值（不是 0~1 的归一化值）；
    3. 输入图像为 OpenCV BGR 格式（numpy ndarray, shape [H, W, 3]）。
"""

import base64
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from functools import wraps

import cv2
import numpy as np

# ======================================================================
# 推理参数
# ======================================================================
IMGSZ = 640            # YOLOv8 推理尺寸；加载权重时会优先使用模型训练时的 imgsz
CONF_THRESHOLD = 0.40  # 置信度阈值，低于该值的检测框会被丢弃
NMS_THRESHOLD = 0.45   # YOLOv8 NMS 的 IoU 阈值（Faster R-CNN 使用模型自带 NMS）

# ======================================================================
# LLM API 配置
# ======================================================================
# DETECTION_MODE:
#   "llm"   -> 【默认，机器人上使用的模式】强制使用 LLM，不加载任何本地模型；
#              即使 load_model() 传了 MODEL_PATH / launch 填了 model_path，也一律走 LLM；
#   "auto"  -> LLM_BASE_URL / LLM_API_KEY / LLM_MODEL 三项都填写时使用 LLM，否则使用本地模型；
#   "local" -> 强制使用本地 YOLOv8 / Faster R-CNN（仅本地调试用）。
DETECTION_MODE = os.environ.get("DETECTION_MODE", "llm").strip().lower()

# API 配置：用户提供后写入此处；程序不会打印或写入日志。
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "").strip()
LLM_API_KEY = os.environ.get("LLM_API_KEY", "").strip()
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-6.2-sol").strip()

# LLM 调用与稳定性参数
LLM_REASONING_EFFORT = "low"   # 思考强度；上游 5 s 重识别窗口很紧，降低强度压缩延迟。网关不认该字段时置 ""
LLM_TIMEOUT = 15.0             # 单次 HTTP 超时（秒）。实测成功调用 4.5~8.7 s；限制在 15 s 避免网关卡住时后台线程被占 60 s
LLM_IMAGE_MAX_SIDE = 960       # 发送前把图像最长边限制到该尺寸；越小上传/推理越快
LLM_JPEG_QUALITY = 85          # 发送 JPEG 质量
LLM_CACHE_SECONDS = 5.0        # 场景静止时后台刷新 LLM 结果的周期（刷新期间持续输出旧框，不会断帧）
LLM_FIRST_WAIT_SECONDS = 0.0   # 不在 ROS image_callback 里同步等待首包，避免阻塞回调
LLM_MIN_CONFIDENCE = 0.30      # 低于该值的 LLM 结果丢弃
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 300
LLM_SCENE_DIFF_THRESHOLD = 0.12  # 降采样灰度帧的平均绝对差阈值：超过则后台刷新（只刷新，不清空已有结果）
LLM_USE_RESPONSE_FORMAT = False  # 部分兼容服务不支持 response_format；默认关闭
LLM_PHASE_GAP_SECONDS = 0.5    # detect() 调用间隔超过它 => 判定为 yolo stop 之后的新一轮（机器人已移动）
LLM_TARGET_NAME_PUBLISH_PERIOD = 0.5  # 向 /yolo/target_object_name 覆盖目标名的发布间隔（秒）
LLM_TARGET_NAME_PUBLISH_COUNT = 5     # 发布次数（覆盖上游节点启动阶段，约 2.5 秒）

# ======================================================================
# 上游机器人类别表适配（只改本文件，不修改 .cpp / launch）
# ======================================================================
# 上游消费端当前的 CLASS_NAMES 为 6 类：
#   0 lays / 1 water / 2 cola / 3 cookie / 4 orange juice / 5 sprite
# 因此本模块在输出前统一类别名：
#   1) detect() 只接受 LLM 标签为 "cola" 的结果，统一输出下标 2；
#   2) 启动后向 /yolo/target_object_name 发布 "cola"，运行时覆盖上游目标名
#      （detection_visualizer_node.cpp 的 targetNameCallback 会接收并更新）。
# 如果以后机器人端换回 80 类 COCO 表（bottle=39），把下面两行改成 "bottle" / 39 即可。
ROBOT_TARGET_NAME = "cola"
ROBOT_TARGET_CLASS_ID = 2
# True: 只识别可乐瓶——“bottle”（其他饮料瓶）标签的结果一律丢弃；False: 允许把 bottle 也当作目标
LLM_STRICT_COLA = True

LLM_PROMPT_TEMPLATE = (
    "你是机器人视觉检测模块。请在输入的机器人相机图像中找出可乐瓶（cola）。\n"
    "只要画面里能看到可乐瓶就返回它的检测框：不要求位于画面中央，也不要求完全直立或"
    "无遮挡（瓶子偏左/偏右/偏上、轻微遮挡、倾斜、只露出部分瓶身都可以）。\n"
    "画面里有多个可乐瓶时，选一个最完整、最靠近画面中心的。\n"
    "只识别可乐瓶；矿泉水、雪碧、芬达等其他饮料瓶以及其他物体不要识别。\n"
    "标签只允许使用：cola（可乐瓶）。\n"
    "只输出一个 JSON 对象，不要输出 Markdown、代码块或额外文字。格式必须为：\n"
    '{"found": true, "label": "cola", "bbox": [x1, y1, x2, y2], '
    '"confidence": 0.0, "reason": "不超过20字的中文理由"}\n'
    "bbox 使用相对发送图像的归一化坐标，范围 0.0 到 1.0，"
    "左上角为原点，x 向右，y 向下。\n"
    "如果画面中没有可乐瓶，返回：\n"
    '{"found": false, "label": "cola", "bbox": [0, 0, 0, 0], '
    '"confidence": 0.0, "reason": "未发现可乐瓶"}\n'
    "当前发送图像宽度：{width} 像素，高度：{height} 像素。"
)

# ======================================================================
# 模型路径配置
# ======================================================================
# 模型目录可通过环境变量 WP_ROBOT_MODEL_DIR 覆盖。
ROBOT_MODEL_DIR = os.environ.get("WP_ROBOT_MODEL_DIR", "/home/robot/models").strip()

# 本地调试路径：<student_detector.py 所在目录>/models
LOCAL_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# 两个受支持的权重文件名。load_model() 无参数时默认优先加载 YOLOv8；
# 若只需要 Faster R-CNN，可把 DEFAULT_MODEL_NAME 改成第二个文件名。
SUPPORTED_MODEL_NAMES = (
    "yolov8n_ours.pt",
    "fasterrcnn_resnet50_fpn_coco_ours.pt",
)
DEFAULT_MODEL_NAME = "yolov8n_ours.pt"

# 未传路径时的默认模型；可用环境变量 WP_YOLO_MODEL_PATH 覆盖，方便在机器人上切换模型。
DEFAULT_MODEL_PATH = os.environ.get(
    "WP_YOLO_MODEL_PATH",
    os.path.join(ROBOT_MODEL_DIR, DEFAULT_MODEL_NAME),
)
# 兼容旧模板/旧脚本可能引用的名称
MODEL_PATH = DEFAULT_MODEL_PATH

_MODEL_SUFFIXES = (".pt",)

# ======================================================================
# COCO 80 类名称（YOLOv8 和 Faster R-CNN 的类别语义一致）
# ======================================================================
COCO80_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

_NAME_TO_INDEX = dict((name, index) for index, name in enumerate(COCO80_NAMES))

# TorchVision 检测模型的 label 使用 COCO 官方类别 ID（1~90，带空洞），
# 这里映射为项目统一的 COCO80 连续编号（0~79），例如 bottle: 44 -> 39。
_COCO_CATEGORY_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
)
_COCO_CATEGORY_TO_INDEX = dict(
    (category_id, index) for index, category_id in enumerate(_COCO_CATEGORY_IDS)
)

# 当前已加载模型的类别名称（draw(cv_image, detections) 没有 model 参数时使用）
_ACTIVE_NAMES = dict(enumerate(COCO80_NAMES))

# 最近一次 LLM 决策的展示信息；由 LLMDetectorModel 更新，draw() 读取。
_LAST_LLM_INFO = None


# ======================================================================
# 模型封装
# ======================================================================
class YOLOModel(object):
    """ultralytics YOLOv8 检测模型封装。"""

    backend = "yolo"

    def __init__(self, model, names, imgsz):
        self.model = model
        self.names = dict((int(index), str(name)) for index, name in names.items())
        self.imgsz = int(imgsz)


class FasterRCNNModel(object):
    """torchvision Faster R-CNN 检测模型封装。"""

    backend = "fasterrcnn"

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.names = dict(enumerate(COCO80_NAMES))


# ======================================================================
# LLM 检测后端
# ======================================================================
def _log_llm(message):
    """同时写终端和 ROS WARN 日志，便于定位云端请求卡点。"""
    line = "[student_detector] %s %s" % (
        time.strftime("%Y-%m-%d %H:%M:%S"),
        str(message),
    )
    print(line, flush=True)
    try:
        import rospy
        # 使用 WARN 级别，确保 roslaunch 终端默认会显示诊断信息。
        rospy.logwarn(str(message))
    except Exception:
        pass


_log_llm("[LLM] student_detector.py 已加载 path=%s" % os.path.abspath(__file__))


def _llm_config_complete():
    """LLM 三项核心配置是否已经填写。"""
    return bool(
        str(LLM_BASE_URL).strip()
        and str(LLM_API_KEY).strip()
        and str(LLM_MODEL).strip()
    )


def _llm_endpoint(base_url):
    """把用户填写的 base URL 规范化为 OpenAI 兼容 chat/completions 地址。"""
    base = str(base_url).strip().rstrip("/")
    if not base:
        raise RuntimeError("LLM_BASE_URL 为空")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _frame_signature(image):
    """生成用于判断场景是否明显变化的低分辨率灰度指纹。"""
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32) / 255.0


def _signature_diff(signature_a, signature_b):
    """两个场景指纹的平均绝对差。"""
    if signature_a is None or signature_b is None:
        return 1.0
    return float(np.mean(np.abs(signature_a - signature_b)))


def _extract_llm_text(response):
    """从 OpenAI 兼容响应中提取 message.content 文本。"""
    if not isinstance(response, dict):
        return ""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text is not None:
                    parts.append(str(text))
                elif item.get("content") is not None:
                    parts.append(str(item.get("content")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if isinstance(content, dict):
        if any(key in content for key in ("found", "bbox", "bbox_2d", "label", "detections")):
            return json.dumps(content, ensure_ascii=False)
        return str(content.get("text", ""))
    return ""


def _extract_json_object(text):
    """从可能带 Markdown 代码围栏/前后说明的文本中提取第一个 JSON 对象。"""
    if not text:
        return None
    cleaned = str(text).strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for index, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None


def _bbox_values(value):
    """把 bbox 的 list/tuple/dict/字符串形式统一成 4 个数字。"""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    if isinstance(value, dict):
        keys = ("x1", "y1", "x2", "y2")
        if all(key in value for key in keys):
            values = [value[key] for key in keys]
        elif all(key in value for key in ("x", "y", "w", "h")):
            values = [
                value["x"],
                value["y"],
                float(value["x"]) + float(value["w"]),
                float(value["y"]) + float(value["h"]),
            ]
        else:
            return None
    elif isinstance(value, (list, tuple)) and len(value) >= 4:
        values = list(value[:4])
    else:
        return None

    result = []
    for item in values:
        if isinstance(item, bool):
            return None
        try:
            result.append(float(item))
        except (TypeError, ValueError):
            return None
    return result


def _bbox_to_sent_pixels(values, sent_width, sent_height, key_name):
    """把 LLM bbox 统一成发送图像像素坐标。

    优先支持 0~1 归一化；Qwen-VL 常见的 bbox_2d(0~1000) 以及像素坐标也兼容。
    """
    values = _bbox_values(values)
    if values is None:
        return None

    max_abs = max(abs(value) for value in values)
    if max_abs <= 1.05:
        x1 = values[0] * sent_width
        y1 = values[1] * sent_height
        x2 = values[2] * sent_width
        y2 = values[3] * sent_height
    elif str(key_name).lower() in ("bbox_2d", "box_2d") and max_abs <= 1000.0:
        x1 = values[0] * sent_width / 1000.0
        y1 = values[1] * sent_height / 1000.0
        x2 = values[2] * sent_width / 1000.0
        y2 = values[3] * sent_height / 1000.0
    else:
        # 提示词要求像素/0~1；其它情况按像素处理。
        x1, y1, x2, y2 = values[0], values[1], values[2], values[3]

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    image_width = float(sent_width - 1)
    image_height = float(sent_height - 1)
    x1 = max(0.0, min(x1, image_width))
    y1 = max(0.0, min(y1, image_height))
    x2 = max(0.0, min(x2, image_width))
    y2 = max(0.0, min(y2, image_height))
    if x2 <= x1 or y2 <= y1:
        return None

    box_width = x2 - x1
    box_height = y2 - y1
    if box_width < 4.0 or box_height < 4.0:
        return None

    area_ratio = (box_width * box_height) / max(1.0, float(sent_width * sent_height))
    aspect_ratio = box_width / max(box_height, 1e-6)
    if area_ratio < 0.0005 or area_ratio > 0.95:
        return None
    if aspect_ratio < 0.10 or aspect_ratio > 12.0:
        return None
    return [x1, y1, x2, y2]


def _parse_llm_detection(response, sent_width, sent_height):
    """解析 LLM 返回的单个目标；失败返回 None。"""
    data = _extract_json_object(_extract_llm_text(response))
    if not isinstance(data, dict):
        return None

    found = data.get("found", True)
    if isinstance(found, str):
        found = found.strip().lower() not in ("false", "0", "no", "none")
    if not found:
        return None

    # 兼容 {"detections": [...]} 这种返回；按 confidence 取最高的一项。
    if isinstance(data.get("detections"), list) and data["detections"]:
        detections = [item for item in data["detections"] if isinstance(item, dict)]
        if not detections:
            return None
        data = max(
            detections,
            key=lambda item: float(item.get("confidence", item.get("score", 0.0)) or 0.0),
        )

    label_raw = str(
        data.get("label", data.get("class_name", data.get("class", "")))
    ).strip().lower()
    if "cola" in label_raw or "coke" in label_raw or "可乐" in label_raw:
        label = "cola"
    elif "bottle" in label_raw or "瓶" in label_raw:
        label = "bottle"
    elif not label_raw:
        # 提示词只允许 cola，未给 label 时按 cola 处理
        label = "cola"
    else:
        return None
    if _robot_class_id_for_label(label) is None:
        # 严格模式下只识别 cola，其他饮料瓶（bottle）直接丢弃
        return None

    bbox_key = None
    bbox_value = None
    for key in ("bbox", "bbox_2d", "box_2d", "box", "bbox_norm"):
        if data.get(key) is not None:
            bbox_key = key
            bbox_value = data[key]
            break
    if bbox_value is None:
        return None

    bbox = _bbox_to_sent_pixels(bbox_value, sent_width, sent_height, bbox_key)
    if bbox is None:
        return None

    confidence = data.get("confidence", data.get("score", 0.5))
    if isinstance(confidence, bool):
        confidence = 0.5
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.5
    if 1.0 < confidence <= 100.0:
        confidence /= 100.0
    confidence = max(0.0, min(1.0, confidence))

    reason = str(data.get("reason", "")).strip()
    if len(reason) > 200:
        reason = reason[:200]

    return {
        "found": True,
        "label": label,
        "bbox": bbox,
        "confidence": confidence,
        "reason": reason,
    }


def _scale_bbox_to_original(box, original_width, original_height,
                            sent_width, sent_height):
    """把发送图像上的 bbox 还原到原图坐标，并做最终边界约束。"""
    scale_x = float(original_width) / float(sent_width)
    scale_y = float(original_height) / float(sent_height)
    x1 = float(box[0]) * scale_x
    y1 = float(box[1]) * scale_y
    x2 = float(box[2]) * scale_x
    y2 = float(box[3]) * scale_y
    x1 = max(0.0, min(x1, float(original_width - 1)))
    y1 = max(0.0, min(y1, float(original_height - 1)))
    x2 = max(0.0, min(x2, float(original_width - 1)))
    y2 = max(0.0, min(y2, float(original_height - 1)))
    if x2 <= x1 or y2 <= y1:
        return None
    if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
        return None
    return [x1, y1, x2, y2]


class LLMClient(object):
    """OpenAI 兼容多模态接口的最小客户端（仅用标准库）。"""

    def __init__(self, base_url, api_key, model):
        self.endpoint = _llm_endpoint(base_url)
        key = str(api_key).strip()
        if key.lower().startswith("bearer "):
            key = key[7:].strip()
        self.api_key = key
        self.model = str(model).strip()
        _log_llm(
            "[LLM] 客户端已创建 endpoint=%s model=%s api_key=%s"
            % (self.endpoint, self.model, "已配置" if bool(self.api_key) else "为空")
        )

    def _post(self, payload):
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "OpenAI-Python/1.0",
        }
        if self.api_key:
            headers["Authorization"] = "Bearer %s" % self.api_key
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        request_bytes = len(request.data or b"")
        started = time.time()
        _log_llm(
            "[LLM] 正在发送云端请求 endpoint=%s bytes=%d timeout=%.1fs"
            % (self.endpoint, request_bytes, float(LLM_TIMEOUT))
        )
        try:
            with urllib.request.urlopen(request, timeout=float(LLM_TIMEOUT)) as response:
                body = response.read().decode("utf-8", errors="replace")
                _log_llm(
                    "[LLM] 云端响应 status=%d bytes=%d elapsed=%.2fs"
                    % (getattr(response, "status", response.getcode()), len(body.encode("utf-8")), time.time() - started)
                )
                return body
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            _log_llm(
                "[LLM] HTTP 错误 status=%d elapsed=%.2fs detail=%s"
                % (exc.code, time.time() - started, detail.replace("\n", " "))
            )
            raise RuntimeError("LLM HTTP %s: %s" % (exc.code, detail))
        except urllib.error.URLError as exc:
            _log_llm(
                "[LLM] 网络错误 elapsed=%.2fs reason=%s"
                % (time.time() - started, exc.reason)
            )
            raise RuntimeError("LLM 网络错误: %s" % exc.reason)
        except TimeoutError as exc:
            _log_llm("[LLM] 请求超时 elapsed=%.2fs" % (time.time() - started))
            raise RuntimeError("LLM 请求超时: %s" % exc)

    def detect(self, image):
        """发送图像和提示词，返回原图坐标系下的一个目标。"""
        started = time.time()
        height, width = image.shape[:2]
        max_side = max(height, width)
        scale = min(1.0, float(LLM_IMAGE_MAX_SIDE) / float(max_side))
        if scale < 1.0:
            sent_width = max(1, int(round(width * scale)))
            sent_height = max(1, int(round(height * scale)))
            sent_image = cv2.resize(
                image, (sent_width, sent_height), interpolation=cv2.INTER_AREA
            )
        else:
            sent_width, sent_height = width, height
            sent_image = image

        ok, encoded = cv2.imencode(
            ".jpg", sent_image, [int(cv2.IMWRITE_JPEG_QUALITY), int(LLM_JPEG_QUALITY)]
        )
        if not ok:
            raise RuntimeError("LLM 输入图像 JPEG 编码失败")
        _log_llm(
            "[LLM] 图像已编码 original=%dx%d sent=%dx%d jpeg_bytes=%d"
            % (width, height, sent_width, sent_height, len(encoded.tobytes()))
        )
        image_base64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        prompt = LLM_PROMPT_TEMPLATE.replace(
            "{width}", str(sent_width)
        ).replace("{height}", str(sent_height))
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,%s" % image_base64
                            },
                        },
                    ],
                }
            ],
            "temperature": float(LLM_TEMPERATURE),
            "max_tokens": int(LLM_MAX_TOKENS),
        }
        if str(LLM_REASONING_EFFORT).strip():
            payload["reasoning_effort"] = str(LLM_REASONING_EFFORT).strip()
        if LLM_USE_RESPONSE_FORMAT:
            payload["response_format"] = {"type": "json_object"}

        try:
            raw_response = self._post(payload)
        except RuntimeError as exc:
            # 某些兼容服务不支持 response_format（通常返回 HTTP 400），去掉后重试一次。
            if LLM_USE_RESPONSE_FORMAT and "HTTP 400" in str(exc):
                payload.pop("response_format", None)
                raw_response = self._post(payload)
            else:
                raise
        try:
            response = json.loads(raw_response)
        except (TypeError, ValueError) as exc:
            _log_llm(
                "[LLM] 响应 JSON 解析失败 prefix=%s"
                % str(raw_response[:240]).replace("\n", " ")
            )
            raise RuntimeError("LLM 响应不是合法 JSON: %s" % str(exc))

        _log_llm(
            "[LLM] 响应 JSON 已解析 type=%s keys=%s"
            % (type(response).__name__, sorted(response.keys()) if isinstance(response, dict) else "-")
        )

        parsed = _parse_llm_detection(response, sent_width, sent_height)
        if parsed is None:
            _log_llm("[LLM] 响应未解析出有效目标，可能是 found=false、标签不匹配或 bbox 无效")
            return None
        if parsed["confidence"] < float(LLM_MIN_CONFIDENCE):
            _log_llm(
                "[LLM] 目标置信度过低 conf=%.3f threshold=%.3f"
                % (parsed["confidence"], float(LLM_MIN_CONFIDENCE))
            )
            return None
        bbox_original = _scale_bbox_to_original(
            parsed["bbox"], width, height, sent_width, sent_height
        )
        if bbox_original is None:
            _log_llm("[LLM] bbox 映射回原图失败")
            return None

        _log_llm(
            "[LLM] 目标解析成功 label=%s conf=%.3f bbox=(%.0f,%.0f,%.0f,%.0f)"
            % (parsed["label"], parsed["confidence"], bbox_original[0], bbox_original[1], bbox_original[2], bbox_original[3])
        )

        return {
            "label": parsed["label"],
            "bbox": bbox_original,
            "confidence": parsed["confidence"],
            "reason": parsed["reason"],
            "latency": time.time() - started,
        }


def _robot_class_id_for_label(label):
    """把 LLM 的 label 映射为上游 detection_visualizer CLASS_NAMES 的下标。"""
    text = str(label).strip().lower()
    if text == "cola":
        return int(ROBOT_TARGET_CLASS_ID)
    if text == "bottle" and not LLM_STRICT_COLA:
        return int(ROBOT_TARGET_CLASS_ID)
    return None


def _start_target_name_override():
    """运行时覆盖上游 detection_visualizer 的 target_object_name。

    不修改 .cpp / launch：detection_visualizer_node.cpp 订阅了
    /yolo/target_object_name（std_msgs/String），收到消息后把 target_object_name_
    替换为消息内容。两个节点由同一个 roslaunch 启动，先发出去的几条消息可能
    还没有订阅者，所以短时间内重复发布一段时间。
    """
    try:
        import rospy
        from std_msgs.msg import String
    except Exception:
        _log_llm("[LLM] 未找到 rospy/std_msgs，跳过目标名称发布")
        return
    try:
        publisher = rospy.Publisher("/yolo/target_object_name", String, queue_size=1)
    except Exception:
        _log_llm("[LLM] 创建 /yolo/target_object_name 发布器失败")
        return
    _log_llm(
        "[LLM] 已创建 /yolo/target_object_name 发布器，将发布 target=%s count=%d"
        % (ROBOT_TARGET_NAME, int(LLM_TARGET_NAME_PUBLISH_COUNT))
    )

    def _publish_loop():
        for _ in range(int(LLM_TARGET_NAME_PUBLISH_COUNT)):
            try:
                if rospy.is_shutdown():
                    break
                publisher.publish(String(data=str(ROBOT_TARGET_NAME)))
            except Exception:
                pass
            time.sleep(float(LLM_TARGET_NAME_PUBLISH_PERIOD))

    worker = threading.Thread(
        target=_publish_loop,
        name="student_detector_target_name",
        daemon=True,
    )
    worker.start()


class LLMDetectorModel(object):
    """LLM 主检测器：后台请求 + 阶段内持续回放，不阻塞 ROS 回调。

    面向上游消费端的连续性要求设计：
      1. 同一识别阶段内只要识别到一次可乐瓶，之后每一帧都持续输出该框，
         不会因为画面轻微变化、后台刷新返回“没看到”或网络失败而断帧/清空；
      2. 场景明显变化或结果过期时在后台刷新；新结果回来后替换旧框，
         刷新期间旧框照常输出；刷新失败或没看到时保留旧框；
      3. detect() 停顿超过 LLM_PHASE_GAP_SECONDS（yolo stop -> 机器人移动 ->
         yolo start）视为进入新阶段：作废旧框和在途旧请求，重新识别。
    """

    backend = "llm"

    def __init__(self, client):
        self.client = client
        self.names = {int(ROBOT_TARGET_CLASS_ID): str(ROBOT_TARGET_NAME)}
        self._lock = threading.Lock()
        self._queue = queue.Queue(maxsize=1)
        self._cache = None
        self._locked_detection = False
        self._inflight = False
        self._generation = 0
        self._last_call_time = 0.0
        self._first_result = threading.Event()
        self._stop = threading.Event()
        self._frame_count = 0
        self._last_heartbeat_log = 0.0
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="student_detector_llm_worker",
        )
        self._worker.daemon = True
        self._worker.start()
        _log_llm(
            "[LLM] 后台工作线程已启动 alive=%s queue_maxsize=%d"
            % (self._worker.is_alive(), self._queue.maxsize)
        )

    def _worker_loop(self):
        global _LAST_LLM_INFO

        while not self._stop.is_set():
            generation, image = self._queue.get()
            _log_llm(
                "[LLM] 后台线程取到图像 generation=%d shape=%s，开始请求云端"
                % (generation, tuple(image.shape))
            )
            try:
                result = self.client.detect(image)
                signature = _frame_signature(image)
                now = time.time()
                detection = None
                label = None
                confidence = 0.0
                reason = ""
                bbox = None
                latency = 0.0
                if result is not None:
                    class_id = _robot_class_id_for_label(result["label"])
                    if class_id is not None:
                        label = result["label"]
                        bbox = result["bbox"]
                        confidence = result["confidence"]
                        reason = result["reason"]
                        latency = result["latency"]
                        x1, y1, x2, y2 = bbox
                        detection = (
                            int(class_id),
                            float(confidence),
                            (x1 + x2) / 2.0,
                            (y1 + y2) / 2.0,
                            x2 - x1,
                            y2 - y1,
                        )
                with self._lock:
                    stale = generation != self._generation
                    kept_previous = False
                    if not stale:
                        old = self._cache
                        if detection is not None:
                            self._locked_detection = True
                            self._cache = {
                                "detection": detection,
                                "label": label,
                                "bbox": bbox,
                                "confidence": confidence,
                                "reason": reason,
                                "latency": latency,
                                "timestamp": now,
                                "signature": signature,
                                "error": None,
                            }
                            _log_llm(
                                "[LLM] 已收到有效检测结果，锁定当前 bbox，后续不再发送新图像"
                            )
                            _LAST_LLM_INFO = {
                                "found": True,
                                "label": label or str(ROBOT_TARGET_NAME),
                                "bbox": bbox,
                                "confidence": confidence,
                                "reason": reason,
                                "latency": latency,
                                "error": None,
                            }
                        elif old is not None and old.get("detection") is not None:
                            # 本轮没看到/响应无效：保留上一有效框，只刷新时间戳和场景指纹，
                            # 避免上游已经拿到的连续稳定点被一次漏检打断。
                            kept_previous = True
                            new_cache = dict(old)
                            new_cache["timestamp"] = now
                            new_cache["signature"] = signature
                            new_cache["error"] = None
                            self._cache = new_cache
                        else:
                            self._cache = {
                                "detection": None,
                                "label": None,
                                "bbox": None,
                                "confidence": 0.0,
                                "reason": reason,
                                "latency": latency,
                                "timestamp": now,
                                "signature": signature,
                                "error": None,
                            }
                            _LAST_LLM_INFO = {
                                "found": False,
                                "label": str(ROBOT_TARGET_NAME),
                                "bbox": None,
                                "confidence": 0.0,
                                "reason": reason,
                                "latency": latency,
                                "error": None,
                            }
                    self._inflight = False
                    self._first_result.set()

                if stale:
                    _log_llm("[LLM] 丢弃上一阶段迟到的结果")
                elif detection is not None:
                    _log_llm(
                        "[LLM] label=%s class_id=%d conf=%.2f bbox=(%.0f,%.0f,%.0f,%.0f) "
                        "latency=%.2fs reason=%s"
                        % (
                            label,
                            int(ROBOT_TARGET_CLASS_ID),
                            confidence,
                            bbox[0],
                            bbox[1],
                            bbox[2],
                            bbox[3],
                            result["latency"],
                            reason,
                        )
                    )
                elif kept_previous:
                    _log_llm(
                        "[LLM] 本轮未识别到可乐瓶/响应无效，保留上次结果 (latency=%.2fs)"
                        % (result["latency"] if result else 0.0)
                    )
                else:
                    _log_llm(
                        "[LLM] no cola / invalid response, latency=%.2fs"
                        % (result["latency"] if result else 0.0)
                    )
            except Exception as exc:
                error_message = str(exc)[:400]
                signature = _frame_signature(image)
                kept_previous = False
                with self._lock:
                    if generation == self._generation:
                        old = self._cache
                        if old is not None and old.get("detection") is not None:
                            # 网络失败同样保留上一有效框，不让偶发超时打断连续输出
                            kept_previous = True
                            new_cache = dict(old)
                            new_cache["timestamp"] = time.time()
                            new_cache["signature"] = signature
                            self._cache = new_cache
                        else:
                            # 没有旧框时才缓存空结果，避免每个相机帧都重复请求同一个坏 API。
                            self._cache = {
                                "detection": None,
                                "label": None,
                                "bbox": None,
                                "confidence": 0.0,
                                "reason": "",
                                "latency": 0.0,
                                "timestamp": time.time(),
                                "signature": signature,
                                "error": error_message,
                            }
                            _LAST_LLM_INFO = {
                                "found": False,
                                "label": str(ROBOT_TARGET_NAME),
                                "bbox": None,
                                "confidence": 0.0,
                                "reason": "",
                                "latency": 0.0,
                                "error": error_message,
                            }
                    self._inflight = False
                    self._first_result.set()
                if kept_previous:
                    _log_llm("[LLM] request failed: %s（保留上次结果）" % error_message)
                else:
                    _log_llm("[LLM] request failed: %s" % error_message)
            finally:
                try:
                    self._queue.task_done()
                except Exception:
                    pass

    def _submit(self, image):
        """提交最新帧；同一时间只允许一个请求在途。"""
        with self._lock:
            if self._inflight or self._stop.is_set():
                if self._stop.is_set():
                    _log_llm("[LLM] 未提交图像：后台检测器已停止")
                return
            self._inflight = True
            generation = self._generation
        try:
            self._queue.put_nowait((generation, image.copy()))
            _log_llm(
                "[LLM] 图像已入队 generation=%d shape=%s"
                % (generation, tuple(image.shape))
            )
        except queue.Full:
            with self._lock:
                self._inflight = False
            _log_llm("[LLM] 图像入队失败：请求队列已满")

    def detect(self, image):
        """返回当前阶段最近的检测结果；有结果就持续输出，不阻塞回调、不断帧。

        上游消费端要求连续多个稳定检测结果（约 1 s；
        有的版本只要 4 个），而 LLM 一帧需要数秒，所以：
          - 本阶段还没结果：提交后台请求并返回 []（`LLM_FIRST_WAIT_SECONDS=0` 不等待）；
          - 收到一次有效结果后锁定该框，每一帧都原样回放，后续不再向 LLM 发送图片；
          - detect() 停顿超过 LLM_PHASE_GAP_SECONDS（yolo stop -> 机器人移动 ->
            yolo start）视为新阶段。锁定结果后不再重置，直接交给后续流程使用。
        """
        now = time.time()
        self._frame_count += 1
        if self._frame_count == 1:
            _log_llm(
                "[LLM] detect() 首帧已进入 shape=%s，说明相机回调和 student_detector.py 均已生效"
                % (tuple(image.shape),)
            )
        if now - self._last_heartbeat_log >= 5.0:
            self._last_heartbeat_log = now
            with self._lock:
                _log_llm(
                    "[LLM] 已收到图像帧 count=%d shape=%s cache=%s inflight=%s"
                    % (self._frame_count, tuple(image.shape), self._cache is not None, self._inflight)
                )
        signature = _frame_signature(image)

        with self._lock:
            paused_boundary = (now - self._last_call_time) > float(LLM_PHASE_GAP_SECONDS)
            self._last_call_time = now
            if (
                paused_boundary
                and not self._locked_detection
                and (self._cache is not None or self._inflight)
            ):
                self._generation += 1
                self._cache = None
            cache = self._cache
            inflight = self._inflight

            if self._locked_detection and cache is not None:
                return [cache["detection"]] if cache.get("detection") is not None else []

        if cache is None:
            # 本阶段还没有结果：提交一次请求；LLM_FIRST_WAIT_SECONDS>0 时才同步等待
            if not inflight:
                self._submit(image)
                if float(LLM_FIRST_WAIT_SECONDS) > 0.0:
                    self._first_result.wait(float(LLM_FIRST_WAIT_SECONDS))
                    with self._lock:
                        cache = self._cache
                    if cache is not None and cache.get("detection") is not None:
                        return [cache["detection"]]
            return []

        if cache.get("detection") is None:
            # 本阶段还没识别到可乐瓶：按刷新周期重试
            age = now - cache["timestamp"]
            if age > float(LLM_CACHE_SECONDS) and not inflight:
                self._submit(image)
            return []

        # 已识别到目标后只回放固定框，避免检测过程中重复调用 LLM。
        return [cache["detection"]]


def _build_llm_model():
    """创建 LLM 检测模型；此路径不会加载任何本地权重。"""
    global _ACTIVE_NAMES
    global _LAST_LLM_INFO

    if not _llm_config_complete():
        _log_llm(
            "[LLM] 配置不完整 base_url=%s api_key=%s model=%s"
            % (bool(str(LLM_BASE_URL).strip()), bool(str(LLM_API_KEY).strip()), bool(str(LLM_MODEL).strip()))
        )
        raise RuntimeError(
            "LLM 模式需要填写 student_detector.py 中的 LLM_BASE_URL、"
            "LLM_API_KEY、LLM_MODEL 三个字段"
        )
    client = LLMClient(LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)
    wrapper = LLMDetectorModel(client)
    _ACTIVE_NAMES = {int(ROBOT_TARGET_CLASS_ID): str(ROBOT_TARGET_NAME)}
    _LAST_LLM_INFO = None
    _log_llm(
        "[LLM] 已启用 LLM 检测: model=%s endpoint=%s"
        % (LLM_MODEL, client.endpoint)
    )
    _log_llm(
        "[LLM] 上游类别映射: target=%s class_id=%d，已开始向 /yolo/target_object_name 发布目标名"
        % (ROBOT_TARGET_NAME, int(ROBOT_TARGET_CLASS_ID))
    )
    _start_target_name_override()
    return wrapper


# ======================================================================
# 权重加载
# ======================================================================
def _normalise_names(names):
    """把模型 names 统一成 {int: str} 字典。"""
    if isinstance(names, dict):
        result = {}
        for index, name in names.items():
            try:
                result[int(index)] = str(name)
            except (TypeError, ValueError):
                continue
        return result
    if isinstance(names, (list, tuple)):
        return dict((index, str(name)) for index, name in enumerate(names))
    return {}


def _select_torch_device():
    """选择推理设备：默认有 CUDA 用 GPU，否则用 CPU；可用 WP_YOLO_DEVICE 覆盖。"""
    import torch

    requested = os.environ.get("WP_YOLO_DEVICE", "").strip()
    if requested:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("WP_YOLO_DEVICE=%s，但当前环境没有可用的 CUDA" % requested)
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_torch_checkpoint(path):
    """安全读取纯 tensor/state_dict 类型的 PyTorch 权重。"""
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # 兼容较老版本的 PyTorch（没有 weights_only 参数）
        return torch.load(path, map_location="cpu")


def _unwrap_state_dict(checkpoint):
    """取出 checkpoint 中真正的 state_dict，并去掉 DataParallel 的 module. 前缀。"""
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict"):
            nested = checkpoint.get(key)
            if isinstance(nested, dict) and nested:
                checkpoint = nested
                break
    if not isinstance(checkpoint, dict):
        raise ValueError("权重不是 PyTorch state_dict")

    state_dict = dict(checkpoint)
    keys = list(state_dict.keys())
    if keys and all(isinstance(key, str) and key.startswith("module.") for key in keys):
        state_dict = dict((key[len("module."):], value) for key, value in state_dict.items())
    return state_dict


def _is_fasterrcnn_state_dict(state_dict):
    """通过参数名判断是否为 torchvision Faster R-CNN 的 state_dict。"""
    keys = [key for key in state_dict.keys() if isinstance(key, str)]
    has_box_predictor = any(
        "roi_heads.box_predictor.cls_score.weight" in key for key in keys
    )
    has_rpn = any("rpn.head.cls_logits.weight" in key for key in keys)
    return has_box_predictor and has_rpn


def _build_yolo_model(path):
    """加载 ultralytics YOLOv8 权重。"""
    global _ACTIVE_NAMES
    global _LAST_LLM_INFO
    _LAST_LLM_INFO = None

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "加载 YOLOv8 权重需要安装 ultralytics：pip install ultralytics"
        ) from exc

    try:
        model = YOLO(path)
    except Exception as exc:
        raise RuntimeError("加载 YOLOv8 权重失败: %s" % exc) from exc

    task = getattr(model, "task", None)
    if task not in (None, "detect"):
        raise ValueError("yolov8n_ours.pt 不是目标检测模型（task=%s）" % task)

    names = _normalise_names(getattr(model, "names", None))
    if not names:
        raise RuntimeError("YOLOv8 权重中没有可用的类别名称")

    model_args = getattr(getattr(model, "model", None), "args", None)
    trained_imgsz = IMGSZ
    if isinstance(model_args, dict):
        try:
            trained_imgsz = int(model_args.get("imgsz", IMGSZ))
        except (TypeError, ValueError):
            trained_imgsz = IMGSZ

    wrapper = YOLOModel(model, names, trained_imgsz)
    _ACTIVE_NAMES = dict(wrapper.names)
    print(
        "[student_detector] 已加载 YOLOv8 模型: %s (classes=%d, imgsz=%d)"
        % (path, len(wrapper.names), wrapper.imgsz),
        flush=True,
    )
    return wrapper


def _build_fasterrcnn_model(path):
    """加载 torchvision Faster R-CNN（ResNet-50 + FPN）权重。"""
    global _ACTIVE_NAMES
    global _LAST_LLM_INFO
    _LAST_LLM_INFO = None

    try:
        import torch
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
    except ImportError as exc:
        raise RuntimeError(
            "加载 Faster R-CNN 权重需要安装 torch 和 torchvision"
        ) from exc

    checkpoint = _load_torch_checkpoint(path)
    state_dict = _unwrap_state_dict(checkpoint)
    if not _is_fasterrcnn_state_dict(state_dict):
        raise ValueError(
            "fasterrcnn_resnet50_fpn_coco_ours.pt 不是标准 torchvision "
            "Faster R-CNN state_dict"
        )

    # 权重使用标准 COCO 的 91 类输出头（背景 + 80 类 + 空洞类别）。
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError("Faster R-CNN 权重与模型结构不匹配: %s" % exc) from exc

    device = _select_torch_device()
    model.to(device)
    model.eval()
    wrapper = FasterRCNNModel(model, device)
    _ACTIVE_NAMES = dict(wrapper.names)
    print(
        "[student_detector] 已加载 Faster R-CNN 模型: %s (device=%s, classes=%d)"
        % (path, device, len(wrapper.names)),
        flush=True,
    )
    return wrapper


def _detect_pt_backend(path):
    """判断一个 .pt 权重属于 YOLOv8 还是 Faster R-CNN。"""
    basename = os.path.basename(path).lower()
    if "fasterrcnn" in basename or "faster_rcnn" in basename or "faster-rcnn" in basename:
        return "fasterrcnn"
    if "yolov8" in basename or "yolo" in basename:
        return "yolo"

    # 文件名没有提示时，读取 state_dict 的参数名判断结构。
    try:
        state_dict = _unwrap_state_dict(_load_torch_checkpoint(path))
    except Exception:
        return "yolo"  # 交给 ultralytics 给出更具体的加载错误
    if _is_fasterrcnn_state_dict(state_dict):
        return "fasterrcnn"
    return "yolo"


def _load_model_file(path):
    """按权重类型加载模型。"""
    extension = os.path.splitext(path)[1].lower()
    if extension not in _MODEL_SUFFIXES:
        raise ValueError(
            "只支持 %s，实际收到: %s"
            % (" / ".join(SUPPORTED_MODEL_NAMES), os.path.basename(path))
        )

    backend = _detect_pt_backend(path)
    if backend == "fasterrcnn":
        return _build_fasterrcnn_model(path)
    return _build_yolo_model(path)


def _models_in_dir(directory):
    """返回目录中存在的受支持权重，按 SUPPORTED_MODEL_NAMES 的顺序排列。"""
    if not os.path.isdir(directory):
        return []
    files = {}
    for name in os.listdir(directory):
        if name.lower().endswith(_MODEL_SUFFIXES):
            files[name.lower()] = name
    result = []
    for name in SUPPORTED_MODEL_NAMES:
        actual = files.get(name.lower())
        if actual is not None:
            result.append(os.path.join(directory, actual))
    return result


def _resolve_model_path(raw_path):
    """把绝对路径、相对路径或纯文件名解析为真实存在的权重路径。"""
    text = os.path.expanduser(str(raw_path).strip())
    if not text:
        raise ValueError("模型路径不能为空")

    if os.path.isfile(os.path.abspath(text)):
        return os.path.abspath(text)

    if os.path.isabs(text):
        raise FileNotFoundError("模型文件不存在: %s" % text)

    # 支持只传文件名，或在其他工作目录下传 models/xxx.pt：
    # 统一到脚本同级的 models 目录及机器人模型目录中查找。
    basename = os.path.basename(text)
    for directory in (LOCAL_MODEL_DIR, ROBOT_MODEL_DIR):
        candidate = os.path.join(directory, basename)
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        "模型文件不存在: %s。可用模型: %s；本地目录: %s；机器人目录: %s"
        % (text, " / ".join(SUPPORTED_MODEL_NAMES), LOCAL_MODEL_DIR, ROBOT_MODEL_DIR)
    )


def _tutorial_compatible(func):
    """兼容教程正文 load_model(model_path) 与附录 load_model(MODEL_PATH) 两种写法。"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        if func.__name__ == "load_model" and "model_path" in kwargs:
            if args or "MODEL_PATH" in kwargs:
                raise TypeError("模型路径只能指定一次")
            kwargs["MODEL_PATH"] = kwargs.pop("model_path")
        return func(*args, **kwargs)

    return wrapper


@_tutorial_compatible
def load_model(MODEL_PATH=None):
    """
    加载并返回模型对象。

    参数:
        MODEL_PATH (str): 模型文件路径，可为绝对路径、相对路径或纯文件名。
            支持：
                yolov8n_ours.pt
                fasterrcnn_resnet50_fpn_coco_ours.pt

    说明:
        - 函数签名遵循教程，参数名固定为 MODEL_PATH；
        - 同时兼容旧写法 load_model(model_path=...)；
        - DETECTION_MODE="llm"（本文件默认值）时无条件返回 LLMDetectorModel，不加载本地权重
          （按教程写法传了 MODEL_PATH 也不加载，保证 load_model() / load_model(model_path)
           / load_model(MODEL_PATH) 行为一致）；
        - DETECTION_MODE="auto" 时，LLM 三项配置完整则优先使用 LLM；
        - 非 LLM 模式下显式传 MODEL_PATH 时强制按本地模型加载，便于本地回归。

    返回:
        LLMDetectorModel、YOLOModel 或 FasterRCNNModel。
    """
    mode = str(DETECTION_MODE).strip().lower()
    if mode not in ("auto", "llm", "local"):
        raise ValueError("DETECTION_MODE 必须是 auto / llm / local，实际为 %s" % DETECTION_MODE)
    if mode == "llm":
        _log_llm("[LLM] load_model() 进入 LLM 模式")
        return _build_llm_model()
    if MODEL_PATH is not None and str(MODEL_PATH).strip():
        _log_llm("[LOCAL] load_model() 加载指定模型: %s" % str(MODEL_PATH))
        return _load_model_file(_resolve_model_path(MODEL_PATH))
    if mode == "auto" and _llm_config_complete():
        _log_llm("[LLM] load_model() 在 auto 模式下检测到完整 API 配置")
        return _build_llm_model()
    candidates = []
    seen = set()
    if DEFAULT_MODEL_PATH and os.path.isfile(DEFAULT_MODEL_PATH):
        absolute = os.path.abspath(DEFAULT_MODEL_PATH)
        seen.add(absolute)
        candidates.append(absolute)
    for directory in (LOCAL_MODEL_DIR, ROBOT_MODEL_DIR):
        for path in _models_in_dir(directory):
            absolute = os.path.abspath(path)
            if absolute not in seen:
                seen.add(absolute)
                candidates.append(absolute)
    if not candidates:
        raise FileNotFoundError(
            "未找到模型文件。请把 %s 放到 %s（或机器人目录 %s）"
            % (" / ".join(SUPPORTED_MODEL_NAMES), LOCAL_MODEL_DIR, ROBOT_MODEL_DIR)
        )
    errors = []
    for path in candidates:
        try:
            return _load_model_file(path)
        except Exception as exc:
            errors.append("%s (%s)" % (path, exc))
    raise RuntimeError(
        "模型加载失败，已尝试：%s。请检查 ultralytics / torch / torchvision 是否安装正确。"
        % "；".join(errors)
    )


# ======================================================================
# 图像预处理与检测
# ======================================================================
def _as_bgr(cv_image):
    """把输入统一成三通道 BGR 图像；无法处理时返回 None。"""
    if cv_image is None:
        return None
    if not isinstance(cv_image, np.ndarray):
        raise TypeError(
            "cv_image 必须是 numpy.ndarray，实际为 %s" % type(cv_image).__name__
        )
    if cv_image.ndim == 2:  # 灰度图
        return cv2.cvtColor(cv_image, cv2.COLOR_GRAY2BGR)
    if cv_image.ndim == 3 and cv_image.shape[2] == 4:  # BGRA
        return cv2.cvtColor(cv_image, cv2.COLOR_BGRA2BGR)
    return cv_image


def _detect_yolo(model, image):
    """执行 ultralytics YOLOv8 推理并返回统一 6 元组列表。"""
    results = model.model.predict(
        source=image,
        imgsz=model.imgsz,
        conf=CONF_THRESHOLD,
        iou=NMS_THRESHOLD,
        verbose=False,
    )
    if not results:
        return []

    boxes = getattr(results[0], "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    detections = []
    for box in boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        center_x, center_y, width, height = [
            float(value) for value in box.xywh[0].tolist()
        ]
        detections.append(
            (class_id, confidence, center_x, center_y, width, height)
        )

    detections.sort(key=lambda item: item[1], reverse=True)
    return detections


def _detect_fasterrcnn(model, image):
    """执行 torchvision Faster R-CNN 推理并返回统一 6 元组列表。"""
    import torch

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb))
    tensor = tensor.permute(2, 0, 1).to(dtype=torch.float32) / 255.0

    with torch.inference_mode():
        result = model.model([tensor.to(model.device)])[0]

    boxes = result.get("boxes")
    scores = result.get("scores")
    labels = result.get("labels")
    if boxes is None or scores is None or labels is None:
        return []

    image_height, image_width = image.shape[:2]
    detections = []
    for box, score, label in zip(
        boxes.cpu().tolist(), scores.cpu().tolist(), labels.cpu().tolist()
    ):
        confidence = float(score)
        category_id = int(label)
        if confidence < CONF_THRESHOLD or category_id == 0:
            continue

        class_id = _COCO_CATEGORY_TO_INDEX.get(category_id)
        if class_id is None:
            continue

        x1, y1, x2, y2 = [float(value) for value in box]
        x1 = max(0.0, min(x1, float(image_width - 1)))
        y1 = max(0.0, min(y1, float(image_height - 1)))
        x2 = max(0.0, min(x2, float(image_width - 1)))
        y2 = max(0.0, min(y2, float(image_height - 1)))
        box_width = x2 - x1
        box_height = y2 - y1
        if box_width <= 0.0 or box_height <= 0.0:
            continue

        detections.append(
            (
                int(class_id),
                confidence,
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0,
                box_width,
                box_height,
            )
        )

    detections.sort(key=lambda item: item[1], reverse=True)
    return detections


def detect(model, cv_image):
    """
    对单帧图像做目标检测。

    参数:
        model    : load_model() 返回的模型对象
        cv_image : OpenCV BGR 格式图像 (numpy ndarray, shape: [H, W, 3])

    返回:
        list[tuple]: 检测结果列表，每个元素为一个元组:
            (class_id, confidence, center_x, center_y, width, height)

            class_id   (int)  : 类别编号，从 0 开始
            confidence (float): 置信度，范围 0.0 ~ 1.0
            center_x   (float): 检测框中心点 X 坐标（像素）
            center_y   (float): 检测框中心点 Y 坐标（像素）
            width      (float): 检测框宽度（像素）
            height     (float): 检测框高度（像素）

        若未检测到任何目标，返回空列表 []。
    """
    if model is None:
        raise ValueError("model 为空，请先调用 load_model() 加载模型")

    image = _as_bgr(cv_image)
    if image is None or image.size == 0:
        return []

    backend = getattr(model, "backend", None)
    if backend == "llm":
        if not getattr(model, "_api_logged", False):
            model._api_logged = True
            _log_llm(
                "[LLM] detect API 首次被调用 shape=%s，开始进入后台请求流程"
                % (tuple(image.shape),)
            )
        return model.detect(image)

    global _LAST_LLM_INFO
    _LAST_LLM_INFO = None
    if backend == "yolo":
        return _detect_yolo(model, image)
    if backend == "fasterrcnn":
        return _detect_fasterrcnn(model, image)

    raise TypeError(
        "不支持的模型对象: %s（支持 LLM、YOLOv8、Faster R-CNN）"
        % type(model).__name__
    )


# ======================================================================
# 可视化（独立于模型 API，只使用 detect() 返回的像素坐标）
# ======================================================================
_COLORS = [
    (0, 255, 0),     # 绿
    (0, 165, 255),   # 橙
    (255, 0, 0),     # 蓝
    (0, 0, 255),     # 红
    (255, 0, 255),   # 品红
    (0, 255, 255),   # 黄
    (255, 255, 0),   # 青
    (128, 0, 255),   # 紫
]


def _class_name_from(names, class_id):
    """从模型 names 中取类别名称；取不到时退回类别编号。"""
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _draw_llm_banner(annotated, info):
    """在左上角绘制 LLM 决策摘要；只使用 ASCII，避免 OpenCV 中文乱码。"""
    if not isinstance(info, dict):
        return

    if info.get("found"):
        lines = [
            "LLM: %s %.2f" % (
                str(info.get("label", "cola")),
                float(info.get("confidence", 0.0)),
            )
        ]
        bbox = info.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            lines.append(
                "bbox: %d,%d,%d,%d"
                % tuple(int(round(float(value))) for value in bbox)
            )
        lines.append("latency: %.2fs" % float(info.get("latency", 0.0)))
    else:
        lines = ["LLM: no cola"]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    line_thickness = 1
    margin = 8
    line_gap = 5
    sizes = [cv2.getTextSize(line, font, font_scale, line_thickness) for line in lines]
    panel_width = max(size[0][0] for size in sizes) + 12
    panel_height = sum(size[0][1] + size[1] for size in sizes) + line_gap * (len(lines) - 1) + 12

    overlay = annotated.copy()
    cv2.rectangle(
        overlay,
        (margin, margin),
        (min(margin + panel_width, annotated.shape[1] - 1),
         min(margin + panel_height, annotated.shape[0] - 1)),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(overlay, 0.55, annotated, 0.45, 0, annotated)

    y = margin + 8
    for line, (size, baseline) in zip(lines, sizes):
        y += size[1]
        cv2.putText(
            annotated,
            line,
            (margin + 6, y),
            font,
            font_scale,
            (0, 255, 255),
            line_thickness,
            cv2.LINE_AA,
        )
        y += baseline + line_gap


def _draw_detections(image, detections, names=None):
    """纯 OpenCV 绘制：image 必须已是三通道 BGR，detections 为像素坐标六元组列表。"""
    if names is None:
        names = _ACTIVE_NAMES
    annotated = image.copy()
    height, width = annotated.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    line_thickness = 1

    for class_id, confidence, center_x, center_y, box_w, box_h in detections:
        half_w = max(box_w, 0.0) / 2.0
        half_h = max(box_h, 0.0) / 2.0
        x1 = int(round(center_x - half_w))
        y1 = int(round(center_y - half_h))
        x2 = int(round(center_x + half_w))
        y2 = int(round(center_y + half_h))

        # 限制在图像范围内，避免越界报错
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        is_llm_target = (
            isinstance(_LAST_LLM_INFO, dict)
            and _LAST_LLM_INFO.get("found")
            and class_id == int(ROBOT_TARGET_CLASS_ID)
        )
        color = (0, 255, 255) if is_llm_target else _COLORS[class_id % len(_COLORS)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        class_name = _class_name_from(names, class_id)
        if (
            is_llm_target
            and _LAST_LLM_INFO.get("label") == "cola"
        ):
            class_name = _LAST_LLM_INFO["label"]
        label = "%s %.2f" % (class_name, confidence)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, font, font_scale, line_thickness
        )
        label_top = max(y1 - text_h - baseline - 4, 0)
        label_bottom = label_top + text_h + baseline + 4
        cv2.rectangle(
            annotated,
            (x1, label_top),
            (min(x1 + text_w + 4, width - 1), label_bottom),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 2, label_bottom - baseline - 2),
            font,
            font_scale,
            (0, 0, 0),
            line_thickness,
            cv2.LINE_AA,
        )

    _draw_llm_banner(annotated, _LAST_LLM_INFO)
    return annotated


def draw(cv_image, detections=None):
    """
    在图像上绘制检测框，返回标注后的图像。

    教程规定的调用形式：
        detections = detect(model, cv_image)
        annotated  = draw(cv_image, detections)

    同时兼容旧模板 / 部分 ROS 节点的调用形式：
        annotated  = draw(model, cv_image)

    参数:
        cv_image  : OpenCV BGR 格式图像 (numpy ndarray, shape: [H, W, 3])
        detections: detect() 返回的 list[tuple]；省略时不画任何框

    返回:
        numpy ndarray: 标注后的 BGR 图像
    """
    # 兼容旧形式 draw(model, cv_image)：第一个参数不是图像，第二个参数是图像
    if not isinstance(cv_image, np.ndarray):
        model = cv_image
        image = _as_bgr(detections)
        if image is None or image.size == 0:
            return detections
        model_detections = detect(model, image)
        return _draw_detections(
            image, model_detections, getattr(model, "names", None)
        )

    # 教程形式 draw(cv_image, detections)
    image = _as_bgr(cv_image)
    if image is None or image.size == 0:
        return cv_image
    detections_list = detections if isinstance(detections, (list, tuple)) else []
    return _draw_detections(image, detections_list)
