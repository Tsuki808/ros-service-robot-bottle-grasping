# 媒体索引与溯源

README 和文档统一使用 ASCII 文件名，便于 GitHub 与跨平台访问。下表保留原始文件名、内容说明和处理方式；媒体只涉及上游检测。

## 一、预览 GIF

| 文件 | 来源 | 内容 | 处理 |
| :--- | :--- | :--- | :--- |
| `preview/preview_yolov8n_detection.gif` | `yolov8n运行视频.mp4` | YOLOv8n 检测窗口与目标框 | 480 px 宽、8 fps、8 s |
| `preview/preview_fasterrcnn_detection.gif` | `fasterrcnn运行视频.mp4` | Faster R-CNN 检测画面 | 480 px 宽、8 fps、8 s |

## 二、结构示意与流程图

| 文件 | 原始来源 | 内容 |
| :--- | :--- | :--- |
| `figures/01_yolov8n_structure.png` | 报告图 1 | YOLOv8n 单阶段检测结构 |
| `figures/02_fasterrcnn_structure.png` | 报告图 2 | Faster R-CNN（ResNet-50 + FPN）结构 |
| `figures/04_gpt62sol_pipeline.png` | 报告图 18（截到统一六元组为止） | gpt-6.2-sol 检测与解析流程 |

## 三、检测截图

| 文件 | 原始来源 | 内容 |
| :--- | :--- | :--- |
| `runtime/01_yolov8n_detection.png` | 报告图 11 | YOLOv8n 终端启动和检测画面 |
| `runtime/02_yolov8n_supplement.png` | 报告图 12 | YOLOv8n 检测补充关键帧 |
| `runtime/04_fasterrcnn_detection.png` | 报告图 14 | Faster R-CNN 终端和检测画面 |
| `runtime/05_fasterrcnn_supplement.png` | 报告图 15 | Faster R-CNN 检测补充关键帧 |

## 四、训练记录

| 文件 | 原始来源 | 内容 |
| :--- | :--- | :--- |
| `training/01_labelimg.png` | `图3_标注界面.png`（裁剪掉文件列表） | LabelImg 标注界面 |
| `training/03_loss_curves.png` | `图5_训练损失_验证损失_总损失.png` | 训练、验证和总损失曲线 |
| `training/04_val_map.png` | `图6_验证集mAP曲线.png` | 验证集 mAP 曲线 |
| `training/05_validation_suite.png` | `图6_验证集mAP_PR_混淆矩阵.png` | 验证集 PR 曲线与混淆矩阵 |

训练原始日志和 `results.csv` 位于 `training/`，绝对路径已替换为 `<dataset_root>` / `<training_output>`。

## 五、调试截图

| 文件 | 原始来源 | 内容 |
| :--- | :--- | :--- |
| `debug/01_uvc_init.jpg` | `调试图片2` | 相机 UVC 初始化失败 |
| `debug/02_calibration_warning.jpg` | `调试图片3` | 相机标定文件警告 |

> API 终端截图中包含内部地址，未放入公开仓库。

## 六、压缩视频

| 文件 | 原始文件 | 处理 |
| :--- | :--- | :--- |
| `video/yolov8n_detection.mp4` | `yolov8n运行视频.mp4` | 1280 px 宽、H.264、CRF 27、无音轨 |
| `video/fasterrcnn_detection.mp4` | `fasterrcnn运行视频.mp4` | 1280 px 宽、H.264、CRF 27、无音轨 |

对应的 `*_poster.jpg` 是从压缩视频第 2 秒截取的首帧图。
