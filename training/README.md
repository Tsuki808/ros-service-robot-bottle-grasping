# YOLOv8n 训练记录

本目录保存自训练 YOLOv8n 的配置、终端日志、验证指标和少量样例图片。完整的 `images/`、`labels/` 数据集和 `weights/best.pt` 没有放入公开仓库，避免上传大体积训练数据和模型 checkpoint。

## 文件

| 文件/目录 | 内容 |
| :--- | :--- |
| `classes.txt` | 6 类名称 |
| `data.yaml` | 数据集配置 |
| `split_manifest.csv` | 113 张图像及 train/val 划分 |
| `prelabel_report.csv` | 预标注记录 |
| `training_terminal_summary.txt` | 训练终端完整记录（路径已脱敏） |
| `training_terminal_summary_short.txt` | 训练关键输出 |
| `config/args.yaml` | Ultralytics 训练参数 |
| `metrics/results.csv` | 逐 epoch 指标 |
| `metrics/results.png` | 训练结果总图 |
| `metrics/confusion_matrix.png` | 混淆矩阵 |
| `metrics/BoxPR_curve.png` | PR 曲线 |
| `figures/` | 报告使用的标注、终端和曲线截图 |
| `samples/` | 训练图像的少量样例 |

## 数据划分

| 项目 | 数值 |
| :--- | ---: |
| 总图像数 | 113 |
| 训练集 | 90 |
| 验证集 | 23 |
| 类别数 | 6 |

类别：`lays`、`water`、`cola`、`cookie`、`orange juice`、`sprite`。

## 训练参数

| 参数 | 值 |
| :--- | ---: |
| 基础模型 | `yolov8n.pt` |
| 输入尺寸 | 640 × 640 |
| Epochs | 100 |
| Batch size | 8 |
| 优化器 | AdamW |
| 初始学习率 | 0.001 |
| 数据增强 | Mosaic、HSV、随机翻转等 |

## 最终验证结果

| 指标 | 值 |
| :--- | ---: |
| Precision | 0.961 |
| Recall | 0.981 |
| mAP50 | 0.991 |
| mAP50-95 | 0.848 |

结果来自 `training_terminal_summary.txt` 的验证输出。验证集图像为 23 张，训练记录中共 26 个验证实例。

## 重新训练

本机环境中的训练入口为（路径按实际工作区修改）：

```bash
yolo detect train model=yolov8n.pt data=data.yaml epochs=100 imgsz=640 batch=8 device=0 workers=4 seed=42 project=runs name=yolov8n_ours
```

训练后把 `runs/yolov8n_ours/weights/best.pt` 重命名为 `yolov8n_ours.pt`，放入检测项目的模型目录即可。
