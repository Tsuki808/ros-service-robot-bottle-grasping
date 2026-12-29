# 验证记录与实验数据

本文件把可从训练日志、检测录像和终端截图中复核的上游检测结果集中列出。这里的“验证”指实验记录和代码静态检查，不等于重新在另一台设备上完成复现。

## 1. YOLOv8n 训练记录

训练命令与终端输出见 [`training/training_terminal_summary.txt`](../training/training_terminal_summary.txt)，训练参数见 [`training/config/args.yaml`](../training/config/args.yaml)。

| 项目 | 记录值 |
| :--- | ---: |
| 训练图像 | 90 |
| 验证图像 | 23 |
| 类别数 | 6 |
| 输入尺寸 | 640 × 640 |
| Batch size | 8 |
| Epochs | 100 |
| 优化器 | AdamW，lr0 = 0.001 |
| 最终验证 Precision | 0.961 |
| 最终验证 Recall | 0.981 |
| 最终验证 mAP50 | 0.991 |
| 最终验证 mAP50-95 | 0.848 |

训练曲线、混淆矩阵和验证集曲线位于 `training/figures/` 与 `training/metrics/`。

## 2. 检测记录

| 实验组 | 检测结果 | 说明 |
| :--- | :--- | :--- |
| YOLOv8n | 检测框显示 `cola`，录屏中可见单帧置信度 0.79 | 检测窗口与检测结果正常 |
| Faster R-CNN | 检测框显示 `cola`，录屏中可见单帧置信度 1.00 | 两阶段检测结果正常 |

说明：

- 界面中的 0.79、1.00 是单帧显示分数，不是整体准确率；
- 实验没有使用统一测试集，因此两种本地模型的对比只作功能验证；
- 本文件只记录检测输出，不记录或评价下游机器人运动。

## 3. gpt-6.2-sol 调试记录

| 阶段 | 记录现象 | 排查/处理 |
| :--- | :--- | :--- |
| API 连通性 | `status=200 bytes=541 elapsed=9.74s`，响应 JSON 可解析但 `found=false` | 网络和鉴权正常，继续检查提示词与图像输入 |
| 图像编码 | `original=1280x720 sent=960x540 jpeg_bytes=34303` | 缩放与 JPEG 编码正常 |
| 目标解析 | `label=cola conf=0.980 bbox=(627,456,695,719) latency=6.29s` | 模型返回有效目标框 |
| 类别映射 | 历史版本曾出现 `colo` / `cola` 不一致 | 已在仓库版本统一为 `cola` |
| 相机 UVC | `Failed to initialize device uvc_open path=2-3-2.2 failed, return res-6` | 检查 USB 连接并重启相机节点 |

## 4. 代码检查

在当前发布目录中执行过：

```bash
python -m py_compile ROS/src/student_detector.py
```

结果：通过。当前环境没有重新连接真实相机进行运行验证；检测样例来自原始录像截图。

## 5. 已知限制

- 模型权重、原始数据集和训练 checkpoint 不随仓库发布；
- gpt-6.2-sol 分支依赖外部网络服务，仓库只保留接口接入、缓存策略和脱敏后的调试结果；
- 公开仓库不包含带个人信息的实验报告源文件。
