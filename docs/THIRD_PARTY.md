# 第三方组件与使用边界

本仓库的原创代码主要是 `student_detector.py`；检测结果的后续使用由外部运行环境负责。以下组件由外部提供，使用时需遵守各自的许可证。

| 组件 | 用途 | 许可证/来源 |
| :--- | :--- | :--- |
| Ultralytics YOLOv8 | YOLOv8n 模型训练与推理 | AGPL-3.0，https://github.com/ultralytics/ultralytics |
| TorchVision Faster R-CNN | ResNet-50 + FPN 两阶段检测 | BSD-3-Clause，https://github.com/pytorch/vision |
| PyTorch | 张量计算与模型运行 | BSD-3-Clause，https://pytorch.org |
| OpenCV | BGR/RGB 转换、绘制和基础视觉处理 | Apache-2.0，https://opencv.org |
| ROS 1 `cv_bridge` / `vision_msgs` / `sensor_msgs` | ROS 图像和检测消息 | ROS 社区许可证，随 ROS 发行版安装 |

补充说明：

- 模型权重和训练数据集没有随仓库提交；
- 仓库不附带单独的开放源代码许可证，机器人平台代码的版权归原提供方；
- 如果要把本项目用于公开部署，需要自行确认上述第三方组件的许可证和机器人平台授权。
