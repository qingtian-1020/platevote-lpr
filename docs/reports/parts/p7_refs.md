## 参考文献

[1] Ultralytics. Ultralytics YOLO (YOLO11) 官方仓库与文档[EB/OL]. https://github.com/ultralytics/ultralytics（AGPL-3.0；本项目的 YOLOv11-Pose 权重与训练/推理代码来源）.

[2] Jocher G., Qiu J. Ultralytics YOLO: 目标检测与姿态估计统一框架[CP/OL]. 2023–2025. https://docs.ultralytics.com.

[3] Zherzdev S., Gruzdev A. LPRNet: License Plate Recognition via Deep Neural Networks[J/OL]. arXiv:1806.10447, 2018.

[4] Xu Z., Yang W., Meng A., Lu N., Huang H., Ying Y., Huang L. Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline[C]//Proceedings of the European Conference on Computer Vision (ECCV). 2018: 255–271.（CCPD 数据集）

[5] 澳门车牌 Roboflow 项目与 AMVD 车牌数据集（`andrewmvd/car-plate-detection`, Kaggle, CC0）[DB/OL]. 本项目数据来源与配额见 `docs/dataset_analysis.md` §1.1；AMVD 文本为人工辨读弱参考。

[6] DAWN 数据集（Kaggle `shuvoalok/dawn-dataset`, CC BY-NC-SA 4.0，非商用）[DB/OL]. 本项目仅用于雨雾场景的完成率/状态统计，不用于准确率结论。

[7] Harris C., Stephens M. A Combined Corner and Edge Detector[C]//Proceedings of the Alvey Vision Conference. 1988: 147–151.（透视变换与角点思想背景）

[8] OpenCV 开发团队. OpenCV: Open Source Computer Vision Library[CP/OL]. https://opencv.org（透视变换 `getPerspectiveTransform`/`warpPerspective`、CLAHE、高斯/中值去噪、非锐化掩模、BGR/RGB 转换等实现）.

[9] Zuiderveld K. Contrast Limited Adaptive Histogram Equalization (CLAHE)[C]//Graphics Gems IV. Academic Press, 1994: 474–485.

[10] Graves A., Fernández S., Gomez F., Schmidhuber J. Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks[C]//Proceedings of the 23rd International Conference on Machine Learning (ICML). 2006: 369–376.

[11] The Qt Company. PySide6: Qt for Python[CP/OL]. https://doc.qt.io/qtforpython-6/（LGPL-3.0；桌面端 GUI 框架）.

[12] Paszke A., Gross S., Massa F., et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library[C]//Advances in Neural Information Processing Systems 32 (NeurIPS). 2019: 8024–8035.

[13] McNemar Q. Note on the sampling error of the difference between correlated proportions or percentages[J]. Psychometrika, 1947, 12(2): 153–157.（配对二分类差异的精确检验，用于增强 A/B 与 BGR/RGB 消融）

[14] Wilson E. B. Probable Inference, the Law of Succession, and Statistical Inference[J]. Journal of the American Statistical Association, 1927, 22(158): 209–212.（整牌准确率 95% 置信区间）

[15] 本项目团队. 车牌识别工作流（用户需求原文，§十一–§十五）[Z]. 2026.（`车牌识别工作流.txt`）

[16] 本项目团队. docs/architecture_contract.md（全项目契约：pipeline 字段、创新模块、GUI、实验与写作口径）[Z]. 2026.

[17] 本项目团队. docs/repository_analysis.md（原仓库与权重静态分析）、docs/dataset_analysis.md（数据集核验）[Z]. 2026.

[18] 本项目团队. docs/innovation_spec.md（创新模块参数、阈值依据与对照实验口径）、docs/experiment_protocol.md（12 项实验协议与指标定义）[Z]. 2026.

[19] 本项目团队. docs/experiments.md（逐项实验结果）、docs/performance.md（性能与稳定性）[Z]. 2026.

[20] 本项目团队. THIRD_PARTY_LICENSES.md（第三方开源许可与合规说明）[Z]. 2026.

> 说明：正文中出现的 `docs/...` 文件均为本项目交付物；[1]–[14] 为模型、数据集、算法与工具链的公开来源，具体版本与许可见 `THIRD_PARTY_LICENSES.md`。本项目未重新训练模型，权重与上游训练/演示脚本的归属以原仓库及其许可证为准。
