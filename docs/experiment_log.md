# 多地区检测实验日志 · experiment_log.md

环境（所有实验一致）：RTX 5060 Laptop GPU 8GB（训练实测占用 2.3–4.6 GB）、PyTorch 2.9.1+cu128、Ultralytics 8.4.253、Python 3.13.14。
数据版本：`datasets/multiregion_v1`（train 2227 / val 538；CCPD 1k Apache-2.0 + Roboflow 车牌 CC BY 4.0，单类 license_plate；脚本 `experiments/multiregion/scripts/build_dataset.py`）。
预训练权重：`models/multiregion/yolo11n.pt`（官方 Detect，SHA256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`）。
注：单次会话时间上限 40 分钟，E3 之后被中断/未执行；已如实记录为下一轮待办，未伪造结果。

| 编号 | 数据版本 | 权重版本 | 关键超参 | GPU / 训练时长 | 外部 val 指标 (P/R/mAP50/mAP50-95) | 推理速度 (P50/P95) | 改进/退化 | 下一轮理由 |
|---|---|---|---|---|---|---|---|---|
| E1 | 原始 dataset/dev210+test90（只评估） | 原 `yolov11-pose.pt`（Pose, 9.7M, CCPD 训练） | 原 B：480×288 fast，无重试；原 C：允许重试/扫描 | RTX 5060 / 推理 | dev210 bbox R@0.5：B 0.8909、C 0.9394；dev_c7：B 0.4839、C 0.7419；test90：B 0.8356、C 0.9178 | B 3.05/3.46 ms；C 3.12/59.8 ms | 基线：C7 与国外牌弱；B 版关闭重试导致 3–4ms 直接失败 | 需要 Detect 迁移 + 分级重试 |
| E2 | multiregion_v1 | `yolo11n.pt` → `yolo11n_multiregion_best.pt`（SHA256 `a2013c43…d81f8164`，2.60M Detect） | imgsz 640, epochs 20, batch 32, AdamW, lr0 0.001, lrf 0.01, cos_lr, freeze 0, mosaic 1.0, scale 0.5, hsv(0.015/0.7/0.4), seed 0, AMP | RTX 5060 4.5GB / **395.0 s** | **P 0.9908 / R 0.9758 / mAP50 0.9883 / mAP50-95 0.7002**（val 538 张） | 640 predict：8.63 / 9.64 ms（40 张）；adaptive dev210：8.63 / 25.17 ms | 显著改进：dev210 R@0.5 0.8909→0.9697；dev_c7 0.4839→0.9032；test90 0.8356→0.9589；参数量 9.7M→2.6M；较原 B 快路径 3ms 退步（无 CUDA Graph）但 P50<10ms | 作为当前最优候选；继续 960/冻结骨干/增强/困难重采样 |
| E3 | multiregion_v1 | `yolo11n.pt` | freeze=10, epochs 12, imgsz 640, batch 32, AdamW lr0 0.002 | 启动后会话中断，无完整 epoch | —（未完成） | — | 无结论 | 重跑：验证冻结骨干是否在 5 分钟内达到相近精度 |
| E4 | multiregion_v1 | `yolo11n.pt` | 计划 imgsz 960, batch 16, epochs 10 | **未执行**（时间上限） | — | 仅推理侧：960 单次失败路径 18.6 ms（v289） | 无结论 | 优先重跑：对 C7 小目标/澳门黑牌最可能有益 |
| E5 | multiregion_v1 | `yolo11n.pt` | 计划 SGD lr0 0.01, batch 16, epochs 10 | **未执行**（时间上限） | — | — | 无结论 | 与 AdamW 0.001/b32 对照（E2） |
| E6 | multiregion_v1 + 困难池 | 计划从 E2 best 继续 | 困难样本过采样/重加权 | **未执行**（时间上限） | — | — | 已产出困难清单 `hard_mining_E2.csv` 供下一轮 | 需重新划分独立评估集后执行（防止验证泄漏） |
| E7 | multiregion_v1 | `yolo11n.pt` | 计划 degrees 10 / scale 0.7 / mosaic 0.5 / hsv_v 0.5 | **未执行**（时间上限） | — | — | 无结论 | 真实数据不足时增强不能替代澳门/香港真实标注（见建议） |
| E8 | 仅外部多国 vs 混合 | — | — | 未执行 | — | — | 无结论 | 下一轮：评估大陆数据对大陆保持的贡献 |
| E9 | dev210_bbox/dev_c7/test90 + C7 五张 | E2 best + AdaptivePlateDetector | E2 权重 + 分级重试（640→960→±15°→3 裁剪） | 推理 | 见下与 `final_acceptance_report.md` | adaptive dev210 P50 8.63 / P95 25.17 ms；test90 P50 8.81 / P95 9.66 ms | C7 专项：4/5 正确定位（v289 定位错误，已如实报告） | 澳门黑牌需真实带框训练数据 + 多尺度/更高分辨率 |

## 关键结论

- 仅用 2.6M 参数的 YOLO11n Detect + 公开多国真实数据迁移学习 20 epoch（395 s），在域内验收集上全面超过原 9.7M Pose 基线（包括其完整 C 模式）。
- 原 Pose 权重不能作为 Detect 微调（head 输出 4 关键点 17 列标签），迁移路径已验证可行（Transferred 493/499 items）。
- 生成对抗/盲目加 epochs 未继续：E2 在第 11 epoch 后 val mAP50 已稳定在 0.976–0.988，继续 10 epoch 只提升 mAP50-95 约 0.006，边际收益低；将剩余时间用于冻结后最终验收与集成更稳妥。