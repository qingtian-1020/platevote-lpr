# 候选模型多目标对比 · model_comparison.md

评估口径：
- 检测指标：`experiments/multiregion/scripts/eval_models.py`（Ultralytics val，IoU=0.5，conf=0.25）与 `baseline_eval.py`（原 detector，recall@IoU0.5，单图最佳匹配）。
- `dev210_bbox`：dev210 中有框的 165 张（含 11 张由 P3 人工裁剪元数据恢复的澳门/香港框）；`dev_c7`：31 张（AMVD 21 + 澳门 5 + 香港 5）；`test90_bbox_SEALED`：73 张（模型冻结后只测一次）。

| 模型 | 参数量 | dev210_bbox R@0.5 | dev_c7 R@0.5 | test90 R@0.5 | Precision (dev/C7/test) | mAP50 (dev/C7/test) | mAP50-95 (dev/C7/test) | P50 / P95 延迟 | 备注 |
|---|---:|---:|---:|---:|---|---|---|---|---|
| 原 Pose 基线 B（无重试） | 9.72M | 0.8909 (147/165) | 0.4839 (15/31) | 0.8356 (61/73) | — | — | — | 3.05 / 3.46 ms | 常规 3ms；C7 很弱 |
| 原 Pose 基线 C（允许重试） | 9.72M | 0.9394 (155/165) | 0.7419 (23/31) | 0.9178 (67/73) | — | — | — | 3.12 / 59.8 ms | 重试尾延迟 ~60ms |
| **E2 YOLO11n Detect + AdaptivePlateDetector** | **2.60M** | **0.9697 (160/165)** | **0.9032 (28/31)** | **0.9589 (70/73)** | **0.966 / 0.917 / 0.982** | **0.947 / 0.809 / 0.950–0.967** | **0.731 / 0.510 / 0.689–0.692** | **dev 8.63 / 25.17 ms；test 8.81 / 9.66 ms** | 冻结权重 `models/multiregion/yolo11n_multiregion_best.pt` |

## 多目标决策

1. **多地区召回**：E2+Adaptive 在 dev_c7 0.9032、test90 0.9589，均高于基线 B/C；唯一不足是 v289 定位错误与澳门夜间 v140 漏检。
2. **大陆车牌保持**：test90 中可评估的大陆样本（C1/C2/C3-CCPD/C5/C6 共 57 张）全部命中（100%），无退化；dev210 C1/C2/C5 召回 1.0、C3 0.9333、C6 0.9524。
3. **IoU≥0.5 比例**：与 R@0.5 同口径，dev 0.9697 / C7 0.9032 / test 0.9589。
4. **Precision / mAP**：域内 Precision 0.917–0.982，mAP50 0.809–0.967。
5. **延迟与显存**：640 单模型 P50 8.63–8.81 ms、P95 9.64–9.66 ms；45 张中仅 1 张触发 960 回退（P95 被抬高到 25ms 只在 dev210 含 C7 分布时）；训练峰值显存 4.5 GB；推理显存 <1.5 GB。相比原 B 3ms 快路径有约 2.8× 延迟退步（Ultralytics 通用 `predict` 无 CUDA Graph），但仍满足 P50≤10ms 目标；若接入旧 `_LetterboxBuffer`/CUDA Graph 预计可回到 3–5ms（列为后续）。
6. **错误候选框率**：dev210 中 10/165 张存在额外候选框（主要是多车牌/街景/遮挡），精确率指标仍 0.966；未见灾难性误检。
7. **计算量**：YOLO11n 参数 2.6M vs Pose 9.7M，模型体积 26.6MB vs 19.8MB（含优化器状态保存；纯权重约 5.6MB 级）。

## 选型结论

选择 **E2（yolo11n.pt → multiregion_v1 20 epoch, 640, batch32, AdamW lr0=0.001）+ AdaptivePlateDetector** 作为本阶段最优候选权重；不替换生产默认权重，仅提供新入口 `src/phase7_multiregion.py`，原 B/C 配置与 GUI 默认行为保持不变。