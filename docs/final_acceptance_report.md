# 最终验收报告（阶段 G/H）· final_acceptance_report.md

模型冻结时间：2026-12-24｜冻结权重：`models/multiregion/yolo11n_multiregion_best.pt`（SHA256 `a2013c438de98aafac78b6d7671b185614716cde780503d88ca61c41d81f8164`）
训练配置：YOLO11n Detect（官方 `yolo11n.pt` 迁移）→ `datasets/multiregion_v1`（train 2227 / val 538）→ imgsz 640, epochs 20, batch 32, AdamW lr0 0.001, lrf 0.01, cos_lr, freeze 0, seed 0, AMP；训练 395.0 s / RTX 5060 Laptop 8GB。
部署形态：新增 `src/adaptive_detector.py`（AdaptivePlateDetector）+ `src/phase7_multiregion.py`（AdaptiveProfilePipeline）；**未替换生产默认权重，未改动 B/C 配置与 GUI 默认行为**。

## 1. 验收结果总表（test90 封存后仅评估一次）

| 指标 | 目标 | 实测 | 是否达标 | 95% Wilson CI（小样本） |
|---|---|---|---|---:|
| C7 召回率（dev_c7，n=31） | ≥90% | **28/31 = 90.32%** | 达标 | [75.1%, 96.7%] |
| C7 召回率（test90，n=15） | ≥90% | **13/15 = 86.67%** | 未达标（差 0.5 张） | [62.1%, 96.3%] |
| C7 IoU≥0.5 比例（dev/test） | ≥90% | **90.32% / 86.67%** | dev 达标、test 未达标 | 同上 |
| 大陆车牌召回保持（test90 可评估 57 张：C1/C2/C3-CCPD/C5/C6；C4 无框不可评） | 相对基线下降 ≤1pp | **57/57 = 100%**（无大陆漏检；全部 3 个漏检属澳门样本 v140/v289/v290） | 达标 | — |
| 5 张专项样本正确定位（IoU≥0.5 且框正确） | 全部或明确报告 | **4/5（80%）**：v276 0.657、v278 0.947、v281 0.652、v287 0.666；**v289 定位错误（IoU 0.0），明确报告无法正确定位** | 部分达标，已如实报告 | [37.6%, 96.4%] |
| 常规快速路径延迟 | 尽量维持 10ms 级 | 640 单模型 **P50 8.63–8.81 ms，P95 9.64–9.66 ms**（test90/dev）；含 1 次 960 回退时 dev210 P95 25.17 ms | 达标（P50<10ms；但比原 B 3ms 慢约 2.8×） | — |
| 错误 OCR 不得伪装成功 | 禁止 | 接口保持 `status=warning/failed`；v287 检测成功但 OCR 输出「皖A9646J」为 `warning` 待复核，未计为成功 | 达标 | — |

## 2. 与原模型基线对比（同一验收集、同一口径）

| 集合 | 原 Pose B（无重试）R@0.5 | 原 Pose C（允许重试）R@0.5 | E2 + Adaptive R@0.5 |
|---|---:|---:|---:|
| dev210_bbox (n=165) | 0.8909 (147/165) | 0.9394 (155/165) | **0.9697 (160/165)** |
| dev_c7 (n=31) | 0.4839 (15/31) | 0.7419 (23/31) | **0.9032 (28/31)** |
| test90 (n=73) | 0.8356 (61/73) | 0.9178 (67/73) | **0.9589 (70/73)** |

Ultralytics val 口径（E2，conf 0.25）：dev210 P 0.9664 / R 0.9345 / mAP50 0.9469 / mAP50-95 0.7308；dev_c7 P 0.9174 / R 0.7353 / mAP50 0.8094 / mAP50-95 0.5102；test90 P 0.9819 / R 0.9452 / mAP50 0.9495（conf0.10: 0.9671）/ mAP50-95 0.6886。外部 val（538 张）P 0.9908 / R 0.9758 / mAP50 0.9883 / mAP50-95 0.7002。

延迟实测（RTX 5060 Laptop，40 张 warmup 后均值）：Ultralytics predict 640：P50 8.63 ms / P95 9.64 ms；AdaptivePlateDetector 全流程（含后处理/回退判断）：test90 P50 8.81 / P95 9.66 ms，dev210 P50 8.63 / P95 25.17 ms（165 张中 1 张触发 960 回退）；原 B：3.05 / 3.46 ms；原 C：3.12 / 59.8 ms。

## 3. 五张专项样本明细（test90，冻结后评估）

| 样本 | 参考文本 | 是否定位 | IoU | 置信度 | 触发层级 | 耗时 |
|---|---|---|---:|---:|---|---:|
| v276 | MH20EE7596 | 是 | 0.657 | 0.758 | fast_640 | 10.1 ms |
| v278 | CHIOOSE | 是 | 0.947 | 0.782 | fast_640 | 9.8 ms |
| v281 | MH14DX9937 | 是 | 0.652 | 0.789 | fast_640 | 9.4 ms |
| v287 | MT-22-10 | 是 | 0.666 | 0.668 | fast_640 | 9.2 ms |
| v289 | MQ-79-17 | **否（错框 531,130 小区域）** | 0.0 | 0.398 | high_res_960 | 18.6 ms |

集成冒烟（AdaptiveProfilePipeline，完整检测→透视→LPRNet）：v001 大陆蓝牌 `success 皖AM195A`；v282 澳门街景 `success AA5548`；v287 检测成功（conf 0.668）但 OCR 为 `warning 皖A9646J`（未伪装成功）；v289 仍 `failed`。原默认 B 流程回归检查：v001 `success`、v282 `success`、v287 `failed 3.6ms`，行为与升级前一致。

## 4. 未达标项与限制披露

1. **test90 C7 召回 86.67% < 90%**：3 个漏检/错检全部为澳门样本（v140 夜间、v289、v290），主因是训练数据没有许可明确的澳门黑牌带框真实样本；dev 达到 90.32% 但 test 未达标，不能宣称达标。
2. **v289 明确无法正确定位**：640/960/旋转/裁剪四级回退均无法给出正确框（960 给出错误小框 0.398）。不将其计为成功。
3. **常规延迟**：P50 8.6–8.8ms 满足 10ms 级，但比原 B 3ms 慢（通用 predict 未接 CUDA Graph）；P95 在低失败率集上 9.6ms，含回退时 25ms。
4. **E3–E8 多数未完成**：单次 40 分钟会话在 E3 中断；E4(960)/E5(SGD)/E6(困难重采样)/E7(增强)/E8(大陆混合消融) 列入下一轮，未编造结果。E3 首个 epoch 日志保留在 `experiments/multiregion/runs/E3_train.log`。
5. **数据规模**：C7 dev n=31、test n=15、专项 n=5，置信区间宽（见上表），不能外推为普遍能力。

## 5. 交付物清单

- 文档：`docs/multiregion_audit.md`、`docs/dataset_audit.md`、`docs/experiment_log.md`、`docs/model_comparison.md`、`docs/hard_example_mining.md`、`docs/final_acceptance_report.md`
- 数据：`datasets/multiregion_v1/data.yaml`、`experiments/multiregion/eval/*`、`experiments/multiregion/audit/*`（统计/基线/终评 JSON、困难挖掘 CSV）
- 权重：`models/multiregion/yolo11n.pt`（预训练 Detect，未改动原始 `models/yolov11-pose.pt`）、`models/multiregion/yolo11n_multiregion_best.pt`（本轮候选，SHA256 见上）
- 训练/评估脚本：`experiments/multiregion/scripts/{backup_manifest,build_dataset,build_eval_sets,train_runner,eval_models,baseline_eval,hard_mining,final_eval}.py`
- 集成代码：`src/adaptive_detector.py`、`src/phase7_multiregion.py`（新增，不改变默认入口）
- 原系统保护：备份清单 `experiments/multiregion/audit/backup_manifest.json` / `.sha256.txt`，原始权重/数据/B/C 配置未修改。