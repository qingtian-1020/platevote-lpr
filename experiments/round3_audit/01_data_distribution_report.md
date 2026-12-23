# 数据分布报告（第三阶段只读审计）

- 基准版本：`9634d28 feat: improve plate region validation and correction`（不做任何代码、阈值、权重、数据修改）
- 审计时间：2026-12-23
- 输出目录：`experiments/round3_audit/`
- 数据来源：`dataset/annotations/ground_truth.csv`（400 行）、`dataset/splits.json`、`tools/tmp/dev210_round2.json`、`tools/tmp/test90_round2.json`、真实图片文件 400 张
- 复现脚本：`experiments/round3_audit/audit.py`、`logits_feasibility.py`
- 原始统计：`data_distribution.json`、`leakage_audit.json`、`prediction_audit.json`

> 说明：本报告中的“车牌颜色/风格”分为两类：人工标注类目（仅车牌照片有 P1 蓝牌、P2 绿牌等类目）与模型预测 `plate_style.style`（车辆照片没有人工颜色标签，预测风格不能当作颜色真值）。所有结论来自实际文件/JSON 统计，不凭主观推断。

## 1. 数据集总体结构

| 类型 | 总数 | dev | test | blind | 备注 |
|---|---:|---:|---:|---:|---|
| 车辆照片 | 300 | 210 | 90 | 0 | 用于 pipeline 识别评估 |
| 车牌照片（裁剪图） | 100 | 70 | 0 | 30 | 本审计不运行 blind 预测 |
| 合计 | 400 | 280 | 90 | 30 | 400/400 文件存在 |

- 文本标签层级（`label_level`）：车辆照片 `reliable=202`、`weak=31`、`none=67`；车牌照片 `reliable=80`、`weak=20`。
- 地区/文本真值范围（`label_scope`）：

| `label_scope` | 车辆 dev | 车辆 test | 车辆合计 | 车牌 dev | 车牌 blind | 车牌合计 |
|---|---:|---:|---:|---:|---:|---:|
| `mainland_truth` | 133 | 57 | 190 | 42 | 18 | 60 |
| `hk_macau_truth` | 6 | 6 | 12 | 14 | 6 | 20 |
| `foreign_reference` | 21 | 10 | 31 | 14 | 6 | 20 |
| `none`（无文本真值） | 50 | 17 | 67 | 0 | 0 | 0 |

- 车辆照片按场景（同时也是当前可用的“图像质量/困难类型”分层）：

| 场景 | 含义 | 总数 | dev | test |
|---|---|---:|---:|---:|
| C1 | 正常光照、正面 | 50 | 35 | 15 |
| C2 | 不同角度、倾斜 | 50 | 35 | 15 |
| C3 | 夜间、暗光 | 40 | 28 | 12 |
| C4 | 雨天、雾天（全部 `none`） | 40 | 28 | 12 |
| C5 | 模糊、远距离 | 40 | 28 | 12 |
| C6 | 遮挡、反光 | 30 | 21 | 9 |
| C7 | 粤港澳及外国车辆 | 50 | 35 | 15 |

- 车辆照片来源：`CCPD=190`、`adverse=39`、`AMVD=31`、`DAWN=18`、`Macau=14`、`HK=8`；车牌照片来源：`CCPD=60`、`Macau=12`、`HK=8`、`AMVD=20`。
- 车牌照片类目：P1 蓝牌 30、P2 绿牌 20、P3 港澳 20、P4 外国 20、P5 模糊/反光/倾斜 10（dev/blind 分别为 21/9、14/6、14/6、14/6、7/3）。

## 2. 地区与车牌号分布：强省份偏斜

- 车辆 `mainland_truth` 中，dev 有 **117/133（87.97%）** 真值以 `皖` 开头，test 有 **51/57（89.47%）** 以 `皖` 开头。
- 模型输出同样被 `皖` 主导：dev 210 张预测首字符为 `皖` 的有 148 张（其中 49 张空文本）；test 90 张中 62 张。
- 在 dev 的 15 个大陆错误中，13 个预测以 `皖` 开头，其中 **5 个真值不是 `皖` 却被识别成 `皖`**：`v052`、`v060`、`v064`、`v087`、`v250`；test 的 9 个大陆错误中 2 个属于此类（`v089`、`v096`）。

结论：当前 `88.72%` 的 dev210 大陆整牌准确率高度集中在 `皖` 省份分布上，**不足以证明跨省份泛化能力**。下一阶段独立数据必须平衡省份，并把 CCPD vs 非 CCPD 分开报告（当前 190 张大陆真值全部来自 CCPD，预训练权重可能也见过 CCPD 同源分布，存在域内偏乐观风险）。

## 3. 车牌颜色/类型分布

### 3.1 人工标注（仅车牌照片 100 张）

- P1 蓝牌 30、P2 绿牌 20、P3 港澳 20、P4 外国 20、P5 模糊/反光/倾斜 10。
- 车辆照片没有人工颜色/类型真值，只有 `cat_code` 场景标签与 `plate_style` 模型预测；因此车辆颜色统计只能作为模型行为画像，不能作为真值分布。

### 3.2 模型预测 `plate_style.style`（车辆照片）

| 预测风格 | dev (n=210) | test (n=90) |
|---|---:|---:|
| blue | 123 | 52 |
| green | 2 | 0 |
| yellow | 9 | 0 |
| white | 9 | 7 |
| black | 0 | 1 |
| low_light | 8 | 4 |
| overexposed | 3 | 1 |
| conflict | 2 | 3 |
| unknown | 5 | 2 |
| none（无有效检测/无车牌文字） | 49 | 20 |

- 可用样式样本中 `plate_style.reliable=True`：dev 140/161，test 58/70；`conflict` dev 2、test 3。
- `plate_style` 中 `green` 仅 2 张、`yellow` 9 张、`black` 0 张（dev），说明当前车辆集的颜色/类型覆盖很窄，不能用于评估绿牌/黄牌/黑牌/特殊号牌的细粒度性能。

### 3.3 预测车牌类型（`plate_type`）

- dev：蓝牌 117、绿牌 4、黄牌 1、黑牌 13、白牌 1、外国车牌 16、8 位新能源 1、未知 57。
- test：蓝牌 46、绿牌 3、黑牌 5、外国车牌 9、8 位新能源 1、未知 26。

## 4. 图像质量与告警分布

当前没有人工逐图质量分数或统一质量真值标签；以下为场景分层与 pipeline 运行告警统计：

| 指标 | dev (210) | test (90) |
|---|---:|---:|
| 有“矫正车牌画质”相关 warning | 121 | 49 |
| 有“低置信度字符”warning | 19 | 11 |
| `plate_style.reliable=True` / 可用样式数 | 140 / 161 | 58 / 70 |
| 亮度（亮度可用的中位值） | 186.0 (n=161) | 200.0 (n=70) |
| 亮度 V<40 | 11 | 6 |
| 亮度 40≤V<100 | 20 | 6 |
| 亮度 100≤V<180 | 44 | 16 |
| 亮度 180≤V<245 | 83 | 39 |
| 亮度 V≥245 | 3 | 3 |
| 高光比例 >0.55 | 0 | 0 |

- 场景分层已覆盖：夜间/暗光 C3（40）、雨天/雾天 C4（40）、模糊/远距离 C5（40）、遮挡/反光 C6（30）；但 C4 全部没有文本真值（`none`），无法衡量该质量层的字符准确率。
- 告警只能说明规则触发了画质检查，不等于人工质量真值；且 15 个 dev 大陆错误全部带 warning（见错误报告），说明 warning 存在但没有阻断错误。

## 5. 标注质量与已知 caveat

`gt_caveat` 非空共 3 条，均不应在本轮擅自修改：

| id | split | 类型 | label_scope | caveat |
|---|---|---|---|---|
| v138 | dev | C3 / Macau | hk_macau_truth | `night_dashcam;low_confidence_manual;paired_plate=p061` |
| v140 | test | C3 / Macau | hk_macau_truth | `night_dashcam;low_confidence_manual;paired_plate=p062` |
| v260 | dev | C7 / AMVD | foreign_reference | `foreign_class_mislabeled_cn_green;true_text=闽AD00008;manual_recheck` |

- `foreign_reference` 是弱参考文本（弱标注），不能等同于严格逐字符真值；错误分析时必须与 `mainland_truth` 分开。
- `v260` 标注备注显示其类别与文本参考存在人工复核 caveat；本审计保留原始标注并在报告中显式标注。

## 6. 数据泄漏、重复与划分审计

| 检查项 | 结果 |
|---|---|
| 400 条标注对应 JPG 文件缺失 | 0 |
| 磁盘 `dataset/vehicles` + `dataset/plates` JPG 数 / 多余文件 | 400 / 0 |
| `splits.json` 与 `ground_truth.csv` 的 4 个 split 集合 | 完全一致（vehicles.dev/test、plates.dev/blind） |
| 全 400 张 SHA256 完全重复 | 0 组 |
| dHash 感知近重复（Hamming ≤6） | 2 对，均在 dev 内；**无跨 split 近重复** |
| `group_id` 跨 split | 6 组，均为 test 车辆 ↔ blind 车牌裁剪配对；**无 dev↔test group 重叠** |
| 非空 `plate_text_norm` 跨 split 重复 | 6 组，全部是上述 test↔blind 配对；**无 dev↔test 文本重叠** |
| 同 split 多行 group | 13 组（车辆+对应车牌裁剪；HK 街景同一视频 16 帧为 1 组） |
| 本地训练集与评测集重叠 | 仓库无本地训练 split；YOLOv11/LPRNet 为外部预训练权重，无法从本地文件核对训练集重叠（结构性风险，需在独立数据报告中披露） |

近重复明细：
- `v146`/`v155`（dev C4，距离 0）：均为低纹理雨/雾场景 `none` 图，文件字节不同、子类分别为 `DAWN 雨天` 与 `DAWN 雾天`；属于低信息图 dHash 碰撞，并非同一文件复制。
- `v296`/`v297`（dev C7，距离 4）：同一香港街景视频组 `hk:video_hk_cars` 的两个 `none` 帧，组内相关性，未跨 split。

同 split 相关性提示：
- `hk:video_hk_cars` 16 行（8 车辆帧 + 8 车牌裁剪）同在 dev；如果后续把这些样本当作独立样本，会高估香港视频帧的有效样本量。
- 车辆与其配对车牌裁剪放在同一 split（rf:03/12/14/19/20/21 etc.）是合理的分组隔离，但正式实验应继续按 `group_id` 分组，不随机拆分同一组。

## 7. 现有预测快照的一个工程事实

- `tools/tmp/dev210_round2.json` 由最终 `9634d28` 代码重跑：210/210 有 `region_decision`，`final_region` 与 `region` 不一致 0。
- `tools/tmp/test90_round2.json` 是冻结的早期保存结果：其中 20 条 failed 无 `region_decision`，`v279` 的追踪字段仍是修正前 `auto_style` 旧记录（当前代码已修复，dev210 追踪 0 缺失/0 不一致）。本审计对 test90 只使用其文本/地区/样式/后处理字段计算统计，不把其旧追踪字段当作当前代码缺陷；后续若需要全字段 test90 基线，应在新目录单独做一次只读评估且不用于调参。

## 8. 数据结论（为下一阶段提供的事实基础）

1. 评测池规模小（车辆 300 张，其中大陆可靠真值 190 张；test 90 张），且大陆真值 88%–89% 省份为 `皖`，颜色覆盖以蓝牌为主；统计置信区间有限，不能把 88.72% 外推为跨地区真实性能。
2. 质量分层（C2–C6）和 non-mainland 分层（C7）提供了困难样本，但 C4 无文本真值、非大陆弱参考样本仅 31 张（dev21/test10），且港澳车辆只有 12 张。
3. 现有数据划分无 dev↔test 重复/分组泄漏证据；但预训练权重与 CCPD 的同源风险无法在本地排除。
4. 下一阶段独立数据集必须补齐：跨省份大陆蓝/绿/黄牌、更多港澳/境外真值与弱参考、真实逐图质量标注、易被“删除修复”误导的 hard negative（非大陆但被识别成大陆 8 位文本），并按 group/source/time 隔离 dev/val/test。