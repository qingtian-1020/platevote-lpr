# 第五阶段工作包 A / B 验证报告

- 日期：2026-12-23
- 分支：`feat/round5-traceability`
- 基线：`main` HEAD 仍为 `9634d28 feat: improve plate region validation and correction`
- Git 状态：**未提交**；仅保留工作区修改与未跟踪产物
- 约束遵守：未修改模型权重、阈值、地区/格式规则、`test90`；未接入候选解码器；未触碰第四阶段旧文件

## 1. 工作包 A：GUI 与 Pipeline 契约修复

### 1.1 代码改动（未提交）

| 文件 | 修改内容 |
|---|---|
| `gui/records.py` | `CSV_FIELDS` 在原有 26 列后追加 19 个追踪字段（共 45 列，原列顺序不变）；新增 raw/最终 OCR、字符置信度、修复前后、postprocess、region_decision、plate_style、检测框、建议、save_consistency 等字段；新增 `format_repair_action`、`format_trace_summary`、`compare_record_result` |
| `gui/worker.py` | `failed_result()` 对齐 Pipeline 失败契约：补齐 raw、字符置信度、`confidence_source=none`、未知类型、unknown 地区决策、enhancement 默认结构等 |
| `gui/main.py` | 历史表第 3 列改为“原始OCR”并显示 `raw_plate_text`；结果卡新增追踪标签（raw → 自动号码、修复动作、地区决策、字符置信度）与完整 tooltip；失败页元信息不再显示为“—”而显示“未知 / 未知 / 不合法”；保存重跑后核对界面记录与落盘结果；sidecar 写入追踪字段 |
| `tests/test_gui_traceability.py` | 新增 7 项测试：CSV 列顺序契约、v240 修复追踪、v279 风险追踪、worker 失败契约、旧记录兼容、保存一致性比较、offscreen 真实窗口验证 |

### 1.2 测试与真实验证结果

- 全量测试：`484 passed, 8 warnings in 53.68s`（原 477 + 新增 7）；日志：`experiments/round5_work_package_a/pytest_round5.log`
- 真实 GUI/模型端到端脚本：`experiments/round5_work_package_a/verify_traceability.py`
  - 结果 JSON：`experiments/round5_work_package_a/traceability_results.json`（`all_passed=true`）
  - 日志：`experiments/round5_work_package_a/verify_traceability.log`
  - 49 项检查全部 PASS（包含历史表显示、追踪信息、CSV 导出、真实保存 sidecar 核对）
- 真实样本追踪：

| 样本 | 原始 OCR | 自动/最终号码 | 追踪结果 |
|---|---|---|---|
| v240 | `浙J1NC535` | `浙JNC535` | 删除 `1@2`，置信度 0.839；历史表显示原始 OCR；保存一致性 `consistent=true` |
| v279 | `皖D11UR14` | `皖D11R14` | 删除 `U@4`，置信度 0.4514；修复后 `region=mainland`，页面保留原始证据与地区升级提示 |
| v051 | `皖ABP090W` | `皖ABP090` | 删除 `W@7`，置信度 0.6468 |
| v196 | `皖A3TY756` | `皖ATY756` | 删除 `3@2`，置信度 0.6194 |
| v141 | — | — | 失败页元信息显示“类别：未知 · 地区：未知 · 格式校验：不合法”，追踪显示 unknown |

- CSV 导出：`experiments/round5_work_package_a/gui_records_traceability.csv`（5 行 × 45 列，表头与 `CSV_FIELDS` 一致）
- 真实截图（5 张）：`experiments/round5_work_package_a/gui_screens/`
  - `gui_v240_trace.png`
  - `gui_v279_risk.png`
  - `gui_v051_trace.png`
  - `gui_v196_trace.png`
  - `gui_v141_failed_meta.png`
- 真实保存 sidecar：`experiments/round5_work_package_a/gui_save/single_20261223_142026_01_v240_c6_challenge/record.json`（含 raw、postprocess、region_decision、save_consistency）

### 1.3 验收判断

工作包 A 的约定修复与真实验证已完成：原始 OCR 不再被修复结果覆盖，修复过程与地区决策可追溯，失败结果字段统一，保存后可核对界面与落盘一致性；原 477 项测试继续通过。

## 2. 工作包 B：R3-Independent 独立数据集准备

### 2.1 已创建产物

- 规范：`docs/round5_r3_independent_dataset_spec.md`
  - 目标：最低 360 张、推荐 600 张；划分 40% dev / 20% val / 40% test_final
  - 配额：大陆/香港/澳门/台湾/境外/unknown，普通 7 位/新能源小型/新能源大型/特殊车牌/多车牌，低照度/过曝/模糊/倾斜/遮挡/境外合法样式陷阱
  - 省份约束：单省建议 ≤25%、硬上限 ≤35%，至少覆盖 20 个省级简称
  - 标注字段、去重（SHA-256 + pHash）、`group_id` 分组隔离、冻结流程、G0–G5 对应关系
  - 新增指标“地区升级错误率（Region Upgrade Error Rate）”公式与统计口径
- Manifest 模板：`experiments/round5_work_package_b/manifest_template.csv`（19 个必需字段）
- 校验脚本：`experiments/round5_work_package_b/validate_r3_manifest.py`
  - 校验列完整性、划分比例、地区/类型/标签配额及 `test_final` 覆盖、省份多样性、SHA-256 重复、pHash 近重复、group 跨划分泄漏、图片路径与文件哈希
  - 支持 `--manifest/--image-root/--out/--tier` 与 `--self-test`

### 2.2 校验器验证结果

- 正向自检：生成 `experiments/round5_work_package_b/self_test_manifest_360.csv`（360 行合成夹具）
  - 结果：`passed=true`，`dev/val/test_final = 144/72/144`，全部地区/类型/标签/省份配额与 `test_final` 覆盖通过（1 条关于未覆盖部分省级简称的提醒）
  - 报告：`experiments/round5_work_package_b/self_test_report.json`
- 负向测试：确认可拦截重复 SHA-256、`group_id` 跨划分泄漏、单省占比 80.6% 超限（3 类错误均被检出）

### 2.3 当前状态与待办

- 当前状态：**规范与校验工具已就绪；真实独立样本尚未采集、标注和验收，test_final 尚未冻结**。
- 下一步：按配额采集/整理有授权的独立图片 → 填写 manifest → 运行校验脚本生成报告 → 评审并冻结 `r3-independent-v1.0`。
- 在 R3 数据冻结前，不基于现有 400 图继续调规则/阈值；工作包 C 保持离线研究，不接入生产。

## 3. 保留的工程约束核对

| 约束 | 状态 |
|---|---|
| 基准版本固定 `9634d28` | 已确认 HEAD 未移动 |
| 原始权重不修改 | 未修改 |
| `test90` 永久独立 | 未使用、未修改 |
| 477 项原测试 | 全部通过（总 484） |
| GUI 真实运行并保留截图 | 已完成，5 张截图 |
| R3 独立来源/标注 | 规范与校验工具就绪，样本待采集 |
| `candidate_decoder` 离线研究 | 未接入生产 |
| Git 每工作包独立分支、验收后合并 | 当前在 `feat/round5-traceability`，未提交、未合并 |
| 实验记录保留配置/指标/耗时 | 日志、JSON、CSV、截图均已落盘 |