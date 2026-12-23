# E1 实施与验证报告：检测框质量校验

## 1. 实施范围

- 分支：`feat/round5-traceability`（基于 `267ce04` 之后实施）。
- 只实施 E1，不修改 YOLOv11/LPRNet 权重、原始数据集、检测阈值、裁剪图路由（E2）、`recognition_scan` 触发逻辑（E3）、CTC 解码（E4）和地区分支选择（E5）。
- 新增 `src/detection_quality.py`，在 `src/detector.py` 为候选标注来源并保留全部候选，在 `src/pipeline.py` 统一做质量校验并输出追溯字段。
- 结果新增字段（增量、向后兼容）：`detection_quality`、`detection_candidates`；`_fail_result()` 已补齐默认值。

## 2. 最终规则与实施校准

最终规则集见 `docs/e1_detection_box_quality_plan.md` 与 `src/detection_quality.py`。实施过程中根据 dev 回归证据做了 4 处必要校准：

1. **YOLO 硬面积上限保持 0.85**：计划初稿为 0.35，但 P5 中 `p098/p099/p100` 是被误路由到 YOLO 的裁剪图，检测框面积占比超过 35%；硬拒会直接降低 P5 整牌结果（`p100` 原本正确），且属于 E2 的职责。因此 >0.35 仅触发 `high_area_margin` 软预警，>0.85 才硬拒（与 `plate_validator.MAX_BBOX_AREA_RATIO` 一致）。
2. **角点退化仅软预警**：`v083/v094` 的 `poly_to_bbox≈0.04`，但 bbox 本身可用且 OCR 结果正确/可识别；若用退化四边形比例做硬拒会误伤 C2 正常车牌。现在 `keypoints_degenerate` 仅 `review`，并在 `poly_to_bbox < 0.25` 时回退到轴对齐 bbox 比例。
3. **四边形比例使用条件收紧**：仅当角点有效、`poly_to_bbox >= 0.25` 且 `quad_aspect` 在 `[0.2, 20]` 时使用四边形比例，避免 v083/v094 因角点退化触发 `aspect_extreme`。
4. **重叠候选来源优先级**：同一位置 IoU≥0.6 时，非拒绝的 YOLO 候选优先于 `recognition_scan`，避免 scan 窗口覆盖已有 YOLO 几何/关键点；同来源内再比较 accept/review、质量和置信度。

`recognition_scan` 功能保留：仍然在 YOLO 无检出时运行，只是候选框必须通过更严格的 scan 几何门（不贴边、面积占比 0.15%–6%、长宽比 1.8–6.2）。`v298` 被拒后不进入识别；`v272/v275` 等有效 scan 候选继续通过。

## 3. 测试结果

命令：

```powershell
$env:PYTHONPYCACHEPREFIX='D:\项目\数据结构-车牌识别\tools\pycache'
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m pytest -q
```

- 全量结果：**521 passed, 11 warnings**（原基线 507 passed + 新增 14 项 E1 测试）。
- 新增 `tests/test_detection_quality.py`：
  - 10 项纯函数规则测试：v298、v229、v265、v272/v275 正常 scan、倾斜四边形比例、单边贴边、高面积裁剪图仅 review、非法/越界/双边界/极端面积与比例、重叠候选 trace 与 YOLO 优先。
  - 4 项 Pipeline 集成回归：`v298`、`v229`、`v265`、`v272/v275/v280/v075`。

## 4. Dev 优化前后对比（280 张，`eval_split=dev`）

证据文件：
- 优化前：`results/reports/phase1_baseline_diagnostics.json`
- 优化后：`results/reports/phase2_e1_after_diagnostics.json`

### 4.1 检测准确性与误拒

| 指标 | 优化前 | E1 优化后 | 说明 |
|---|---:|---:|---|
| 整车有 GT bbox 样本 | 154 | 154 | 检测指标仅统计有 GT bbox 的整车图 |
| 任意检出率（有 GT bbox） | 100.00% | 100.00% | 无 GT 框误拒 |
| IoU≥0.3 | 99.35%（153/154） | 99.35%（153/154） | 不变 |
| IoU≥0.5 | 98.70%（152/154） | 98.70%（152/154） | 不变；仍为 v229、v265 |
| 整车有最终检测框 | 210/210 | 199/210 | 11 张被拒，全部为 `recognition_scan` 候选，且均无 GT bbox |
| 最终候选质量分布 | 无质量门 | accept 158 / review 41 / reject 11 | 按被选中候选统计 |
| 候选明细决策 | — | accept 162 / review 43 / reject 11 | 保留全部候选 trace |

被拒绝的 11 张整车样本（全部 `recognition_scan`）：

| 样本 | 类别 | 是否有可靠 GT 文本 | 优化前输出 | 拒绝原因（硬规则） |
|---|---|---|---|---|
| v121 | C3 | 无 | 皖A | `scan_area_out_of_range` |
| v122 | C3 | 无 | 皖A | `scan_area_out_of_range` |
| v138 | C3 | 有（MP2622） | T66（原本错误） | `scan_area_out_of_range` |
| v143 | C4 | 无 | 皖A3T | `scan_touches_border` |
| v146 | C4 | 无 | T5C | `scan_touches_border` + `scan_area_out_of_range` |
| v149 | C4 | 无 | T67BE | `scan_touches_border` + `scan_area_out_of_range` |
| v152 | C4 | 无 | WUU | `scan_touches_border` + `scan_area_out_of_range` |
| v155 | C4 | 无 | T5C | `scan_touches_border` + `scan_area_out_of_range` |
| v157 | C4 | 无 | MAAH | `scan_area_out_of_range` |
| v295 | C7 | 无 | K326 | `scan_touches_border` + `scan_area_out_of_range` |
| v298 | C7 | 无 | G626 | `scan_touches_border` + `scan_area_out_of_range` |

另有 2 张 P3 误路由裁剪图 `p056/p067` 的 scan 候选也被拒（均为原本错误输出）；`p098/p099/p100` 的 YOLO 坏框在面积上限校准后保留，未产生新的 P5 回归（仍留给 E2 处理错误路由）。总计 failed 从 0 变为 13（11 整车 + p056 + p067）。

### 4.2 v298 / v229 / v265 回归结果

| 样本 | 优化前 | E1 优化后 |
|---|---|---|
| v298 | `warning`，bbox `[0,391,775,617]`，输出 G626 | `failed`，bbox 为 None，`plate_text=""`，错误信息包含“候选框几何质量不合格”；`detection_candidates[0]` 保留 source=`recognition_scan`、reject 原因和原始 bbox，trace 中的 `scan_text=G626` 仅作追溯，不再作为最终结果 |
| v229 | bbox 保留，输出 皖AFF945 | bbox 保留，输出 皖AFF945；`decision=review`，soft 原因 `low_area_margin` |
| v265 | `high_res_960`，bbox 保留 | bbox 保留；`decision=review`，soft 原因 `short_side`（22.1 px） |
| v272 / v275 | scan 正确输出 TN21BC6225 / MH12MR0613 | 保持不变，仅增加分辨率/长宽比/scan 无佐证等软提醒 |
| v075 / v280 | 正常输出 | 输出与 bbox 保持不变（v075 仅 `edge_touch_single` 软预警） |

### 4.3 识别指标

| 范围 | 优化前整牌 | E1 后整牌 | 优化前字符准确率 | E1 后字符准确率 |
|---|---:|---:|---:|---:|
| 全部可靠 dev（195） | 161/195 = 82.56% | 161/195 = 82.56% | 95.02% | 94.84% |
| 整车可靠 dev（139） | 123/139 = 88.49% | 123/139 = 88.49% | 96.93% | 96.81% |
| 裁剪图可靠 dev（56） | 38/56 = 67.86% | 38/56 = 67.86% | 90.25% | 89.96% |

说明：整牌正确数完全不变。字符准确率下降 0.18 个百分点，不是正确样本被改错，而是 3 条原本识别错误的可靠样本（`v138: T66`、`p056: T2216`、`p067: 皖A`）现在被质量门拒绝为 `failed`，按失败样本字符准确率=0 计入后产生的统计效应；它们原本均不是整牌正确。分场景整牌准确率保持不变（C1 100%、C2 77.14%、C3 80%、C5 89.29%、C6 90.48%、C7 100%、P1 85.71%、P2 42.86%、P3 71.43%、P5 57.14%）。

### 4.4 推理耗时

| 指标（ms） | 优化前 | E1 优化后 | 差值 |
|---|---:|---:|---:|
| 平均检测耗时 | 77.43 | 75.36 | -2.07 |
| 平均端到端耗时 | 81.75 | 79.24 | -2.51 |
| P50 | 7.93 | 7.71 | -0.22 |
| P90 | 516.24 | 504.35 | -11.89 |
| P95 | 569.01 | 560.52 | -8.49 |
| P99 | 761.71 | 762.43 | +0.72 |
| 最大耗时 | 892.26 | 880.10 | -12.16 |
| `recognition_scan` 均值 | 592.48 | 579.20 | -13.28 |
| C4 均值 | 379.89 | 371.83 | -8.06 |

E1 质量评估为纯几何 O(候选数²) 计算，候选通常 ≤10，单图开销可忽略；端到端均值/P95 略降主要是因为 11 个被拒候选不再进入透视/增强/识别。**E1 不解决 scan 触发本身的高延迟**：`recognition_scan` 仍然要跑完滑窗才拒绝候选，均值仍约 579 ms，需由 E3 单独限制触发条件。

## 5. 剩余风险与后续

- 本轮只在 dev 280 张上验证；`R3-Independent` 独立集尚未冻结，scan 面积/边界阈值后续需在冻结独立集上复核，禁止再用 test90 调参。
- `v229/v265` 属于“几何比例正常但 IoU 偏低”，运行时没有 GT 无法硬判 IoU；E1 用 `review` 预警保留识别，IoU 改善留待后续候选对比或模型优化。
- `v138`（有 GT 文本但原 OCR 已错误）和 `p056/p067`（P3 误路由）被拒后 `failed` 数量增加；这是安全优先的预期行为，但 E2 仍需修复裁剪图路由，E3 仍需收敛 scan 延迟，E4/E5 继续处理识别解码与地区分支。
- 回滚方式：E1 单独提交，可直接 revert 该提交；不涉及权重/数据集回滚。