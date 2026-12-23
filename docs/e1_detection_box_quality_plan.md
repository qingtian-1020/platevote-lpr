# E1 修改方案：检测框质量校验（仅第二阶段 E1）

> 状态：待评审。本方案只覆盖 E1，不修改裁剪图路由（E2）、不改变 `recognition_scan` 触发条件/耗时（E3）、不改 CTC 解码（E4）和地区分支选择（E5）；不修改 YOLOv11/LPRNet 权重和原始数据集。

## 1. 目标与已知证据

目标：在检测候选进入透视矫正/LPRNet 之前增加可解释的几何质量校验，重点解决 `recognition_scan` 仅凭识别置信度生成错误候选框的问题，同时不误伤正常车牌、不直接把 `recognition_scan` 功能删除。

已知 dev 证据（来自 `results/reports/phase1_baseline_diagnostics.json`）：

- 210 张整车图最终都有框，但其中 30 张来自 `recognition_scan`、19 张来自 YOLO 高分辨率/旋转重试、161 张来自 YOLO 快路径（含 low_conf）。
- `v298`：`recognition_scan` 候选 bbox `[0,391,775,617]`（1920×1080），面积占比 8.45%，左边界贴边，最终误识别 `G626`；YOLO 本身检测数为 0。
- `v229`：YOLO bbox `[337.4,505.8,425.9,538.4]`，面积占比 0.35%，IoU 0.232（GT 框更大）；框的几何比例本身正常，运行时不能使用 GT，E1 应将其标为**待复核/质量预警**而不是直接删除。
- `v265`：`high_res_960` bbox `[82.7,219.3,176.9,241.4]`，IoU 0.352，短边约 22 px；同样应保留并通过软预警标记风险。
- 30 个 `recognition_scan` 候选中，当前 dev 已验证正确的 `v262/v272/v275` bbox 均不贴边、面积占比在 0.94%–3.02%、长宽比约 4.5–5.4；`v298` 面积 8.45% 且贴左边，`v295` 面积 11.9% 且贴左边。
- 154 张有 GT bbox 的整车图：轴对齐框长宽比 0.74–5.19、面积占比 0.3%–30%；其中 C2 倾斜车牌的轴对齐框长宽比可低至 0.75，不能用统一的高宽比下限直接拒绝 YOLO 框，必须优先使用角点四边形比例。
- 有效边界样本：`v075` 的车牌框贴左边界且识别正确（面积占比 21.2%），因此 YOLO 框贴单边不能直接拒绝；只有 `recognition_scan` 候选采用严格边界规则。

## 2. 修改范围与文件

计划改动：

1. 新增 `src/detection_quality.py`：纯函数质量评估模块，不依赖模型/数据库，方便单测与追溯。
   - `evaluate_detection_candidate(candidate, image_shape, *, source=None, other_candidates=None) -> dict`
   - 输出：`decision`（`accept` / `review` / `reject`）、`score`、`metrics`、`reasons`（规则 ID + 中文说明）、`source`。
   - 规则与阈值集中在本文件顶部，后续 E1 调参只改此处，并有明确注释依据。
2. `src/config.py`：如需要，仅增加 E1 质量阈值常量（不改现有检测阈值、不降低 `DET_CONF`）。
3. `src/detector.py`：给每个候选标注 `source`（`yolo_fast`、`low_conf`、`high_res_960`、`rotate_*`），保留所有原始候选（不再只留下排序后的一个最佳候选），供质量门和追溯使用；不改变检测模型/触发条件。
4. `src/pipeline.py`：
   - 对 YOLO 候选和 `recognition_scan` 候选统一调用质量评估；
   - 拒绝的候选不进入矫正/识别；没有可接受候选时走现有失败返回，并在结果中保留 `detection_candidates` 追溯；
   - 结果新增 `detection_quality` 汇总和 `detection_candidates` 明细；保留 `detections`（仅保留被接受候选）、`bbox`、`keypoints`、`detection_validation` 等旧字段，GUI 旧逻辑不受影响；
   - `_fail_result()` 补齐新字段默认值。
5. `tests/test_detection_quality.py`：规则单测 + v298/v229/v265 集成回归 + 正常车牌不误伤检查。
6. `docs/`：更新 E1 实现说明/指标记录（不修改第一阶段报告结论）。

不做：不删除 `_scan_plate_with_intl`；不修改它的滑窗搜索策略/耗时；不改 `DET_RETRY_*` 或 `DET_CONF`；不改 `is_plate_crop_image`/裁剪直通；不改 `_recognize_best`、CTC 解码、字符表、模型权重和数据集。

## 3. 质量规则设计

所有规则只判断候选框是否“像一块可矫正的车牌”，不把提高置信度当作解决方案。质量结果分三档：

- `accept`：无硬规则触发、无软预警，直接进入后续流程。
- `review`：无硬规则，但有软预警；保留并参与识别，同时写入 `warnings`/追溯，提醒人工复核（用于 v229/v265 这类几何正常但质量可疑的框）。
- `reject`：触发硬规则；不允许作为有效检测框进入识别。

### 3.1 字段与几何定义

- `bbox = [x1,y1,x2,y2]`，图像尺寸 `(H,W)`。
- 轴对齐框宽高比 `bbox_aspect = (x2-x1)/(y2-y1)`。
- 如果四角点有效，计算四边形长宽比 `quad_aspect = 长边均值 / 短边均值`；仅当 `poly_to_bbox >= 0.25` 且比例在合理范围时作为几何比例主指标（避免 C2 倾斜车牌轴对齐框接近正方形被误判，也避免退化角点导致误拒）。
- 面积占比 `area_ratio = bbox面积 / (H*W)`。
- 边界接触：`touchL/R/T/B` 为 bbox 与图像边界距离 ≤ 2 px；`clipped_sides` 计数；`outside_overflow` 为超出图像边界的像素比例。
- 位置：`center_x = (x1+x2)/2/W`，`center_y = (y1+y2)/2/H`。
- 角点一致性：`poly_area / bbox_area`；无有效角点时记录 `keypoints_missing`。

### 3.2 硬规则（触发即 `reject`）

| 规则 ID | 适用来源 | 条件（初版阈值） | 依据 | 潜在误伤与缓解 |
|---|---|---|---|---|
| `invalid_bbox` | 全部 | 非 4 元坐标、非有限数、宽或高 ≤ 0 | 无法构造有效矫正区域 | 无正常车牌应触发；单测覆盖 |
| `bbox_outside` | 全部 | 超出图像边界 > 图像边长 1% | 已无法完整裁剪 | 保留 1% 容差；轻微越界仅软预警 |
| `area_too_small` | 全部 | `area_ratio < 0.001` | 现有 `MIN_BBOX_AREA_RATIO`；dev 有 GT 框最小 0.3%，0.1% 以下几乎不可识别 | 极远小车牌可能被拒；用 `review` 阈值 0.4% 先提示，硬阈值保持现有口径 |
| `area_too_large` | YOLO | `area_ratio > 0.85`（`>0.35` 仅软预警 `high_area_margin`） | 与现有 `MAX_BBOX_AREA_RATIO=0.85` 对齐；dev 整车 GT 最大 30%，但被误路由的 P 类裁剪图/近景可超过 35%，E1 不应替 E2 拒绝它们 | 仅在 >85% 时硬拒；35% 以上提示复核 |
| `aspect_extreme` | YOLO | 有效四边形比例或轴对齐比例 `< 0.5` 或 `> 7.0` | dev 整车 GT 轴对齐 0.74–5.19；极端细条/扁条不是车牌 | 放宽边界避免误伤大倾角；中间区间只软预警 |
| `edge_clipped_multi` | YOLO | 贴边数 ≥ 2 或单边越界超出 1% | 两边界同时截断时车牌不完整 | `v075` 单边贴左仍保留，不触发硬拒 |
| `scan_touches_border` | `recognition_scan` | 任一图像边界接触（2 px 容差） | 30 个 scan 候选中正确 v262/v272/v275 均不贴边；v298 贴左边界 | 真正贴边车牌无法可靠矫正；拒绝后可通过人工复核处理，风险可接受 |
| `scan_area_out_of_range` | `recognition_scan` | `area_ratio < 0.0015` 或 `> 0.06` | 有效 scan 样本 v262/v272/v275 为 0.94%–3.02%；v298 为 8.45%，v295 为 11.9% | 近景大牌若 YOLO 漏检且被 scan 找回可能被拒；大牌正常情况下 YOLO 应能检出，且 E1 保留 trace，后续可用独立集再校阈值 |
| `scan_aspect_out_of_range` | `recognition_scan` | 轴对齐比例 `< 1.8` 或 `> 6.2` | scan 窗口按车牌长条搜索；有效 scan 约 4.5–5.4，留出余量 | 极端透视/倾斜 scan 候选可能被拒；拒绝后不产生错误识别，符合安全优先 |

### 3.3 软规则（触发 `review`，不阻断识别）

| 规则 ID | 条件 | 目的 / 风险 |
|---|---|---|
| `low_area_margin` | `0.001 ≤ area_ratio < 0.004` | 标记 v229（0.35%）这类小框；但 dev GT 最小 0.3%，所以只提示不拒 |
| `short_side` | `min(bbox宽, bbox高) < 24 px` | 标记 v265（高约 22 px）等低分辨率框；不误杀，仍允许识别 |
| `edge_touch_single` | YOLO 候选仅贴 1 条边 | v075 类有效贴边牌仅提示复核，不拒绝 |
| `aspect_unusual` | 四边形/轴对齐比例超出较宽正常区间（初版 1.7–5.2） | 提醒人工复核；倾斜牌轴对齐比例异常时优先看四边形比例 |
| `position_unusual` | 中心点 x 不在 [0.05,0.95] 或 y 不在 [0.08,0.95] | 位置异常提示；不直接拒绝边界附近合法牌 |
| `keypoints_missing` | 无有效四角点且来源非 scan | 提示透视矫正回退为 bbox 四角，降低几何可信度 |
| `keypoints_degenerate` | 四角点存在但 `poly_area/bbox_area < 0.25` | 仅软预警并使用 bbox 比例，避免误拒角点退化但 OCR 可用的倾斜牌（v083/v094） |
| `high_area_margin` | `0.35 < area_ratio ≤ 0.85` | 提示近景大牌/裁剪图区域，不阻断识别（保留 E2 范围） |
| `scan_uncorroborated` | `recognition_scan` 候选没有重叠的 YOLO 候选（通常都是） | 记录 scan 来源风险；不靠置信度，靠几何硬规则兜底 |
| `det_low_confidence` | 检测置信度低于现有 `DET_LOW_CONF` / `DET_WARN_MIN` | 仅提示，不作为硬门槛（满足“不要仅靠提高置信度阈值”） |

### 3.4 候选框重叠与排序

- 每个候选保存原始 `source`、`bbox`、`confidence`、`quality`。
- 候选之间计算 IoU（轴对齐 bbox）；若两个候选 IoU ≥ 0.6，视为同一位置重复候选，优先保留：
  1. 非拒绝的 YOLO 来源优先于 `recognition_scan`（避免 scan 窗口覆盖已有 YOLO 几何/关键点）；
  2. 同来源时 `decision` 为 `accept` 优于 `review`；
  3. 同档时质量分高者优先，质量分相同再按原检测置信度排序。
- 若已有 YOLO 候选通过检查，`recognition_scan` 不会在正常流程中被触发；若 detector 保留了被拒绝的 YOLO 候选且 scan 候选与之 IoU ≥ 0.5，在 trace 中记录 `overlap_rejected_yolo`，但 scan 候选仍必须独立通过 scan 的严格几何门，不能因为“重叠”就自动放行。
- 保持既有“按 confidence 排序后取最佳”的效果：对正常通过 `accept` 的 YOLO 候选不做无依据重排，质量分只用于拒绝过滤、去重和 review 记录，避免改变现有正常样本排序。

## 4. 处理流程与追溯输出

1. Detector 返回全部候选（带 source），不再只保留一个最佳候选；对 YOLO 快路径/低阈值/高分辨率/旋转结果都打上来源。
2. Pipeline 对每个候选调用 `evaluate_detection_candidate`，结果写入：
   - `result["detection_candidates"]`：每个候选的 `source`、`bbox`、`confidence`、`decision`、`score`、`reasons`、`metrics`、是否选中；
   - `result["detection_quality"]`：`accepted/review/rejected` 计数、最终 decision、选中来源和拒绝原因汇总。
3. 过滤 `reject`，优先选择 `accept` 或 `review` 中质量分最高/原有顺序稳定的候选；若全部 `reject`：
   - 不调用透视矫正和 LPRNet；
   - 走 `_finalize_failed`，错误信息明确说明“检测候选框几何质量不合格”；
   - `plate_text` 保持空字符串，不把 `recognition_scan` 的 `scan_text` 作为最终结果；
   - `detection_candidates` 仍保留被拒绝的 bbox/source/reasons，供 GUI/人工复核和审计追溯。
4. 对 `review` 候选正常识别，并把质量预警追加到 `result["warnings"]`（不改变 `status` 判定以外的既有逻辑；`needs_review` 由现有校验流程按 warning 语义处理）。
5. 旧的 `result["detections"]` 只放被接受候选（保持外部调用兼容），`bbox/keypoints/detection_confidence/detection_validation` 语义不变；新增字段全部为增量字段。

## 5. 针对 v298 / v229 / v265 的预期行为

| 样本 | 当前 | E1 预期 |
|---|---|---|
| v298 | `recognition_scan` bbox `[0,391,775,617]`，识别 G626，warning | 命中 `scan_touches_border`、`scan_area_out_of_range`（8.45% > 6%）→ `reject`；不进入识别，最终 `failed`/无有效候选，`plate_text=""`；trace 保留 bbox/source/reasons |
| v229 | YOLO bbox，面积 0.35%，识别正确 `皖AFF945` | 通过硬规则，触发 `low_area_margin` → `review`；继续识别，文本保持 `皖AFF945`，warnings/trace 含低面积预警 |
| v265 | `high_res_960` bbox，短边约 22 px，IoU 0.352 | 通过硬规则，触发 `short_side` → `review`；继续识别，原结果不回归 |
| v272 / v275 | `recognition_scan`，正确识别外国牌 | 不贴边、面积/比例在 scan 接受区间 → 通过，识别结果保持 `TN21BC6225` / `MH12MR0613` |
| v075 | YOLO 框贴左边界但识别正确 | 仅 `edge_touch_single` 软预警，不拒绝，文本保持正确 |
| 154 张有 GT 框整车 | 检出率 100%（含兜底） | 目标：GT 有效框误拒 0；可接受 recall 不下降；v298 从“错误有框”变为“明确拒绝” |

## 6. 回归测试计划

新增 `tests/test_detection_quality.py`：

1. 纯函数单测（快，不加载模型）：
   - `v298` 的真实 bbox + `recognition_scan` → `reject`，reasons 包含边界贴边和面积超限；
   - `v229` 真实 bbox → `review`，不 reject；
   - `v265` 真实 bbox → `review`（short_side），不 reject；
   - 正常大陆框（C1/C2 倾斜、GT 比例）、`v075` 单边贴边、`v272/v275` 正常 scan 框 → 不 reject；
   - 非法/NaN/倒置框、双边界贴边、极端长宽比、超小/超大框 → reject；
   - 重叠候选去重与来源优先级、reasons/score 结构完整性。
2. 集成回归（`@slow`，复用已有 pipeline fixture 或 session 级加载）：
   - `v298`：最终无有效 bbox/plate_text，status=failed，trace 中出现 rejected 原因，不出现 G626；
   - `v229`：plate_text 保持 `皖AFF945`，decision=review，不丢框；
   - `v265`：bbox 保留，decision=review，输出不回归；
   - `v272/v275/v280`：仍走通且识别文本不变；
   - 运行现有 `test_core.py` / `test_intl_region.py` / `test_gui_traceability.py` / `test_review_center.py` 全量 pYtest，基线 507 passed 不减少。
3. 比较脚本/临时只读诊断（不写入数据集）：
   - 重跑 dev 280 张，对比 E1 前后：检测框是否有有效候选、GT 框误拒数、v298 状态、可靠 195 张整牌/字符准确率、耗时 P50/P95/mean；
   - 记录 `recognition_scan` 30 张中 accept/review/reject 数量和 v262/v272/v275 是否保持；test90 不参与本轮调参。

## 7. 风险、误伤控制与回滚

- **倾斜车牌误伤**：C2 轴对齐框可接近正方形；几何比例优先用 keypoints 四边形，硬阈值放宽到 [0.5, 7.0]，先用 154 张 GT 框回归确认误拒 0。
- **贴边合法牌误伤**：YOLO 单边贴边只给 `review`，不拒绝；只有 `recognition_scan` 使用严格贴边拒绝。
- **大牌 scan 候选误伤**：scan 只作为 YOLO 无候选时的最后兜底；面积上限 6% 的假设有 dev 有效 scan 样本支撑，但独立集尚未冻结，后续需用 R3 独立集复核；拒绝时保留 trace，不把错误结果直接放给用户。
- **v229 这类 IoU 低但几何正常的框**：运行时没有 GT，单靠几何规则无法判定 IoU 0.232；E1 通过低面积软预警和 trace 标记风险，不强行删除（避免误杀正确识别），IoU 改善留待后续候选对比实验。
- **结果兼容性**：只新增字段、不删除旧字段；若 GUI/历史 JSON 未识别新字段也不影响旧逻辑；`_fail_result` 默认值补齐避免 KeyError。
- **耗时**：质量评估是纯几何 O(候选数²)，候选通常 ≤10，预计单图 <1 ms；不改变 scan 触发条件，因此 E1 不会降低 `recognition_scan` 的 592 ms 耗时（E3 单独处理）；验收时单独报告 E1 的增量耗时。
- **回滚**：在 `feat/round5-traceability` 上单独提交 E1；不 amend 已有提交；如需回滚直接 revert 该提交即可，不动模型权重/数据集。

## 8. 验收口径

- 功能：`v298` 被拒绝且不再输出 G626；`v229/v265` 不被误删并保留质量预警；`v272/v275` 等正常 scan 结果保持；154 张有 GT 框整车图无因 E1 新增的误拒。
- 回归：全量 pytest 通过（基线 507 passed 不减）；相关旧测试不回归。
- 指标：输出优化前后检测有效候选数、GT 框误拒数、误检/错误框（v298）、可靠集整牌准确率、字符准确率、P50/P95 耗时；说明 E1 不解决 E3 耗时问题。

## 9. 实施记录

最终实施参数与验证数据见 `docs/e1_detection_box_quality_result.md`。实施中依据 dev 回归证据校准了 4 处细节（硬面积上限 0.85、角点退化仅软预警、四边形比例使用条件、重叠去重来源优先），均已在本文档第 3 节同步更新。