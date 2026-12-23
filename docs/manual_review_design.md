# 人工复核逻辑与 GUI 设计说明

对应实现文件：

- `src/review_policy.py`：风险评分、P0–P3 分流、原因分类码、输入校验、字符差异与审计事件构造
- `gui/records.py`：`HistoryRecord` 三层状态、复核决定/撤销/恢复 AI/重新复核、审计日志、统计与 JSON 导出
- `gui/review_center.py`：独立「人工复核中心」工作台（四视图、确认区、风险队列、统计、快捷键）
- `gui/main.py`：主界面状态兼容、顶栏入口「人工复核中心」、快捷确认与 record.json/审计落盘
- `docs/manual_review_design.md`：本说明

---

## 1. 截图案例暴露的问题（v298_c7_hkmacao_foreign.jpg）

原实现只有「识别成功 / 待复核 / 失败 / 已复核」四分法，复核只是主界面里的一个号码输入框，因此出现：

1. **检测框明显错位/疑似误检时仍按普通“待复核”处理**
   - v298 的 YOLO-Pose 检测未成功，结果来自 `detection_fallback_mode = recognition_scan` 的滑窗粗扫，检测框 `[0, 391, 775, 617]` 覆盖车头而非真实车牌，检测置信度只有 0.600。
   - 旧逻辑没有“疑似误检/检测框错误”的硬触发，也没有 P0 紧急队列，排错序时会被普通待复核淹没。
2. **状态语义混淆**
   - 旧 `review_state` 只有 `none / pending / failed / reviewed`，无法区分“自动失败”“人工无法确认”“人工补录成功”“转交高级复核”；最终状态直接把 `reviewed` 覆盖到 `success/warning/failed` 上。
3. **缺少风险分、复核原因与审计历史**
   - 界面只显示检测/识别/可信度三项评分，无法看出“为什么需要复核”，也不能按原因统计；人工修改只有最终值，没有 before/after、操作人、字符级变化和撤销记录。
4. **缺少多视图对照与专门工作台**
   - 检测错误时，右侧检测框、车牌裁剪图和透视矫正图显示的是车辆局部；旧界面无法同时对照原图、检测框、裁剪图、矫正图与增强前后对比，也不能旋转/调亮度对比度辅助观察。
5. **人工确认动作不完整**
   - 旧实现只有「确认修正」，没有「确认无误 / 人工补录 / 无法确认 / 转交高级复核 / 撤销 / 恢复 AI / 重新复核」，且 `failed + approved` 无法表达为人工补录。
6. **缺少质量统计与可追溯导出**
   - 没有修正率、自动准确率、最终准确率、平均复核耗时、未解决比例、原因分布；CSV/JSON 也没有风险分、优先级、复核人与追加历史。

---

## 2. 三层状态模型

`HistoryRecord`（`gui/records.py`）保留三个独立层次，互不覆盖：

| 字段 | 取值 | 含义 |
|---|---|---|
| `raw_status` | `success` / `warning` / `failed` | 自动识别原始状态，创建后只读 |
| `review_state` | `not_required` / `pending` / `in_progress` / `approved` / `rejected` / `escalated` | 人工复核流程状态 |
| `effective_status` | `confirmed` / `pending` / `unresolved` / `manual_entry` | 最终业务处理状态 |

映射规则（`effective_status` 属性）：

```text
success + not_required            -> confirmed
warning + pending / in_progress   -> pending
warning + approved                -> confirmed
failed  + pending / in_progress   -> pending
failed  + approved                -> manual_entry   （人工补录，raw_status 仍为 failed）
任意    + rejected / escalated    -> unresolved
```

- `approved` 表示人工已给出最终结论；`rejected` 表示无法确认（模糊/遮挡/信息不足）；`escalated` 表示转交高级复核。
- `auto_plate` 永不被人工修改；人工结果只写 `final_plate`。
- 旧版 `review_state` 值在 `normalize_review_state()` 中自动迁移：`none→not_required`、`reviewed→approved`、`failed→pending`。
- 主界面历史筛选通过 `display_state`（success/warning/failed/reviewed）保持旧视觉四分区；复核中心使用新的 `effective_label`（已确认/待处理/未解决/人工补录）。

---

## 3. 智能风险评分与复核分流

实现在 `src/review_policy.py::compute_review_assessment(data)`，输出：

```json
{
  "review_score": 85,
  "review_priority": "P0",
  "review_reasons": ["plate_detection_error", "low_detection", "low_trust", "geometry_risk"],
  "review_required": true,
  "sampled": false
}
```

### 3.1 硬触发项（不得被其他高分抵消）

| 条件 | 原因码 | 最低优先级 |
|---|---|---|
| `raw_status == failed` | `auto_failed` | P0 |
| 自动失败且无检测 | `empty_detection` | P0 |
| 矫正失败/无法有效矫正 | `invalid_rectification` | P0 |
| 自动结果为空或字符数异常（<2 或 >12） | `empty_or_abnormal_text` | P0 |
| 检测框面积/长宽比/边界异常（面积占比 >20%、宽 >92% 图宽、宽高比 <1.2 或 >7.5 等） | `false_detection` | P0 |
| 检测失败后使用 `recognition_scan` 滑窗兜底 | `plate_detection_error` | P0 |
| 地区不支持 | `unsupported_region` | P2 |
| 格式校验未通过 | `format_invalid` | P1 |
| 识别置信度 <0.65 或预警含“低置信度字符” | `low_recognition` | P1 |
| 检测置信度 <0.70（有检测置信度时） | `low_detection` | P1 |
| 预警含模糊/偏暗/过曝/夜间/雾 | `image_quality` | P2 |

### 3.2 加权风险分（0–100）

- 识别置信度风险、检测置信度风险、可信度风险、格式校验、地区支持、图像质量、几何质量、字符歧义分别加权；`crop_passthrough` 直通图会调整权重。
- 字符歧义：同时出现 `0/O`、`1/I`、`8/B`、`5/S`、`2/Z` 等易混对，或出现大陆规则不使用的字母 `O/I`。
- 阈值：`0–19` 自动通过（但 P3 抽样除外）、`20–49` P2 普通复核、`50–79` P1 高风险、`80–100` P0 紧急；`raw_status=warning/failed` 至少进入 P2/P0。
- P3 抽样：对自动通过项按 `sha1(filename)` 稳定抽取 10%，避免只复核 AI 自认为有问题的图片。

> 风险分不是识别置信度；阈值/权重仍需用标注数据校准，这里先提供可解释的规则基线。v298 当前会得到 `P0`，原因包含 `plate_detection_error / low_detection / low_trust / geometry_risk`。

---

## 4. 复核操作与审计

### 4.1 提交流程（`HistoryRecord.submit_review`）

- `confirm`：确认无误；要求 `raw_status != failed` 且最终号码与自动号码一致。
- `correct`：确认修正；校验输入（非空、仅允许中文省份简称/字母/数字、长度 2–16），按地区给警告而不给外国车牌强套大陆规则。
- `manual_entry`：仅自动失败记录人工补录；`raw_status` 保持 `failed`，`effective_status=manual_entry`。
- `reject`：无法确认（模糊/遮挡等）→ `rejected / unresolved`。
- `escalate`：转交高级复核 → `escalated / unresolved`。
- 提交前调用 `validate_review_plate_input()`：非法字符/空号码直接拒绝；地区规则不符只提示警告，避免误拒外国/港澳车牌。

### 4.2 审计事件（不可覆盖）

每次操作向 `review_history` 追加事件：

```json
{
  "event_id": "uuid",
  "record_id": "R0001",
  "before_plate": "G626",
  "after_plate": "TN21BC6225",
  "action": "correct",
  "changed_chars": [{"position": 1, "before": "G", "after": "T"}],
  "reason_code": "character_misrecognition",
  "reason_note": "",
  "reviewer_id": "本地复核员",
  "review_time": "2026-12-23T...+08:00",
  "previous_event_id": "...",
  "before_state": "in_progress",
  "before_effective": "pending",
  "before_corrected": false
}
```

- 追加写入 `results/review_audit/review_history.jsonl`（`append_review_audit`，flush + fsync）。
- `undo_last_review()` 不删除旧事件，而是新增 `action=revert` 事件并恢复上一事件前的号码/状态。
- `restore_auto_result()` 追加 `restore_auto` 事件，恢复 `auto_plate`。
- `reopen_review(reason_note)` 要求必填原因，追加 `reopen` 事件并把任务重新置为 `in_progress`。
- 主界面保存过的记录会同步更新其 `record.json`。

### 4.3 原因分类码

`character_misrecognition / plate_detection_error / perspective_error / image_blur / low_light / occlusion / unsupported_region / foreign_plate / false_detection / other`；另有系统原因 `auto_failed / empty_detection / invalid_rectification / empty_or_abnormal_text / low_recognition / low_detection / low_trust / format_invalid / character_ambiguity / image_quality / geometry_risk / sampling / manual_rejected / manual_escalated`，展示名称集中在 `REVIEW_REASON_LABELS`。

---

## 5. 人工复核中心 GUI

入口：主窗口顶栏「人工复核中心」（`MainWindow.open_review_center()`），弹出独立 `ReviewCenterWindow`（`gui/review_center.py`），与主窗口共享同一批 `HistoryRecord` 对象。

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 人工复核中心   [待复核 N][高风险 N][已完成 N][未解决 N] 复核员[本地复核员]   │
│ 导出复核JSON │ 导出复核CSV │ 关闭                                          │
├───────────────────────────────────────────────┬──────────────────────────────┤
│ 图像对照：隐藏检测框 放大/恢复 适应 旋转90°   │ 复核确认                     │
│ 亮度± 对比度± 重置视图                        │ #序号 文件名        [P0 徽章]│
│ ┌─────────────────────┬───────────────────┐   │ 自动识别：G626（只读）       │
│ │ 原始车辆图（可缩放/ │ 检测框图          │   │ 状态/置信度/地区/格式        │
│ │ 拖拽/叠加检测框）   │ 车牌裁剪图        │   │ 风险评分：85/100 · 优先级    │
│ │                     │ 透视矫正图        │   │ 风险原因：检测框错误；…      │
│ └─────────────────────┴───────────────────┘   │ [最终号码输入框]             │
│ 增强前后对比（左矫正 / 右增强）               │ [原因分类▼][复核说明]        │
│                                               │ [确认无误][确认修正][人工补录]│
│                                               │ [无法确认][转交高级][撤销]    │
│                                               │ [恢复AI结果][重新复核]        │
│                                               │ 复核历史表（追加事件）        │
│                                               │ 质量统计（准确率/修正率/耗时）│
├───────────────────────────────────────────────┴──────────────────────────────┤
│ 复核任务队列：待复核 P0 P1 P2 P3 已完成 未解决 全部                          │
│ 优先级│序号│文件名│自动号码│最终号码│处理状态/复核状态│风险分│复核原因     │
└──────────────────────────────────────────────────────────────────────────────┘
```

要点：

- **四视图 + 增强对比**：原始车辆图（`ImageCanvas`，滚轮缩放/拖拽/双击适应/检测框开关/旋转/亮度/对比度）、`DetectionView` 检测框图、`FitImageView` 车牌裁剪图与透视矫正图、`CompareView` 增强前后对比。
- **只读自动区**：自动号码、原始状态、检测/识别/可信度、风险分/优先级/原因全部只读展示。
- **过滤与排序**：默认「待复核」；队列按 `P0→P1→P2→P3`、风险分降序、序号排序；支持 P0–P3、已完成、未解决、全部筛选。
- **自动跳转**：提交后先追加审计日志并更新 `record.json`，持久化成功才跳到当前筛选队列的下一条；队列为空提示“当前筛选队列已完成”。保存失败完整回滚记录状态且不切换任务。
- **快捷键**：`Enter` 确认当前修改（号码改了→修正/补录，未改→确认无误）；`Ctrl+Enter` 确认无误；`←/→` 上/下一条；`Ctrl+Z` 撤销上次修改；`Ctrl+S` 保存当前复核；`Space` 放大/恢复；`Esc` 退出放大/恢复视图；输入框/下拉框获得焦点时不触发左右导航。
- **批量操作**：不提供“一键全部确认”；仅支持筛选、多选勾选后导出/逐条处理，批量确认必须经过逐条检查。

---

## 6. 质量统计、导出与持久化

`gui/records.py`：

- `review_statistics(records)`：待复核、高风险、已完成/已复核（通过/无法确认/升级）、人工修正数、修正率=修正数/已复核数（≠自动错误率）、未解决比例、平均复核耗时、原因分布、优先级分布；自动准确率/最终准确率来自 `compute_accuracy`（仅统计 `ground_truth.csv` 中 `label_level=reliable` 的已知真值）。
- CSV 在旧列后追加：`处理状态 / 复核状态码 / 风险评分 / 复核优先级 / 复核原因 / 复核说明 / 复核人 / 修正次数 / 复核历史数 / 复核耗时ms`。
- `export_review_json()` 按 `record_id` 输出 `auto_result`（只读）/`final_result`（可更新）/`review_history`（追加），临时文件 + `os.replace` 原子写入。
- 审计日志默认 `results/review_audit/review_history.jsonl`（JSONL 追加），多人协作可平滑迁移 SQLite。