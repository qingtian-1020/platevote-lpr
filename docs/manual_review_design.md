# 人工复核逻辑与 GUI 设计说明

对应实现文件：

- `gui/records.py`：复核状态模型、人工修正应用、修正前后比较、CSV/record.json 字段
- `gui/main.py`：可编辑号码框、确认修正按钮、提示条、历史表与状态筛选
- `src/plate_validator.py`：自动分流（success / warning / failed）与 `compare_correction`

---

## 1. 总体流程

```text
识别完成
  │
  ├─ status = success ──→ 自动通过：review_state = none
  ├─ status = warning ──→ 待复核：review_state = pending
  └─ status = failed  ──→ 失败：review_state = failed

人工在结果卡编辑号码 / 或失败时补录号码
  │
  └─ 点击「确认修正」或按 Enter
        │
        ├─ 号码变化 → review_state = reviewed，记录 changed_chars / review_time
        ├─ 号码未变且 raw_status = warning → 视为人工确认无误，review_state = reviewed
        └─ 号码未变且非 warning → 不改变复核状态
        │
        └─ 若原记录是待复核：自动跳到下一条待复核（末尾回绕）
```

## 2. 复核状态模型

`HistoryRecord`（`gui/records.py`）中与复核相关的字段：

| 字段 | 含义 |
|---|---|
| `raw_status` | 自动识别原始状态：`success` / `warning` / `failed` |
| `review_state` | 人工复核状态：`none` / `pending` / `failed` / `reviewed` |
| `auto_plate` | 自动识别号码（保留原始结果） |
| `final_plate` | 最终号码（人工修正后） |
| `corrected` | 是否发生人工修改 |
| `changed_chars` | 字符级修改明细，如 `皖→粤` |
| `correction_note` | 修正说明 |
| `review_time` | 复核时间（ISO 8601，含时区） |

状态派生逻辑：

```python
@property
def is_reviewed(self) -> bool:
    return self.review_state == "reviewed"

@property
def effective_status(self) -> str:
    if self.is_reviewed:
        return "reviewed"
    if self.raw_status in ("success", "warning", "failed"):
        return self.raw_status
    return "failed"

@property
def review_state_base(self) -> str:
    if self.raw_status == "success":
        return "none"
    if self.raw_status == "warning":
        return "pending"
    return "failed"
```

## 3. 应用人工修正

核心逻辑在 `HistoryRecord.apply_correction()`：

```python
def apply_correction(self, corrected_text: str, *, record_time: bool = True) -> dict:
    new_text = (corrected_text or "").strip()
    info = compare_texts(self.auto_plate, new_text)
    self.final_plate = new_text
    self.corrected = bool(info.get("corrected", False))
    self.changed_chars = list(info.get("changed_chars") or [])
    self.correction_note = str(info.get("note") or "")

    if self.corrected:
        # 人工修改号码 → 已复核
        self.review_state = "reviewed"
        self.review_time = now_iso()
    elif self.raw_status == "warning":
        # 号码未改但人工确认无误 → 同样视为已复核
        self.review_state = "reviewed"
        self.review_time = now_iso()
        self.correction_note = "人工复核确认无误（未修改号码）"
    else:
        # success 未修改 → 不改变状态；failed 未补录 → 仍失败
        self.review_state = self.review_state_base
        self.review_time = ""
    return info
```

修正比较 `compare_texts()` 优先调用 `src.plate_validator.compare_correction`，模块缺失时使用本地 `_fallback_compare`，统一返回：

```json
{"corrected": true, "changed_chars": ["皖→粤", "0→8"], "note": "人工修正：..."}
```

## 4. GUI 确认与自动跳转

`main.py` 中确认逻辑：

```python
def confirm_correction(self):
    if self._busy:
        return None
    record = self._current_record
    if record is None:
        return None
    new_text = self.plate_edit.text().strip()
    if not new_text:
        self._set_status("请输入车牌号码后再确认修正（空号码无法复核）。", level="warning")
        return None

    was_warning = record.effective_status == "warning"
    current_idx = self._records.index(record)
    info = record.apply_correction(new_text)
    self._present_record(record)
    self._tried_correction = True

    if record.is_reviewed:
        # 更新状态提示；若原为 warning，则自动跳到下一条待复核
        next_idx = self._next_pending_index_after(current_idx) if was_warning else None
        if next_idx is not None:
            self._select_record(next_idx)
        ...
    else:
        self._set_status("号码未发生变化，未标记为人工修正。", level="info")
    return info
```

下一条待复核查找（按历史顺序循环）：

```python
def _next_pending_index_after(self, current_index: int):
    total = len(self._records)
    for offset in range(1, total + 1):
        idx = (current_index + offset) % total
        if self._records[idx].effective_status == "warning":
            return idx
    return None
```

## 5. GUI 布局设计

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 顶栏：导入图片 │ 开始识别 │ 批量识别 │ 保存结果 │ 导出CSV │ 清空 │ 增强开关 │ 地区提示 │
├──────────────────────────────────────┬───────────────────────────────────────┤
│ 左侧：图片画布                       │ 右侧：识别结果卡片                    │
│  - 原图 / 检测框与角点               │  ┌ 状态徽章：成功 / 待复核 / 失败 / 已复核 │
│  - 缩放 / 适应 / 上一张 / 下一张     │  ├ 类别 · 地区 · 格式校验              │
│                                      │  ├ [ 可编辑车牌号码输入框 ] [确认修正] │
│ 车牌矫正图                          │  ├ 可信度条 / 识别置信度条 / 检测条   │
│ 增强前后对比                        │  ├ 追踪信息：原始OCR、修复前后、地区判定 │
│                                      │  ├ 提示条（失败/待复核/已复核/提示）   │
│                                      │  ├ 问题与预警列表                     │
│                                      │  └ 检测/透视/质量/增强/识别 耗时芯片   │
├──────────────────────────────────────┴───────────────────────────────────────┤
│ 底部：识别历史                                                               │
│ [全部 N] [成功 N] [待复核 N] [失败 N] [已复核 N]    正确率 XX%              │
│ ┌────┬──────────────┬──────────┬──────────┬──────┬────────┬──────┬──────┐  │
│ │序号│ 文件名       │ 最终号码 │ 原始OCR  │ 状态 │ 类别   │ 评分 │ 耗时 │  │
│ └────┴──────────────┴──────────┴──────────┴──────┴────────┴──────┴──────┘  │
│ 点击状态按钮筛选集合；点击任意行回看该记录                                   │
└──────────────────────────────────────────────────────────────────────────────┘
```

界面细节：

- 状态颜色：成功绿色、待复核琥珀色、失败红色、已复核蓝色。
- 号码输入框：`textChanged` 修改后给输入框设置 `modified` 属性，QSS 高亮“已修改未确认”。
- `确认修正` 按钮仅当「当前有记录 + 非忙碌 + 号码非空」时启用；失败记录补录号码后自动启用。
- `Enter` 等同于点击「确认修正」。
- 历史表状态按钮把相同状态记录筛到同一集合；顶部正确率只统计有可靠真值的记录，同时区分自动结果与复核后结果。
- 保存结果时写 `record.json`，包含 `auto_plate / final_plate / corrected / changed_chars / correction_note / review_state / review_time`；CSV 含「自动识别号码」「最终号码（人工修正后）」「是否人工修正」「复核状态」「复核时间」。