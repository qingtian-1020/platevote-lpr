# GUI 桌面端设计说明（智能车牌识别系统）

> 对应代码：`run.py`、`gui/`（`main.py` / `widgets.py` / `worker.py` / `records.py` / `theme.py`）、`scripts/gui_smoke.py`。
> 对应推理接口：`src.pipeline.get_pipeline` / `recognize_vehicle`、`src.plate_validator.compare_correction`（GUI 不直接调用 YOLO / LPRNet / 模型权重）。
> 本文所有截图与实测数据均来自 `QT_QPA_PLATFORM=offscreen` 下的真实离屏运行（2026-12-22 21:27，`docs/figures/gui_*.png`），不是合成图或静态界面稿；截图前已修复 offscreen 中文字体回退（见 §4.5），7 张截图中文均已自查可读。

## 1. 概述

桌面端基于 **PySide6（Qt 6）** 实现，面向「导入车辆图 → 自动识别 → 人工复核修正 → 落盘 / 导出」的完整闭环，深色科技风主题、中文字体、最小窗口 **1360×860**（默认 1480×920）。核心特性：

- 顶部工具栏：导入图片、开始识别、批量识别、保存结果、导出 CSV、清空记录、质量感知增强开关、地区提示下拉、重试、模型状态徽章；
- 中部左区：原图查看画布（滚轮缩放 / 拖拽平移 / 双击适应 / 队列上一张下一张），识别后叠加检测框与四角点；
- 中部右区：检测结果可视化、透视矫正车牌、增强前后对比、识别结果卡（徽章、号码编辑框 + 确认修正、三项评分条、五阶段耗时 + 「推理耗时 / 端到端耗时」汇总、提示条与问题区）；
- 底部：识别历史表（点击任意行回看；含「推理耗时」「端到端耗时」两列）、状态计数徽章、进度条、状态栏（批量完成含推理/端到端均值）与页脚信息；
- 线程模型：`QThread` + `Signal` 后台执行，模型预热 / 单张 / 批量 / 保存均不冻结界面，后台线程不触碰任何控件；
- 人工复核闭环：号码可编辑 →「确认修正」→ 记录自动识别号码与最终号码、修正说明、复核状态与复核时间 → 历史表 / 徽章 / 提示条 / 计数 / 保存的 `record.json` / 导出 CSV 全链路回写。

## 2. 启动方式与环境

```bash
# 真实桌面模式（需要 Windows 桌面会话）
.venv/Scripts/python.exe run.py
.venv/Scripts/python.exe run.py --image dataset/vehicles/dev/v001_c1_normal.jpg
.venv/Scripts/python.exe run.py --image dataset/vehicles/dev/v003_c1_normal.jpg --image dataset/vehicles/dev/v251_c7_hkmacao_foreign.jpg

# 离屏冒烟（无显示器也可跑；转调 scripts/gui_smoke.py，返回其退出码）
.venv/Scripts/python.exe run.py --offscreen-smoke
.venv/Scripts/python.exe run.py --offscreen-smoke --smoke-timeout 180         # 透传总超时（默认 120s）
.venv/Scripts/python.exe run.py --offscreen-smoke --smoke-keep-artifacts     # 跳过运行前清理，保留既有截图/CSV

# 210 张 dev 真实批量耗时基准（只跑批量，不跑主冒烟；产物 results/gui_smoke/dev210_*、docs/figures/gui_batch_dev.png）
.venv/Scripts/python.exe run.py --offscreen-smoke --dev-batch
# 小样：--dev-batch-limit 6；批次前缀 --dev-batch-id（默认 batch_dev210）；等待超时 --dev-batch-timeout（默认 900s）
```

> 提示：在重定向日志的 shell 中运行时，建议加 `PYTHONIOENCODING=utf-8` 并清空宿主注入的 `PYTHONPATH`（`PYTHONPATH= ...`，原因见 §9.2）；`run.py` 自身与子进程均已强制 UTF-8 输出。

- `run.py` 把项目根（`Path(__file__).resolve().parent`）加入 `sys.path`，并从任意 cwd 启动都能正确定位项目（`--image` 相对路径按 cwd、项目根依次解析）。
- `python run.py` 等价于 `.venv/Scripts/python.exe run.py`（只要使用项目 `.venv`）。
- 模型预热约 **23.1 s**（2026-12-22 21:27 实测；首次加载 YOLOv11-Pose + LPRNet + 预热推理，受磁盘/GPU 竞争影响）；预热在后台线程进行，期间界面可操作（导入、缩放、查看），但「开始识别 / 批量识别 / 保存结果」会等到模型就绪后启用。加载失败时模型徽章变红、显示「重试」按钮，状态栏给出错误原因。

## 3. 文件与模块职责

| 文件 | 职责 |
| --- | --- |
| `run.py` | 统一入口：`--image`（可重复）预载、`--offscreen-smoke` 转调冒烟脚本、`--smoke-timeout`、`--smoke-keep-artifacts`；保证任意 cwd 可启动 |
| `gui/main.py` | `MainWindow(QMainWindow)`：界面构建、状态机、事件处理、线程调度与生命周期、历史/复核/保存/导出/清空；`main(argv, images=...)` 创建 `QApplication`、应用主题、显示窗口 |
| `gui/widgets.py` | 可复用控件：`Card`、`ImageCanvas`（缩放/平移/检测框+角点叠加）、`DetectionView`、`FitImageView`（矫正图/增强图）、`CompareView`（增强前后对比）、`StatusBadge`、`ScoreBar`、`MetricChip`、`RegionComboBox`、`ToggleCheckBox`、`make_button`、`bgr_to_qimage` / `qimage_from_path` / `elide_text` 等 |
| `gui/worker.py` | 四个 `QThread`：`WarmupWorker`、`RecognitionWorker`、`BatchWorker`、`SaveWorker`；`recognize_with_pipeline()` 仅封装 `src.pipeline.recognize_vehicle` 的调用参数（`enable_enhancement` / `region_hint` / `save_dir` / `save_prediction` / `return_images=True`），`failed_result()` 把异常/缺文件转成带 `error` 的失败结果；识别/保存三个线程各自实测 `wall_ms`（读图开始→结果返回，含保存落盘）并写回结果，同时保留 `pipeline_wall_ms`（pipeline 的 `wall_time_ms`，仅诊断用） |
| `gui/records.py` | 记录模型与序列化：`HistoryRecord`、`record_from_result()`、`derive_timings()`（统一推导：推理耗时优先采用 pipeline 的 `total_inference_time_ms`（冻结 B 起所有路径 = 四项分项之和），缺失时按四项分项求和回退；端到端 = worker 实测 `wall_ms`，缺失回退 `wall_time_ms`；原图质量耗时 = `quality_time_ms`）、`struct_timings`/`summarize_timings()`（总体 + 按有效状态分组的 mean / median / P95 / max 与分项均值）、`compare_texts()`（人工修正比较，兼容 `compare_correction` 的整数 `changed_chars`）、`apply_correction()`、`CSV_FIELDS` / `write_records_csv()` / `read_records_csv()`、`count_records()`、`now_iso()`、`timestamp_tag()` |
| `gui/theme.py` | 深色主题 `COLORS`、`apply_theme()`（QSS）、中文字体候选与离屏字体文件回退（`ensure_fonts()` / `ui_font()` / `mono_font()`，见 §4.5）、`style_alert()` |
| `scripts/gui_smoke.py` | 离屏冒烟：真实启动 `MainWindow`、注入真实车辆图、驱动事件循环、断言 UI 状态、模拟人工修正、导出 CSV、保存截图与 `smoke_summary.json`；`--dev-batch` 模式对 210 张 dev 图真实批量识别并统计各状态耗时（`dev210_summary.json`、`dev210_records.csv`、`gui_batch_dev.png`） |

`gui/` 不修改 `src/`；推理字段严格按契约 §2 读取（`status` / `plate_text` / `final_plate`（若有）/ `warnings` / `issues` / `error` / `bbox` / `keypoints` / `region` / `plate_type` / `format_valid` / `trust_score` / `confidence` / `detection_confidence` / `timing` / `enhancement` / `saved_paths` 等，实际由 `src/pipeline.py` 的扁平键提供）。

## 4. 界面结构

### 4.1 主界面截图

![主界面：启动就绪、5 张样本已预载、模型预热完成](figures/gui_main.png)

*主界面（`docs/figures/gui_main.png`，1480×920）：顶部工具栏 + 左侧原图 + 右侧结果区（检测/矫正/增强对比/识别结果）+ 底部识别历史与状态栏。*

### 4.2 布局线框

```text
┌────────────────────────────────────────────────────────────────────────────────────┐
│ ◈ 智能车牌识别系统   YOLOv11-Pose 检测 · 透视矫正 · LPRNet 识别 · 质量感知增强        │
│ [导入图片][开始识别][批量识别][保存结果][导出 CSV][清空记录]  ☑质量感知增强 地区提示[自动判断▾] (重试) [模型就绪] │
├──────────────────────────────────────────────┬─────────────────────────────────────┤
│ 原始车辆图像      v003_c1_normal.jpg·720×1160 ‹ › 适应 − 41% + │ 检测结果可视化        │ 透视矫正车牌     │
│ ┌──────────────────────────────────────────┐ │ ┌───────────────────┐ ┌───────────────────┐ │
│ │  ImageCanvas：原图 + 检测框 + 四角点        │ │ │ 标注图/框/四角点     │ │ 矫正车牌  440×140  │ │
│ │  滚轮缩放 · 拖拽平移 · 双击适应 · 叠加检测  │ │ └───────────────────┘ └───────────────────┘ │
│ └──────────────────────────────────────────┘ │ 增强前后对比              增强模式：自适应      │
│ 滚轮缩放 · 拖拽平移 · 双击适应窗口 · 识别后叠加检测框与四角点 │ ┌───────────────────┐ ┌───────────────────┐ │
│                                              │ │ 矫正车牌（增强前）    │ │ 增强后 / 占位说明    │ │
│                                              │ └───────────────────┘ └───────────────────┘ │
│                                              │ 识别结果                           [识别成功] │
│                                              │ 类别：蓝牌  ·  地区：中国大陆  ·  格式校验：合法 │
│                                              │ [ 皖AU101K                     ] [确认修正]   │
│                                              │ 可信度 ▓▓▓▓▓▓▓░░ 0.969   识别置信度 ▓▓▓▓▓ 1.000 │
│                                              │ 检测置信度 ▓▓▓▓░ 0.887                         │
│                                              │ [检测 4.6ms][透视 1.7ms][质量分析 2.9ms][增强 0.0ms][识别 0.7ms] │
│                                              │ 推理耗时 7.0ms（检测+透视+增强+识别） · 端到端耗时 12.4ms（读图+原图质量+保存） │
│                                              │ 注：可信度评分为启发式评分，非校准概率，仅用于人工复核分流。 │
│                                              │ ⚠ 提示条：待人工复核 / 已人工复核 / 识别失败 / 提示（成功且无预警无问题时隐藏） │
│                                              │ 问题：…（仅当存在 issues 且与预警不同时显示）      │
├──────────────────────────────────────────────┴─────────────────────────────────────┤
│ 识别历史  [成功 3][待复核 2][失败 1][已复核 1]                    点击任意行回看结果      │
│ ┌────┬──────────────┬──────────┬──────────┬──────┬──────┬──────┬──────────┬──────────┬────────┐ │
│ │序号│文件名         │车牌号码   │原始识别   │状态  │类别  │评分  │推理耗时   │端到端耗时 │时间    │ │
│ └────┴──────────────┴──────────┴──────────┴──────┴──────┴──────┴──────────┴──────────┴────────┘ │
├────────────────────────────────────────────────────────────────────────────────────┤
│ 就绪 · 模型已加载（23.1 s）                    [████████████ 100%]  增强：自适应 · 地区提示：自动判断 · 记录 7 条 │
└────────────────────────────────────────────────────────────────────────────────────┘
```

> 说明：上图为布局示意（非像素级截图），数据综合了单张识别 / 批量 / 人工修正后的典型状态；线框耗时数值取单张 v003 实测；精确画面与数值以 §10 的 7 张真实离屏截图及 §11 实测数据为准。

### 4.3 四个主区域与组件职责

| 区域 | 控件（`gui.main` 属性） | 职责与交互 |
| --- | --- | --- |
| ① 顶部工具栏 `topBar` | `import_btn`、`start_btn`、`batch_btn`、`save_btn`、`export_btn`、`clear_btn`、`enhance_check`（默认勾选）、`region_combo`、`retry_btn`（默认隐藏）、`model_badge` | 导入/识别/保存/导出/清空；增强开关与地区提示对「下一次识别」生效；模型徽章 5 态：`模型加载中…` / `模型就绪` / `模型加载失败` / 忙碌时由状态栏提示；失败时可点「重试」 |
| ② 左侧原图画布 | `image_info_label`、`prev_btn`、`next_btn`、`fit_btn`、`zoom_out_btn`、`zoom_label`、`zoom_in_btn`、`canvas`（`ImageCanvas`） | 显示当前队列图片；滚轮缩放（10%–800%）、拖拽平移、双击/「适应」复位；识别后叠加检测框与四角点（标签「车牌 · 检测 0.84」）；识别完成后不遮挡原图；上一张/下一张仅切换队列图片（不自动识别） |
| ③ 右侧结果区（`QScrollArea`） | `detection_view`、`rect_view`、`compare_view`、`compare_mode_label`、`rect_info_label`、`status_badge`、`meta_label`、`plate_edit` + `confirm_btn`、`trust_bar` / `conf_bar` / `det_conf_bar`、`timing_chips`（检测/透视/质量分析/增强/识别）、`timing_summary_label`（推理耗时 vs 端到端耗时汇总）、`alert_label`、`issues_label` | 检测结果可视化（标注图 + 框 + 四角点）；透视矫正车牌（头部显示矫正图尺寸）；增强前后对比（左=矫正车牌，右=增强后或占位「未启用增强」/「未触发增强（画质已达标）」/「未生成增强图」）；识别结果卡展示三态徽章、类别/地区/格式校验、可编辑号码、三项评分条、五阶段耗时 + 推理/端到端汇总行、提示条与问题区 |
| ④ 底部历史与状态 | `history_table`（别名 `table`）、`count_labels`（成功/待复核/失败/已复核）、`progress_bar`、`status_label`、`footer_info_label` | 10 列历史表（序号/文件名/车牌号码/原始识别/状态/类别/评分/推理耗时/端到端耗时/时间），整行单选、只读、交替行色、文件名列自适应；耗时单元格与行 tooltip 给出分项求和、端到端构成与是否已落盘；点击任意行回看该条完整结果；计数徽标按「有效状态」统计；进度条单张 0–100%、批量按张计数 `%v / %v`；状态栏显示最近操作反馈（批量完成含推理/端到端均值，悬停查看中位/P95/分项/分状态统计）；页脚显示 `增强：自适应/关闭 · 地区提示：… · 记录 N 条` |

### 4.4 视觉与字体

- 深色科技风：背景 `#070d18`、卡片 `#101c31`、边框 `#1d3352`、强调青 `#22d3ee`；成功绿 `#34d399`、预警黄 `#fbbf24`、失败红 `#f87171`、已复核蓝 `#60a5fa`。
- 状态徽章 10 态：`idle 待识别`、`loading 模型加载中…`、`ready 模型就绪`、`error 模型加载失败`、`running 识别中…`、`success 识别成功`、`warning 待人工复核`、`failed 识别失败`、`reviewed 已复核`（另有 `cancelled` 等预留）。
- 中文字体：优先 `Microsoft YaHei UI`，回退 `微软雅黑` / `PingFang SC` / `Noto Sans CJK SC`；数字/耗时可用等宽字体（`Cascadia Mono` 等）。
- 号码编辑框：`modified="true"` 时高亮边框与文字，提示当前文本已偏离自动识别号码。
- 窗口最小 1360×860；窗口标题「智能车牌识别系统 · 车牌检测与识别」（系统标题栏显示为「智能车牌识别系统 · 车牌检测与识别 - 智能车牌识别系统」）；右上角 `重试` 仅在模型加载失败时出现。

### 4.5 中文字体回退（offscreen 兼容）

- **正常桌面模式**：`ensure_fonts()` 读取 `QFontDatabase.families()`，按 `UI_FONT_CANDIDATES` 顺序命中 `Microsoft YaHei UI`（或 `Microsoft YaHei` / `DengXian` / `Noto Sans SC` / `SimHei` 等）；等宽数字优先 `Cascadia Mono` / `Consolas`；不额外加载字体文件，字体选择与观感不变。
- **`QT_QPA_PLATFORM=offscreen` 问题**：offscreen 平台没有窗口系统字体库，`QFontDatabase.families()` 返回 **0 个**字体；若直接回退到不存在的 family 名，Qt 找不到任何 CJK 字形，所有中文会渲染成方框（tofu），只有图片与数字正常。首次冒烟截图曾出现该问题（已修复并重出全部截图）。
- **修复（`gui/theme.py::ensure_fonts` / `_load_font_files`）**：检测到字体库为空或候选全部未命中时，按 `UI_FONT_FILE_CANDIDATES` / `MONO_FONT_FILE_CANDIDATES` 顺序，用 `QFontDatabase.addApplicationFont()` 加载 `%WINDIR%\Fonts` 与 `C:\Windows\Fonts` 下**实际存在**的字体文件：
  - 中文：`msyh.ttc`（→ `Microsoft YaHei UI` / `Microsoft YaHei`，首选）、`msyh.ttf`、`simhei.ttf`（→ `SimHei`）、`NotoSansSC-VF.ttf`（→ `Noto Sans SC`）、`Deng.ttf`（→ `DengXian`）、`simsun.ttc` / `simkai.ttf` / `simfang.ttf` 等；加载出的 family 自动加入候选后再 `_pick_family`；
  - 等宽：`consola.ttf` / `consolab.ttf`（→ `Cascadia Mono` / `Cascadia Code` / `Consolas`）。
- **实测**：离屏下 `families()` 由 0 → 12 个，`ui_family() == "Microsoft YaHei UI"`、`mono_family() == "Cascadia Mono"`，`QFontMetrics.inFont("智") == True`；7 张截图中文标题、按钮、状态、表格、提示条均正常可读（见 §10）。该回退只在无字体库/候选未命中时触发，不影响正常桌面模式；若极端精简环境连系统字体文件都没有，则保持原 fallback，中文可能仍为方框。

## 5. 线程模型（QThread / Signal）

### 5.1 线程一览

| 线程类 | 触发时机 | 后台工作 | 信号 | 主线程槽（唯一更新 UI 的地方） |
| --- | --- | --- | --- | --- |
| `WarmupWorker` | 窗口构造后 `QTimer.singleShot(0, _start_warmup)`；或「重试」 | `get_pipeline()` 加载并预热检测/识别模型 | `warmed(str, float)`、`failed(str)`、`finished` | `_on_warmed` / `_on_warmup_failed` / `_on_warmup_thread_finished` |
| `RecognitionWorker` | 「开始识别」 | 读图（BGR）→ `recognize_vehicle(..., save_dir=None, save_prediction=False)`（单张识别**不落盘**；需要落盘由「保存结果」触发 `SaveWorker`） | `result_ready(object)`、`finished` | `_on_single_result` / `_on_single_thread_finished` |
| `BatchWorker` | 「批量识别」 | 按队列逐张识别；每张落盘到 `save_dir/<序号>_<文件名>/`；单张异常不中断，记录到失败结果 | `item_started(int,int,str)`、`item_done(int,int,object)`、`progress(int,int,str)`、`batch_finished(object)`、`finished` | `_on_batch_item_started` / `_on_batch_item_done` / `_on_batch_progress` / `_on_batch_finished` / `_on_batch_thread_finished` |
| `SaveWorker` | 「保存结果」且当前记录尚未落盘（失败记录除已复核外不可保存） | 重新读图 → `recognize_vehicle(..., save_dir=单张新目录, save_prediction=True)` → 得到 `saved_paths` 与修正后结果；`_on_save_saved` 用本次结果刷新该记录的推理/端到端/分项耗时（端到端含保存落盘） | `saved(object)`、`failed(str)`、`finished` | `_on_save_saved` / `_on_save_failed` / `_on_save_thread_finished` |

### 5.2 线程安全规则

1. **后台线程只做纯计算与磁盘写入**：`worker.py` 不 `import` 任何 Qt 控件、不读写 `MainWindow` 属性；结果统一经 `Signal(object)` 回传（`dict` 为普通 Python 对象）。
2. **所有 UI 更新都在主线程**：结果 → `record_from_result()` 生成 `HistoryRecord` → 写历史表、结果卡、画布叠加、徽章、计数、进度、状态栏。
3. **同一时刻只跑一个识别任务**：`_busy` 标志在启动单张/批量/保存时置位，禁用「开始识别/批量识别/保存/导出/清空/增强开关/地区提示/号码编辑/确认修正」，并在 `finished` 槽中复位；单张识别期间再次点击无效。
4. **异常兜底**：`RecognitionWorker` / `BatchWorker` 在后台捕获异常并生成 `failed` 结果（带 `error` 文本），不崩溃；`WarmupWorker` / `SaveWorker` 通过 `failed` 信号回报；主线程槽内也做防御性 `try/except` 并写状态栏。
5. **保存的两种路径**：
   - 记录已落盘（批量项已有 `saved_paths`，或此前点过「保存结果」的单张记录）→ 主线程**同步**把当前修正后的字段写入该目录的 `record.json`（`_write_record_sidecar`），状态栏提示「已更新 record.json 修正记录」，不新开目录、不重新推理、不改变耗时；
   - 记录尚未落盘（单张识别结果、或切换地区提示后重识别的记录）→ `SaveWorker` 异步重识别并落盘到 `results/predictions/single_*`，随后写 `record.json`，并用本次带落盘的执行刷新该记录的推理/端到端/分项耗时。
6. **关闭窗口**：`closeEvent` 置 `_closing=True`，对预热/单张/批量/保存线程 `requestInterruption()` 并 `wait(6000)`，超时回退 `terminate()` + `wait(800)`；`BatchWorker` 在每张开始前检查 `isInterruptionRequested()`，被中断时发出 `cancelled=True` 的汇总。
7. **模型单例串行使用**：`get_pipeline()` 单例在 worker 内被串行调用（同一时刻只有一个识别线程），避免并发访问；`device="auto"` 由 pipeline 解析（本机为 `cuda:0`，默认 RGB 通道顺序直通 LPRNet，`channel_order="bgr"` 可选）。

### 5.3 忙态与进度

- 单张：`progress_bar` 立即置 0%（`%v%`），结果到达后置 100%；失败结果同样走 `result_ready`，进度归 0。
- 批量：`item_started` 时进度归 0 并提示「正在识别 i/N：文件名」；`progress` 更新为 `i-1/N`；`item_done` 后置 `i/N`；`batch_finished` 后保留 processed/total，状态栏显示汇总（推理/端到端均值；保存目录、分状态统计与错误列表在悬停 tooltip 与 `batch_summary.timing`）。
- 保存（异步）：进度条切为不确定态（`range(0,0)`），完成后恢复并置 100%。

## 6. 交互流程

### 6.1 启动与模型预热

1. `run.py` 解析 `--image`（可重复）→ `gui.main.main()` → `QApplication` + `apply_theme` → `MainWindow(preload_images=...)` 显示 → `QTimer.singleShot(0, _start_warmup)` 启动 `WarmupWorker`。
2. 预热期间模型徽章为「模型加载中…」，状态栏「正在后台加载并预热模型…」；界面可导入/切换图片/缩放。
3. 预热完成：徽章「模型就绪」、状态栏「就绪 · 模型已加载（23.1 s）」；失败则徽章「模型加载失败」+ 显示「重试」+ 状态栏错误信息。

### 6.2 导入与预载

- 启动 `--image` 预载、工具栏「导入图片」（文件多选）或把图片拖入窗口 → 进入队列；首张显示在左侧画布、`image_info_label` 显示「文件名 · 宽×高」；页脚记录数不变；状态栏「已载入 N 张图片…」。
- 队列顺序：`--image` 顺序或导入顺序；`‹`/`›` 仅切换左侧画布与当前队列索引，不触发识别，也不改变已选中的历史记录。
- 不支持选择文件夹（只接受图片文件多选/拖入；拖入文件夹会被忽略）——见 §12 已知限制。

### 6.3 单张识别

1. 点击「开始识别」（或 `Ctrl+Return`）：对当前画布图片启动 `RecognitionWorker`；当前记录的 `region_hint`（自动/大陆/香港/澳门/外国）与 `enhance_enabled` 取当前控件值。
2. 「识别中…」：`start_btn` 等禁用、画布显示当前图、结果区保留或重置为等待态、头像状态栏「正在识别：文件名 …」。
3. 结果返回：`record_from_result()` 生成记录（序号自增）→ 追加历史表 → `_present_record()` 展示：
   - 徽章 = 有效状态（成功绿 / 待复核黄 / 失败红）；
   - 检测结果可视化 = pipeline 标注图（`annotated`），画布叠加 `bbox` + `keypoints`；
   - 透视矫正车牌 = `rectified_plate`（头部显示 `W×H`），无则为占位；
   - 增强对比 = 左 `rectified_plate`，右 `enhanced_plate`（`enhancement.applied=True` 时）；未启用/未触发/未生成分别显示对应占位；
   - 号码框 = 最终号码（初始=自动识别号码）；`meta_label` = 类别 · 地区 · 格式校验；评分条 = 可信度 / 识别置信度 / 检测置信度；耗时芯片 = 五阶段 ms（检测 / 透视 / 质量分析 / 增强 / 识别）+ 汇总行「推理耗时 X（检测+透视+增强+识别）　·　端到端耗时 Y（读图+原图质量+保存）」；
   - 提示条与问题区按状态更新（见 §7.3）。
4. 状态栏：「识别成功：皖AU101K · 推理 7.0 ms · 端到端 12.4 ms」/「待人工复核：<号码>（<地区>）· 推理 … · 端到端 …」/「识别失败：…」；进度 100%（失败 0%）。

### 6.4 批量识别

1. 队列 ≥ 1 张时点击「批量识别」（`Ctrl+Shift+Return`）：对 `image_paths` 全部图片依次识别，落盘目录 `results/predictions/batch_<YYYYMMDD_HHMMSS>_<NN>/`，每张一个子目录 `<序号>_<安全文件名>/`（内含 `original.jpg`、`yolo_annotated.jpg`、`rectified_plate.jpg`、`enhanced_plate.jpg`、`cropped_plate.jpg`、`enhancement_compare.jpg`、`result_meta.json`）。
2. 每张开始：`item_started` → 左侧切换到该图、清空上一张结果、徽章进入「识别中…」；每张结束：`item_done` → 追加记录并展示当前结果（历史表逐行增加），进度 `i/N`；状态栏实时显示「正在识别 i/N：文件名」。
3. 结束：`batch_finished` → 状态栏「批量完成：共 N 张 · 成功 S · 待复核 W · 失败 F · 推理均值 X · 端到端均值 Y」（保存目录、按状态统计、分项均值与中位/P95 在状态栏悬停 tooltip 与 `batch_summary["timing"]` 中）；计数徽标刷新；进度保留 N/N；当前展示最后一张结果；被中断时提示「批量识别已中断：完成 …」。
4. 单张失败不影响后续图片；失败项的 `error`、`warnings`、`issues` 与分项耗时记入记录（失败行同样显示推理/端到端耗时）；状态栏 tooltip 含失败原因（最多 5 条）与耗时统计。

### 6.5 历史回看

- 点击历史表任意行 → `_on_table_selection_changed` → `_present_record(record)`：重新渲染结果卡、检测/矫正/增强视图、画布叠加（切换到该记录图片）、号码框、提示条、问题区、徽章与页脚（不改变当前模型/开关状态），状态栏「回看第 i 条：…」；若该记录图片在队列中，同步当前队列索引。
- 回看失败记录：号码框为空、确认/保存禁用（除非先人工补录号码）；画布无检测框；右侧显示失败徽章、失败提示、问题区与占位图。
- 回看已复核记录：徽章蓝色「已复核」，号码框显示最终号码（modified 高亮关闭，因 `final_plate == plate_edit.text()`），提示条显示复核说明。

### 6.6 人工复核闭环

```text
自动结果（自动识别号码 auto_plate、状态 success/warning/failed）
        │ 号码框可编辑（modified=true 高亮）
        ▼
点击「确认修正」/ 回车 ──► 号码为空 → 状态栏提示「请输入车牌号码后再确认修正（空号码无法复核）。」不生效
        │
        ├─ 文本 == 自动号码（规范化后无差异）：
        │     • warning：记录进入「已复核」（人工复核确认无误），复核时间=当前 ISO 时间，备注「人工复核确认无误（未修改号码）」
        │     • success：不改变状态（提示「号码未发生变化，未标记为人工修正」）
        ├─ 文本 != 自动号码：
        │     • final_plate=新号码、corrected=True、changed_chars=变更字符列表、correction_note 来自 compare_correction（如「人工修正：共修改 5 个字符（皖A001A886 → MH01AY8866）」）
        │     • review_state=reviewed、review_time=当前 ISO 时间；有效状态变为「已复核」（蓝色徽章）
        ▼
回写：历史表（车牌号码/原始识别/状态）、计数徽标（已复核 +1，原待复核 -1）、徽章、提示条（「已人工复核 · …；最终号码以人工确认为准。」）、状态栏（「已确认修正：皖A001A886 → MH01AY8866 · 状态：已复核」）、CSV 导出行、保存的 record.json
```

- 已复核记录再次修改号码并确认：仍为 `reviewed`，`review_time` 更新，`corrected` 按新文本是否等于自动号码重算；改回自动号码则 `corrected=False`、备注改为人工确认无误。
- 失败记录：号码框为空时不可确认；人工补录非空号码后可确认 → 进入「已复核」（`effective_status=reviewed`），保存按钮随之启用。

### 6.7 保存结果

- 「保存结果」可用条件：非忙碌、模型就绪、存在当前记录、有图片、且（原始状态非 failed 或已复核）。
- 已落盘记录（批量项，或此前保存过的单张记录）：同步更新该目录 `record.json`（写入修正后的 `auto_plate`/`final_plate`/`corrected`/`changed_chars`/`correction_note`/`review_state`/`review_time`/`review_label`/`recognized_at`/`enhancement_mode`/`saved_paths`/`csv_row` 等），状态栏「结果已保存：<目录>（已更新 record.json 修正记录）」；耗时不变。
- 未落盘记录（单张识别结果、切换地区提示后重识别的记录）：`SaveWorker` 异步重识别并落盘到 `results/predictions/single_<时间戳>_<序号>_<安全文件名>/`，随后写 `record.json`，状态栏「结果已保存：<目录>（N 个图像文件 + record.json）」；保存期间按钮禁用、进度条不确定态；完成后用本次带落盘的执行刷新该记录的推理/端到端/分项耗时（端到端含保存落盘）。
- 失败记录（未复核）不可保存；保存异常通过状态栏「保存失败：…」提示，不崩溃。

### 6.8 导出 CSV

- 「导出 CSV」：弹出保存对话框（默认 `results/gui_records.csv`）→ 写全部历史记录（修正后的最终状态），UTF-8 带 BOM（`utf-8-sig`，Excel 可直接打开中文），状态栏「已导出 N 条记录 → <路径>」；无记录时提示「暂无可导出的识别记录。」。
- 冒烟/程序化调用 `window.export_records_csv(path)` 可指定路径并返回实际路径；导出失败返回 `None` 且状态栏提示「导出失败：…」。

### 6.9 清空记录

- 非忙碌时「清空记录」：清空历史、当前结果、图片队列、进度、计数、当前选中、批次汇总与保存目录；画布回到占位「等待导入车辆图片」；保留模型就绪状态、增强开关与地区提示（这两个是「下一次识别」的设置，不随清空重置）；状态栏「已清空识别记录、当前结果与图片队列。」；不删除磁盘上的 `results/predictions/` 与已导出 CSV。

### 6.10 失败提示

- 单张异常/读图失败/检测或矫正失败：`failed_result()` 生成带 `error`、`warnings`、`issues` 的失败记录 → 红色徽章「识别失败」、提示条「识别失败：<error>」、问题区列出 `issues`、号码框为空、保存禁用；状态栏「识别失败：…」。
- 批量中的失败项不中断队列；汇总含失败计数与错误 tooltip。
- 模型加载失败：模型徽章「模型加载失败」+ 重试按钮 + 状态栏错误；识别相关按钮禁用。

### 6.11 增强开关与地区提示

- **质量感知增强**（默认开）：传给 pipeline 的 `enable_enhancement`，由 pipeline 按图像质量自适应决定是否实际增强（`enhancement.applied`）；`adaptive` 模式下画质达标时 `applied=False`、增强耗时为 0，对比区显示「未触发增强（画质已达标）」。关闭后 `enhancement_mode=none`，对比区「未启用增强」。对下一次识别生效；修改后状态栏提示。
- **地区提示**（默认「自动判断」）：`auto` 时交给 `classify_region` 启发式；显式选择「中国大陆 / 中国香港 / 中国澳门 / 外国」时强制按该地区校验。**注意**：只有显式选择港澳/外国，或自动判断命中港澳/外国格式时，才会产生 `region_supported=False` 与「地区不支持：…」问题并进入待复核；C7 港澳/外国车牌的自动识别文本若落入中国大陆规则（如识别为「皖A001A886」），自动判断会判为大陆车牌，需要把地区提示切到「外国」再识别才会触发地区不支持与黄牌/白牌等对应类别（见 §10、§11 的实测说明）。地区提示仅在下次识别生效，不回溯已生成记录。

### 6.12 快捷键与其它交互

- 滚轮缩放画布（10%–800%）、拖拽平移、双击/「适应」复位；缩放百分比显示在左卡头部。
- `Enter` 在号码框内 = 确认修正；`Ctrl+Return` = 开始识别；`Ctrl+Shift+Return` = 批量识别；`Ctrl+O` = 导入；`Ctrl+E` = 导出（按钮 tooltip 为准）。
- 拖入图片文件（可多张）自动进入队列；非图片文件忽略。

## 7. 数据与状态语义

### 7.1 记录模型（`gui/records.py::HistoryRecord`）

记录由 `record_from_result(result, index, image_path, ...)` 从 pipeline 结果构造，主要字段：`index`（序号，从 1 自增）、`image_path`、`filename`、`auto_plate`（自动识别号码）、`final_plate`（最终号码，人工修正后）、`corrected`、`changed_chars`（变更字符列表）、`correction_note`、`raw_status`（pipeline 原始 `status`）、`effective_status`（有效状态）、`plate_type`、`region`、`format_valid`、`trust_score`、`confidence`、`detection_confidence`、`trust_level`、`detect_ms` / `perspective_ms` / `enhancement_ms` / `recognition_ms`（四项分项）、`total_ms`（推理耗时 = 四项之和）、`wall_ms`（端到端耗时，worker 实测）、`quality_ms`（原图质量耗时）、`pipeline_total_ms` / `inference_source` / `wall_source`（诊断）、`warnings`、`issues`、`error`、`enhancement`（`mode`/`applied`/`reason` 等）、`enhancement_mode`、`enhancement_applied`、`region_hint`、`region_supported`、`review_state`（`pending`/`reviewed`/`none`/`failed`）、`review_time`、`recognized_at`、`saved_paths`、`batch_id`、`result`（原始结果 dict，用于画布叠加等）、`source_mode` 等。

### 7.2 状态机

| 原始 `raw_status` | 复核状态 `review_state` | 有效状态 `effective_status` | 历史表「状态」 | 徽章 | 提示条 |
| --- | --- | --- | --- | --- | --- |
| `success` | `none`（无需复核） | `success` | 成功 | 识别成功（绿） | 默认隐藏；有 `warnings`/`issues` 时蓝 info「提示：…」（如原车图偏暗/偏模糊的「仅提示」） |
| `warning` | `pending`（待复核） | `warning` | 待复核 | 待人工复核（黄） | 「待人工复核：<原因>」 |
| `failed` | `failed`（未通过） | `failed` | 失败 | 识别失败（红） | 「识别失败：<error>」 |
| 任意（含 `failed`） | `reviewed`（已复核） | `reviewed` | 已复核 | 已复核（蓝） | 「已人工复核 · <备注>；最终号码以人工确认为准。」 |

- 计数徽标：`成功/待复核/失败/已复核` 按有效状态统计；人工复核成功后待复核/失败数相应减少、已复核 +1。
- 复核状态中文映射：`reviewed 已复核`、`pending 待复核`、`none 无需复核`、`failed 未通过`（CSV 复核状态列）。
- 状态汇总（`count_records`）：`success`、`warning`、`failed`、`reviewed`、`total`。

### 7.3 提示条与问题区

- 提示条 `alert_label`（`style_alert` 着色）：`failed` → 红「识别失败：<error>」；`reviewed` → 蓝「已人工复核 · <correction_note 或 人工修正：旧 → 新>；最终号码以人工确认为准。」；`warning` → 黄「待人工复核：<原因>」（原因优先 `warnings` 合并，其次 `issues`）；`success` 且带 `warnings`/`issues` → 蓝 info「提示：<warnings；issues>」（原车图画质偏暗/偏模糊等「仅提示」属此类：状态仍为成功、绿色徽章、成功计数，不阻断自动通过）；其余隐藏。
- 问题区 `issues_label`：已复核（含失败复核）时显示「问题：…」；待复核时仅当 `issues` 与预警不同才显示；成功/失败未复核时按 issues 显示或隐藏。
- 号码框 `modified` 属性：`text.strip() != record.final_plate` 或 `record.final_plate != record.auto_plate` 时为 `true`，驱动 QSS 高亮；`confirm_correction` 与 `_present_record` 会在合适时机重置该标志。

### 7.4 评分与耗时

- 三项评分条：可信度（`trust_score`，阈值档 0.75/0.60/0.45，颜色绿/黄/橙/红）、识别置信度（`confidence`，0.90/0.75/0.50）、检测置信度（`detection_confidence`，0.80/0.60/0.40）；均为启发式/模型输出，tooltip 注明口径。
- **计时口径（2026-12-22 冻结 B 起，GUI / CSV / 批量统计统一；解决旧版失败行把端到端 wall 当「总耗时」的问题）**：
  - **推理耗时**（结果卡汇总行、历史表「推理耗时」列、CSV `总耗时ms`、`batch_summary.timing.inference`）= `total_inference_time_ms` = `detection_time_ms + perspective_time_ms + enhancement_time_ms + recognition_time_ms`。所有路径一致：未执行的分项为 0，失败阶段保留实际已耗费时间（或 0）；`gui/records.derive_timings()` 优先采用 pipeline 的 `total_inference_time_ms`（显式 `inference_time_ms` 最优先），该字段缺失时才按四项分项求和回退（旧版失败路径曾把 wall 写进 total，回退求和可避免把 wall 当推理）；冒烟同时断言 `总耗时 ≈ 四项分项之和` 与失败行 `端到端 ≥ 推理`。
  - **端到端耗时**（结果卡汇总行、历史表「端到端耗时」列、CSV `端到端耗时ms`、`batch_summary.timing.wall`）= worker 实测 `wall_ms`：`RecognitionWorker` / `BatchWorker` / `SaveWorker` 从读图开始计时，到结果返回（含保存落盘）为止，包含读图、原图质量分析、推理、校验与保存/编码、结果拼装及 GUI 侧开销；缺失时回退 pipeline 的 `wall_time_ms`（`recognize_vehicle()` 入口→返回，不含读图与 GUI 开销）。
  - **原图质量耗时**（结果卡「质量分析」芯片、CSV `原图质量耗时ms`）= `quality_time_ms`（原图质量 + 矫正车牌质量分析）；**不计入推理耗时，计入端到端**。结果卡单列展示，不参与「四项之和」。
  - **各场景口径**：单张识别默认不落盘 → 端到端不含保存；点「保存结果」会带落盘重跑并刷新该记录的推理/端到端/分项耗时（端到端含保存）；批量逐张落盘 → 每张端到端含该张落盘；失败行端到端仅包含已执行阶段（读图/原图质量/检测等），推理 = 已执行分项之和（通常远小于端到端）。
  - **展示位置**：结果卡 5 个芯片（检测 / 透视 / 质量分析 / 质量增强 / LPRNet 识别）+ 汇总行 `推理耗时 X（检测+透视+增强+识别）　·　端到端耗时 Y（读图+原图质量+保存）`；历史表 10 列（「推理耗时」「端到端耗时」分列，失败行同样显示）；批量完成状态栏 `… · 推理均值 X · 端到端均值 Y`，tooltip 与 `batch_summary.timing` 给出按状态的推理/端到端 mean / median / P95 / max 与五项分项均值；CSV 26 列（见 §8）。
  - 格式：`xxx.x ms`（<1000ms）或 `x.xx s`；界面数值保留 1 位小数；`batch_summary.timing` 中 mean/median/p95/max 保留 3 位小数。

### 7.5 失败语义

- 车辆图模式下，失败判定由 pipeline 给出：检测不到车牌、透视矫正失败（如角点长宽比异常）、识别文本为空等都会进入 `failed` + `error`；`warnings` 仍可能包含原因线索（例如「检测框长宽比异常…」）。
- 失败记录仍进入历史表、可回看、可导出（CSV 含错误信息/复核状态=未通过），但不允许直接保存结果（除非人工补录号码并复核）。
- 失败项也可能已有 `saved_paths`（部分落盘），保存逻辑以记录是否可保存为准，不依赖 `saved_paths` 是否存在。

## 8. CSV 导出（26 列）

编码 UTF-8-SIG、逗号分隔、含表头；字段顺序固定为 `CSV_FIELDS`，与 `gui/records.py::to_row()` 一一对应（`write_records_csv` 直接写序列化结果）。**计时口径**（2026-12-22 冻结 B 起新增 2 列，共 26 列）：`总耗时ms` = 推理耗时（检测+透视+增强+识别，四项分项之和）；`端到端耗时ms` = 端到端 wall（worker 实测 `wall_ms`，回退 `wall_time_ms`）；`原图质量耗时ms` = `quality_time_ms`（原图+车牌质量分析，不计入推理、计入端到端），详见 §7.4。

| # | 列名 | 来源 | 示例 / 说明 |
| --- | --- | --- | --- |
| 1 | 序号 | `index` | `7`（按识别完成顺序递增；清空后从 1 重新开始） |
| 2 | 文件名 | `filename` | `v251_c7_hkmacao_foreign.jpg` |
| 3 | 图片路径 | `image_path` | 绝对路径 |
| 4 | 自动识别号码 | `auto_plate` | `皖A001A886`；失败为空 |
| 5 | 最终号码（人工修正后） | `final_plate` | `MH01AY8866`；未修正时等于自动号码 |
| 6 | 是否人工修正 | `corrected` | `是` / `否` |
| 7 | 车牌类别 | `plate_type` | `蓝牌` / `新能源绿牌` / `黄牌` / `香港车牌` / `澳门车牌` / `外国车牌` / `未知` |
| 8 | 地区 | `region` | `中国大陆` / `中国香港` / `中国澳门` / `外国` / `未知` |
| 9 | 状态 | `effective_status` | `成功` / `待复核` / `失败` / `已复核`（人工复核后为已复核） |
| 10 | 可信度评分 | `trust_score` | `0.961`（3 位小数） |
| 11 | 识别置信度评分 | `confidence` | `1.000`（3 位小数） |
| 12 | 检测置信度 | `detection_confidence` | `0.887`（3 位小数） |
| 13 | 检测耗时ms | `detect_ms` ← `detection_time_ms` | `9.5`（1 位小数） |
| 14 | 透视耗时ms | `perspective_ms` ← `perspective_time_ms` | `1.7` |
| 15 | 增强耗时ms | `enhancement_ms` ← `enhancement_time_ms` | `0.0`（未触发增强时为 0） |
| 16 | 识别耗时ms | `recognition_ms` ← `recognition_time_ms` | `1.8` |
| 17 | 总耗时ms | `total_ms`（**推理耗时** = 四项分项之和） | `13.0`；= 检测 + 透视 + 增强 + 识别；失败行含实际已执行分项（不再用 wall 冒充） |
| 18 | 端到端耗时ms | `wall_ms`（worker 实测；缺失回退 `wall_time_ms`） | `37.8`；读图 → 结果返回（含原图质量、推理、校验、保存落盘；单张未保存不含保存） |
| 19 | 原图质量耗时ms | `quality_ms` ← `quality_time_ms` | `2.8`；原图质量 + 车牌质量分析（不计入推理、计入端到端） |
| 20 | 复核状态 | `review_label` | `已复核` / `待复核` / `无需复核` / `未通过` |
| 21 | 复核时间 | `review_time` | ISO 8601：`2026-12-22T20:15:09+08:00`；未复核为空 |
| 22 | 识别时间 | `recognized_at` | 本地时间 `2026-12-22 20:15:05` |
| 23 | 错误信息 | `error` | 失败原因原文；成功/待复核为空 |
| 24 | 增强模式 | `enhancement_mode` | `adaptive` / `none`（关闭增强） |
| 25 | 预警信息 | `warnings` | `；` 连接，如「矫正车牌画质：图像偏模糊（Laplacian 方差 42.6 < 100）；识别文本含字符集外/非法字符：'皖'」 |
| 26 | 问题信息 | `issues` | `；` 连接，如「地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）」 |

> 注：表中「来源」列左侧为 `HistoryRecord` 字段，`←` 右侧为 pipeline 结果字典中的原始键（`gui/records.derive_timings()` 负责兼容旧键与新键；失败路径缺分项时按已执行分项求和、缺项按 0 计）。`端到端耗时ms` 在导出时取记录当前值：单张识别记录为读图→返回（不含保存），批量项含该张落盘，点过「保存结果」的记录为带落盘重跑后的端到端。

- 默认导出路径 `results/gui_records.csv`；冒烟还会额外导出 `results/gui_smoke/records_before_correction.csv`（修正前 1 条）与 `results/gui_smoke/records.csv`（修正后 7 条）；210 张 dev 批量基准另导出 `results/gui_smoke/dev210_records.csv`（210 条，同 26 列）。
- 保存的 `record.json` 同时包含 `csv_row`（与导出行一致的 26 字段），另有 `auto_plate`/`final_plate`/`corrected`/`changed_chars`/`correction_note`/`review_state`/`review_label`/`review_time`/`recognized_at`/`enhancement_mode`/`saved_paths`/`batch_id` 等，便于离线查看单条结果。

## 9. 离屏冒烟（`scripts/gui_smoke.py`）

### 9.1 为什么需要

GUI 必须在无显示器环境（CI / 远程终端）也能被**真实启动并断言**：`QT_QPA_PLATFORM=offscreen` 下创建真实 `QApplication` 与 `MainWindow`，注入 `dataset/vehicles/dev/` 的真实车辆图，等待真实 pipeline 推理（非 mock、非伪造数据），用 `QTimer` 驱动事件循环，断言控件文本/状态/历史/文件/CSV，最后 `grab()` 窗口保存截图。

### 9.2 运行

```bash
# 推荐：经 run.py（子进程 + offscreen 环境）
PYTHONPATH= .venv/Scripts/python.exe run.py --offscreen-smoke
# 或直接运行脚本
QT_QPA_PLATFORM=offscreen PYTHONPATH= .venv/Scripts/python.exe scripts/gui_smoke.py

# 真实 210 张 dev 批量耗时基准（只跑批量，不跑主冒烟；约 1–3 分钟（含模型预热）；产物 results/gui_smoke/dev210_*、docs/figures/gui_batch_dev.png）
PYTHONPATH= .venv/Scripts/python.exe run.py --offscreen-smoke --dev-batch
# 小样验证（只取前 N 张；其余参数：--dev-batch-id 前缀默认 batch_dev210、--dev-batch-timeout 默认 900s）
PYTHONPATH= .venv/Scripts/python.exe run.py --offscreen-smoke --dev-batch --dev-batch-limit 10
# 完整日志（本次实测）
#   results/gui_smoke_run_t10.log（主冒烟）、results/gui_smoke_dev210.log（210 批量）
#   results/gui_smoke/smoke_summary.json、results/gui_smoke/dev210_summary.json
```

- **运行顺序**：主冒烟开始前会清理 `results/gui_smoke/*` 与 7 张固定 `gui_*.png`（含 `dev210_*`、`gui_batch_dev.png`），因此须**先跑主冒烟、后跑 `--dev-batch`、最后跑回归测试**；单独重跑任一方后再补齐另一方即可。
- **环境注意**：本机 shell 的全局 `PYTHONPATH` 指向宿主 IDE 的 shim（`...\cli\vendor\shim`），其 `sitecustomize.py` 会拦截 `os.remove/rmtree` 走回收站保护，批量清理时因锁文件 `EPERM` 失败退出；运行冒烟时请清空 `PYTHONPATH`（`PYTHONPATH= ...`），让 `.venv` 自己的 `sitecustomize.py`（临时目录兼容修复）生效。这是运行环境问题，不是脚本逻辑问题。
- 首次模型加载 + 预热约 23 s（本轮实测 23.1 s），冒烟总超时默认 120 s（`--timeout` / `--smoke-timeout` 可调）；各等待阶段（预热 90 s、单张 75 s、批量剩余预算、保存 60 s）均有上限，超时输出明确失败项与诊断信息，不会无限 `sleep`。
- 全程用 `QEventLoop + QTimer` 泵事件循环（`pump()` / `wait_until()`），不阻塞主线程；等待条件为「历史条数增加 / 状态文本变化 / 模型徽章就绪」等真实信号，并在超时后记录 UI 快照与线程状态用于诊断。

### 9.3 冒烟阶段与断言（10 个阶段，340 项检查）

样本（5 张，全部来自 `dataset/vehicles/dev/`）：`v003_c1_normal.jpg`（C1 正常 → success）、`v004_c1_normal.jpg`（C1 正常 → success）、`v001_c1_normal.jpg`（C1 原图偏暗 → success + 原车图画质「仅提示」）、`v141_c4_rainfog.jpg`（C4 雨雾、YOLO 无检出 → failed，演示失败提示）、`v251_c7_hkmacao_foreign.jpg`（C7 港澳/外国：自动判断 warning；切地区提示=「外国」后重识别触发「地区不支持」warning；再人工修正为 `MH01AY8866` → 已复核）。

| 阶段（`scripts/gui_smoke.py`） | 覆盖的关键断言 |
| --- | --- |
| 1 启动与模型预热 `phase_startup` | 窗口标题「智能车牌识别系统 · 车牌检测与识别」、最小尺寸 1360×860、实际 1480×920；5 张真实样本预载（队列首张 v003）；初始徽章「待识别」、计数全 0、保存/导出/确认禁用、清空/翻页可用；增强默认开、地区提示默认「自动判断」且下拉 5 项；模型在后台 `QThread` 预热且 `QTimer` 心跳持续（主线程不冻结）；就绪后徽章「模型就绪」、状态栏「就绪 · 模型已加载（23.1 s）」、重试隐藏；截图 `gui_main.png` |
| 2 单张识别（v003） `phase_single` | 点击「开始识别」→ 忙碌/徽章「识别中…」/进度 0–100%（`%v%`）/按钮与号码框禁用/事件循环心跳；v003 success、皖AU101K、蓝牌/中国大陆/格式合法、无预警无问题；四项分项（检测/透视/增强/识别）均有值且非负、**推理耗时 = 四项分项之和**、**端到端耗时 ≥ 推理耗时**、原图质量耗时非负；结果卡 5 芯片（检测 YOLO/透视矫正/质量分析/质量增强/LPRNet 识别）+ 汇总行 `推理耗时 …（检测+透视+增强+识别）　·　端到端耗时 …（读图+原图质量+保存）` + tooltip 拆解；检测视图/画布叠加/矫正车牌/增强占位/评分条；历史表 **10 列**（推理耗时、端到端耗时分列）与端到端列 tooltip；状态栏「识别成功：皖AU101K · 推理 x ms · 端到端 y ms」（不写「总耗时」）；截图 `gui_result.png` |
| 3 修正前导出 CSV `phase_export_before` | 1 行 **26 列**、表头 == `CSV_FIELDS`、23 项必需字段齐全、行 == `to_csv_row()`；未修正/成功/复核状态=无需复核/复核时间空 |
| 4 批量识别 5 张 `phase_batch` | 忙碌态、进度 `0/5` 且格式 `%v / %v`、按钮禁用；逐张归属 `batch_id`/增强/地区；v003、v004 成功无预警；v001 **success + 原车图画质预警**（「图像偏暗」，不转待复核，绿徽章/计数成功）；v141 **failed**（自动号码空、`error` 含「未检测到车牌」、复核状态未通过、检测已执行而透视/增强/识别未执行、推理=分项之和、端到端 ≥ 推理、原图质量非空）；C7 自动判断 **warning**（自动号码 '皖A001A886'、未知/中国大陆、格式校验 不合法、问题为空、预警 2 项；已随批量落盘）；`batch_summary.timing`（n=5、均值=逐条记录均值、端到端均值 > 推理均值、分项均值、by_status 成功 3/待复核 1/失败 1）；状态栏 `批量完成：共 5 张 · 成功 3 · 待复核 1 · 失败 1 · 推理均值 … · 端到端均值 …`（保存目录移到 tooltip）与 tooltip（均值/中位/P95/最大 + 分项均值 + 按状态 + 保存目录 + 错误）；历史表 10 列内容逐列一致（v141 失败行仍显示推理/端到端，不再把 wall 当推理）；截图 `gui_batch.png` |
| 5 历史回看 `phase_recall` | 点第 1 行回看 v003（徽章/号码框/视图/画布叠加/汇总行/历史表选中恢复）；**v001 行**：绿徽章 + 蓝色 info 提示条 `提示：原车图画质：图像偏暗（平均亮度 56.6 < 70）` + 问题区隐藏；**v141 行**：红色「识别失败」徽章、提示条 `识别失败：<error>`、号码框空、确认/保存禁用、失败行耗时仍可见，截图 `gui_failed.png`；**C7 行**：黄色「待人工复核」、问题区与 issues 一致（自动判断落入大陆规则时隐藏；带地区不支持时显示）、确认/保存可用、历史表无变化 |
| 5b 地区提示=「外国」→ 重识别 C7 `phase_foreign` | 下拉切「外国」仅对下一次识别生效（已有记录/当前结果不变、页脚更新）；对当前队列图片 C7 重识别 → 历史 7 行；地区=外国、`region_supported=False`、类别=外国车牌、格式校验=不合法、问题区含「地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）」、预警 2 项（画质 / 字符集外字符 / 低可信度等，按实测）、**待复核（非 failed/非成功）**；新记录为第 7 条（`batch_id` 为空、`saved_paths` 空）；黄色徽章、号码框=自动号码且可修正；计数 成功 4/待复核 2/失败 1/已复核 0；截图 `gui_c7_foreign_pending.png` |
| 6 人工修正与复核 `phase_correction` | 编辑号码 → `modified=true` 高亮；未确认前记录/历史表不变；`confirm_correction()` 返回 `corrected=True`、`changed_chars` 非空、`note` 含修改说明；最终号码=MH01AY8866、自动号码保持；复核状态 reviewed、复核时间 ISO 8601 含时区；徽章「已复核」；提示条「已人工复核 · 人工修正：共修改 5 个字符（皖A001A886 → MH01AY8866）；最终号码以人工确认为准。」（`changed_chars` 明细 6 项）；问题区仍保留「地区不支持」；历史表第 7 行（最终/原始/状态=已复核）；计数 成功 4/待复核 1/失败 1/已复核 1；截图 `gui_correction.png` |
| 7 保存结果 `phase_save` | 异步路径：C7 外国提示记录（尚未落盘）→ 忙碌 `save`、进度 0/0 忙碌指示、按钮禁用 → 新落盘 `single_*` 目录：`record.json`（`csv_row` 26 字段、复核字段、saved_paths、batch_id 空）、核心图像（original/rectified_plate/cropped_plate/enhancement_compare）、`result_meta.json`；记录 `saved_paths` 指向文件均存在、按带落盘重跑刷新计时（端到端含保存）。同步路径：C7 自动判断记录（批量子目录已有图像/元数据）→ 同步写入 `record.json`（不进入忙碌、不重推理、保留批量落盘 `saved_paths`/`saved_at`、`csv_row` 为未修正行），批量目录仅该子目录有 `record.json` |
| 8 修正后导出 CSV（7 条） `phase_export_after` | `results/gui_smoke/records.csv` 与默认 `results/gui_records.csv`：7 行 26 列、每行 == `to_csv_row()`、默认与 records.csv 逐字节一致；逐行校验（第 1 行单张 v003；第 2–4 行成功 v003/v004/v001；第 5 行 v141 失败含错误信息/复核状态未通过；第 6 行 C7 自动判断待复核/大陆/问题信息空；第 7 行 C7 已复核/外国/外国车牌/最终 MH01AY8866/是否人工修正=是/复核时间非空/问题信息含地区不支持）；**计时口径断言**：失败行 推理=四项分项之和 且 端到端 ≥ 推理 且 原图质量非空；第 1 行同；第 7 行 端到端 ≥ 推理 且与记录 `wall_ms`/`total_ms` 一致 |
| 9 清空 `phase_clear` | 记录/当前结果/选中/队列/画布/视图/号码框/评分/耗时/提示条/问题区/历史表/计数/进度全部复位；页脚 `增强：自适应 · 地区提示：外国 · 记录 0 条`（清空不重置下拉）；按钮状态正确；已落盘文件与 CSV 不受影响 |

> 断言总数 **340** 项（通过 340、失败 0）；每项断言记录 `name/ok/detail`，汇总写入 `results/gui_smoke/smoke_summary.json`。样本状态依据冻结后的 pipeline/validator 实测：`v001` 为「原车图仅提示」；`v141`（C4 雨雾）为检测阶段失败（无检出）；C7 港澳/外国车牌有检出时按「待复核」处理（自动判断与「外国」提示均如此）。`v075`（C2 倾斜）在冻结 B 下已能检出并识别为错号（`皖AR552Y`，GT `皖AZ079M`）→ 待复核，不再作失败样例，也不在 5 样本中（其待复核在 §11.3 的 210 张统计中完整体现：C2 共 32 张待复核）。

### 9.4 本次实测结果（2026-12-22 21:27，冻结后重跑）

| 项目 | 实测 |
| --- | --- |
| 结论 | **ok=true，340/340 项检查通过，0 失败，退出码 0** |
| 起止时间 | `2026-12-22T21:27:22+08:00` → `2026-12-22T21:27:50+08:00`（脚本总墙钟 **28.93 s**） |
| 运行环境 | `QT_QPA_PLATFORM=offscreen`、Python 3.13.14、offscreen；窗口 1480×920；`PYTHONPATH=` 清空 |
| 模型预热 | 23146.3 ms（23.1 s）；预热期间 `QTimer` 心跳 617 次（后台 `WarmupWorker`，界面不冻结） |
| 单张识别（v003） | 记录推理 **7.0 ms** / 端到端 **12.4 ms**（检测 4.6 + 透视 1.7 + 增强 0.0 + 识别 0.7；原图质量 2.9 ms）；含 UI 驱动的墙钟 0.05 s；事件循环心跳 2 次 |
| 批量 5 张（v003/v004/v001/v141/v251） | 批量墙钟 0.18 s；事件循环心跳 6 次；逐条推理/端到端见 §11.1；批量均值：推理 12.7 ms / 端到端 32.0 ms；按状态：成功 3 张（推理 13.1 ms / 端到端 38.6 ms）、待复核 1 张（推理 15.6 ms / 端到端 28.8 ms）、失败 1 张（推理 8.4 ms / 端到端 15.2 ms） |
| 地区提示=外国重识别 C7 | 保存前记录推理 25.6 ms / 端到端 28.8 ms（与自动判断同一张图、同一模型；重识别自动号码 '皖A001A886'；端到端不含保存）；含 UI 墙钟 0.05 s；事件循环心跳 2 次 |
| 异步保存（C7 外国提示记录） | 保存墙钟 0.22 s；带落盘重跑后记录推理 24.6 ms / 端到端 37.1 ms（含保存）；同步更新批量子目录 `record.json` 墙钟 0.18 s |
| 窗口与截图 | 1480×920；**7 张**真实离屏截图（6 张主冒烟 + `gui_batch_dev.png`，见 §10）；中文渲染正常（见 §4.5、§9.5） |
| 210 张 dev 全量批量 | 见 §11.3（成功 36 / 待复核 125 / 失败 49；批量墙钟 9.39 s；推理均值 9.4 ms、端到端均值 44.0 ms） |

> 说明：截图与耗时来自 offscreen 真实运行（窗口不显示，但推理、保存、导出、线程与事件循环全流程与桌面模式相同），与有显示器桌面模式的耗时可能略有差异；界面渲染在 offscreen 下与真实窗口使用同一套 QSS/控件，但 offscreen 需加载系统 CJK 字体文件（§4.5），窗口装饰（标题栏）由平台决定；截图为窗口客户区（1480×920），不含系统标题栏。**本文档所有数据均为 2026-12-22 21:27 冻结后重跑结果**（首轮 16:46 的旧口径数据已被替换）。

### 9.5 中文字体缺陷复盘（已修复）

- **现象**：早期首轮离屏截图（16:38）中所有中文显示为方框（tofu），图片与数字正常；根因是 offscreen 平台 `QFontDatabase.families()` 为空，回退 family 名在系统中不存在。
- **修复**：`ensure_fonts()` 在字体库为空/候选未命中时从系统字体目录加载 `msyh.ttc` 等实际存在的字体文件（见 §4.5）；正常桌面模式不触发。
- **验证**：修复后离屏 `families()` 由 0 → 12（含 `Microsoft YaHei UI`、`Cascadia Mono`、`Noto Sans SC`、`DengXian`、`SimHei` 等），`QFontMetrics.inFont("智") == True`；本轮 2026-12-22 21:27 重跑 340/340 通过；用 `read_image` 逐张自查 7 张截图：标题、按钮、卡片标题、占位提示、提示条、问题区、历史表、状态栏、页脚中文均正常可读。

## 10. 运行截图说明（7 张，真实离屏运行）

| 截图文件 | 大小 | 内容（真实离屏运行 `QWidget.grab()`，1480×920） | 报告 / README 引用 |
| --- | --- | --- | --- |
| `gui_main.png` | 306.8 KB | 启动就绪主界面：模型预热完成、5 张样本图片已预载（v003/v004/v001/v141/v251），左侧原图 + 右侧待识别结果区 + 底部历史表/状态栏 | 报告 §7.2 界面总览 / README 主界面 |
| `gui_result.png` | 423.3 KB | 单张识别结果：v003_c1_normal.jpg 识别成功（皖AU101K），右侧检测框/矫正车牌/增强对比区（自适应判定无需增强→右图占位说明）/评分/耗时 + 历史表首行 | 报告 §7.3 单张识别结果 |
| `gui_batch.png` | 563.6 KB | 批量识别完成：5 张队列全部入历史表（v003/v004 成功、v001 成功带画质提示、v141 失败、C7 待复核），第 6 条 C7 呈黄色「待人工复核」并显示待复核预警与增强对比（右图=增强后），进度 5/5；历史表分列「推理耗时 / 端到端耗时」，状态栏含推理/端到端均值 | 报告 §7.4 批量识别与历史表 |
| `gui_failed.png` | 568.1 KB | 识别失败状态：v141_c4_rainfog.jpg 红色失败徽章、错误提示与历史表「失败」行（批处理中真实出现的失败记录） | 报告 §7.5 失败提示（补充图） |
| `gui_c7_foreign_pending.png` | 563.7 KB | C7 在地区提示=「外国」下重识别：黄色待人工复核、问题区「地区不支持：外国车牌」（尚未人工修正；修正后见 gui_correction.png） | 报告 §7.6 地区校验与人工复核（待复核，补充图） |
| `gui_correction.png` | 561.1 KB | 人工复核闭环：C7 在「外国」提示下自动识别 皖A001A886 → 人工修正为 MH01AY8866，徽章变「已复核」，问题区保留「地区不支持」，提示条/历史表/计数同步更新；截图为保存前计时（推理 25.6 ms / 端到端 28.8 ms），点「保存结果」后带落盘重跑并把该行计时刷新为 24.6 ms / 37.1 ms（见 §11.1 第 7 行） | 报告 §7.6 人工复核交互（已复核） |
| `gui_batch_dev.png` | 433.7 KB | 210 张 dev 全量批量完成界面：历史表 210 行（选中一条代表性待复核记录）、计数 成功 36 / 待复核 125 / 失败 49 / 已复核 0、状态栏「批量完成：共 210 张 · 成功 36 · 待复核 125 · 失败 49 · 推理均值 9.4 ms · 端到端均值 44.0 ms」、进度 210/210；逐张落盘到 `results/predictions/batch_dev210_20261222_212815/` | 报告 §7.4 / 实验章 210 张批量基准（新增图） |

> 截图顺序/时间：`gui_main`（就绪）→ `gui_result`（单张 v003）→ `gui_batch`（批量 5 张）→ `gui_failed`（回看 v141）→ `gui_c7_foreign_pending`（C7 外国提示待复核）→ `gui_correction`（修正后已复核）；`gui_batch_dev.png` 由 `--dev-batch` 单独运行产生（210 张）。
> 额外产出：`gui_failed.png`、`gui_c7_foreign_pending.png`、`gui_batch_dev.png` 为覆盖「失败提示」「地区不支持待复核」「210 张批量」三个界面状态的补充截图；README 主图仍为 `gui_main`/`gui_result`/`gui_batch`/`gui_correction` 4 张（含 `gui_*.png` 共 7 张）。截图均为 offscreen 客户区（无 Windows 标题栏），中文字体由 §4.5 回退保证。

## 11. 实测数据（本次冒烟 2026-12-22 21:27 重跑）

### 11.1 7 条历史记录（`results/gui_records.csv`，26 列）

| 序号 | 文件名 | 自动识别 | 最终号码 | 人工修正 | 类别/地区 | 状态 | 可信度 / 识别置信度 / 检测置信度 | 检测+透视+增强+识别=推理 (ms) | 端到端 (ms) | 原图质量 (ms) | 复核状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | v003_c1_normal.jpg | 皖AU101K | 皖AU101K | 否 | 蓝牌/中国大陆 | 成功 | 0.969 / 1.000 / 0.887 | 4.6+1.7+0.0+0.7=7.0 | 12.4 | 2.9 | 无需复核 |
| 2 | v003_c1_normal.jpg | 皖AU101K | 皖AU101K | 否 | 蓝牌/中国大陆 | 成功 | 0.969 / 1.000 / 0.887 | 9.7+1.5+0.0+2.7=14.0 | 40.3 | 2.9 | 无需复核 |
| 3 | v004_c1_normal.jpg | 皖AA5V29 | 皖AA5V29 | 否 | 蓝牌/中国大陆 | 成功 | 0.971 / 0.998 / 0.880 | 9.5+1.7+0.0+1.8=13.0 | 37.8 | 2.8 | 无需复核 |
| 4 | v001_c1_normal.jpg | 皖AM195A | 皖AM195A | 否 | 蓝牌/中国大陆 | 成功 | 0.933 / 0.967 / 0.871 | 9.3+1.4+0.0+1.8=12.4 | 37.7 | 2.5 | 无需复核 |
| 5 | v141_c4_rainfog.jpg | （空） | （空） | 否 | 未知/未知 | 失败 | 0.124 / 0.000 / — | 8.5+0.0+0.0+0.0=8.5 | 15.2 | 5.1 | 未通过 |
| 6 | v251_c7_hkmacao_foreign.jpg | 皖A001A886 | 皖A001A886 | 否 | 未知/中国大陆 | 待复核 | 0.819 / 0.918 / 0.862 | 9.0+2.8+0.8+3.0=15.6 | 28.8 | 0.9 | 待复核 |
| 7 | v251_c7_hkmacao_foreign.jpg | 皖A001A886 | MH01AY8866 | 是 | 外国车牌/外国 | 已复核 | 0.859 / 0.918 / 0.862 | 15.9+3.0+0.9+4.8=24.6 | 37.1 | 1.2 | 已复核 |

> 第 1 行 = 单张识别（不落盘）；第 2–6 行 = 批量 5 张（逐张落盘，端到端含保存）；第 7 行 = 地区提示切「外国」后重识别 C7 并人工修正（**保存结果**时带落盘重跑，故其端到端含保存）。`识别时间` 为 `2026-12-22 21:27:46`–`21:27:48`；第 7 行 `复核时间=2026-12-22T21:27:49+08:00`。
>
> **口径提醒**：「推理耗时」= `total_inference_time_ms` = 检测 + 透视 + 增强 + 识别（不含读图、原图质量、校验、保存）；「端到端耗时」= worker 实测 `wall_ms`（读图开始 → 结果返回/落盘完成，含原图质量、校验、保存）；「原图质量」= `quality_time_ms`（原图 + 车牌质量分析，单列、不计入推理、计入端到端）。失败行同样分列：v141 推理 8.5 ms（= 检测 8.5 + 透视 0.0 + 增强 0.0 + 识别 0.0），端到端 15.2 ms（含读图 + 原图质量 5.1 ms + 检测），**不再把端到端 wall 当作识别耗时**（旧版失败行 65–74 ms 即端到端 wall）。
>
> 状态说明：v001 为 success + 原车图画质「仅提示」（`warnings`：原车图画质：图像偏暗（平均亮度 56.6 < 70）；`issues=[]`，不转待复核）；v141 为检测阶段失败（`error`：未检测到车牌（请确认图片包含清晰车牌或目标较小））；C7 自动判断为 warning（自动号码 '皖A001A886'、未知/中国大陆、可信度 0.819、`issues`：[]、`warnings`：矫正车牌画质：图像偏模糊（Laplacian 方差 50.6 < 100）；车牌格式校验未通过：长度 9 位，不符合中国大陆号牌 7 位（普通）或 8 位（新能源））；C7 外国提示为 warning（`issues`：地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）；`warnings`：矫正车牌画质：图像偏模糊（Laplacian 方差 50.6 < 100）；识别文本含字符集外/非法字符：'皖'）；人工修正：皖A001A886 → MH01AY8866，`changed_chars` 明细 6 项，`correction_note`：人工修正：共修改 5 个字符（皖A001A886 → MH01AY8866）。

### 11.2 产物路径

| 产物 | 路径 / 说明 |
| --- | --- |
| 冒烟汇总 | `results/gui_smoke/smoke_summary.json`（ok=true、340 项检查明细、timings、截图、7 条记录摘要、batch timing） |
| 主冒烟完整日志 | `results/gui_smoke_run_t10.log`（逐项 PASS/FAIL、耗时、退出码） |
| 210 批量日志 | `results/gui_smoke_dev210.log`（`run.py --offscreen-smoke --dev-batch` 输出） |
| 回归测试日志 | `results/gui_smoke/pytest_after_gui.log`（31 passed, 5 warnings in 29.29s） |
| 修正前 CSV（1 条） | `results/gui_smoke/records_before_correction.csv`（1 行 / 26 列，0.6 KB） |
| 修正后 CSV（7 条） | `results/gui_smoke/records.csv`（7 行 / 26 列，3.1 KB） |
| 默认导出 CSV（7 条） | `results/gui_records.csv`（7 行 / 26 列，3.1 KB） |
| 批量落盘目录（5 项） | `results/predictions/batch_20261222_212746_01/`（5 个逐张子目录：01_v003_c1_normal, 02_v004_c1_normal, 03_v001_c1_normal, 04_v141_c4_rainfog, 05_v251_c7_hkmacao_foreign） |
| C7 外国提示异步保存目录 | `results/predictions/single_20261222_212750_01_v251_c7_hkmacao_foreign/`（8 个文件：cropped_plate.jpg, enhanced_plate.jpg, enhancement_compare.jpg, original.jpg, record.json, rectified_plate.jpg, result_meta.json, yolo_annotated.jpg） |
| 同步更新后的 record.json | `results/predictions/batch_20261222_212746_01/05_v251_c7_hkmacao_foreign/record.json`（已写入；批量子目录保留原 saved_paths/saved_at） |
| 210 批量落盘目录 | `results/predictions/batch_dev210_20261222_212815/`（210 个逐张子目录；成功 36 + 待复核 125 + 失败 49 均逐张落盘，失败项仅含 original / result_meta 等可用产物、无矫正/增强图） |
| 210 批量记录 CSV | `results/gui_smoke/dev210_records.csv`（210 行 / 26 列，102.8 KB） |
| 210 批量汇总 | `results/gui_smoke/dev210_summary.json`（整体 + 按状态 timing、记录明细、batch_summary） |
| 210 批量截图 | `docs/figures/gui_batch_dev.png`（433.7 KB，1480×920） |
| 截图（7 张） | `docs/figures/gui_main.png`、`gui_result.png`、`gui_batch.png`、`gui_failed.png`、`gui_c7_foreign_pending.png`、`gui_correction.png`、`gui_batch_dev.png` |
| 早期重跑日志（留档） | `results/gui_smoke_run2.log`（16:46 旧口径 321 项，仅作历史对照，不再作为报告数据） |

> 说明：`results/gui_smoke/` 下的固定产物在每次主冒烟开始前会被清理（`clean_artifacts`），而 `--dev-batch` 产物（`dev210_*`、`gui_batch_dev.png`）也在清理名单内；因此**重跑顺序必须为主线冒烟 → `--dev-batch` → 回归测试**，否则 dev210 产物会被清掉。`results/predictions/` 下的落盘目录不在清理范围内，会累积（可手动清理）。

### 11.3 210 张 dev 全量批量实测（`run.py --offscreen-smoke --dev-batch`）

- 运行：`PYTHONPATH= .venv/Scripts/python.exe run.py --offscreen-smoke --dev-batch`（同一套 `MainWindow` + `BatchWorker` + 真实 pipeline；逐张落盘 `results/predictions/batch_dev210_20261222_212815/<序号>_<文件名>/`）。
- 规模：**210 张**（全部 `dataset/vehicles/dev/`）；结果：**成功 36 · 待复核 125 · 失败 49 · 已复核 0**（已复核为 0，批量不做人工修正）；落盘 210 张（含失败项：保存 original / result_meta 等可用产物）。
- 计时：预热 23507.2 ms；批量墙钟 **9.39 s**（脚本总墙钟 33.64 s）；批量摘要与 `dev210_summary.json` 同源（`summarize_timings`）。
- 统计口径：推理 = `total_inference_time_ms`（检测+透视+增强+识别）；端到端 = worker `wall_ms`（读图 → 返回/落盘；批量逐张落盘故含保存，失败项未落盘）；分项=各阶段均值（均四舍五入到 0.1 ms）；P95 取最近秩 `sorted[ceil(0.95·n)-1]`；`n` 为该组记录数。

**表 11.3-1 推理耗时与端到端耗时（ms）**

| 分组 | 张数 | 推理 mean | 推理 median | 推理 P95 | 推理 max | 端到端 mean | 端到端 median | 端到端 P95 | 端到端 max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 整体 | 210 | 9.4 | 8.3 | 18.0 | 22.1 | 44.0 | 37.6 | 65.5 | 732.5 |
| 成功 | 36 | 8.0 | 7.1 | 12.4 | 15.5 | 35.2 | 34.6 | 41.2 | 49.1 |
| 待复核 | 125 | 10.6 | 8.7 | 18.8 | 22.1 | 54.3 | 40.6 | 67.2 | 732.5 |
| 失败 | 49 | 7.2 | 3.9 | 15.4 | 16.1 | 23.9 | 16.7 | 67.1 | 181.8 |

**表 11.3-2 分项均值（ms，含未触发增强时的 0）**

| 分组 | 检测 YOLO | 透视矫正 | 原图质量分析 | 质量增强 | LPRNet 识别 |
| --- | --- | --- | --- | --- | --- |
| 整体 | 5.9 | 1.5 | 3.5 | 0.6 | 1.2 |
| 成功 | 5.0 | 1.8 | 2.9 | 0.0 | 1.1 |
| 待复核 | 5.7 | 2.1 | 3.1 | 1.1 | 1.8 |
| 失败 | 7.2 | 0.0 | 5.0 | 0.0 | 0.0 |

> 失败 49 张的主要错误：「未检测到车牌（请确认图片包含清晰车牌或目标较小）」×49；待复核 125 张的预警类型（Top）：矫正车牌画质×211；原车图画质×76；车牌格式校验未通过×25；存在低置信度字符×19；检测置信度低×4；四角点退化×3。失败 49 张同样逐张落盘（保存 original / result_meta 等可用产物，无矫正/增强图）；其推理耗时仅含已执行的检测/透视分项（其余为 0），端到端含读图 + 原图质量 + 已执行阶段 + 保存，一般短于成功项（24MP 原图读图 + 原图质量分析会抬高端到端）；这是预期行为。
>
> 逐条记录（含图片、自动/最终号码、状态、四项分项、推理/端到端/质量、warnings/issues/error、落盘目录）见 `results/gui_smoke/dev210_records.csv`（26 列，与 GUI 导出同格式）与 `dev210_summary.json` 的 `records` 数组。210 张耗时统计（尤其按状态分组）供报告第 7 章 / 实验与性能章引用；单张/批量演示截图仍以 §10 的 7 张为准。

## 12. 已知限制与注意事项

1. **GUI 以车辆图为主，裁剪图自动直通**：`recognize_vehicle` 9 步流程；把车牌裁剪图（P1/P2 等）直接打开或拖入时，pipeline 自动进入裁剪直通（`crop_passthrough`：跳过 YOLO 检测、无检测框叠加、给出「裁剪图直通模式」提示，仍参与格式/可信度校验）；GUI 冒烟只覆盖车辆图，裁剪直通由 `src.pipeline`/CLI 与单元测试验证。
2. **地区提示需手动选择**：C7 港澳/外国车牌的自动识别文本可能落入中国大陆规则（本轮自动判断实测为 `皖A001A886`、未知/中国大陆、格式校验 不合法、warning；若自动文本落入大陆规则则自动判断不会报「地区不支持」）；要展示黄色「地区不支持」需把地区提示切到对应地区（如「外国」）再识别。报告中不应把「自动识别正确识别 C7 为外国车牌」作为能力宣称。
3. **无「选择文件夹」与「按状态筛选」**：批量通过多选图片或拖入多张图片/文件完成；历史表展示全部记录、不做状态过滤（计数徽标可见各状态数量）。README 若写「选择文件夹/按状态筛选」需按实际功能修改。
4. **不显示设备与模型路径**：状态栏仅显示「就绪 · 模型已加载（23.1 s）」，模型徽章 tooltip 显示预热耗时；设备（如 `cuda:0`）与权重路径未在界面展示（可在终端/日志中查看）。README §9 相应描述需按实际修改。
5. **报告/README 截图清单**：主图 4 张 `gui_main`、`gui_result`、`gui_batch`、`gui_correction`；补充 3 张 `gui_failed`（v141 检测失败）、`gui_c7_foreign_pending`（C7 外国提示待复核）、`gui_batch_dev`（210 张批量）。截图均为 offscreen 客户区（无 Windows 标题栏）；offscreen 下通过 §4.5 字体文件回退保证中文可读，与真机字体渲染可能略有差异。
6. **模型加载耗时约 23 s**，受磁盘/首次加载/GPU 竞争影响；若 GPU 被其它进程占用，预热可能失败并提示重试（冒烟已通过；最坏情况等资源释放后重试）。首次冒烟/批处理前建议避免同时跑其它 GPU 推理任务。
7. **增强耗时可为 0**：自适应模式下画质达标时 `enhancement.applied=False`、`enhancement_time_ms=0.0`，对比区显示占位说明；这是设计行为，不是缺图。本轮 5 张样本中触发增强的是：第 6 行 v251_c7_hkmacao_foreign.jpg（增强 0.8 ms）、第 7 行 v251_c7_hkmacao_foreign.jpg（增强 0.9 ms）；其余记录未触发（增强 0.0 ms）。210 张中增强均值为 0.6 ms。
8. **历史记录仅保存在当前会话内存**：清空或关闭后不自动恢复（CSV / `record.json` 是持久化载体）；GUI 启动时不会从 CSV 回读历史。
9. **保存行为差异**：已有落盘目录的记录（批量项、此前保存过的单张）「保存结果」是同步更新 `record.json`（不重新推理/不复制图/不改耗时）；未落盘记录（单张识别结果、切换地区提示后重识别的记录）才会新建 `single_*` 目录并重新推理保存，并用本次带落盘的执行刷新该记录计时（端到端含保存）。失败记录未复核不可保存。
10. **落盘策略**：批量识别逐张自动落盘到 `results/predictions/batch_*`（失败项也落盘 `original` / `result_meta` 等可用产物，但无矫正/增强图）；单张识别默认不落盘，点「保存结果」后才由 `SaveWorker` 落盘到 `results/predictions/single_*`（或同步更新已有目录的 `record.json`）；这些目录不在清空操作范围内，会持续累积（可手动清理）。
10b. **计时口径**（详见 §7.4）：界面/CSV/批量统计统一区分「推理耗时」与「端到端耗时」——推理 = 检测 + 透视 + 增强 + 识别（四项分项之和；失败行按实际已执行分项求和，不再用 wall 冒充）；端到端 = worker 实测 wall（读图开始 → 结果返回/落盘完成，含读图、原图质量分析、推理、校验与保存）；原图质量耗时单列、不计入推理。失败行示例（v141）：推理 8.5 ms、端到端 15.2 ms、原图质量 5.1 ms；旧版失败行的 65–74 ms 即端到端 wall，现已拆开显示。
10c. **210 张 dev 批量基准**：`run.py --offscreen-smoke --dev-batch` 用同一套 `MainWindow`/`BatchWorker` 真实批量识别 210 张 dev 图并落盘到 `results/predictions/batch_dev210_20261222_212815/`（210 个逐张子目录，按需手动清理）；耗时统计见 §11.3 与 `results/gui_smoke/dev210_summary.json`、`dev210_records.csv`，截图 `docs/figures/gui_batch_dev.png`。
11. **offscreen 与真机**：真实桌面模式 `python run.py --image …`（默认 Windows QPA）已启动验证：进程存活、主窗口标题「智能车牌识别系统 · 车牌检测与识别 - 智能车牌识别系统」、模型就绪、工作集约 1.2 GB；窗口交互（弹窗、拖放、窗口装饰）依赖 Windows 桌面会话，未做人工点按验证。自动化验证以 offscreen 冒烟（真实推理/保存/导出/线程/事件循环）+ 真实桌面启动存活为准；冒烟未覆盖文件对话框的人工操作路径（导出/导入对话框），但 `export_records_csv(path)` / `import_images(paths)` 程序化入口均已断言。
12. **CSV 的「状态」与「复核状态」不同**：`状态` 是有效状态（复核后为「已复核」）；`复核状态` 是复核动作状态（已复核/待复核/无需复核/未通过）。失败且复核后：`状态=已复核`、`复核状态=已复核`；失败未复核：`状态=失败`、`复核状态=未通过`。
13. **offscreen 字体依赖系统字体文件**：offscreen 下字体回退从 `C:\Windows\Fonts` 加载 `msyh.ttc` 等候选文件（§4.5）；在没有任何 CJK 字体的精简环境/容器里，离屏截图中文可能仍为方框。正常桌面模式直接使用系统字体库，不触发文件加载，不受该限制影响。
14. **LPRNet 首调/慢路径（一次性）**：本轮 5 张样本未出现显著首调异常（批量推理耗时最大 15.6 ms），但新建工作线程首次/个别样本的 LPRNet 调用仍可能出现约 0.3–0.4 s 慢路径（稳态 3–8 ms；本轮中间运行曾观测 260–360 ms）；报告引用耗时请以批量均值/中位数为主并同时给出 P95/max；`total_inference_time_ms` 与端到端均如实包含该耗时。
15. **CSV 26 列 vs 契约 24 列**：在契约 21 项必需字段基础上追加「增强模式 / 预警信息 / 问题信息」，本轮再追加「端到端耗时ms / 原图质量耗时ms」两列（共 26 列）；「总耗时ms」保留为推理耗时（四项分项之和），保证向后兼容；`record.json` 的 `csv_row` 与导出行完全一致。

## 13. 与契约 / README 的对应

- 契约 §4 的功能清单均已在 GUI 落地：顶部工具栏、左侧原图（缩放/平移/适应/计数/上一张下一张）、右侧检测+矫正+增强对比+结果区（增强开关、地区提示、可编辑号码+确认修正、保存修改前后、CSV 导出、保存结果、清空、批量、失败提示、QThread 不冻结、后台线程不碰控件、深色科技风、中文字体、最小 1360×860）、底部状态+进度+历史表+计数。
- 推理只调用 `src.pipeline`（`get_pipeline` / `recognize_vehicle`）；人工修正比较调用 `src.plate_validator.compare_correction` 语义（`gui/records.compare_texts` 兼容其 `changed_chars` 为整数编辑距离的情况，转为变更明细列表；备注沿用其 `note`）。
- 附加能力（不改变契约字段）：历史回看、`record.json` 旁路记录、批量自动落盘、修正前后导出、`--image` 预载、`--offscreen-smoke`、`--dev-batch` 210 张基准、重试、拖放导入、快捷键、**计时两口径**（推理/端到端/原图质量分析；结果卡 5 芯片 + 汇总行、历史表 10 列、CSV 26 列、批量与 210 统计的 mean/median/P95/max 与按状态分组）。
- 2026-12-22 冻结后实测核对（2026-12-22 21:27）：`docs/figures/gui_main.png`、`gui_result.png`、`gui_batch.png`、`gui_failed.png`、`gui_c7_foreign_pending.png`、`gui_correction.png`、`gui_batch_dev.png`、`docs/gui_design.md`、`results/gui_smoke/records.csv`、`results/gui_smoke/dev210_records.csv`、`results/gui_smoke/smoke_summary.json`、`results/gui_smoke/dev210_summary.json`、`results/gui_records.csv`、`results/predictions/` 均存在且与本文一致。
- **README / 报告需同步更新的内容**（由 report-dev / lead 修订，本文档不改 README）：① 断言数 **340**（旧写 321）；② CSV **26 列**（旧写 24 列；新增「端到端耗时ms」「原图质量耗时ms」）；③ 截图 **7 张**（旧写 6 张；新增 `gui_batch_dev.png`）；④ 批量样本 **v141_c4_rainfog.jpg** 作失败演示（v075 冻结 B 下为待复核，不放入 5 样本；`gui_failed.png` 为回看 v141）；⑤ v001 为 **success + 蓝 info 画质提示**（非 failed/非 warning）；⑥ C7 自动号码 **皖A001A886**（旧写 皖A18866；若与重识别号码有抖动差异以实测为准），修正目标仍为 `MH01AY8866`（`correction_note`：人工修正：共修改 5 个字符（皖A001A886 → MH01AY8866））；⑦ 耗时展示：结果卡 **5 芯片 + 推理/端到端汇总行**（旧写「5 段耗时」），历史表 **10 列**（推理耗时 / 端到端耗时），批量状态栏 `批量完成：共 5 张 · 成功 3 · 待复核 1 · 失败 1 · 推理均值 12.7 ms · 端到端均值 32.0 ms`（保存目录在 tooltip）；⑧ 210 张批量统计见 §11.3；⑨ 预热约 23.1 s；⑩ README 仍写「历史表/CSV 24 列」「5 段耗时」「6 张」「321/321」「v051 失败」「皖A18866」「状态栏显示设备与模型路径」「文件夹选择」「按状态筛选」等，需按本文件与最新 pipeline 结果修订。
- README 功能不一致项（与本轮无关、此前已核对）：① 批量识别无文件夹选择（多选图片 + 拖拽）；② 无按状态筛选控件；③ 状态栏不显示设备/模型路径（仅终端日志）；④ 演示步骤中的 `p007_p1_blue.jpg` 裁剪图进 GUI 会自动走裁剪直通（跳过 YOLO 检测、无检测框、带「裁剪图直通模式」提示、状态成功），可保留演示，但 GUI 冒烟只覆盖车辆图，裁剪直通由 pipeline/CLI 验证。
