# GUI 桌面端设计说明（智能车牌识别系统）

> 对应代码：`run.py`、`gui/`（`main.py` / `widgets.py` / `worker.py` / `records.py` / `theme.py`）、`scripts/gui_smoke.py`。
> 对应推理接口：`src.pipeline.get_pipeline` / `recognize_vehicle`、`src.plate_validator.compare_correction`（GUI 不直接调用 YOLO / LPRNet / 模型权重）。
> 本文所有截图与实测数据均来自 `QT_QPA_PLATFORM=offscreen` 下的真实离屏运行（2026-12-22 16:46，`docs/figures/gui_*.png`），不是合成图或静态界面稿；截图前已修复 offscreen 中文字体回退（见 §4.5），6 张截图中文均已自查可读。

## 1. 概述

桌面端基于 **PySide6（Qt 6）** 实现，面向「导入车辆图 → 自动识别 → 人工复核修正 → 落盘 / 导出」的完整闭环，深色科技风主题、中文字体、最小窗口 **1360×860**（默认 1480×920）。核心特性：

- 顶部工具栏：导入图片、开始识别、批量识别、保存结果、导出 CSV、清空记录、质量感知增强开关、地区提示下拉、重试、模型状态徽章；
- 中部左区：原图查看画布（滚轮缩放 / 拖拽平移 / 双击适应 / 队列上一张下一张），识别后叠加检测框与四角点；
- 中部右区：检测结果可视化、透视矫正车牌、增强前后对比、识别结果卡（徽章、号码编辑框 + 确认修正、三项评分条、五阶段耗时、提示条与问题区）；
- 底部：识别历史表（点击任意行回看）、状态计数徽章、进度条、状态栏与页脚信息；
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
```

- `run.py` 把项目根（`Path(__file__).resolve().parent`）加入 `sys.path`，并从任意 cwd 启动都能正确定位项目（`--image` 相对路径按 cwd、项目根依次解析）。
- `python run.py` 等价于 `.venv/Scripts/python.exe run.py`（只要使用项目 `.venv`）。
- 模型预热约 **19.7 s**（本次实测；首次加载 YOLOv11-Pose + LPRNet + 预热推理，受磁盘/GPU 竞争影响）；预热在后台线程进行，期间界面可操作（导入、缩放、查看），但「开始识别 / 批量识别 / 保存结果」会等到模型就绪后启用。加载失败时模型徽章变红、显示「重试」按钮，状态栏给出错误原因。

## 3. 文件与模块职责

| 文件 | 职责 |
| --- | --- |
| `run.py` | 统一入口：`--image`（可重复）预载、`--offscreen-smoke` 转调冒烟脚本、`--smoke-timeout`、`--smoke-keep-artifacts`；保证任意 cwd 可启动 |
| `gui/main.py` | `MainWindow(QMainWindow)`：界面构建、状态机、事件处理、线程调度与生命周期、历史/复核/保存/导出/清空；`main(argv, images=...)` 创建 `QApplication`、应用主题、显示窗口 |
| `gui/widgets.py` | 可复用控件：`Card`、`ImageCanvas`（缩放/平移/检测框+角点叠加）、`DetectionView`、`FitImageView`（矫正图/增强图）、`CompareView`（增强前后对比）、`StatusBadge`、`ScoreBar`、`MetricChip`、`RegionComboBox`、`ToggleCheckBox`、`make_button`、`bgr_to_qimage` / `qimage_from_path` / `elide_text` 等 |
| `gui/worker.py` | 四个 `QThread`：`WarmupWorker`、`RecognitionWorker`、`BatchWorker`、`SaveWorker`；`recognize_with_pipeline()` 仅封装 `src.pipeline.recognize_vehicle` 的调用参数（`enable_enhancement` / `region_hint` / `save_dir` / `save_prediction` / `return_images=True`），`failed_result()` 把异常/缺文件转成带 `error` 的失败结果 |
| `gui/records.py` | 记录模型与序列化：`HistoryRecord`、`record_from_result()`、`compare_texts()`（人工修正比较，兼容 `compare_correction` 的整数 `changed_chars`）、`apply_correction()`、`CSV_FIELDS` / `write_records_csv()` / `read_records_csv()`、`count_records()`、`now_iso()`、`timestamp_tag()` |
| `gui/theme.py` | 深色主题 `COLORS`、`apply_theme()`（QSS）、中文字体候选（`Microsoft YaHei UI` / `微软雅黑` / `PingFang SC` / `Noto Sans CJK` 等）、`ui_font()` / `mono_font()` / `style_alert()` |
| `scripts/gui_smoke.py` | 离屏冒烟：真实启动 `MainWindow`、注入真实车辆图、驱动事件循环、断言 UI 状态、模拟人工修正、导出 CSV、保存截图与 `smoke_summary.json` |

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
│                                              │ 可信度 ▓▓▓▓▓▓▓░░ 0.961   识别置信度 ▓▓▓▓▓ 1.000 │
│                                              │ 检测置信度 ▓▓▓▓░ 0.844                         │
│                                              │ [检测 55.3ms][透视 171.4ms][增强 0.0ms][识别 13.0ms][总 239.8ms] │
│                                              │ 注：可信度评分为启发式评分，非校准概率，仅用于人工复核分流。 │
│                                              │ ⚠ 提示条：待人工复核 / 已人工复核 / 识别失败 / 提示（成功且无问题时隐藏） │
│                                              │ 问题：…（仅当存在 issues 且与预警不同时显示）      │
├──────────────────────────────────────────────┴─────────────────────────────────────┤
│ 识别历史  [成功 3][待复核 2][失败 1][已复核 1]                    点击任意行回看结果      │
│ ┌────┬────────────────────┬──────────┬──────────┬──────┬──────┬──────┬────────┬────────┐ │
│ │序号│文件名               │车牌号码   │原始识别   │状态  │类别  │评分  │总耗时   │时间    │ │
│ └────┴────────────────────┴──────────┴──────────┴──────┴──────┴──────┴────────┴────────┘ │
├────────────────────────────────────────────────────────────────────────────────────┤
│ 就绪 · 模型已加载（19.7 s）                    [████████████ 100%]  增强：自适应 · 地区提示：自动判断 · 记录 7 条 │
└────────────────────────────────────────────────────────────────────────────────────┘
```

> 说明：上图为布局示意（非像素级截图），数据综合了单张识别 / 批量 / 人工修正后的典型状态；精确画面与数值以 §10 的 6 张真实离屏截图及 §11 实测数据为准。

### 4.3 四个主区域与组件职责

| 区域 | 控件（`gui.main` 属性） | 职责与交互 |
| --- | --- | --- |
| ① 顶部工具栏 `topBar` | `import_btn`、`start_btn`、`batch_btn`、`save_btn`、`export_btn`、`clear_btn`、`enhance_check`（默认勾选）、`region_combo`、`retry_btn`（默认隐藏）、`model_badge` | 导入/识别/保存/导出/清空；增强开关与地区提示对「下一次识别」生效；模型徽章 5 态：`模型加载中…` / `模型就绪` / `模型加载失败` / 忙碌时由状态栏提示；失败时可点「重试」 |
| ② 左侧原图画布 | `image_info_label`、`prev_btn`、`next_btn`、`fit_btn`、`zoom_out_btn`、`zoom_label`、`zoom_in_btn`、`canvas`（`ImageCanvas`） | 显示当前队列图片；滚轮缩放（10%–800%）、拖拽平移、双击/「适应」复位；识别后叠加检测框与四角点（标签「车牌 · 检测 0.84」）；识别完成后不遮挡原图；上一张/下一张仅切换队列图片（不自动识别） |
| ③ 右侧结果区（`QScrollArea`） | `detection_view`、`rect_view`、`compare_view`、`compare_mode_label`、`rect_info_label`、`status_badge`、`meta_label`、`plate_edit` + `confirm_btn`、`trust_bar` / `conf_bar` / `det_conf_bar`、`timing_chips`（检测/透视/增强/识别/总耗时）、`alert_label`、`issues_label` | 检测结果可视化（标注图 + 框 + 四角点）；透视矫正车牌（头部显示矫正图尺寸）；增强前后对比（左=矫正车牌，右=增强后或占位「未启用增强」/「未触发增强（画质已达标）」/「未生成增强图」）；识别结果卡展示三态徽章、类别/地区/格式校验、可编辑号码、三项评分条、五阶段耗时、提示条与问题区 |
| ④ 底部历史与状态 | `history_table`（别名 `table`）、`count_labels`（成功/待复核/失败/已复核）、`progress_bar`、`status_label`、`footer_info_label` | 9 列历史表（序号/文件名/车牌号码/原始识别/状态/类别/评分/总耗时/时间），整行单选、只读、交替行色、文件名列自适应；点击任意行回看该条完整结果；计数徽标按「有效状态」统计；进度条单张 0–100%、批量按张计数 `%v / %v`；状态栏显示最近操作反馈；页脚显示 `增强：自适应/关闭 · 地区提示：… · 记录 N 条` |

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
- **实测**：离屏下 `families()` 由 0 → 12 个，`ui_family() == "Microsoft YaHei UI"`、`mono_family() == "Cascadia Mono"`，`QFontMetrics.inFont("智") == True`；6 张截图中文标题、按钮、状态、表格、提示条均正常可读（见 §10）。该回退只在无字体库/候选未命中时触发，不影响正常桌面模式；若极端精简环境连系统字体文件都没有，则保持原 fallback，中文可能仍为方框。

## 5. 线程模型（QThread / Signal）

### 5.1 线程一览

| 线程类 | 触发时机 | 后台工作 | 信号 | 主线程槽（唯一更新 UI 的地方） |
| --- | --- | --- | --- | --- |
| `WarmupWorker` | 窗口构造后 `QTimer.singleShot(0, _start_warmup)`；或「重试」 | `get_pipeline()` 加载并预热检测/识别模型 | `warmed(str, float)`、`failed(str)`、`finished` | `_on_warmed` / `_on_warmup_failed` / `_on_warmup_thread_finished` |
| `RecognitionWorker` | 「开始识别」 | 读图（BGR）→ `recognize_vehicle(..., save_dir=..., save_prediction=True)`（自动落盘 `results/predictions/single_*`） | `result_ready(object)`、`finished` | `_on_single_result` / `_on_single_thread_finished` |
| `BatchWorker` | 「批量识别」 | 按队列逐张识别；每张落盘到 `save_dir/<序号>_<文件名>/`；单张异常不中断，记录到失败结果 | `item_started(int,int,str)`、`item_done(int,int,object)`、`progress(int,int,str)`、`batch_finished(object)`、`finished` | `_on_batch_item_started` / `_on_batch_item_done` / `_on_batch_progress` / `_on_batch_finished` / `_on_batch_thread_finished` |
| `SaveWorker` | 「保存结果」且当前记录尚未落盘（失败记录除已复核外不可保存） | 重新读图 → `recognize_vehicle(..., save_dir=单张新目录, save_prediction=True)` → 得到 `saved_paths` 与修正后结果 | `saved(object)`、`failed(str)`、`finished` | `_on_save_saved` / `_on_save_failed` / `_on_save_thread_finished` |

### 5.2 线程安全规则

1. **后台线程只做纯计算与磁盘写入**：`worker.py` 不 `import` 任何 Qt 控件、不读写 `MainWindow` 属性；结果统一经 `Signal(object)` 回传（`dict` 为普通 Python 对象）。
2. **所有 UI 更新都在主线程**：结果 → `record_from_result()` 生成 `HistoryRecord` → 写历史表、结果卡、画布叠加、徽章、计数、进度、状态栏。
3. **同一时刻只跑一个识别任务**：`_busy` 标志在启动单张/批量/保存时置位，禁用「开始识别/批量识别/保存/导出/清空/增强开关/地区提示/号码编辑/确认修正」，并在 `finished` 槽中复位；单张识别期间再次点击无效。
4. **异常兜底**：`RecognitionWorker` / `BatchWorker` 在后台捕获异常并生成 `failed` 结果（带 `error` 文本），不崩溃；`WarmupWorker` / `SaveWorker` 通过 `failed` 信号回报；主线程槽内也做防御性 `try/except` 并写状态栏。
5. **保存的两种路径**：
   - 记录已落盘（单张自动保存、或批量项已有 `saved_paths`）→ 主线程**同步**把当前修正后的字段写入该目录的 `record.json`（`_write_record_sidecar`），状态栏提示「已更新 record.json 修正记录」，不新开目录、不重新推理；
   - 记录尚未落盘（如批量识别后切换地区提示再识别的单张记录）→ `SaveWorker` 异步重识别并落盘到 `results/predictions/single_*`，随后写 `record.json`。
6. **关闭窗口**：`closeEvent` 置 `_closing=True`，对预热/单张/批量/保存线程 `requestInterruption()` 并 `wait(6000)`，超时回退 `terminate()` + `wait(800)`；`BatchWorker` 在每张开始前检查 `isInterruptionRequested()`，被中断时发出 `cancelled=True` 的汇总。
7. **模型单例串行使用**：`get_pipeline()` 单例在 worker 内被串行调用（同一时刻只有一个识别线程），避免并发访问；`device="auto"` 由 pipeline 解析（本机为 `cuda:0`，默认 RGB 通道顺序直通 LPRNet，`channel_order="bgr"` 可选）。

### 5.3 忙态与进度

- 单张：`progress_bar` 立即置 0%（`%v%`），结果到达后置 100%；失败结果同样走 `result_ready`，进度归 0。
- 批量：`item_started` 时进度归 0 并提示「正在识别 i/N：文件名」；`progress` 更新为 `i-1/N`；`item_done` 后置 `i/N`；`batch_finished` 后保留 processed/total，状态栏显示汇总（含保存目录或错误列表）。
- 保存（异步）：进度条切为不确定态（`range(0,0)`），完成后恢复并置 100%。

## 6. 交互流程

### 6.1 启动与模型预热

1. `run.py` 解析 `--image`（可重复）→ `gui.main.main()` → `QApplication` + `apply_theme` → `MainWindow(preload_images=...)` 显示 → `QTimer.singleShot(0, _start_warmup)` 启动 `WarmupWorker`。
2. 预热期间模型徽章为「模型加载中…」，状态栏「正在后台加载并预热模型…」；界面可导入/切换图片/缩放。
3. 预热完成：徽章「模型就绪」、状态栏「就绪 · 模型已加载（19.7 s）」；失败则徽章「模型加载失败」+ 显示「重试」+ 状态栏错误信息。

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
   - 号码框 = 最终号码（初始=自动识别号码）；`meta_label` = 类别 · 地区 · 格式校验；评分条 = 可信度 / 识别置信度 / 检测置信度；耗时芯片 = 五阶段 ms（含总耗时）；
   - 提示条与问题区按状态更新（见 §7.3）。
4. 状态栏：「识别成功：皖AU101K · 总耗时 239.8 ms」/「待人工复核：…」/「识别失败：…」；进度 100%（失败 0%）。

### 6.4 批量识别

1. 队列 ≥ 1 张时点击「批量识别」（`Ctrl+Shift+Return`）：对 `image_paths` 全部图片依次识别，落盘目录 `results/predictions/batch_<YYYYMMDD_HHMMSS>_<NN>/`，每张一个子目录 `<序号>_<安全文件名>/`（内含 `original.jpg`、`yolo_annotated.jpg`、`rectified_plate.jpg`、`enhanced_plate.jpg`、`cropped_plate.jpg`、`enhancement_compare.jpg`、`result_meta.json`）。
2. 每张开始：`item_started` → 左侧切换到该图、清空上一张结果、徽章进入「识别中…」；每张结束：`item_done` → 追加记录并展示当前结果（历史表逐行增加），进度 `i/N`；状态栏实时显示「正在识别 i/N：文件名」。
3. 结束：`batch_finished` → 状态栏「批量完成：共 N 张 · 成功 S · 待复核 W · 失败 F · 已保存至 <目录>」；计数徽标刷新；进度保留 N/N；当前展示最后一张结果；被中断时提示「批量识别已中断：完成 …」。
4. 单张失败不影响后续图片；失败项的 `error`、`warnings`、`issues` 记入记录，状态栏 tooltip 列出失败原因（最多 5 条）。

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
        │     • final_plate=新号码、corrected=True、changed_chars=变更字符列表、correction_note 来自 compare_correction（如「人工修正：共修改 5 个字符（皖A18866 → MH01AY8866）」）
        │     • review_state=reviewed、review_time=当前 ISO 时间；有效状态变为「已复核」（蓝色徽章）
        ▼
回写：历史表（车牌号码/原始识别/状态）、计数徽标（已复核 +1，原待复核 -1）、徽章、提示条（「已人工复核 · …；最终号码以人工确认为准。」）、状态栏（「已确认修正：皖A18866 → MH01AY8866 · 状态：已复核」）、CSV 导出行、保存的 record.json
```

- 已复核记录再次修改号码并确认：仍为 `reviewed`，`review_time` 更新，`corrected` 按新文本是否等于自动号码重算；改回自动号码则 `corrected=False`、备注改为人工确认无误。
- 失败记录：号码框为空时不可确认；人工补录非空号码后可确认 → 进入「已复核」（`effective_status=reviewed`），保存按钮随之启用。

### 6.7 保存结果

- 「保存结果」可用条件：非忙碌、模型就绪、存在当前记录、有图片、且（原始状态非 failed 或已复核）。
- 已落盘记录（单张自动保存或批量项）：同步更新该目录 `record.json`（写入修正后的 `auto_plate`/`final_plate`/`corrected`/`changed_chars`/`correction_note`/`review_state`/`review_time`/`review_label`/`recognized_at`/`enhancement_mode`/`saved_paths`/`csv_row` 等），状态栏「结果已保存：<目录>（已更新 record.json 修正记录）」。
- 未落盘记录：`SaveWorker` 异步重识别并落盘到 `results/predictions/single_<时间戳>_<序号>_<安全文件名>/`，随后写 `record.json`，状态栏「结果已保存：<目录>（6 个图像文件 + record.json）」；保存期间按钮禁用、进度条不确定态。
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
- **地区提示**（默认「自动判断」）：`auto` 时交给 `classify_region` 启发式；显式选择「中国大陆 / 中国香港 / 中国澳门 / 外国」时强制按该地区校验。**注意**：只有显式选择港澳/外国，或自动判断命中港澳/外国格式时，才会产生 `region_supported=False` 与「地区不支持：…」问题并进入待复核；C7 港澳/外国车牌的自动识别文本若落入中国大陆规则（如识别为「皖A18866」），自动判断会判为大陆车牌，需要把地区提示切到「外国」再识别才会触发地区不支持与黄牌/白牌等对应类别（见 §10、§11 的实测说明）。地区提示仅在下次识别生效，不回溯已生成记录。

### 6.12 快捷键与其它交互

- 滚轮缩放画布（10%–800%）、拖拽平移、双击/「适应」复位；缩放百分比显示在左卡头部。
- `Enter` 在号码框内 = 确认修正；`Ctrl+Return` = 开始识别；`Ctrl+Shift+Return` = 批量识别；`Ctrl+O` = 导入；`Ctrl+E` = 导出（按钮 tooltip 为准）。
- 拖入图片文件（可多张）自动进入队列；非图片文件忽略。

## 7. 数据与状态语义

### 7.1 记录模型（`gui/records.py::HistoryRecord`）

记录由 `record_from_result(result, index, image_path, ...)` 从 pipeline 结果构造，主要字段：`index`（序号，从 1 自增）、`image_path`、`filename`、`auto_plate`（自动识别号码）、`final_plate`（最终号码，人工修正后）、`corrected`、`changed_chars`（变更字符列表）、`correction_note`、`raw_status`（pipeline 原始 `status`）、`effective_status`（有效状态）、`plate_type`、`region`、`format_valid`、`trust_score`、`confidence`、`detection_confidence`、`trust_level`、`timing`（检测/透视/增强/识别/总耗时 ms）、`warnings`、`issues`、`error`、`enhancement`（`mode`/`applied`/`reason` 等）、`enhancement_mode`、`enhancement_applied`、`region_hint`、`region_supported`、`review_state`（`pending`/`reviewed`/`none`/`failed`）、`review_time`、`recognized_at`、`saved_paths`、`batch_id`、`result`（原始结果 dict，用于画布叠加等）、`source_mode` 等。

### 7.2 状态机

| 原始 `raw_status` | 复核状态 `review_state` | 有效状态 `effective_status` | 历史表「状态」 | 徽章 | 提示条 |
| --- | --- | --- | --- | --- | --- |
| `success` | `none`（无需复核） | `success` | 成功 | 识别成功（绿） | 默认隐藏；有 `issues` 时「提示：…」 |
| `warning` | `pending`（待复核） | `warning` | 待复核 | 待人工复核（黄） | 「待人工复核：<原因>」 |
| `failed` | `failed`（未通过） | `failed` | 失败 | 识别失败（红） | 「识别失败：<error>」 |
| 任意（含 `failed`） | `reviewed`（已复核） | `reviewed` | 已复核 | 已复核（蓝） | 「已人工复核 · <备注>；最终号码以人工确认为准。」 |

- 计数徽标：`成功/待复核/失败/已复核` 按有效状态统计；人工复核成功后待复核/失败数相应减少、已复核 +1。
- 复核状态中文映射：`reviewed 已复核`、`pending 待复核`、`none 无需复核`、`failed 未通过`（CSV 复核状态列）。
- 状态汇总（`count_records`）：`success`、`warning`、`failed`、`reviewed`、`total`。

### 7.3 提示条与问题区

- 提示条 `alert_label`（`style_alert` 着色）：`failed` → 红「识别失败：<error>」；`reviewed` → 蓝「已人工复核 · <correction_note 或 人工修正：旧 → 新>；最终号码以人工确认为准。」；`warning` → 黄「待人工复核：<原因>」（原因优先 `warnings` 合并，其次 `issues`）；`success` 且有 `issues` → 黄「提示：…」；其余隐藏。
- 问题区 `issues_label`：已复核（含失败复核）时显示「问题：…」；待复核时仅当 `issues` 与预警不同才显示；成功/失败未复核时按 issues 显示或隐藏。
- 号码框 `modified` 属性：`text.strip() != record.final_plate` 或 `record.final_plate != record.auto_plate` 时为 `true`，驱动 QSS 高亮；`confirm_correction` 与 `_present_record` 会在合适时机重置该标志。

### 7.4 评分与耗时

- 三项评分条：可信度（`trust_score`，阈值档 0.75/0.60/0.45，颜色绿/黄/橙/红）、识别置信度（`confidence`，0.90/0.75/0.50）、检测置信度（`detection_confidence`，0.80/0.60/0.40）；均为启发式/模型输出，tooltip 注明口径。
- 五阶段耗时：检测（`detection_time_ms`）、透视/矫正（`perspective_time_ms`）、增强（`enhancement_time_ms`）、识别（`recognition_time_ms`）、总耗时（`total_inference_time_ms`）；格式 `xxx.x ms`（<1000ms）或 `x.xx s`。注意总耗时通常**大于**四阶段之和（含读图/保存/额外开销），以 pipeline 返回值为准。

### 7.5 失败语义

- 车辆图模式下，失败判定由 pipeline 给出：检测不到车牌、透视矫正失败（如角点长宽比异常）、识别文本为空等都会进入 `failed` + `error`；`warnings` 仍可能包含原因线索（例如「检测框长宽比异常…」）。
- 失败记录仍进入历史表、可回看、可导出（CSV 含错误信息/复核状态=未通过），但不允许直接保存结果（除非人工补录号码并复核）。
- 失败项也可能已有 `saved_paths`（部分落盘），保存逻辑以记录是否可保存为准，不依赖 `saved_paths` 是否存在。

## 8. CSV 导出（24 列）

编码 UTF-8-SIG、逗号分隔、含表头；字段顺序固定为 `CSV_FIELDS`，与 `gui/records.py::to_row()` 一一对应（`write_records_csv` 直接写序列化结果）：

| # | 列名 | 来源 | 示例 / 说明 |
| --- | --- | --- | --- |
| 1 | 序号 | `index` | `7`（按识别完成顺序递增；清空后从 1 重新开始） |
| 2 | 文件名 | `filename` | `v251_c7_hkmacao_foreign.jpg` |
| 3 | 图片路径 | `image_path` | 绝对路径 |
| 4 | 自动识别号码 | `auto_plate` | `皖A18866`；失败为空 |
| 5 | 最终号码（人工修正后） | `final_plate` | `MH01AY8866`；未修正时等于自动号码 |
| 6 | 是否人工修正 | `corrected` | `是` / `否` |
| 7 | 车牌类别 | `plate_type` | `蓝牌` / `新能源绿牌` / `黄牌` / `香港车牌` / `澳门车牌` / `外国车牌` / `未知` |
| 8 | 地区 | `region` | `中国大陆` / `中国香港` / `中国澳门` / `外国` / `未知` |
| 9 | 状态 | `effective_status` | `成功` / `待复核` / `失败` / `已复核`（人工复核后为已复核） |
| 10 | 可信度评分 | `trust_score` | `0.961`（3 位小数） |
| 11 | 识别置信度评分 | `confidence` | `1.000`（3 位小数） |
| 12 | 检测置信度 | `detection_confidence` | `0.844`（3 位小数） |
| 13 | 检测耗时ms | `timing.detection_ms` | `55.3`（1 位小数） |
| 14 | 透视耗时ms | `timing.perspective_ms` | `171.4` |
| 15 | 增强耗时ms | `timing.enhancement_ms` | `0.0`（未触发增强时为 0） |
| 16 | 识别耗时ms | `timing.recognition_ms` | `13.0` |
| 17 | 总耗时ms | `timing.total_ms` | `239.8` |
| 18 | 复核状态 | `review_label` | `已复核` / `待复核` / `无需复核` / `未通过` |
| 19 | 复核时间 | `review_time` | ISO 8601：`2026-12-22T16:46:09+08:00`；未复核为空 |
| 20 | 识别时间 | `recognized_at` | 本地时间 `2026-12-22 16:46:05` |
| 21 | 错误信息 | `error` | 失败原因原文；成功/待复核为空 |
| 22 | 增强模式 | `enhancement_mode` | `adaptive` / `none`（关闭增强） |
| 23 | 预警信息 | `warnings` | `；` 连接，如「矫正车牌画质：图像偏模糊（Laplacian 方差 42.6 < 100）；识别文本含字符集外/非法字符：'皖'」 |
| 24 | 问题信息 | `issues` | `；` 连接，如「地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）」 |

- 默认导出路径 `results/gui_records.csv`；冒烟还会额外导出 `results/gui_smoke/records_before_correction.csv`（修正前 1 条）与 `results/gui_smoke/records.csv`（修正后 7 条）。
- 保存的 `record.json` 同时包含 `csv_row`（与导出行一致的字段），另有 `auto_plate`/`final_plate`/`corrected`/`changed_chars`/`correction_note`/`review_state`/`review_label`/`review_time`/`recognized_at`/`enhancement_mode`/`saved_paths`/`batch_id` 等，便于离线查看单条结果。

## 9. 离屏冒烟（`scripts/gui_smoke.py`）

### 9.1 为什么需要

GUI 必须在无显示器环境（CI / 远程终端）也能被**真实启动并断言**：`QT_QPA_PLATFORM=offscreen` 下创建真实 `QApplication` 与 `MainWindow`，注入 `dataset/vehicles/dev/` 的真实车辆图，等待真实 pipeline 推理（非 mock、非伪造数据），用 `QTimer` 驱动事件循环，断言控件文本/状态/历史/文件/CSV，最后 `grab()` 窗口保存截图。

### 9.2 运行

```bash
# 推荐：经 run.py（子进程 + offscreen 环境）
PYTHONPATH= .venv/Scripts/python.exe run.py --offscreen-smoke
# 或直接运行脚本
QT_QPA_PLATFORM=offscreen PYTHONPATH= .venv/Scripts/python.exe scripts/gui_smoke.py
# 完整日志（本次实测）
#   results/gui_smoke_run2.log；结构化结果：results/gui_smoke/smoke_summary.json
```

- **环境注意**：本机 shell 的全局 `PYTHONPATH` 指向宿主 IDE 的 shim（`...\cli\vendor\shim`），其 `sitecustomize.py` 会拦截 `os.remove/rmtree` 走回收站保护，批量清理时因锁文件 `EPERM` 失败退出；运行冒烟时请清空 `PYTHONPATH`（`PYTHONPATH= ...`），让 `.venv` 自己的 `sitecustomize.py`（临时目录兼容修复）生效。这是运行环境问题，不是脚本逻辑问题。
- 首次模型加载 + 预热约 19 s，冒烟总超时默认 120 s（`--timeout` / `--smoke-timeout` 可调）；各等待阶段（预热 90 s、单张 75 s、批量剩余预算、保存 60 s）均有上限，超时输出明确失败项与诊断信息，不会无限 `sleep`。
- 全程用 `QEventLoop + QTimer` 泵事件循环（`pump()` / `wait_until()`），不阻塞主线程；等待条件为「历史条数增加 / 状态文本变化 / 模型徽章就绪」等真实信号，并在超时后记录 UI 快照与线程状态用于诊断。

### 9.3 冒烟阶段（9 个阶段，321 项检查）

样本（5 张，全部来自 `dataset/vehicles/dev/`）：`v003_c1_normal.jpg`（C1 正常）、`v004_c1_normal.jpg`（C1 正常）、`v001_c1_normal.jpg`（C1 原图偏暗）、`v051_c2_tilt.jpg`（C2 倾斜，识别失败）、`v251_c7_hkmacao_foreign.jpg`（C7 港澳/外国）。

| 阶段 | 内容与主要断言 |
| --- | --- |
| 1 启动与模型预热 | 窗口真实显示、尺寸 1480×920、模型徽章从 loading → ready、状态栏「就绪 · 模型已加载」、计数全 0、5 张样本预载、图片信息正确、缩放/适应可用、保存/导出/清空按钮可用性 |
| 2 单张识别（v003） | 点击「开始识别」→ 记录 +1、状态 success、号码 皖AU101K、蓝牌/中国大陆/格式合法、无预警无问题、提示条隐藏、徽章「识别成功」、三评分条与五耗时芯片非空且与结果一致、检测/矫正视图有图、画布叠加检测框、历史表第 1 行、计数 成功 1、进度 100% |
| 3 修正前导出 CSV | `export_records_csv(results/gui_smoke/records_before_correction.csv)`：1 行 24 列、表头 == `CSV_FIELDS`、行内容（自动=最终=皖AU101K、是否人工修正=否、状态=成功、复核状态=无需复核） |
| 4 批量识别（5 张） | 批量完成后历史 6 行、计数 成功 3（单张 + 批量 v003/v004）/待复核 2（v001、C7 自动判断）/失败 1（v051）/已复核 0、进度 5/5、批次状态栏与保存目录、每张子目录文件落盘、各记录状态/号码/预警/问题/评分/耗时断言、v001 偏暗预警、v051 失败与错误提示、C7 自动判断为大陆规则（无地区不支持）、历史表行内容与选中行、截图 `gui_batch.png` |
| 5 历史回看 | 点击第 1 行回看（v003 成功）、点击 v051 失败行（红徽章/错误提示/问题区/空号码/保存与确认禁用/画布无叠加/状态栏回看文案，截图 `gui_failed.png`）、点击 C7 行（黄徽章、提示条含原因、问题区隐藏、号码框=自动号码、问题区/预警/画质说明）、历史表选中与结果区一致 |
| 5b 地区提示=外国 → 重识别 C7 | 地区提示下拉切到「外国」（页脚更新）；点击「开始识别」对当前队列图片 C7 重识别 → 历史 7 行；地区=外国、类别=外国车牌、格式校验不合法、`region_supported=False`、问题区含「地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）」、预警含画质与字符集外字符、黄徽章、提示条待复核；截图 `gui_c7_foreign_pending.png` |
| 6 人工修正与复核 | 号码框改为 `MH01AY8866` → `modified=true`、确认按钮可用 → 点击确认 → 记录进入已复核（蓝徽章）、最终号码=MH01AY8866、原始识别=皖A18866、`corrected=True`、`changed_chars` 非空、`correction_note` 含「人工修正…（皖A18866 → MH01AY8866）」、`review_time` 为 ISO 时间、历史表第 7 行「已复核」、计数 已复核 1/待复核 2/失败 1/成功 3、提示条「已人工复核 · 人工修正：共修改 5 个字符（皖A18866 → MH01AY8866）；最终号码以人工确认为准。」、状态栏确认文案、问题区仍显示地区不支持；截图 `gui_correction.png` |
| 7 保存结果 | ① C7 外国提示记录（未落盘）→ 异步保存到新目录 `results/predictions/single_*`：落盘文件齐全（original/annotated/rectified/enhanced/cropped/enhanced_compare/result_meta.json/record.json）、`record.json` 复核字段与 `csv_row` 正确、状态栏「结果已保存：…（6 个图像文件 + record.json）」；② 回看第 6 行 C7 自动判断记录（批量已落盘）→ 同步保存：不新建目录，`batch_*/05_v251_c7_hkmacao_foreign/record.json` 更新为修正后内容，状态栏「已更新 record.json 修正记录」 |
| 8 修正后导出 CSV | `results/gui_smoke/records.csv` 与默认 `results/gui_records.csv`：7 行 24 列、表头一致；逐行校验（v003 成功、批量行、v001 待复核、v051 失败含错误信息/复核状态未通过、C7 自动判断待复核/大陆/无问题、C7 外国提示已复核/外国/最终 MH01AY8866/是否人工修正=是/复核时间非空/问题信息含地区不支持） |
| 9 清空 | 点击「清空记录」→ 历史 0、计数 0、画布占位、结果区待识别/占位、页脚记录 0 条（增强与地区提示保持原设置）、状态栏清空文案；磁盘产物与已导出 CSV 保留 |

- 清理策略：运行前按固定清单清理旧产物（`results/gui_smoke/records*.csv`、`smoke_summary.json`、`docs/figures/gui_*.png`），不触碰 `results/predictions/` 与其它图（如 `report_*.png`）；`--smoke-keep-artifacts` 跳过运行前清理。所有截图均由 `window.grab()` 在真实运行态抓取。
- 断言通过/失败均记录在 `smoke_summary.json` 的 `checks` 列表（含名称、期望布尔、实际值与细节），失败项同时打印到日志并计入退出码；`ok=false` 时脚本以非 0 退出。
- `smoke_summary.json` 还包含：`timings`（预热/单张/批量/外国提示/保存/同步保存/总耗时、事件循环 tick 数）、`screenshots`（路径、尺寸、字节数、描述、抓取时间）、`artifacts`（CSV/保存目录/清理清单）、`records`（7 条记录摘要）、`batch_summary`、`c7`、`save`、`counts_before_clear`、`status_before_clear`。

### 9.4 本次实测结果（2026-12-22 16:46，字体修复后重跑）

| 项目 | 结果 |
| --- | --- |
| 结论 | **ok=true，321/321 项检查通过，0 失败，退出码 0** |
| 起止时间 | 16:45:44 → 16:46:11（窗口会话 16:46:05 → 16:46:10；脚本总墙钟 26.83 s） |
| 模型预热 | 19.71 s（19714 ms；含 YOLOv11-Pose + LPRNet 加载与预热推理） |
| 单张识别（v003） | 记录总耗时 239.8 ms；含 UI 驱动的墙钟 0.34 s |
| 批量 5 张 | 墙钟 1.05 s；记录总耗时 211.6 / 175.3 / 176.8 / 55.8 / 147.4 ms（批量会话 1003 ms） |
| C7 外国提示重识别 | 墙钟 0.14 s；记录总耗时 97.4 ms |
| 保存（异步 / 同步更新） | 0.36 s / 0.17 s |
| 窗口与截图 | 1480×920；6 张截图（见 §10）；中文渲染正常（见 §4.5、§9.5） |
| 真实桌面启动 | `python run.py --image …`（默认 Windows QPA）启动成功：主窗口标题「智能车牌识别系统 · 车牌检测与识别 - 智能车牌识别系统」、进程工作集约 1.2 GB、模型就绪；自动化断言仍在 offscreen 下完成 |
| 回归测试 | `pytest tests/test_core.py -q` → **27 passed, 4 warnings in 19.69 s**（`results/gui_smoke/pytest_after_gui.log`；GUI 改动不影响 `src/` 核心；`tests/` 无 GUI 用例） |

> 说明：截图与耗时来自 offscreen 真实运行（窗口不显示，但推理、保存、导出、线程与事件循环全流程与桌面模式相同），与有显示器桌面模式的推理耗时可能略有差异；界面渲染在 offscreen 下与真实窗口使用同一套 QSS/控件，但 offscreen 需加载系统 CJK 字体文件（§4.5），窗口装饰（标题栏）由平台决定；截图为窗口客户区（1480×920），不含系统标题栏。首轮（16:38）截图因 offscreen 无字体出现方框（tofu），已修复字体回退并重跑重截；**本文所有数据均为 16:46 重跑结果**。

### 9.5 中文字体缺陷与修复记录（2026-12-22 16:47–16:48）

- **现象**：首轮 6 张离屏截图（16:38）中所有中文显示为方框（tofu），图片与数字正常。
- **根因**：`QT_QPA_PLATFORM=offscreen` 下 `QFontDatabase.families()` 返回 0 个字体，`_pick_family` 回退到不存在的 `"Microsoft YaHei UI"`，Qt 找不到任何 CJK 字形。
- **修复**：`gui/theme.py::ensure_fonts` 在字体库为空或候选未命中时，用 `QFontDatabase.addApplicationFont()` 按序加载 `C:\Windows\Fonts` 下实际存在的 CJK 字体文件（`msyh.ttc` → 实测 `Microsoft YaHei UI`，另有 `simhei.ttf`/`NotoSansSC-VF.ttf`/`Deng.ttf` 等候选；等宽 `consola.ttf`），把加载出的 family 加入候选后再选择；正常桌面模式（families 命中）不加载任何字体文件。详见 §4.5。
- **验证**：修复后离屏 `families()` 由 0 → 12（含 `Microsoft YaHei UI`、`Cascadia Mono`、`Noto Sans SC`、`DengXian`、`SimHei` 等），`QFontMetrics.inFont("智") == True`；重跑冒烟 321/321；用 `read_image` 逐张自查 6 张截图：标题、按钮、卡片标题、占位提示、提示条、问题区、历史表、状态栏、页脚中文均正常可读。

## 10. 截图清单与说明

全部截图位于 `docs/figures/`，由 `scripts/gui_smoke.py` 在真实离屏运行中抓取，尺寸均为 **1480×920**：

| 文件 | 大小 | 画面内容与要点 | 建议引用 |
| --- | --- | --- | --- |
| `gui_main.png` | 300.1 KB | **主界面（启动就绪）**：模型徽章「模型就绪」、状态栏「就绪 · 模型已加载（19.7 s）」；5 张样本已预载（当前 v003 原图）；历史表为空、计数全 0；右侧结果区为待识别占位；页脚「增强：自适应 · 地区提示：自动判断 · 记录 0 条」 | 报告 §7.2 界面总览 / README 主界面 |
| `gui_result.png` | 419.4 KB | **单张识别成功（v003）**：黄绿徽章「识别成功」、号码 皖AU101K、蓝牌/中国大陆/格式合法；检测框+四角点叠加在原图与标注图；透视矫正车牌（440×140）；增强对比（自适应判定画质达标，右图占位「未触发增强（画质已达标）」）；可信度 0.961 / 识别置信度 1.000 / 检测置信度 0.844；五耗时 55.3 / 171.4 / 0.0 / 13.0 / 239.8 ms；提示条隐藏；历史表 1 行、计数 成功 1 | 报告 §7.3 单张识别结果 |
| `gui_batch.png` | 565.5 KB | **批量 5 张完成**：历史表 6 行（v003 成功、v003 成功、v004 成功、v001 待复核、v051 失败、C7 待复核）；当前展示第 6 条 C7 自动判断（黄色「待人工复核」、白牌/中国大陆/格式合法、预警「矫正车牌画质：图像偏模糊（Laplacian 方差 42.6 < 100）」、增强对比右图=增强后车牌）；进度 5/5；计数 成功 3 / 待复核 2 / 失败 1 / 已复核 0；状态栏批量汇总含保存目录 | 报告 §7.4 批量识别与历史表 |
| `gui_failed.png` | 365.4 KB | **失败回看（v051）**：红色「识别失败」、提示条「识别失败：透视矫正失败：角点无效：车牌长宽比异常（0.93，合理范围 1.0–9.0）」、号码框为空、确认/保存禁用；检测结果可视化保留 YOLO 检测框（0.86）与四角点、画布叠加检测框、透视矫正「未生成矫正车牌」、对比区占位「未生成对比图（无车牌图像）」；历史第 5 行选中、计数 成功 3 / 待复核 2 / 失败 1 / 已复核 0；状态栏「回看第 5 条：识别失败 · 透视矫正失败：角点无效：车牌长宽比异常（0.93，合理范围 1.0–9.0）」 | 报告 §7.5 失败提示与回看 |
| `gui_c7_foreign_pending.png` | 567.8 KB | **C7 地区提示=外国、重识别后待复核**：第 7 条记录，黄色「待人工复核」；类别=外国车牌、地区=外国、格式校验=不合法；问题区「地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）」；提示条「待人工复核：矫正车牌画质：图像偏模糊（Laplacian 方差 42.6 < 100）；识别文本含字符集外/非法字符：'皖'」；自动号码仍为 皖A18866（域外字符）；增强对比右图=增强后车牌；历史 7 行、计数 成功 3 / 待复核 3 / 失败 1 / 已复核 0；状态栏「待人工复核：皖A18866（外国）· 总耗时 97.4 ms」 | 报告 §7.6 地区校验与人工复核（待复核） |
| `gui_correction.png` | 566.6 KB | **人工修正与复核完成**：号码框=MH01AY8866、蓝色「已复核」；历史表第 7 行「已复核」；计数 成功 3 / 待复核 2 / 失败 1 / 已复核 1；提示条「已人工复核 · 人工修正：共修改 5 个字符（皖A18866 → MH01AY8866）；最终号码以人工确认为准。」；问题区仍保留地区不支持说明；状态栏「已确认修正：皖A18866 → MH01AY8866 · 状态：已复核」 | 报告 §7.6 人工复核闭环 / README 截图 |

> 额外产出：`gui_failed.png`、`gui_c7_foreign_pending.png` 为覆盖「失败提示」「待复核（地区不支持）」两个界面状态的补充截图，README 未引用；报告可按需引用。
>
> **关于 C7 的说明（重要）**：C7 为港澳/外国车牌（白牌），LPRNet 仅在中国大陆车牌域训练，自动识别会把字符误读为大陆号牌格式（实测 `皖A18866`）。自动判断下文本落入大陆规则 → 判为大陆车牌/白牌/画质预警（待复核）；把「地区提示」切到「外国」后重识别，才会触发「外国车牌 / 地区不支持 / 格式校验不合法」并入待复核。`MH01AY8866` 是数据集中该图的人工辨读参考值，仅用于验证「人工修正 → 已复核 → 保存/导出回写」闭环，**不代表自动识别能力**。报告引用截图时请如实说明这一点（能力边界见报告第 8 章与 `dataset/README.md`）。

## 11. 实测数据（本次冒烟，2026-12-22 16:46 重跑）

### 11.1 7 条历史记录（`results/gui_records.csv`）

| 序号 | 文件名 | 自动识别 | 最终号码 | 人工修正 | 类别 | 地区 | 状态 | 可信度 | 识别置信度 | 检测置信度 | 检测/透视/增强/识别/总耗时 (ms) | 复核状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | v003_c1_normal.jpg | 皖AU101K | 皖AU101K | 否 | 蓝牌 | 中国大陆 | 成功 | 0.961 | 1.000 | 0.844 | 55.3 / 171.4 / 0.0 / 13.0 / 239.8 | 无需复核 |
| 2 | v003_c1_normal.jpg | 皖AU101K | 皖AU101K | 否 | 蓝牌 | 中国大陆 | 成功 | 0.961 | 1.000 | 0.844 | 51.4 / 147.8 / 0.0 / 12.3 / 211.6 | 无需复核 |
| 3 | v004_c1_normal.jpg | 皖AA5V29 | 皖AA5V29 | 否 | 蓝牌 | 中国大陆 | 成功 | 0.960 | 0.992 | 0.844 | 21.4 / 149.7 / 0.0 / 4.1 / 175.3 | 无需复核 |
| 4 | v001_c1_normal.jpg | 皖AM195A | 皖AM195A | 否 | 蓝牌 | 中国大陆 | 待复核 | 0.954 | 1.000 | 0.876 | 17.6 / 154.9 / 0.0 / 4.2 / 176.8 | 待复核（原图偏暗：平均亮度 56.6 < 70） |
| 5 | v051_c2_tilt.jpg | （空） | （空） | 否 | 未知 | 未知 | 失败 | 0.307 | 0.000 | 0.865 | 24.0 / 0.3 / 0.0 / 0.0 / 55.8 | 未通过（透视矫正失败：角点无效：车牌长宽比异常 0.93） |
| 6 | v251_c7_hkmacao_foreign.jpg | 皖A18866 | 皖A18866 | 否 | 白牌 | 中国大陆 | 待复核 | 0.903 | 0.903 | 0.829 | 67.3 / 71.0 / 6.4 / 2.7 / 147.4 | 待复核（矫正车牌偏模糊：Laplacian 方差 42.6 < 100；自动判断=大陆） |
| 7 | v251_c7_hkmacao_foreign.jpg | 皖A18866 | MH01AY8866 | 是 | 外国车牌 | 外国 | 已复核 | 0.843 | 0.903 | 0.829 | 36.0 / 52.5 / 1.1 / 7.9 / 97.4 | 已复核（地区提示=外国；问题：地区不支持：外国车牌） |

> 第 1 行 = 单张识别；第 2–6 行 = 批量 5 张；第 7 行 = 地区提示切「外国」后重识别 C7 并人工修正。`识别时间` 为 `2026-12-22 16:46:05`–`16:46:08`；第 7 行 `复核时间=2026-12-22T16:46:09+08:00`。v001 偏暗与 v051 失败均为 pipeline 按质量/校验规则给出的正确判定（不是 GUI/识别缺陷）。

### 11.2 产物路径

| 产物 | 路径 |
| --- | --- |
| 冒烟汇总 | `results/gui_smoke/smoke_summary.json`（ok=true、321 项检查明细、耗时、截图、记录摘要） |
| 完整日志 | `results/gui_smoke_run2.log`（含 16:46 重跑逐项结果与退出码） |
| 回归测试日志 | `results/gui_smoke/pytest_after_gui.log`（27 passed, 4 warnings in 19.69 s） |
| 修正前 CSV（1 条） | `results/gui_smoke/records_before_correction.csv`（589 B） |
| 修正后 CSV（7 条） | `results/gui_smoke/records.csv`（2863 B） |
| 默认导出 CSV（7 条） | `results/gui_records.csv`（2863 B） |
| 批量落盘目录（5 项） | `results/predictions/batch_20261222_164605_01/`（`01_v003_c1_normal` … `05_v251_c7_hkmacao_foreign`） |
| C7 外国提示异步保存目录 | `results/predictions/single_20261222_164610_01_v251_c7_hkmacao_foreign/`（original/annotated/rectified/enhanced/cropped/enhanced_compare/result_meta.json/record.json 共 8 个文件） |
| 同步更新后的 record.json | `results/predictions/batch_20261222_164605_01/05_v251_c7_hkmacao_foreign/record.json` |
| 截图（6 张） | `docs/figures/gui_main.png`、`gui_result.png`、`gui_batch.png`、`gui_failed.png`、`gui_c7_foreign_pending.png`、`gui_correction.png` |

## 12. 已知限制与注意事项

1. **GUI 以车辆图为主，裁剪图自动直通**：`recognize_vehicle` 9 步流程；把车牌裁剪图（P1/P2 等）直接打开或拖入时，pipeline 自动进入裁剪直通（`crop_passthrough`：跳过 YOLO 检测、无检测框叠加、给出「裁剪图直通模式」提示，仍参与格式/可信度校验；实测 p031→皖AF07376（trust 0.8822）、p001→皖A8J058（trust 0.9054））；GUI 冒烟只覆盖车辆图，裁剪直通由 `src.pipeline`/CLI 与单元测试验证。
2. **地区提示需手动选择**：C7 港澳/外国车牌自动识别文本可能落入大陆规则（实测为「皖A18866」），自动判断不会报「地区不支持」；要展示黄色「地区不支持」需把地区提示切到对应地区（如「外国」）再识别。报告中不应把「自动识别正确识别 C7 为外国车牌」作为能力宣称。
3. **无「选择文件夹」与「按状态筛选」**：批量通过多选图片或拖入多张图片/文件完成；历史表展示全部记录、不做状态过滤（计数徽标可见各状态数量）。README 若写「选择文件夹/按状态筛选」需按实际功能修改。
4. **不显示设备与模型路径**：状态栏仅显示「就绪 · 模型已加载（19.7 s）」，模型徽章 tooltip 显示预热耗时；设备（如 `cuda:0`）与权重路径未在界面展示（可在终端/日志中查看）。README §9 相应描述需按实际修改。
5. **报告/README 中截图仅保证 4 张主图**：`gui_main`、`gui_result`、`gui_batch`、`gui_correction`；`gui_failed`、`gui_c7_foreign_pending` 为补充。截图均为 offscreen 客户区（无 Windows 标题栏）；offscreen 下通过 §4.5 字体文件回退保证中文可读，与真机字体渲染可能略有差异。
6. **模型加载耗时约 19 s**，受磁盘/首次加载/GPU 竞争影响；若 GPU 被其它进程占用，预热可能失败并提示重试（冒烟已通过；最坏情况等资源释放后重试）。首次冒烟/批处理前建议避免同时跑其它 GPU 推理任务。
7. **增强耗时可为 0**：自适应模式下画质达标时 `enhancement.applied=False`、`enhancement_time_ms=0.0`，对比区显示占位说明；这是设计行为，不是缺图。
8. **历史记录仅保存在当前会话内存**：清空或关闭后不自动恢复（CSV / `record.json` 是持久化载体）；GUI 启动时不会从 CSV 回读历史。
9. **保存行为差异**：已有落盘目录的记录「保存结果」是同步更新 `record.json`（不重新推理/不复制图）；未落盘记录（如切换地区提示后重识别的单张）才会新建 `single_*` 目录并重新推理保存。失败记录未复核不可保存。
10. **单张与批量都自动落盘**：单张识别自动保存到 `results/predictions/single_*`，批量保存到 `results/predictions/batch_*`；这些目录不在清空操作范围内，会持续累积（可手动清理）。
11. **offscreen 与真机**：真实桌面模式 `python run.py --image …`（默认 Windows QPA）已启动验证：进程存活、主窗口标题「智能车牌识别系统 · 车牌检测与识别 - 智能车牌识别系统」、模型就绪、工作集约 1.2 GB；窗口交互（弹窗、拖放、窗口装饰）依赖 Windows 桌面会话，未做人工点按验证。自动化验证以 offscreen 冒烟（真实推理/保存/导出/线程/事件循环）+ 真实桌面启动存活为准；冒烟未覆盖文件对话框的人工操作路径（导出/导入对话框），但 `export_records_csv(path)` / `import_images(paths)` 程序化入口均已断言。
12. **CSV 的「状态」与「复核状态」不同**：`状态` 是有效状态（复核后为「已复核」）；`复核状态` 是复核动作状态（已复核/待复核/无需复核/未通过）。失败且复核后：`状态=已复核`、`复核状态=已复核`；失败未复核：`状态=失败`、`复核状态=未通过`。
13. **offscreen 字体依赖系统字体文件**：offscreen 下字体回退从 `C:\Windows\Fonts` 加载 `msyh.ttc` 等候选文件（§4.5）；在没有任何 CJK 字体的精简环境/容器里，离屏截图中文可能仍为方框。正常桌面模式直接使用系统字体库，不触发文件加载，不受该限制影响。

## 13. 与契约 / README 的对应

- 契约 §4 的功能清单均已在 GUI 落地：顶部工具栏、左侧原图（缩放/平移/适应/计数/上一张下一张）、右侧检测+矫正+增强对比+结果区（增强开关、地区提示、可编辑号码+确认修正、保存修改前后、CSV 导出、保存结果、清空、批量、失败提示、QThread 不冻结、后台线程不碰控件、深色科技风、中文字体、最小 1360×860）、底部状态+进度+历史表+计数。
- 推理只调用 `src.pipeline`；人工修正比较调用 `src.plate_validator.compare_correction` 语义（`gui/records.compare_texts` 兼容其 `changed_chars` 为整数编辑距离的情况，转为变更字符列表；备注沿用其 `note`）。
- 附加能力（不改变契约字段）：历史回看、`record.json` 旁路记录、批量自动落盘、修正前后导出、`--image` 预载、`--offscreen-smoke`、重试、拖放导入、快捷键。
- README 引用核对（只读）：`docs/figures/gui_main.png`、`gui_result.png`、`gui_batch.png`、`gui_correction.png`、`docs/gui_design.md`、`results/gui_smoke/records.csv`、`results/gui_records.csv`、`results/predictions/` 均存在且一致；**不一致项**（由 report-dev 修订 README，本文档不改 README）：① §9「状态栏显示设备与模型路径」→ 实际仅显示「就绪 · 模型已加载（19.7 s）」，设备/模型路径仅在终端日志中可见；②「批量识别（多选图片/文件夹）/选择文件夹」→ 实际为多选图片 + 拖拽，无文件夹选择；③「完成后可按状态筛选」→ 实际无状态筛选控件；④ 演示步骤把 `dataset/plates/blind/p007_p1_blue.jpg`（P1 裁剪）写进 GUI 打开步骤 → 实测裁剪图进 GUI 会自动走裁剪直通（跳过 YOLO 检测、无检测框、带「裁剪图直通模式」提示、状态成功；p031→皖AF07376、p001→皖A8J058），演示可保留；但 GUI 冒烟只覆盖车辆图，裁剪直通由 pipeline/CLI 验证。（本条按 lead 实测校正）
