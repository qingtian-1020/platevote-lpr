# 演示与录屏指南（Demo & Recording Guide）

> 适用项目：**基于 YOLOv11-Pose 与 LPRNet 的多场景智能车牌识别系统**
> 目标：在 5–8 分钟内完整展示「桌面端演示 → 单张识别 → 批量识别 → 人工复核闭环 → 实验/性能证据」。
> 本文所有命令与文件路径均为本仓库真实路径；示例预测结果来自本机实测冒烟（`scripts/gui_smoke.py`、`docs/figures/gui_*.png`），**以你机器上的实际输出为准**。

---

## 1. 演示前准备（约 2 分钟）

1. **进入项目目录**（Windows + Git Bash 示例；PowerShell 同理）：

   ```bash
   cd /d/项目/数据结构-车牌识别
   ```

2. **确认虚拟环境与模型**：

   ```bash
   ls .venv/Scripts/python.exe
   ls models/yolov11-pose.pt models/LPRnet.pt
   ```

   `.venv` 为项目自带虚拟环境（Python 3.13 + torch 2.9.1+cu128 等，见 `requirements.txt`）。若在没有 `.venv` 的机器上演示，按 `README.md` §4 安装。

3. **确认演示图片存在**：

   | 用途 | 文件 | 说明 |
   | --- | --- | --- |
   | 单张识别（正常车） | `dataset/vehicles/dev/v001_c1_normal.jpg` | C1 正常光照；实测识别为 **皖AM195A**（冒烟 15:40，`gui_main` 预载） |
   | 倾斜车 | `dataset/vehicles/dev/v051_c2_tilt.jpg` | C2 倾斜（透视矫正展示） |
   | 模糊/远距车 | `dataset/vehicles/test/v181_c5_blurfar.jpg` | C5 模糊/远距（增强展示） |
   | 港澳/外国车 | `dataset/vehicles/dev/v251_c7_hkmacao_foreign.jpg` | C7 外国参考牌 MH01AY8866（应触发「待人工复核」） |
   | 蓝牌裁剪 | `dataset/plates/dev/p001_p1_blue.jpg` | P1 车牌裁剪直通；实测 **皖A8J058**，success |
   | 绿牌裁剪（8 位） | `dataset/plates/dev/p031_p2_green.jpg` | P2 8 位绿牌直通；实测 **皖AF07376**，success |

   图片清单与来源见 `dataset/README.md`、`docs/dataset_analysis.md`；样本仅用于课程/研究演示（许可见 `THIRD_PARTY_LICENSES.md`）。

4. **可选：启动前自检**（无显示器 / 远程桌面也可验证 GUI 可运行）：

   ```bash
   QT_QPA_PLATFORM=offscreen .venv/Scripts/python.exe run.py --offscreen-smoke
   ```

   该命令在 offscreen 平台真实启动 `MainWindow`、注入样本、完成单张/批量/修正/导出全流程并截图；退出码 0 表示通过。测试产物在 `results/gui_smoke/`，截图即 `docs/figures/gui_*.png` 的来源。

> **内存提示**：本机演示时若同时运行实验/其他程序，可能偶发 OpenCV 内存分配失败（本次实验曾出现一次并自动重试成功）。演示前建议关闭不必要的重负载程序；若遇到 `cv2.error: Insufficient memory`，关闭占用后重跑即可。

---

## 2. 启动方式

### 2.1 桌面端（演示主入口）

```bash
.venv/Scripts/python.exe run.py
```

- 窗口默认 1480×920（最小 1360×860）。首次启动会加载 YOLOv11-Pose 与 LPRNet 并预热（工具栏显示「模型加载中…」→「模型就绪」；本机冷启动约数秒，模型只加载一次）。
- 可预载图片队列：`.venv/Scripts/python.exe run.py --image dataset/vehicles/dev/v001_c1_normal.jpg --image dataset/vehicles/dev/v251_c7_hkmacao_foreign.jpg`

### 2.2 命令行单张（无需 GUI，适合截图/排错）

```bash
.venv/Scripts/python.exe -m src.pipeline dataset/vehicles/dev/v001_c1_normal.jpg
.venv/Scripts/python.exe -m src.pipeline dataset/plates/dev/p031_p2_green.jpg --region-hint mainland
.venv/Scripts/python.exe -m src.pipeline dataset/vehicles/dev/v251_c7_hkmacao_foreign.jpg --region-hint foreign --save-dir results/demo
```

- 输出为 JSON 摘要（`plate_text`、`status`、`confidence`、`trust_score`、耗时等，完整字段见 `docs/architecture_contract.md` §2）。
- 常用参数：`--mode adaptive|legacy_fixed|none`、`--no-enhance`、`--region-hint mainland|hongkong|macau|foreign`、`--plate-crop auto|on|off`、`--device auto|cpu|cuda:0`、`--no-warmup`、`--save-dir`。

### 2.3 批量 / 实验 / 测试

```bash
# 全量 400 张批量识别（含 blind；不参与调参，仅演示/稳定性用）—— 输出到 results/experiments/ 由脚本管理
.venv/Scripts/python.exe -u scripts/experiments/run_stability.py

# 快速回归测试（模型未就绪时自动 skip）
.venv/Scripts/python.exe -m pytest tests/ -q

# 重建技术报告 DOCX（演示前如改了 md）
.venv/Scripts/python.exe scripts/build_report.py
```

> 12 项实验的完整命令、数据口径与产物见 `docs/experiment_protocol.md` 与 `docs/experiments.md`。**演示时不要现场重跑全部实验**（约 10–15 分钟；CPU 耗时基准更久），直接展示 `results/reports/experiment_results.json` 与 `docs/figures/exp_*.png`、`perf_*.png` 即可。

---

## 3. 演示脚本（推荐 7 分钟）

> 对应工作流 §十一/§十二：展示系统功能、创新点与实验数据。录屏建议 1080p（或 1920×1080 窗口最大化），鼠标移动放慢；旁白要点已给出。

### 第 1 步（0:00–0:40）开场与主界面

- 画面：默认主界面（对应 `docs/figures/gui_main.png`）。若从 `run.py` 冷启动，可保留「模型加载中 → 模型就绪」过程 3–5 秒。
- 旁白：项目定位——「YOLOv11-Pose 检测 + 透视矫正 + 质量感知自适应增强 + LPRNet 识别 + 地区/格式/可信度校验 + 人工复核闭环」的桌面端系统；说明三套指标口径分开（原仓库 README 自述 95.37% / 权重内嵌 / 本项目实测），本演示展示的是**本项目实测**。
- 指一下界面分区：顶部工具栏（打开图片、单张/批量识别、增强模式、保存/导出 CSV）、左侧原图画布、右侧检测框/四角点/矫正车牌/增强对比/识别结果与评分、下方历史表与四类计数、状态栏。

### 第 2 步（0:40–1:50）单张识别：C1 正常车 + 四角点/矫正/增强全链路

1. 打开 `dataset/vehicles/dev/v001_c1_normal.jpg`（或直接点「识别当前」）。
2. 观察：原图 → 检测框 + 四个角点（红/黄/蓝/绿）→ 矫正车牌 440×140 → 增强前后对比（自适应未触发时标注「未触发」，说明原图质量合格）→ 识别号码 **皖AM195A** → 状态徽章「识别成功」或「待人工复核」+ 三项评分（可信度/识别置信度/检测置信度）+ 5 个阶段耗时。
3. 旁白：该样本原图偏暗（质量标签提示），但增强策略按质量分决定是否触发；检测 → 透视 → 增强 → 识别 → 校验为一条流水线；`total_inference_time_ms` 只含四项核心推理耗时，不含读图/绘图/写盘。
4. 小技巧：在工具栏切换增强模式为「不增强 / 固定增强（legacy_fixed）」，再识别一次，用右侧增强对比与结果评分的差异引出第 8 章 A/B 实验（**不要在演示中下结论「增强一定更好」**，以实验数字为准，见 `docs/experiments.md` §4）。

### 第 3 步（1:50–3:10）批量识别：多场景一次跑完

1. 点「批量识别」选择多张图，或用 `run.py --image ...` 预载后批量。推荐 6 张：C1 正常（v001）、C2 倾斜（v051）、C5 模糊/远距（v181）、C6 反光/遮挡（v221）、C7 港澳/外国（v251 或 v253）、P2 绿牌裁剪（p031）。
2. 观察：进度条逐张推进、左侧当前图与右侧结果实时刷新、历史表逐行追加；完成后状态栏给出「批量完成 6/6」与四类计数（成功/待复核/失败/已复核）。对应截图 `docs/figures/gui_batch.png`（冒烟用 5 张：3×C1 + v051 C2 倾斜 + v251 C7）。
3. 旁白：批量在后台线程顺序执行，单张失败不中断整批；某些场景（如港澳/外国、低质量图）会进入「待人工复核」而不是硬报成功；绿牌裁剪图（p031）走裁剪直通（跳过检测、无检测框、带「裁剪图直通模式」提示），仍按 8 位识别。

### 第 4 步（3:10–4:30）人工复核闭环：待复核 → 修正 → 已复核 → 导出

1. 在历史表选中 C7 待复核记录（黄色徽章「待人工复核」）。
2. 右侧显示问题/预警信息（如「地区/格式待扩展或需人工确认」）；点编辑/修正，输入人工判读号码（例如参考文本 `MH01AY8866`），点「确认修正」。
3. 观察：徽章变蓝「已复核」、提示条显示修改前后、历史表状态列更新为「已复核」、计数「已复核 1」。对应截图 `docs/figures/gui_correction.png`。
4. 点「导出 CSV」，打开 `results/gui_records.csv`（或 `results/gui_smoke/` 下的冒烟 CSV），展示 24 列（自动号码/最终号码/是否人工修正/复核状态/复核时间/评分/各阶段耗时/增强模式/预警/问题等）。旁白：人工复核结果与自动结果分列保存，**不污染自动指标**；复核记录可用于后续错误分析与阈值迭代。

### 第 5 步（4:30–5:40）创新点讲解（对照界面依次指认）

1. **创新一：质量感知自适应增强**（`src/image_quality.py` + `src/image_enhancement.py`）：原图与矫正车牌各做一次质量分析（亮度/对比度/锐度/噪声四指标 → 标签 + 质量分），按质量分/标签决定增强链（去噪 → Gamma → CLAHE → 非锐化）及其强度；质量合格时不增强（避免误增强）。对照 A/B 见 `docs/innovation.md` §3 与 `docs/figures/exp_*.png`。
2. **创新二：地区-格式-可信度校验**（`src/plate_region.py` + `src/plate_validator.py`）：地区判定（大陆 7/8 位、港澳、外国）→ 格式/非法字符/颜色提示 → 可信度评分（检测 × 识别 × 格式 × 质量）→ 三态（success / warning / failed）→ 建议；港澳/外国等未支持格式显式标「待扩展」而非硬判错。
3. **创新三：人工复核闭环**（`gui/records.py` + `plate_validator.compare_correction`）：待复核 → 人工修正 → 已复核；记录修改前后、复核状态与时间；导出 CSV；复核率与一致率进入实验/稳定性分析。

### 第 6 步（5:40–6:40）实验与性能证据（切到文档/图片，不现场跑）

- 打开 `docs/reports/experiment_results.json`（或 `docs/experiments.md` 表 9-x）：12 项实验、BGR/RGB 消融、增强 A/B、检测阶段指标、blind 30 单列。
- 展示 `docs/figures/exp_*.png` 与 `perf_*.png`：分场景表现、增强 A/B 配对变化、通道消融、CPU/GPU 各阶段耗时、批量稳定性。
- 关键口径提醒（旁白）：整牌/字符指标只在 `mainland_truth` 250 行上计算、小样本报分子/分母；港澳/外国只报参考一致率与待扩展标记率；C4 雨雾无文本真值；8 位绿牌只有裁剪图；**不声称「全场景通用准确率」**；三套口径分开。
- 失败案例与局限 1–2 个（如低照度/强反光导致字符混淆、港澳/外国格式未覆盖、无 bbox 的雨雾样本只做检测补充实验），体现分析真实性。

### 第 7 步（6:40–7:00）收尾

- 交付物一览：`docs/technical_report.docx`（十章）、`README.md`、`docs/innovation.md`、`docs/experiment_protocol.md`、`docs/experiments.md`、`docs/performance.md`、`THIRD_PARTY_LICENSES.md`、代码 `src/`、`gui/`、`tests/`、`scripts/`。
- 一句总结：系统完成「检测 → 矫正 → 增强 → 识别 → 校验 → 复核 → 导出」闭环；创新点均有对照实验与失败边界说明；所有数字可追溯到 `results/` 实际产物。

---

## 4. 录屏与剪辑建议

- **时长**：完整版 6–8 分钟；答辩快剪 3 分钟（第 1 步 20s + 第 2 步 50s + 第 3/4 步 70s + 第 5/6 步 50s）。
- **分辨率/帧率**：1920×1080、30fps；窗口最大化后录制；字号过小处（CSV、JSON）用局部放大/截图叠加（`docs/figures/gui_*.png`、`exp_*.png` 可直接作为画中画素材）。
- **鼠标与节奏**：关键点击后停顿 1–2 秒再操作；修正演示先放大右侧问题信息再输入。
- **字幕/旁白关键词**：三套口径分开、小样本报分子/分母、不声称全场景通用、待复核不是失败、人工修正不污染自动指标、增强按质量触发、已知限制。
- **不要做的事**：不现场重跑全量实验/CPU 基准；不展示 `dataset/` 中未脱敏的原始来源大图之外的内容；不口播未在文档/JSON 中出现的数字；不宣称港澳/外国/8 位绿牌「准确率」。
- **录屏文件建议**：`docs/reports/demo_recording.mp4`（或课程平台提交链接；如文件过大可只交链接/网盘，并在 README §9 记录）。

---

## 5. 演示前检查清单（逐项打勾）

- [ ] `.venv` 可运行、`models/yolov11-pose.pt` 与 `models/LPRnet.pt` 存在。
- [ ] 演示图片 6 张存在且可打开（上表路径）。
- [ ] `run.py` 冷启动到「模型就绪」在可接受时间（本机数秒；若首次很慢，提前启动一次预热 GPU）。
- [ ] 单张 C1、批量 6 张、C7 待复核 → 修正 → 已复核 → 导出 CSV 全流程彩排过一遍。
- [ ] `docs/figures/gui_main.png`、`gui_result.png`、`gui_batch.png`、`gui_correction.png` 存在（若某张缺失，用 `run.py --offscreen-smoke` 重新生成或现场演示对应步骤）。
- [ ] `results/reports/experiment_results.json`、`docs/experiments.md`、`docs/performance.md`、`docs/figures/exp_*.png`、`perf_*.png` 可打开。
- [ ] `docs/technical_report.docx` 可打开、目录/页码正常（用 Word/WPS 检查；见 `scripts/build_report.py` 校验输出）。
- [ ] 关闭占用内存/GPU 的无关程序；录屏软件已选好窗口。
- [ ] 准备 1–2 个失败案例与局限表述（见 `docs/experiments.md` §7 与报告第 9.8 节）。

---

## 6. 常见问题（演示现场）

| 现象 | 处理 |
| --- | --- |
| 启动报缺依赖 / `ModuleNotFoundError` | 确认用 `.venv/Scripts/python.exe`；按 `README.md` §4 安装（或 `pip install -r requirements.txt`） |
| 启动慢、首次识别慢 | 模型加载 + 首次 CUDA 初始化；等待「模型就绪」，不要重复点击识别；必要时先跑一次 `python -m src.pipeline dataset/plates/dev/p001_p1_blue.jpg` 预热 |
| 无 GPU / `cuda_available=False` | 自动回退 CPU；耗时变长（见 `docs/performance.md`）；演示时避免现场批量大图 |
| 中文路径/中文文件名打不开 | 读写统一走 `visualize.imread_bgr / imwrite_bgr`（`cv2.imdecode/imencode`），支持中文路径；勿用 `cv2.imread` 自写脚本 |
| `cv2.error: Insufficient memory` | 关闭其他占内存程序后重试（本次实验曾一次瞬时失败并自动重试成功） |
| 批量中某张失败 | 单张失败不中断批次，历史表该行标「失败」并显示错误信息；属预期行为，可作失败案例讲解 |
| 截图缺失 | 运行 `QT_QPA_PLATFORM=offscreen .venv/Scripts/python.exe run.py --offscreen-smoke` 重新生成（不伪造截图） |
| 修正后计数/状态未变 | 确认已点「确认修正」且该行处于待复核状态；CSV 以 `final_text`/`review_status` 列为准 |
| 录屏没有鼠标指针/窗口 | 使用系统录屏（Xbox Game Bar / OBS）；offscreen 冒烟不用于录屏，录屏用真实 GUI |

---

## 7. 相关文档与素材索引

| 素材 | 路径 |
| --- | --- |
| GUI 截图（演示步骤对应） | `docs/figures/gui_main.png`、`gui_result.png`、`gui_batch.png`、`gui_correction.png` |
| GUI 设计说明（结构/交互/线程/CSV/截图说明） | `docs/gui_design.md` |
| 技术报告（十章，含架构/流程图与实验表） | `docs/technical_report.md` / `docs/technical_report.docx` |
| 创新说明（创新一二三 + A/B + 局限） | `docs/innovation.md` |
| 实验协议 / 实验结果 / 性能专章 | `docs/experiment_protocol.md`、`docs/experiments.md`、`docs/performance.md` |
| 机器可读结果 | `results/reports/experiment_results.json` |
| 实验图 / 性能图 | `docs/figures/exp_*.png`、`docs/figures/perf_*.png` |
| 架构图 / 流程图 / 模块图 / 线程图 | `docs/figures/report_architecture.png`、`report_pipeline_flow.png`、`report_module_graph.png`、`report_gui_threads.png` |
| 项目总览与运行说明 | `README.md` |
| 许可与合规 | `THIRD_PARTY_LICENSES.md` |
| 原工作流需求 | `车牌识别工作流.txt`（用户提供；§十一 演示、§十二 文档、§十三 报告、§十五 交付清单） |
