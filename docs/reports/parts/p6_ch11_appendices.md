# 第11章 系统总结与未来改进

## 11.1 工作总结

本项目围绕「多场景智能车牌识别」这一课程设计任务，完成了一套从数据、算法、创新模块、桌面端到实验评估与文档交付的完整系统。工作可以概括为四个层面。

**（1）可运行的系统。** 以 `src/pipeline.py:PlateRecognitionPipeline` 为唯一推理入口，把 YOLOv11-Pose 检测、透视矫正与回退、原图/车牌两级质量分析、质量感知自适应增强、LPRNet 字符识别、地区-格式-可信度校验串成一条可配置、可解释、失败可回退的流水线；以 PySide6 桌面端（`gui/`）承载「打开图片 → 单张/批量识别 → 结果与评分展示 → 待复核 → 人工修正 → 已复核 → 导出 CSV」的完整交互；以 `run.py` 统一启动；以 `src/pipeline.py` 的命令行入口支持无界面单张测试与产物落盘。

**（2）可解释的创新模块。** 在「检测 + 识别」两段式开源基线之上，团队自主设计并实现了三项创新：创新一「质量感知自适应增强」（`image_quality.py` + `image_enhancement.py`），把增强从「固定流水线」改为「按质量标签与质量分触发的条件增强」；创新二「地区-格式-可信度校验」（`plate_region.py` + `plate_validator.py`），把识别结果从「一串字符」升级为「带地区、格式、可信度、三态与建议的结构化结果」；创新三「人工复核闭环」（`gui/records.py` + `compare_correction`），让低可信或格式待扩展的样本进入人工复核而不是被静默判错，自动结果与人工结果分列保存。三项创新均配有单元测试（`tests/test_innovation.py`）与对照/专项实验。

**（3）可追溯的实验。** 在固定权重、固定默认配置下完成 12 项实验、BGR/RGB 通道消融与检测阶段单独评估，覆盖正常、倾斜、夜间、雨雾、模糊/远距、反光/遮挡、绿牌、港澳、外国 12 类场景；所有数字来自 `results/` 下的实际运行产物，经 `scripts/experiments/analysis.py` 汇总为 `results/reports/experiment_results.json`，并由 `docs/experiment_protocol.md` 固定数据口径与指标定义。实验严格区分「大陆可靠真值上的识别指标」「港澳/外国的参考一致率与待扩展标记率」「无真值场景的检测/结构化覆盖」「裁剪图直通的 8 位识别」，盲测 30 行仅在最终一次运行出现并单列。

**（4）可交付的文档。** 技术报告十一章（本文件）、`docs/innovation.md`、`docs/experiment_protocol.md`、`docs/experiments.md`、`docs/performance.md`、`docs/gui_design.md`、`docs/demo_guide.md`、`README.md`、`THIRD_PARTY_LICENSES.md`，以及架构/流程/模块/线程图与实验/性能/GUI 截图；`scripts/build_report.py` 从 Markdown 重建 DOCX 并做结构化校验。

## 11.2 主要结论

以下结论均可回溯到第 9 章对应小节与 `results/reports/experiment_results.json`；此处只做归纳，不引入新数字。

1. **基线能力成立**：在固定权重与默认配置下，系统能在正常、倾斜、模糊/远距、反光/遮挡等车辆场景完成「检测 → 矫正 → 增强 → 识别 → 校验」全链路，大陆 7 位蓝牌与 8 位绿牌裁剪图均可输出整牌与字符级结果（9.3–9.5）。
2. **质量感知自适应增强是「有条件收益」**：与不增强（`none`）和原仓库固定增强（`legacy_fixed`）的配对对照显示，自适应增强在质量合格样本上避免无谓增强、在低质量样本上按缺陷类型触发，整体整牌/字符表现与对照的差异见 9.4 与 `docs/innovation.md` §3；其价值不仅是均值，更在于「可解释的触发与不触发」以及跨场景的稳健性。
3. **通道顺序是容易踩坑的工程细节**：BGR/RGB 消融给出了明确的配对差异（9.4），说明移植原仓库 LPRNet 时通道顺序必须与训练/演示时保持一致，且这一结论只能靠实测而非「看起来一样」。
4. **校验与复核显著改善可交付性**：三态（success/warning/failed）与「待人工复核」把「识别错误」与「不确定」分开；对港澳/外国等未覆盖格式显式标「待扩展」，避免把未知当错误；人工复核闭环让低可信样本有明确出口（9.6–9.7）。
5. **性能满足桌面交互**：GPU 端到端单张耗时与 CPU 回退耗时、各阶段占比、批量 400 张稳定性与内存漂移见 9.5 与 `docs/performance.md`；GPU 上以毫秒级为主，CPU 明显变慢但仍可批量运行，满足「可演示、可批处理」的目标。
6. **边界必须如实说明**：8 位绿牌只验证了裁剪图识别、未验证车辆图检测；港澳/外国仅做参考一致率与规则覆盖，不报准确率；雨雾 C4 无文本真值；权重与基线模型来自原仓库、未重新训练，原 README 自述 95.37% 与本项目实测口径不同，三套口径不可混用。

## 11.3 创新点的贡献

三项创新的问题、实现位置与主要证据汇总于表 11-1。

**表 11-1 三项创新的问题、实现与证据**

| 创新点 | 解决的问题 | 实现位置 | 主要证据 |
| --- | --- | --- | --- |
| 创新一：质量感知自适应增强 | 固定增强对优质图过处理、对劣质图欠处理；增强不可解释 | `src/image_quality.py`、`src/image_enhancement.py`，接入 `src/pipeline.py` | 第 8.2–8.5 节、9.4 节；`docs/innovation.md` §3；`exp10` 配对结果与 `gui` 增强对比图 |
| 创新二：地区-格式-可信度校验 | 仅输出字符串，无法区分「错」与「不确定」，港澳/外国无规则可依 | `src/plate_region.py`、`src/plate_validator.py` | 第 8.6–8.8 节、9.3/9.6 节；`exp08`/`exp09`、`pending_extension` 与参考一致率 |
| 创新三：人工复核闭环 | 低可信/待扩展样本没有出口，自动错误与人工修正混在一起 | `gui/records.py`、`gui/main.py`、`plate_validator.compare_correction` | 第 8.9 节、7.4 节；`gui_correction.png`、`results/gui_smoke/records*.csv`、`records.csv` |

## 11.4 不足与局限

1. **模型能力来自开源基线**：检测（YOLOv11-Pose）与识别（LPRNet）权重均来自原仓库且未重新训练；本项目不改进网络结构，实测上限受基线权重与训练数据（CCPD 为主）约束；原 README 自述 95.37% 不能视为本项目实测，详见第 1 章三套口径与 `docs/repository_analysis.md` §8。
2. **场景覆盖不均衡**：大陆可靠真值 250 行中皖牌占 89.6%，省份/字符泛化有限；8 位绿牌只有 20 张裁剪图；港澳/外国只有人工辨读参考（港澳 39 行中参考 30 行、外国 51 行中参考 51 行，且均为弱标签）；雨雾 40 行无文本真值。因此本报告不做「全场景通用准确率」结论。
3. **检测评估受限**：仅 221 行有图像坐标系 bbox 的样本可评检测；8 位绿牌、C4 雨雾、港澳车辆图无法评估检测；检测与识别在端到端指标中未做严格误差归因（仅按失败阶段与状态统计）。
4. **单次运行与盲测规模**：识别指标为一次运行结果（无多次重复的置信区间展开，除整牌 Wilson 区间外）；blind 仅 30 行（大陆可靠 18 行），只作最终一次泛化观察，不足以支撑强统计结论。
5. **耗时依赖本机环境**：GPU/CPU 耗时随驱动、显卡、后台负载变化；`total_inference_time_ms` 不含质量分析/读图/绘图/写盘，与用户感知的端到端时间存在差异（`wall_ms` 另报）。
6. **`region_hint` 依赖来源提示**：实验中的地区提示按样本来源给定；无提示时系统按大陆规则优先判定，港澳/外国牌可能落入大陆格式校验而不触发「待扩展」，真实部署需结合用户选择或图像/OCR 线索补全。
7. **GUI 自动化验证为 offscreen 冒烟**：`scripts/gui_smoke.py` 真实启动主窗口并完成流程断言与截图，但不覆盖真实显示器下的缩放、多屏与人工交互手感；演示录屏需实机录制。

## 11.5 未来改进

1. **换用/微调更强的识别与检测权重**：在合规前提下用本项目数据（含港澳/绿牌/雨雾）做小规模微调或字符级数据增强，并补充 8 位绿牌车辆图样本，验证车辆图检测。
2. **规则扩展**：完善港澳/外国格式规则与 `RegionSpec` 扩展机制，加入「图像线索 + 用户选择」的地区判定；对新能源 8 位牌做更细的格式与颜色校验。
3. **增强策略学习化**：把质量标签/质量分驱动的规则与轻量学习策略（如按下游识别置信度回传选择增强）结合，在更多场景上做配对 A/B 与显著性检验。
4. **误差归因与端到端诊断**：对失败样本按「检测失败 / 矫正失败 / 识别错误 / 校验误判」自动归因，输出可交互的错误分析面板。
5. **工程化**：打包为可分发桌面应用（PyInstaller 等），支持批量文件夹、拖拽、历史记录持久化、模型热切换与配置界面；为 GPU/CPU 耗时增加多机基准。
6. **数据与评测**：扩大港澳/外国与雨雾的人工真值规模；对多省车牌做分层采样；引入多次重复运行与置信区间、显著性检验；扩充 `tests/` 的端到端回归用例。

## 11.6 结语

本项目的核心产出不是「一个更高的准确率数字」，而是一条**可解释、可复核、可追溯**的车牌识别链路：用开源模型做检测与识别，用团队自主的感知、校验与复核机制补齐「不确定」与「边界」，用真实产物与协议把每一个数字落到可核对的文件与字段上。系统已具备完整的演示、批处理、实验复现与文档交付能力；其局限与失败案例同样被记录在案，为后续迭代提供了明确方向。

---

# 附录

## 附录 A 缩略语与术语

**表 A-1 缩略语与术语**

| 缩略语/术语 | 全称 | 中文说明 |
| --- | --- | --- |
| YOLOv11-Pose | You Only Look Once v11 Pose | 单阶段检测 + 关键点回归网络；本项目用其输出车牌框与四角点 |
| LPRNet | License Plate Recognition Network | 轻量车牌字符识别网络，CTC 解码，无需字符分割 |
| CTC | Connectionist Temporal Classification | 连接时序分类损失/解码；本项目用贪心解码并保留逐字符评分 |
| IoU | Intersection over Union | 交并比，检测框与真值框重合度 |
| TP / FP / FN | True/False Positive, False Negative | 真正例 / 假正例 / 假负例 |
| CI | Confidence Interval | 置信区间；整牌指标报 Wilson 95% CI |
| CLAHE | Contrast Limited Adaptive Histogram Equalization | 限制对比度自适应直方图均衡 |
| Gamma | Gamma Correction | 伽马校正（幂律亮度变换） |
| Unsharp Mask | — | 非锐化掩蔽，用于锐化 |
| PSNR / SSIM | Peak Signal-to-Noise Ratio / Structural Similarity | 峰值信噪比 / 结构相似性（本报告未用其做增强评价，改以质量四指标与配对识别指标） |
| OCR | Optical Character Recognition | 光学字符识别 |
| GUI | Graphical User Interface | 图形用户界面 |
| PySide6 | Qt for Python | Qt 6 官方 Python 绑定（LGPL-3.0） |
| DOCX | Office Open XML Document | Word 文档格式 |
| CSV | Comma-Separated Values | 逗号分隔值 |
| HUD / UI | — | 界面（本项目指 PySide6 桌面端界面） |
| CCPD | Chinese City Parking Dataset | 中国城市停车场车牌数据集（含 C1–C7 等子集） |
| AMVD | — | 外国车牌参考图来源之一（弱标签） |
| DAWN | — | 雨雾等恶劣天气来源之一（CC BY-NC-SA 4.0） |
| RegionSpec | — | `plate_region.py` 中的地区规则描述结构，便于扩展新地区 |
| 可信度评分 `trust_score` | — | 综合检测置信度、识别置信度、格式与质量等得到的 0–1 分（公式见 8.7 与 `docs/innovation_spec.md`） |
| 待人工复核 | needs_review | 三态之外的复核标记：warning 且满足触发条件，或地区/格式待扩展 |
| 待扩展 `pending_extension` | — | `region_supported=False` 且 issues 含「待扩展」，是能力边界标记而非识别错误 |

## 附录 B 代码与文件清单

> 行数由 `wc -l` 统计（2026-12-22 最终版），仅列主要文件。

**表 B-1 代码与测试文件清单（行数）**

| 类别 | 文件 | 行数 | 职责 |
| --- | --- | ---: | --- |
| 入口 | `run.py` | 124 | 统一入口：桌面端 / 预载图片 / 离屏冒烟 |
| 核心 | `src/config.py` | 111 | 路径、65 字符集、检测/可信度/质量阈值、权重路径 |
| 核心 | `src/detector.py` | 184 | YOLOv11-Pose 检测，输出框 + 4 角点 + 置信度 |
| 核心 | `src/perspective.py` | 236 | 角点排序/校验、3× 放大、440×140 透视矫正、bbox 回退 |
| 核心 | `src/image_quality.py` | 238 | 亮度/对比度/锐度/噪声四指标、质量标签与质量分（创新一） |
| 核心 | `src/image_enhancement.py` | 435 | 质量感知自适应增强、固定增强（legacy_fixed）、none 对照 |
| 核心 | `src/recognizer.py` | 313 | LPRNet 前向、CTC 贪心解码、字符评分 |
| 核心 | `src/plate_region.py` | 792 | 地区判定、7/8 位/港澳/外国格式、非法字符、颜色/类别提示、RegionSpec |
| 核心 | `src/plate_validator.py` | 812 | 检测框/角点校验、可信度评分、三态状态机、人工修正比较 |
| 核心 | `src/pipeline.py` | 809 | 流水线编排、缓存/异常/耗时汇总、统一结果字典、CLI |
| 核心 | `src/visualize.py` | 241 | 中文路径读写、检测叠加、增强对比图 |
| GUI | `gui/main.py` | 2060 | 主窗口：工具栏、画布、结果区、历史表、状态栏、槽函数 |
| GUI | `gui/widgets.py` | 1407 | 自定义控件：画布/检测视图/对比视图/徽章/评分条等 |
| GUI | `gui/worker.py` | 407 | QThread 后台线程：预热/单张/批量/保存 |
| GUI | `gui/records.py` | 540 | 历史记录模型、CSV 24 列导出、人工修正比较 |
| GUI | `gui/theme.py` | 651 | 主题与 QSS |
| GUI | `gui/__init__.py` | 16 | 包初始化 |
| 数据/实验 | `scripts/prepare_dataset.py` | — | 数据集准备与清单/统计生成（见 `docs/dataset_analysis.md`） |
| 数据/实验 | `scripts/repro_original_demo.py` | — | 原仓库演示复现（BGR 对照问题定位，见 `docs/repository_analysis.md`） |
| 实验 | `scripts/experiments/eval_lib.py` | — | 指标与逐样本记录构造（唯一指标实现） |
| 实验 | `scripts/experiments/run_batch.py` | — | 主批（370）/ 消融（175×2）/ exp10（none、legacy_fixed） |
| 实验 | `scripts/experiments/run_timing.py` | — | exp11 CPU/GPU 耗时基准 |
| 实验 | `scripts/experiments/run_stability.py` | — | exp12 全量 400×2 稳定性 + 内存时间线 |
| 实验 | `scripts/experiments/detection_pass.py` | — | 检测阶段单独评估（221 行） |
| 实验 | `scripts/experiments/analysis.py` | — | 汇总 12 项实验 + 消融 + blind + failures → JSON/CSV |
| 构建 | `scripts/build_report.py` | — | 从 Markdown 构建 `technical_report.docx` 并校验 |
| 构建 | `scripts/make_report_figures.py` | — | 生成 `docs/figures/report_*.png` 与 `perf_*.png` |
| 测试 | `scripts/gui_smoke.py` | — | 离屏 GUI 冒烟（真实主窗口 + 断言 + 截图 + CSV） |
| 测试 | `tests/test_core.py` | 375 | 核心算法/流水线单测 |
| 测试 | `tests/test_experiments.py` | 436 | 实验产物与口径一致性测试 |
| 测试 | `tests/test_innovation.py` | 2612 | 创新模块（质量/增强/校验/地区/复核）单测 |
| 测试 | `tests/conftest.py` | 22 | 测试夹具 |

> 完整清单见工作区目录树与 `README.md` §7；`scripts/experiments/` 另有 `_retry.sh`、`diag_channel_probe.py`、`smoke_probe.py` 等辅助脚本。

## 附录 C 复现步骤（命令级）

```bash
cd /d/项目/数据结构-车牌识别
export TMP="D:/项目/数据结构-车牌识别/tools/tmp" TEMP="$TMP"    # 本机可写临时目录（可选）

# 0) 环境（已装可跳过；详见 README §4、requirements.txt）
.venv/Scripts/python.exe -c "import torch,cv2,ultralytics,PySide6;print(torch.__version__, torch.cuda.is_available())"

# 1) 单张 CLI
.venv/Scripts/python.exe -m src.pipeline dataset/vehicles/dev/v001_c1_normal.jpg

# 2) GUI 与离屏冒烟
.venv/Scripts/python.exe run.py
QT_QPA_PLATFORM=offscreen .venv/Scripts/python.exe run.py --offscreen-smoke

# 3) 单元测试
.venv/Scripts/python.exe -m pytest tests/ -q

# 4) 实验（顺序执行；完整说明见 docs/experiment_protocol.md §6）
.venv/Scripts/python.exe -u scripts/experiments/detection_pass.py
.venv/Scripts/python.exe -u scripts/experiments/run_batch.py --job main
.venv/Scripts/python.exe -u scripts/experiments/run_batch.py --job exp10
.venv/Scripts/python.exe -u scripts/experiments/run_batch.py --job ablation
.venv/Scripts/python.exe -u scripts/experiments/run_timing.py --device cuda:0 --repeats 3
.venv/Scripts/python.exe -u scripts/experiments/run_timing.py --device cpu    --repeats 3
.venv/Scripts/python.exe -u scripts/experiments/run_stability.py
.venv/Scripts/python.exe -u scripts/experiments/analysis.py

# 5) 图表与报告重建
.venv/Scripts/python.exe scripts/make_report_figures.py
.venv/Scripts/python.exe scripts/build_report.py
```

## 附录 D 指标口径与数字来源核对表

**表 D-1 指标口径与数字来源核对表**

| 报告位置 | 指标 | 来源文件（字段） |
| --- | --- | --- |
| 表 9-3、9.3 节 | 各场景整牌/字符（exp01/02/04/05/06/07） | `results/reports/experiment_results.json` → `experiments.expNN.groups.*.recognition.*`；`results/experiments/expNN/metrics.json`、`per_sample.csv` |
| 9.3 节 | 总体/主批/分划分 | 同上（`exp01` 等分组与 `exp12.pass1`；`blind_30` 单列） |
| 9.4 节 | 增强 A/B（配对） | `experiments.exp10.paired_mainland_175`、`modes.*`、`text_changes_all280`；`results/experiments/exp10/mode_{none,legacy_fixed}_per_sample.json`、`master/per_sample.json` |
| 9.4 节 | 通道消融 | `ablation_bgr_rgb.conclusion`、`results/reports/channel_order_ablation.json`、`results/experiments/ablation/per_sample.json` |
| 9.5 节 | 检测阶段 | `detection`（`experiments`/`sources` 中对应块）与 `experiments.exp01/04/05/06` 的检测字段；`results/experiments/detection/raw_detections.json` |
| 9.5 节 | CPU/GPU 耗时 | `experiments.exp11`、`results/experiments/exp11/{gpu,cpu}_per_sample.json`、`{gpu,cpu}_meta.json` |
| 9.5 节 | 批量稳定性/内存 | `experiments.exp12`、`results/experiments/exp12/pass{1,2}_per_sample.json`、`memory_timeline.csv` |
| 9.6 节 | 港澳/外国 | `experiments.exp08`、`exp09`；`blind_30`；`per_sample.csv` |
| 9.7 节 | 失败案例 | `experiment_results.json` → `failures`、`blind_30.rows`、`exp*.per_sample`（`whole_match=false`/`failed`） |
| 9.8 节 | 局限 | `docs/dataset_analysis.md`、`docs/repository_analysis.md`、本文件第 9 章与 `docs/experiments.md` §7 |
| 第 7 章 | GUI 截图/CSV/耗时 | `docs/figures/gui_*.png`、`results/gui_smoke/`、`docs/gui_design.md` |
| 第 4/5/6 章 | 阈值/字段/公式 | `src/config.py`、`src/detector.py`、`src/perspective.py`、`src/recognizer.py`、`src/pipeline.py` |

> 说明：`experiments.exp11` 的键名以最终 `experiment_results.json` 为准（`speedup.all`/`devices`）；本表用于核对，不替代 JSON 原始字段。

## 附录 E 交付清单对照（工作流 §十五）

**表 E-1 交付清单对照**

| 交付物 | 状态 | 路径 |
| --- | --- | --- |
| 源代码（流水线、创新模块、GUI） | ✅ | `src/`、`gui/`、`run.py` |
| 数据集与标注/统计 | ✅ | `dataset/`、`docs/dataset_analysis.md` |
| 技术报告（十一章） | ✅ | `docs/technical_report.md`、`docs/technical_report.docx` |
| 创新说明 | ✅ | `docs/innovation.md`、`docs/innovation_spec.md` |
| 实验协议/结果/性能 | ✅ | `docs/experiment_protocol.md`、`docs/experiments.md`、`docs/performance.md`、`results/reports/experiment_results.json` |
| 实验与性能图 | ✅ | `docs/figures/exp_*.png`、`docs/figures/perf_*.png` |
| GUI 截图与设计说明 | ✅ | `docs/figures/gui_*.png`、`docs/gui_design.md` |
| 架构/流程/模块/线程图 | ✅ | `docs/figures/report_*.png` |
| 演示与录屏指南 | ✅ | `docs/demo_guide.md`（录屏文件由团队按指南录制） |
| 自动化测试 | ✅ | `tests/`（`pytest tests/ -q`） |
| 构建脚本 | ✅ | `scripts/assemble_report.py`、`scripts/build_report.py`、`scripts/make_report_figures.py`、`scripts/gui_smoke.py` |
| 环境依赖 | ✅ | `requirements.txt`、`README.md` §4 |
| 许可与合规 | ✅ | `THIRD_PARTY_LICENSES.md` |
| Git 提交记录 | ✅ 已提交至 `main`：9 个交付提交（`d636290`…`e19d229`）+ 记录回填提交；`docs/reports/git_log.txt` 含 `git log --stat --decorate` 全量输出 | `docs/reports/git_log.txt`、`README.md` §10 |
| 项目说明 | ✅ | `README.md` |
