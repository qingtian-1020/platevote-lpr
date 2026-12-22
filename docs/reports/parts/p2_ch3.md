## 第3章 系统总体架构设计

### 3.1 设计原则

系统设计遵循以下原则：

1. **复用与自主边界清晰**：模型结构与预训练权重沿用开源仓库，保证字符映射、网络结构、预处理与权重完全对齐；所有工程能力（流水线、校验、增强、GUI、实验、文档）自主实现，不把开源仓库的说明文档当作本项目的成果。
2. **单一推理入口**：GUI、命令行、实验脚本统一调用 `src.pipeline`，避免多套推理逻辑导致结果与耗时口径不一致。
3. **契约先行**：先以 `docs/architecture_contract.md` 固定统一返回字段、三态状态机、可信度公式、阈值与目录约定，再实现各模块；模块间只通过约定字段通信。
4. **失败可解释、可回退**：任何阶段失败都返回结构化 `failed` 结果并说明原因；角点矫正失败回退检测框四角；单张失败不中断批量任务。
5. **结果可追溯**：每个结果携带检测/识别/格式/质量四分量与耗时拆分；每张增强结果携带增强前后质量与算子参数；每个实验数字可追溯到产物文件。
6. **不夸大能力**：系统在界面、CSV、报告中对“识别成功”“待人工复核”“识别失败”“已复核”与“地区不支持”做明确区分；格式合法不等于识别正确，可信度评分是启发式评分而非校准概率。

### 3.2 总体架构

系统采用分层架构，自上而下分为交互层、服务层、算法层、校验层与支撑层，离线数据与实验评估作为独立支路，如图 3-1 所示。

![图 3-1 系统总体架构](figures/report_architecture.png)

各层职责如下：

- **交互层**：`run.py` 统一启动入口（桌面端、`--image` 预载、`--offscreen-smoke` 冒烟）；`gui/` 提供 PySide6 桌面端；`src/pipeline.py` 的命令行入口提供单张测试；实验脚本通过 Python 接口调用流水线。
- **服务层**：`PlateRecognitionPipeline` 编排“读图 → 质量分析 → 检测 → 检测校验 → 透视矫正 → 车牌质量分析 → 增强 → 识别 → 地区/格式/可信度校验 → 保存”，负责模式解析、异常处理、耗时汇总与结果落盘；`get_pipeline()` 提供进程级缓存单例。
- **算法层**：`detector.py`（YOLOv11-Pose 检测与角点）、`perspective.py`（角点校验、透视矫正与回退）、`image_quality.py`（质量分析）、`image_enhancement.py`（自适应增强与固定增强复现）、`recognizer.py`（LPRNet 结构与 CTC 解码）。
- **校验层**：`plate_region.py`（地区判定、格式校验、非法字符定位、颜色分类与类别提示、`RegionSpec` 扩展接口）与 `plate_validator.py`（检测框/角点校验、可信度评分、三态状态机、人工修正比较）。
- **支撑层**：`config.py`（路径、字符集、阈值与展示常量）、`visualize.py`（中文路径读写、检测叠加绘制、增强对比图）。
- **离线层**：`scripts/`（数据准备、原演示复现、实验、基准、冒烟、报告构建）、`dataset/`（图像、标注、manifest）、`results/`（实验与性能产物）、`docs/`（文档与图）。

### 3.3 单张识别主流程

单张车辆图像的识别主流程如图 3-2 所示。流程中的每一步均对应 `PlateRecognitionPipeline.recognize_vehicle()` 的一个阶段，阶段耗时分别记录在 `detection_time_ms`、`perspective_time_ms`、`enhancement_time_ms`、`recognition_time_ms` 中，`total_inference_time_ms` 为四者之和（不含原图质量分析、读图、画图与写盘；质量分析耗时记入 `quality_time_ms`）。

![图 3-2 单张识别主流程与失败回退](figures/report_pipeline_flow.png)

流程的关键设计点如下：

1. **原图质量分析先行**：在检测之前对原始车辆图做质量分析（创新一感知层），结果既用于自适应增强决策，也作为可信度评分中 `quality_score` 的来源；该步骤不参与 `total_inference_time_ms`。
2. **检测与校验**：YOLOv11-Pose 输出按置信度降序的候选列表，默认取 top-1 作为主牌；`validate_detection()` 检查检测框面积占比、宽高比、越界、四角点多边形面积与退化情况，异常记入 `warnings` 或 `issues`。
3. **矫正与回退**：先对关键点做有效性检查，再执行透视矫正；关键点无效或矫正结果空白时，回退到检测框四角重新矫正；两次均失败则返回 `failed` 并说明原因。`rectification.method` 记录实际使用的路径（`keypoints` / `bbox_fallback`）。
4. **车牌质量分析与增强**：对 440×140 矫正车牌再次做质量分析，按增强模式（`none` / `adaptive` / `legacy_fixed`）处理；`adaptive` 模式下原图质量正常时不做任何处理，保证像素不变。
5. **识别与解码**：识别器使用增强后的车牌图（`cropped_plate`）前向，得到 23 帧×66 类 logits，CTC 贪心解码得到文本、字符级置信度与综合识别评分。
6. **校验与分流**：地区判定、格式校验、可信度评分与三态状态机给出 `status`、`region`、`plate_type`、`format_valid`、`issues`、`warnings`、`needs_review` 与 `suggestion`。`success` 仅表示“通过格式与分数校验”，不保证识别正确；港澳、外国与特殊号牌一律 `warning` 且 `needs_review=True`。
7. **保存与返回**：按需保存原图、检测叠加图、矫正车牌、增强车牌、增强对比图与裁剪图，返回统一结果字典。

### 3.4 模块划分与依赖关系

系统代码模块、职责与关键接口见表 3-1，模块依赖关系如图 3-3 所示。依赖方向严格单向：`config` 不依赖其他业务模块；算法模块依赖 `config` 与基础库；校验模块依赖 `config` 与 `plate_region`；`pipeline` 汇总算法与校验模块；`gui` 与 `run.py` 只依赖 `pipeline` 与 `records`，不直接引用模型权重或推理细节。

**表 3-1 代码模块划分**

| 模块 | 代码行数 | 核心职责 | 关键类/函数 |
| --- | --- | --- | --- |
| `src/config.py` | 99 | 路径、65 字符集、模型常量、检测/质量/可信度阈值、展示常量 | `CHARS`、`NUM_CLASSES=66`、`DET_CONF` 等 |
| `src/detector.py` | 184 | YOLOv11-Pose 加载、检测、角点排序、GPU 计时同步、预热 | `PlateDetector`、`detect()` |
| `src/perspective.py` | 236 | 角点排序与校验、3 倍放大透视矫正、空白检测、bbox 回退 | `sort_corners()`、`validate_corners()`、`rectify_with_fallback()` |
| `src/image_quality.py` | 238 | 亮度/对比度/锐度/噪声四指标、四类标签、主导项、质量分 | `analyze_quality()`、`estimate_noise()` |
| `src/image_enhancement.py` | 424 | 质量感知自适应增强（去噪/Gamma/CLAHE/非锐化）、原演示固定增强复现 | `adaptive_enhance()`、`legacy_fixed_enhance()`、`solve_gamma_for_brightness()` |
| `src/recognizer.py` | 310 | LPRNet 结构、BGR/RGB 预处理、CTC 贪心解码、权重校验、批量接口 | `LPRNet`、`LPRRecognizer`、`greedy_decode()` |
| `src/plate_region.py` | 782 | 地区判定、7/8 位与港澳/外国格式规则、非法字符、颜色分类、类别提示、扩展注册 | `classify_region()`、`validate_region_format()`、`classify_plate_color()` |
| `src/plate_validator.py` | 771 | 检测框/角点校验、可信度评分、三态状态机、人工修正比较 | `validate_detection()`、`validate_plate()`、`compare_correction()` |
| `src/pipeline.py` | 685 | 统一流水线编排、模式解析、异常处理、耗时汇总、结果保存、单例与 CLI | `PlateRecognitionPipeline`、`get_pipeline()`、`recognize_vehicle()` |
| `src/visualize.py` | 241 | 中文路径读写、检测框与角点叠加、增强前后对比图 | `imread_bgr()`、`imwrite_bgr()`、`draw_overlay()` |
| `gui/main.py` | 2039 | 主窗口、工具栏、画布、结果区、历史表、交互与线程调度 | `MainWindow`、`main()` |
| `gui/widgets.py` | 1407 | 自定义控件：状态徽章、评分条、图像画布、检测视图、对比视图等 | `StatusBadge`、`ScoreBar`、`ImageCanvas`、`CompareView` |
| `gui/worker.py` | 407 | 预热、单张识别、批量识别、保存四类后台线程 | `WarmupWorker`、`RecognitionWorker`、`BatchWorker`、`SaveWorker` |
| `gui/records.py` | 529 | 历史记录模型、状态/复核映射、24 列 CSV 导出与读取、修正比较 | `HistoryRecord`、`CSV_FIELDS`、`export_records_csv()` |
| `gui/theme.py` | 651 | 深色主题配色、全局 QSS、字体选择 | `COLORS`、`apply_theme()` |
| `run.py` | 124 | 统一启动入口：桌面端、图片预载、冒烟透传 | `main()` |

![图 3-3 代码模块依赖关系](figures/report_module_graph.png)

### 3.5 统一数据契约

流水线对每次识别返回一个字段完整的字典（失败时同样返回，未执行阶段置空或 0），主要字段分组见表 3-2。完整字段定义见 `docs/architecture_contract.md` §2。

**表 3-2 统一返回结果的主要字段**

| 分组 | 字段 | 说明 |
| --- | --- | --- |
| 输入与图像 | `image_path`、`original_image`、`rectified_image`、`cropped_plate`、`enhanced_image`、`saved_paths` | 原始图、矫正图（440×140）、参与识别的增强图、落盘路径 |
| 检测 | `bbox`、`keypoints`、`detection_confidence`、`detections`、`detection_validation` | 主牌框与四角点、检测置信度、全部候选、检测校验结果 |
| 矫正 | `rectification` | `method`（keypoints / bbox_fallback / failed）、`warnings`、`error` |
| 识别 | `plate_text`、`confidence`、`char_confidences`、`logits` | 识别文本、字符级评分均值、逐字符评分、原始 logits |
| 校验 | `status`、`region`、`region_supported`、`plate_type`、`plate_type_cn`、`format_valid`、`issues`、`warnings`、`needs_review`、`suggestion`、`trust_score` | 三态结论、地区、号牌类别、格式合法性与提示信息 |
| 质量与增强 | `quality`、`plate_quality`、`enhancement`、`enhancement_mode` | 原图/车牌质量分析、增强模式与前后质量、算子与参数 |
| 耗时 | `detection_time_ms`、`perspective_time_ms`、`enhancement_time_ms`、`recognition_time_ms`、`quality_time_ms`、`total_inference_time_ms` | 分阶段耗时与核心推理总耗时（ms） |
| 其他 | `region_hint`、`error`、`timestamp` | 地区提示、错误信息、时间戳 |

**三态状态机**：`failed`（红）表示无检测、无有效车牌文本、检测框无效或矫正失败；`warning`（黄）表示地区不支持、格式非法、可信度低于 0.80、识别评分低于 0.65、检测置信度低于 0.30、检测框/角点异常、画质预警、低置信度字符或缺少置信度；`success`（绿）表示以上均未触发。状态判定规则与可信度公式见 8.2 节（8.2.4 可信度评分、8.2.5 三态状态机）。

### 3.6 关键设计决策与取舍

**（1）模型加载一次、进程级复用。** 原演示每次调用都重新实例化模型，既慢又浪费显存。本系统把检测器与识别器作为流水线成员，`load()` 幂等；`get_pipeline()` 以参数为键缓存流水线实例；GUI 启动后在后台线程预热（默认 3 次），避免首次识别卡顿。基准测试在预热后执行，并分别报告冷启动与预热后耗时（见第 9 章）。

**（2）默认沿用 BGR 通道顺序，但可切换并做消融。** 原演示推理直接使用 OpenCV 读入的 BGR 图像，而原仓库训练代码将 BGR 转为 RGB。二者必有一个与训练分布不一致。本系统默认保持 BGR（与原演示输出可比），同时提供 `channel_order="rgb"` 开关，并以独立消融实验量化差异（见 9.4 节），由实验数据而非直觉决定最终默认值。

**（3）增强顺序固定为“去噪 → Gamma → CLAHE → 非锐化”。** 去噪在 Gamma 之前，避免提亮放大噪声；Gamma 在 CLAHE 之前，先把整体亮度拉到合理区间再增强局部对比度；非锐化放在最后，避免先锐化后被去噪抹平。该顺序与原演示中“去噪 → CLAHE → 非锐化”的流水线结构一致，仅新增按需 Gamma 并改为按质量标签触发。

**（4）核心推理耗时口径明确。** `total_inference_time_ms = 检测 + 透视 + 增强 + 识别`，不含原图质量分析、读图、绘图与写盘；质量分析单独记入 `quality_time_ms`。这样定义的“端到端”聚焦用户可感知的识别链路，同时保留质量分析开销的透明记录，避免把质量分析成本藏进其他阶段。

**（5）启发式评分不冒充概率。** LPRNet 输出未经概率校准，`trust_score` 与 `confidence` 是启发式评分；阈值（0.80/0.55、0.65、0.30 等）用于工单分流（绿/黄/红），不是“识别正确的概率”。界面上明确标注“启发式评分，非校准概率”，报告中也只将其用于分流效果与分数分布分析，不当作校准置信度。

**（6）不重新训练模型，把工程价值放在“用对模型、说清边界”。** 在课程实践周期内重新训练 YOLOv11-Pose 与 LPRNet 既不现实，也会引入不可比因素；本项目选择在开源权重之上补齐工程与评估链路，并用真实实验揭示其能力边界与短板，这一取舍在第 10 章“局限与改进”中进一步讨论。

### 3.7 运行环境与部署形态

系统运行于 Windows 桌面环境，使用项目自带虚拟环境 `.venv`（Python 3.13）。核心依赖包括 PyTorch（cu128 构建）、Ultralytics、OpenCV、PySide6、NumPy、pandas、matplotlib、python-docx、openpyxl、pytest 等，具体版本以 `requirements.txt` 为准。运行形态包括：

- **桌面端**：`.venv/Scripts/python.exe run.py`（或 `python run.py`，取决于环境是否激活）；
- **命令行单张**：`python -m src.pipeline <图片> [--mode adaptive|none|legacy_fixed] [--region-hint ...] [--save-dir ...]`；
- **批量与实验**：`scripts/` 下的实验、基准、数据准备与冒烟脚本；
- **无显示器环境**：`run.py --offscreen-smoke`（`QT_QPA_PLATFORM=offscreen`）；
- **文档构建**：`scripts/build_report.py`，从 `docs/technical_report.md` 构建 DOCX 并校验。

硬件方面，检测与识别在 NVIDIA GPU（CUDA 可用时自动选择 `cuda:0`）或 CPU 上均可运行；GPU 计时在模型前后调用 `torch.cuda.synchronize()`，CPU 与 GPU 结果分开报告。
