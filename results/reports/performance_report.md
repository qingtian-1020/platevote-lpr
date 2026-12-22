# 性能基准报告（performance_report.md）

> 生成时间：2026-12-22 21:25:17；数据来源：`results/benchmark/<tag>_<gpu|cpu>_meta.json` 与 `results/benchmark.csv`；优化前（基线）实验数字：`results/reports/baseline_v1/experiment_results.json`。
>
> 本文件只回答**单图耗时拆解与「优化前 vs 优化后」对比**；多场景准确率/检测/稳定性仍见 `docs/experiments.md`、`docs/experiment_report.md` 与 `results/reports/experiment_results.json`。

## 1. 结论摘要（先看这里）

- **`final` / GPU / `v001`（C1 车辆图）**：端到端 wall 均值 7.62 ms（中位 7.53、P95 8.15），核心推理 total 均值 5.99 ms（中位 5.93）。
- **`final` / CPU / `v001`（C1 车辆图）**：端到端 wall 均值 53.55 ms（中位 53.82、P95 56.03），核心推理 total 均值 51.10 ms（中位 51.40）。
- **优化前后（GPU / `v001`）**：wall 41.49 → 7.62 ms（-81.6%），total 24.32 → 5.99 ms（-75.4%），检测 16.84 → 3.78 ms，透视 4.22 → 1.52 ms。
- **优化前后（CPU / `v001`）**：wall 79.72 → 53.55 ms（-32.8%），total 62.18 → 51.10 ms（-17.8%），检测 51.23 → 43.41 ms，透视 4.07 → 1.84 ms。
- **「10 ms 目标」对照**：如 §7.3 表所示，GPU 上 `v001` 单图核心推理 total 均值 5.99 ms、端到端 wall 均值 7.62 ms，均低于 10 ms；CPU 上 `v001` 为 total 51.10 ms / wall 53.55 ms，未达 10 ms（裁剪图 `p001`/`p031` 在 CPU 与 GPU 均低于 10 ms）。判定规则与瓶颈分解见 §7.3。

## 2. 计时口径与协议

- **样本**：固定 `v001`（C1 正常光照车辆图，1280×720）、`p001`（P1 蓝牌裁剪图）、`p031`（P2 绿牌 8 位裁剪图，附加覆盖）；图像在计时前**预解码为 ndarray**，`wall` **不含**磁盘读图、结果绘图与写盘。
- **预热 / 正式**：每样本先预热（默认 20 次，计入 `per_call.csv` 的 `phase=warmup` 但不参与统计），再正式运行（默认 100 次）；统计仅取正式循环。
- **`wall_ms`**：外部 `perf_counter()` 包住一次 `recognize_vehicle()` 调用的墙钟；GPU 在调用前后各执行一次 `torch.cuda.synchronize()`（`gpu_sync=true`），并叠加 pipeline 内部 detector/recognizer 的 `_sync`。CPU 无 GPU 同步。
- **`total_inference_ms`**：pipeline 字段 `total_inference_time_ms` = `detection + perspective + enhancement + recognition`；**不含**原图质量分析、读图、绘图、写盘。
- **`quality_total_ms`**：pipeline 字段 `quality_time_ms` = 原图质量分析 + 矫正车牌质量分析（另计，不在 total 内；`wall` 包含它）。
- **`quality_original_ms`**：benchmark 在 `wall` 之外**单独**计时同一原图的 `analyze_quality(img)`（不含在 wall 中，仅用于估算原图质量分析占比）。
- **`enhancement_ms`**：pipeline 字段 `enhancement_time_ms`（矫正车牌质量分析 + 增强；其内部质量分析同时计入 `quality_time_ms`，因此 `enhancement` 与 `quality_total` 有重叠，勿相加）。
- **`other_ms`**：`wall − total_inference − quality_total`，含角点校验/格式与地区校验/可信度评分/结果组装等公共开销（以及计时边界差），可能为小负值或较小正值。
- **统计**：mean / median(P50) / P95（numpy percentile 线性插值）/ max / min / std(ddof=1)。
- **样本量**：单图循环（非全量评测）；`v001` 覆盖「检测+透视+增强+识别+原图质量」全链路，`p001`/`p031` 覆盖车牌裁剪直通路径（无检测/透视）。

## 3. 运行环境与代码状态（每次运行记录）

| tag | 设备 | 运行时间 | 代码状态（HEAD / 未提交改动） | src 关键 sha256（config/detector/perspective/pipeline/recognizer） | 检测模式（fast_mode / half） | 兜底 0.10 触发（正式/预热） | cv2 线程（运行前→运行中） | torch 线程 | GPU（环境） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | gpu | 2026-12-22 19:49:11 | `b5f836bf40` / — | config=e82ad58b / detector=25fd55f5 / perspective=2c929468 / pipeline=30519de8 / recognizer=4be4b27d | 未记录（该次运行 meta 无 fast_mode；baseline 采集于 detector 快速路径合入之前，走 `model.predict`） | 未记录 | 24→8 | 12 | NVIDIA GeForce RTX 5060 Laptop GPU |
| baseline | cpu | 2026-12-22 19:49:27 | `b5f836bf40` / — | config=e82ad58b / detector=25fd55f5 / perspective=2c929468 / pipeline=30519de8 / recognizer=4be4b27d | 未记录（该次运行 meta 无 fast_mode；baseline 采集于 detector 快速路径合入之前，走 `model.predict`） | 未记录 | 24→8 | 8 | NVIDIA GeForce RTX 5060 Laptop GPU |
| final | gpu | 2026-12-22 21:25:05 | `b5f836bf40` / — | config=fae7c4fa / detector=6d011e90 / perspective=b85250b7 / pipeline=beb74a76 / recognizer=a7cc5bc9 | graph / half=False | 0/300（预热 0） | 24→8 | 8 | NVIDIA GeForce RTX 5060 Laptop GPU |
| final | cpu | 2026-12-22 21:25:17 | `b5f836bf40` / — | config=fae7c4fa / detector=6d011e90 / perspective=b85250b7 / pipeline=beb74a76 / recognizer=a7cc5bc9 | predict / half=False | 0/300（预热 0） | 24→8 | 8 | NVIDIA GeForce RTX 5060 Laptop GPU |

- **`baseline` → `final` 之间变化的 src 文件**：`config.py`、`detector.py`、`image_enhancement.py`、`image_quality.py`、`perspective.py`、`pipeline.py`、`plate_validator.py`、`recognizer.py`。

- 运行时：Python 3.13.14，PyTorch 2.9.1+cu128（CUDA 12.8），Ultralytics 8.4.253，OpenCV 5.1.0，NumPy 2.5.5；GPU：NVIDIA GeForce RTX 5060 Laptop GPU；CPU：AMD Ryzen 9 7845HX with Radeon Graphics（逻辑核 24）。
- 关键配置（运行结束时读取 `src/config.py`）：CV2_NUM_THREADS=8，DET_FAST=True，DET_FAST_IMGSZ=640，DET_IMGSZ=640，channel_order=rgb。
- 说明：`cv2 线程（运行前→运行中）` 记录导入 pipeline/ultralytics 之前与正式运行时的 `cv2.getNumThreads()`；torch 线程为 `torch.get_num_threads()`（运行结束时记录）。若各次运行值不同，说明线程数未固定，属对比局限（在 §8 说明）。`兜底 0.10 触发` 统计正式/预热调用中 `detection_fallback=True` 的次数（仅车辆图可能触发；裁剪直通不经过检测）。baseline 运行早于该字段记录，显示「未记录」。

## 4. 单图各阶段耗时（正式循环，mean / median / P95 / max，单位 ms）

### 4.1 `baseline` / GPU

| 样本 | 阶段 | mean | median | P95 | max |
| --- | --- | ---: | ---: | ---: | ---: |
| `v001` | 端到端 wall（含全流程+原图质量） | 41.49 | 40.06 | 49.20 | 105.08 |
| `v001` | 核心推理 total（检测+透视+增强+识别） | 24.32 | 22.54 | 30.25 | 86.85 |
| `v001` | YOLO 检测（detector.detect） | 16.84 | 15.50 | 22.08 | 80.03 |
| `v001` | 透视矫正（perspective.rectify） | 4.22 | 4.14 | 4.96 | 5.91 |
| `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.02 | 0.02 | 0.03 | 0.04 |
| `v001` | LPRNet 识别（recognize） | 3.25 | 2.77 | 4.35 | 16.24 |
| `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 15.71 | 15.71 | 18.24 | 19.21 |
| `v001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 15.09 | 14.85 | 18.02 | 19.48 |
| `v001` | 其他公共开销（wall − total − quality_total） | 1.46 | 1.41 | 1.83 | 3.85 |
| `p001` | 端到端 wall（含全流程+原图质量） | 5.04 | 4.90 | 6.49 | 10.27 |
| `p001` | 核心推理 total（检测+透视+增强+识别） | 2.99 | 2.80 | 4.46 | 8.03 |
| `p001` | YOLO 检测（detector.detect） | 0.00 | 0.00 | 0.00 | 0.00 |
| `p001` | 透视矫正（perspective.rectify） | 0.08 | 0.09 | 0.10 | 0.12 |
| `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.02 | 0.05 |
| `p001` | LPRNet 识别（recognize） | 2.90 | 2.70 | 4.38 | 7.91 |
| `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.41 | 1.47 | 1.58 | 1.77 |
| `p001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.41 | 0.43 | 0.48 | 0.57 |
| `p001` | 其他公共开销（wall − total − quality_total） | 0.64 | 0.66 | 0.76 | 0.89 |
| `p031` | 端到端 wall（含全流程+原图质量） | 3.74 | 3.67 | 4.19 | 4.84 |
| `p031` | 核心推理 total（检测+透视+增强+识别） | 2.14 | 2.10 | 2.56 | 3.01 |
| `p031` | YOLO 检测（detector.detect） | 0.00 | 0.00 | 0.00 | 0.00 |
| `p031` | 透视矫正（perspective.rectify） | 0.06 | 0.06 | 0.08 | 0.09 |
| `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.01 | 0.02 |
| `p031` | LPRNet 识别（recognize） | 2.07 | 2.03 | 2.50 | 2.94 |
| `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.09 | 1.05 | 1.21 | 1.40 |
| `p031` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.26 | 0.25 | 0.32 | 0.34 |
| `p031` | 其他公共开销（wall − total − quality_total） | 0.52 | 0.50 | 0.59 | 0.70 |

### 4.2 `baseline` / CPU

| 样本 | 阶段 | mean | median | P95 | max |
| --- | --- | ---: | ---: | ---: | ---: |
| `v001` | 端到端 wall（含全流程+原图质量） | 79.72 | 79.71 | 86.85 | 91.45 |
| `v001` | 核心推理 total（检测+透视+增强+识别） | 62.18 | 62.00 | 67.18 | 70.27 |
| `v001` | YOLO 检测（detector.detect） | 51.23 | 51.31 | 55.85 | 58.57 |
| `v001` | 透视矫正（perspective.rectify） | 4.07 | 4.06 | 4.61 | 4.85 |
| `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.02 | 0.02 | 0.03 | 0.05 |
| `v001` | LPRNet 识别（recognize） | 6.86 | 6.78 | 8.02 | 9.07 |
| `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 16.47 | 16.34 | 19.80 | 22.69 |
| `v001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 15.71 | 15.60 | 18.42 | 19.24 |
| `v001` | 其他公共开销（wall − total − quality_total） | 1.08 | 1.06 | 1.28 | 1.80 |
| `p001` | 端到端 wall（含全流程+原图质量） | 8.20 | 8.19 | 9.39 | 9.84 |
| `p001` | 核心推理 total（检测+透视+增强+识别） | 6.16 | 6.16 | 7.09 | 7.66 |
| `p001` | YOLO 检测（detector.detect） | 0.00 | 0.00 | 0.00 | 0.00 |
| `p001` | 透视矫正（perspective.rectify） | 0.09 | 0.09 | 0.10 | 0.17 |
| `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.02 | 0.03 |
| `p001` | LPRNet 识别（recognize） | 6.06 | 6.06 | 6.97 | 7.56 |
| `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.39 | 1.39 | 1.58 | 1.62 |
| `p001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.42 | 0.41 | 0.50 | 0.55 |
| `p001` | 其他公共开销（wall − total − quality_total） | 0.65 | 0.64 | 0.78 | 0.93 |
| `p031` | 端到端 wall（含全流程+原图质量） | 7.18 | 7.23 | 8.07 | 8.48 |
| `p031` | 核心推理 total（检测+透视+增强+识别） | 5.42 | 5.41 | 6.23 | 6.70 |
| `p031` | YOLO 检测（detector.detect） | 0.00 | 0.00 | 0.00 | 0.00 |
| `p031` | 透视矫正（perspective.rectify） | 0.07 | 0.07 | 0.08 | 0.09 |
| `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.01 | 0.02 |
| `p031` | LPRNet 识别（recognize） | 5.34 | 5.32 | 6.15 | 6.62 |
| `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.18 | 1.22 | 1.32 | 1.47 |
| `p031` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.29 | 0.29 | 0.33 | 0.39 |
| `p031` | 其他公共开销（wall − total − quality_total） | 0.58 | 0.61 | 0.68 | 0.75 |

### 4.3 `final` / GPU

| 样本 | 阶段 | mean | median | P95 | max |
| --- | --- | ---: | ---: | ---: | ---: |
| `v001` | 端到端 wall（含全流程+原图质量） | 7.62 | 7.53 | 8.15 | 9.72 |
| `v001` | 核心推理 total（检测+透视+增强+识别） | 5.99 | 5.93 | 6.36 | 7.94 |
| `v001` | YOLO 检测（detector.detect） | 3.78 | 3.73 | 3.94 | 5.85 |
| `v001` | 透视矫正（perspective.rectify） | 1.52 | 1.50 | 1.69 | 2.06 |
| `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.02 | 0.03 |
| `v001` | LPRNet 识别（recognize） | 0.68 | 0.67 | 0.76 | 1.07 |
| `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 2.51 | 2.49 | 2.73 | 3.03 |
| `v001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 1.97 | 1.94 | 2.19 | 2.36 |
| `v001` | 其他公共开销（wall − total − quality_total） | -0.88 | -0.89 | -0.53 | -0.32 |
| `p001` | 端到端 wall（含全流程+原图质量） | 2.13 | 2.05 | 2.52 | 2.73 |
| `p001` | 核心推理 total（检测+透视+增强+识别） | 0.73 | 0.71 | 0.86 | 0.95 |
| `p001` | YOLO 检测（detector.detect） | 0.00 | 0.00 | 0.00 | 0.00 |
| `p001` | 透视矫正（perspective.rectify） | 0.10 | 0.10 | 0.14 | 0.18 |
| `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.02 | 0.04 |
| `p001` | LPRNet 识别（recognize） | 0.62 | 0.61 | 0.71 | 0.83 |
| `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 0.41 | 0.39 | 0.54 | 0.72 |
| `p001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.09 | 0.09 | 0.12 | 0.15 |
| `p001` | 其他公共开销（wall − total − quality_total） | 0.99 | 0.94 | 1.21 | 1.37 |
| `p031` | 端到端 wall（含全流程+原图质量） | 2.19 | 2.11 | 2.46 | 3.00 |
| `p031` | 核心推理 total（检测+透视+增强+识别） | 0.77 | 0.75 | 0.84 | 0.96 |
| `p031` | YOLO 检测（detector.detect） | 0.00 | 0.00 | 0.00 | 0.00 |
| `p031` | 透视矫正（perspective.rectify） | 0.09 | 0.08 | 0.09 | 0.14 |
| `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.02 | 0.04 |
| `p031` | LPRNet 识别（recognize） | 0.67 | 0.65 | 0.73 | 0.83 |
| `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 0.41 | 0.39 | 0.49 | 0.62 |
| `p031` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.08 | 0.07 | 0.12 | 0.15 |
| `p031` | 其他公共开销（wall − total − quality_total） | 1.02 | 0.97 | 1.18 | 1.43 |

### 4.4 `final` / CPU

| 样本 | 阶段 | mean | median | P95 | max |
| --- | --- | ---: | ---: | ---: | ---: |
| `v001` | 端到端 wall（含全流程+原图质量） | 53.55 | 53.82 | 56.03 | 57.45 |
| `v001` | 核心推理 total（检测+透视+增强+识别） | 51.10 | 51.40 | 53.36 | 54.94 |
| `v001` | YOLO 检测（detector.detect） | 43.41 | 43.62 | 45.41 | 46.20 |
| `v001` | 透视矫正（perspective.rectify） | 1.84 | 1.84 | 2.02 | 2.55 |
| `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.02 | 0.04 |
| `v001` | LPRNet 识别（recognize） | 5.84 | 5.90 | 6.31 | 6.78 |
| `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 3.26 | 3.27 | 3.62 | 3.88 |
| `v001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 2.36 | 2.37 | 2.64 | 3.36 |
| `v001` | 其他公共开销（wall − total − quality_total） | -0.82 | -0.82 | -0.44 | -0.06 |
| `p001` | 端到端 wall（含全流程+原图质量） | 7.19 | 7.25 | 7.68 | 7.84 |
| `p001` | 核心推理 total（检测+透视+增强+识别） | 5.54 | 5.59 | 5.91 | 6.17 |
| `p001` | YOLO 检测（detector.detect） | 0.00 | 0.00 | 0.00 | 0.00 |
| `p001` | 透视矫正（perspective.rectify） | 0.11 | 0.10 | 0.19 | 0.20 |
| `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.02 | 0.03 |
| `p001` | LPRNet 识别（recognize） | 5.42 | 5.47 | 5.76 | 6.04 |
| `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 0.50 | 0.49 | 0.69 | 0.80 |
| `p001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.11 | 0.11 | 0.12 | 0.14 |
| `p001` | 其他公共开销（wall − total − quality_total） | 1.14 | 1.18 | 1.29 | 1.34 |
| `p031` | 端到端 wall（含全流程+原图质量） | 7.18 | 7.25 | 7.62 | 7.83 |
| `p031` | 核心推理 total（检测+透视+增强+识别） | 5.53 | 5.59 | 5.87 | 5.94 |
| `p031` | YOLO 检测（detector.detect） | 0.00 | 0.00 | 0.00 | 0.00 |
| `p031` | 透视矫正（perspective.rectify） | 0.10 | 0.09 | 0.15 | 0.17 |
| `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 0.02 | 0.04 |
| `p031` | LPRNet 识别（recognize） | 5.41 | 5.48 | 5.74 | 5.83 |
| `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 0.47 | 0.46 | 0.66 | 0.81 |
| `p031` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.09 | 0.09 | 0.10 | 0.10 |
| `p031` | 其他公共开销（wall − total − quality_total） | 1.18 | 1.21 | 1.30 | 1.33 |

### 4.x 正式循环输出一致性

| tag | 设备 | 样本 | GT（ground_truth.csv） | plate_text（正式循环内取值） | 与 GT 一致 | status | 置信度均值 | 检测数 | rect_method |
| --- | --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| baseline | gpu | `v001` | 皖AM195A | 皖AM195A | 是 | warning | 1.0 | [1] | ['keypoints'] |
| baseline | gpu | `p001` | 皖A8J058 | 皖A8J058 | 是 | success | 0.8952 | [0] | ['crop_passthrough'] |
| baseline | gpu | `p031` | 皖AF07376 | 皖AF07376 | 是 | success | 0.8604 | [0] | ['crop_passthrough'] |
| baseline | cpu | `v001` | 皖AM195A | 皖AM195A | 是 | warning | 1.0 | [1] | ['keypoints'] |
| baseline | cpu | `p001` | 皖A8J058 | 皖A8J058 | 是 | success | 0.8952 | [0] | ['crop_passthrough'] |
| baseline | cpu | `p031` | 皖AF07376 | 皖AF07376 | 是 | success | 0.8604 | [0] | ['crop_passthrough'] |
| final | gpu | `v001` | 皖AM195A | 皖AM195A | 是 | success | 0.9667 | [1] | ['keypoints'] |
| final | gpu | `p001` | 皖A8J058 | 皖A8J058 | 是 | success | 0.8954 | [0] | ['crop_passthrough'] |
| final | gpu | `p031` | 皖AF07376 | 皖AF07376 | 是 | success | 0.8606 | [0] | ['crop_passthrough'] |
| final | cpu | `v001` | 皖AM195A | 皖AM195A | 是 | success | 1.0 | [1] | ['keypoints'] |
| final | cpu | `p001` | 皖A8J058 | 皖A8J058 | 是 | success | 0.8952 | [0] | ['crop_passthrough'] |
| final | cpu | `p031` | 皖AF07376 | 皖AF07376 | 是 | success | 0.8604 | [0] | ['crop_passthrough'] |

（注：GT 取自 `dataset/annotations/ground_truth.csv` 的 `plate_text_norm`；本表仅确认单图循环内输出稳定、无异常抖动与是否命中，准确率评测以 exp 系列为准。若 `plate_text` 显示为列表，说明正式循环内出现不一致取值。）

## 5. CPU vs GPU 加速比（同 tag、同样本、同阶段；mean 口径）

### 5.1 `baseline`

| 样本 | 阶段 | GPU mean | CPU mean | 加速比（CPU/GPU） | GPU median | CPU median |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `v001` | 端到端 wall（含全流程+原图质量） | 41.49 | 79.72 | 1.92× | 40.06 | 79.71 |
| `v001` | 核心推理 total（检测+透视+增强+识别） | 24.32 | 62.18 | 2.56× | 22.54 | 62.00 |
| `v001` | YOLO 检测（detector.detect） | 16.84 | 51.23 | 3.04× | 15.50 | 51.31 |
| `v001` | 透视矫正（perspective.rectify） | 4.22 | 4.07 | 0.96× | 4.14 | 4.06 |
| `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.02 | 0.02 | 1.06× | 0.02 | 0.02 |
| `v001` | LPRNet 识别（recognize） | 3.25 | 6.86 | 2.12× | 2.77 | 6.78 |
| `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 15.71 | 16.47 | 1.05× | 15.71 | 16.34 |
| `v001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 15.09 | 15.71 | 1.04× | 14.85 | 15.60 |
| `v001` | 其他公共开销（wall − total − quality_total） | 1.46 | 1.08 | 0.74× | 1.41 | 1.06 |
| `p001` | 端到端 wall（含全流程+原图质量） | 5.04 | 8.20 | 1.63× | 4.90 | 8.19 |
| `p001` | 核心推理 total（检测+透视+增强+识别） | 2.99 | 6.16 | 2.06× | 2.80 | 6.16 |
| `p001` | 透视矫正（perspective.rectify） | 0.08 | 0.09 | 1.06× | 0.09 | 0.09 |
| `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 1.08× | 0.01 | 0.01 |
| `p001` | LPRNet 识别（recognize） | 2.90 | 6.06 | 2.09× | 2.70 | 6.06 |
| `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.41 | 1.39 | 0.98× | 1.47 | 1.39 |
| `p001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.41 | 0.42 | 1.03× | 0.43 | 0.41 |
| `p001` | 其他公共开销（wall − total − quality_total） | 0.64 | 0.65 | 1.02× | 0.66 | 0.64 |
| `p031` | 端到端 wall（含全流程+原图质量） | 3.74 | 7.18 | 1.92× | 3.67 | 7.23 |
| `p031` | 核心推理 total（检测+透视+增强+识别） | 2.14 | 5.42 | 2.53× | 2.10 | 5.41 |
| `p031` | 透视矫正（perspective.rectify） | 0.06 | 0.07 | 1.16× | 0.06 | 0.07 |
| `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 1.11× | 0.01 | 0.01 |
| `p031` | LPRNet 识别（recognize） | 2.07 | 5.34 | 2.58× | 2.03 | 5.32 |
| `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.09 | 1.18 | 1.08× | 1.05 | 1.22 |
| `p031` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.26 | 0.29 | 1.11× | 0.25 | 0.29 |
| `p031` | 其他公共开销（wall − total − quality_total） | 0.52 | 0.58 | 1.13× | 0.50 | 0.61 |

### 5.2 `final`

| 样本 | 阶段 | GPU mean | CPU mean | 加速比（CPU/GPU） | GPU median | CPU median |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `v001` | 端到端 wall（含全流程+原图质量） | 7.62 | 53.55 | 7.03× | 7.53 | 53.82 |
| `v001` | 核心推理 total（检测+透视+增强+识别） | 5.99 | 51.10 | 8.53× | 5.93 | 51.40 |
| `v001` | YOLO 检测（detector.detect） | 3.78 | 43.41 | 11.47× | 3.73 | 43.62 |
| `v001` | 透视矫正（perspective.rectify） | 1.52 | 1.84 | 1.21× | 1.50 | 1.84 |
| `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 1.40× | 0.01 | 0.01 |
| `v001` | LPRNet 识别（recognize） | 0.68 | 5.84 | 8.60× | 0.67 | 5.90 |
| `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 2.51 | 3.26 | 1.30× | 2.49 | 3.27 |
| `v001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 1.97 | 2.36 | 1.20× | 1.94 | 2.37 |
| `v001` | 其他公共开销（wall − total − quality_total） | -0.88 | -0.82 | 0.93× | -0.89 | -0.82 |
| `p001` | 端到端 wall（含全流程+原图质量） | 2.13 | 7.19 | 3.38× | 2.05 | 7.25 |
| `p001` | 核心推理 total（检测+透视+增强+识别） | 0.73 | 5.54 | 7.56× | 0.71 | 5.59 |
| `p001` | 透视矫正（perspective.rectify） | 0.10 | 0.11 | 1.11× | 0.10 | 0.10 |
| `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 1.27× | 0.01 | 0.01 |
| `p001` | LPRNet 识别（recognize） | 0.62 | 5.42 | 8.72× | 0.61 | 5.47 |
| `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 0.41 | 0.50 | 1.23× | 0.39 | 0.49 |
| `p001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.09 | 0.11 | 1.16× | 0.09 | 0.11 |
| `p001` | 其他公共开销（wall − total − quality_total） | 0.99 | 1.14 | 1.16× | 0.94 | 1.18 |
| `p031` | 端到端 wall（含全流程+原图质量） | 2.19 | 7.18 | 3.28× | 2.11 | 7.25 |
| `p031` | 核心推理 total（检测+透视+增强+识别） | 0.77 | 5.53 | 7.22× | 0.75 | 5.59 |
| `p031` | 透视矫正（perspective.rectify） | 0.09 | 0.10 | 1.16× | 0.08 | 0.09 |
| `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | 1.18× | 0.01 | 0.01 |
| `p031` | LPRNet 识别（recognize） | 0.67 | 5.41 | 8.09× | 0.65 | 5.48 |
| `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 0.41 | 0.47 | 1.16× | 0.39 | 0.46 |
| `p031` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.08 | 0.09 | 1.13× | 0.07 | 0.09 |
| `p031` | 其他公共开销（wall − total − quality_total） | 1.02 | 1.18 | 1.17× | 0.97 | 1.21 |

## 6. 优化前（baseline）vs 优化后（final）

### 6.1 GPU：同设备同样本对比（Δ = final − baseline；降幅为负表示变快）

| 样本 | 阶段 | baseline mean | final mean | Δms | Δ% | 加速比（baseline/final） | baseline median | final median | baseline P95 | final P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v001` | 端到端 wall（含全流程+原图质量） | 41.49 | 7.62 | -33.87 | -81.6% | 5.45× | 40.06 | 7.53 | 49.20 | 8.15 |
| `v001` | 核心推理 total（检测+透视+增强+识别） | 24.32 | 5.99 | -18.33 | -75.4% | 4.06× | 22.54 | 5.93 | 30.25 | 6.36 |
| `v001` | YOLO 检测（detector.detect） | 16.84 | 3.78 | -13.05 | -77.5% | 4.45× | 15.50 | 3.73 | 22.08 | 3.94 |
| `v001` | 透视矫正（perspective.rectify） | 4.22 | 1.52 | -2.71 | -64.1% | 2.78× | 4.14 | 1.50 | 4.96 | 1.69 |
| `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.02 | 0.01 | -0.01 | -44.4% | 1.80× | 0.02 | 0.01 | 0.03 | 0.02 |
| `v001` | LPRNet 识别（recognize） | 3.25 | 0.68 | -2.57 | -79.1% | 4.78× | 2.77 | 0.67 | 4.35 | 0.76 |
| `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 15.71 | 2.51 | -13.21 | -84.0% | 6.27× | 15.71 | 2.49 | 18.24 | 2.73 |
| `v001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 15.09 | 1.97 | -13.12 | -87.0% | 7.67× | 14.85 | 1.94 | 18.02 | 2.19 |
| `v001` | 其他公共开销（wall − total − quality_total） | 1.46 | -0.88 | -2.33 | -160.3% | -1.66× | 1.41 | -0.89 | 1.83 | -0.53 |
| `p001` | 端到端 wall（含全流程+原图质量） | 5.04 | 2.13 | -2.91 | -57.8% | 2.37× | 4.90 | 2.05 | 6.49 | 2.52 |
| `p001` | 核心推理 total（检测+透视+增强+识别） | 2.99 | 0.73 | -2.26 | -75.5% | 4.08× | 2.80 | 0.71 | 4.46 | 0.86 |
| `p001` | YOLO 检测（detector.detect） | 0.00 | 0.00 | +0.00 | — | — | 0.00 | 0.00 | 0.00 | 0.00 |
| `p001` | 透视矫正（perspective.rectify） | 0.08 | 0.10 | +0.02 | +23.2% | 0.81× | 0.09 | 0.10 | 0.10 | 0.14 |
| `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | -0.00 | -8.3% | 1.09× | 0.01 | 0.01 | 0.02 | 0.02 |
| `p001` | LPRNet 识别（recognize） | 2.90 | 0.62 | -2.28 | -78.6% | 4.67× | 2.70 | 0.61 | 4.38 | 0.71 |
| `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.41 | 0.41 | -1.01 | -71.2% | 3.47× | 1.47 | 0.39 | 1.58 | 0.54 |
| `p001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.41 | 0.09 | -0.32 | -77.9% | 4.52× | 0.43 | 0.09 | 0.48 | 0.12 |
| `p001` | 其他公共开销（wall − total − quality_total） | 0.64 | 0.99 | +0.35 | +55.0% | 0.65× | 0.66 | 0.94 | 0.76 | 1.21 |
| `p031` | 端到端 wall（含全流程+原图质量） | 3.74 | 2.19 | -1.55 | -41.6% | 1.71× | 3.67 | 2.11 | 4.19 | 2.46 |
| `p031` | 核心推理 total（检测+透视+增强+识别） | 2.14 | 0.77 | -1.38 | -64.2% | 2.80× | 2.10 | 0.75 | 2.56 | 0.84 |
| `p031` | YOLO 检测（detector.detect） | 0.00 | 0.00 | +0.00 | — | — | 0.00 | 0.00 | 0.00 | 0.00 |
| `p031` | 透视矫正（perspective.rectify） | 0.06 | 0.09 | +0.03 | +48.3% | 0.67× | 0.06 | 0.08 | 0.08 | 0.09 |
| `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | +0.00 | +22.2% | 0.82× | 0.01 | 0.01 | 0.01 | 0.02 |
| `p031` | LPRNet 识别（recognize） | 2.07 | 0.67 | -1.40 | -67.7% | 3.10× | 2.03 | 0.65 | 2.50 | 0.73 |
| `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.09 | 0.41 | -0.68 | -62.7% | 2.68× | 1.05 | 0.39 | 1.21 | 0.49 |
| `p031` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.26 | 0.08 | -0.18 | -70.3% | 3.36× | 0.25 | 0.07 | 0.32 | 0.12 |
| `p031` | 其他公共开销（wall − total − quality_total） | 0.52 | 1.02 | +0.50 | +96.9% | 0.51× | 0.50 | 0.97 | 0.59 | 1.18 |

### 6.2 CPU：同设备同样本对比（Δ = final − baseline；降幅为负表示变快）

| 样本 | 阶段 | baseline mean | final mean | Δms | Δ% | 加速比（baseline/final） | baseline median | final median | baseline P95 | final P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v001` | 端到端 wall（含全流程+原图质量） | 79.72 | 53.55 | -26.18 | -32.8% | 1.49× | 79.71 | 53.82 | 86.85 | 56.03 |
| `v001` | 核心推理 total（检测+透视+增强+识别） | 62.18 | 51.10 | -11.07 | -17.8% | 1.22× | 62.00 | 51.40 | 67.18 | 53.36 |
| `v001` | YOLO 检测（detector.detect） | 51.23 | 43.41 | -7.82 | -15.3% | 1.18× | 51.31 | 43.62 | 55.85 | 45.41 |
| `v001` | 透视矫正（perspective.rectify） | 4.07 | 1.84 | -2.23 | -54.8% | 2.21× | 4.06 | 1.84 | 4.61 | 2.02 |
| `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.02 | 0.01 | -0.01 | -26.3% | 1.36× | 0.02 | 0.01 | 0.03 | 0.02 |
| `v001` | LPRNet 识别（recognize） | 6.86 | 5.84 | -1.02 | -14.9% | 1.18× | 6.78 | 5.90 | 8.02 | 6.31 |
| `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 16.47 | 3.26 | -13.21 | -80.2% | 5.05× | 16.34 | 3.27 | 19.80 | 3.62 |
| `v001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 15.71 | 2.36 | -13.35 | -85.0% | 6.66× | 15.60 | 2.37 | 18.42 | 2.64 |
| `v001` | 其他公共开销（wall − total − quality_total） | 1.08 | -0.82 | -1.90 | -175.8% | -1.32× | 1.06 | -0.82 | 1.28 | -0.44 |
| `p001` | 端到端 wall（含全流程+原图质量） | 8.20 | 7.19 | -1.01 | -12.4% | 1.14× | 8.19 | 7.25 | 9.39 | 7.68 |
| `p001` | 核心推理 total（检测+透视+增强+识别） | 6.16 | 5.54 | -0.62 | -10.0% | 1.11× | 6.16 | 5.59 | 7.09 | 5.91 |
| `p001` | YOLO 检测（detector.detect） | 0.00 | 0.00 | +0.00 | — | — | 0.00 | 0.00 | 0.00 | 0.00 |
| `p001` | 透视矫正（perspective.rectify） | 0.09 | 0.11 | +0.03 | +28.7% | 0.78× | 0.09 | 0.10 | 0.10 | 0.19 |
| `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | +0.00 | +7.7% | 0.93× | 0.01 | 0.01 | 0.02 | 0.02 |
| `p001` | LPRNet 识别（recognize） | 6.06 | 5.42 | -0.65 | -10.6% | 1.12× | 6.06 | 5.47 | 6.97 | 5.76 |
| `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.39 | 0.50 | -0.89 | -63.9% | 2.77× | 1.39 | 0.49 | 1.58 | 0.69 |
| `p001` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.42 | 0.11 | -0.32 | -75.1% | 4.01× | 0.41 | 0.11 | 0.50 | 0.12 |
| `p001` | 其他公共开销（wall − total − quality_total） | 0.65 | 1.14 | +0.49 | +76.3% | 0.57× | 0.64 | 1.18 | 0.78 | 1.29 |
| `p031` | 端到端 wall（含全流程+原图质量） | 7.18 | 7.18 | +0.00 | +0.0% | 1.00× | 7.23 | 7.25 | 8.07 | 7.62 |
| `p031` | 核心推理 total（检测+透视+增强+识别） | 5.42 | 5.53 | +0.11 | +2.0% | 0.98× | 5.41 | 5.59 | 6.23 | 5.87 |
| `p031` | YOLO 检测（detector.detect） | 0.00 | 0.00 | +0.00 | — | — | 0.00 | 0.00 | 0.00 | 0.00 |
| `p031` | 透视矫正（perspective.rectify） | 0.07 | 0.10 | +0.03 | +49.3% | 0.67× | 0.07 | 0.09 | 0.08 | 0.15 |
| `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | +0.00 | +30.0% | 0.77× | 0.01 | 0.01 | 0.01 | 0.02 |
| `p031` | LPRNet 识别（recognize） | 5.34 | 5.41 | +0.07 | +1.3% | 0.99× | 5.32 | 5.48 | 6.15 | 5.74 |
| `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.18 | 0.47 | -0.71 | -60.2% | 2.51× | 1.22 | 0.46 | 1.32 | 0.66 |
| `p031` | 原图质量分析（墙钟外单独计时 analyze_quality(img)） | 0.29 | 0.09 | -0.20 | -69.8% | 3.31× | 0.29 | 0.09 | 0.33 | 0.10 |
| `p031` | 其他公共开销（wall − total − quality_total） | 0.58 | 1.18 | +0.60 | +103.8% | 0.49× | 0.61 | 1.21 | 0.68 | 1.30 |

## 7. 与旧版 exp11（baseline_v1，16:43）对照及「10 ms 目标」

> 口径提醒：旧 exp11 是 **dev 280 全量混合**（车辆 210 含 C2/C4/C5/C6/C7 等困难图 + 裁剪 70）逐图 3 次重复的均值；本基准是 **v001/p001/p031 三张固定样本**的 100 次循环。二者**不可直接相减**；因此另给「同样本旧 exp11 逐图」对照。

### 7.1 旧 exp11 dev 280 均值（口径参考）

| 设备 | wall | total | 检测 | 透视 | 增强 | 识别 | 质量（另计） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU | 124.75 | 111.73 | 10.27 | 89.01 | 1.72 | 2.25 | 20.75 |
| CPU | 159.54 | 145.36 | 36.41 | 92.76 | 1.82 | 5.16 | 22.71 |

（来源：`results/reports/baseline_v1/experiment_results.json → experiments.exp11.devices.{gpu,cpu}.all_280`；报告说明见 `docs/performance.md` 旧版。）

### 7.2 同样本旧 exp11 逐图（v001/p001/p031，3 次重复）vs 新基准

| 设备 | 样本 | 阶段 | 旧 exp11 mean（3 次） | 新 final mean（100 次） | 变化 | 备注 |
| --- | --- | --- | ---: | ---: | --- | --- |
| GPU | `v001` | 端到端 wall（含全流程+原图质量） | 160.31 | 7.62 | -152.69 ms (-95.2%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `v001` | 核心推理 total（检测+透视+增强+识别） | 140.94 | 5.99 | -134.95 ms (-95.7%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `v001` | YOLO 检测（detector.detect） | 15.40 | 3.78 | -11.62 ms (-75.4%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `v001` | 透视矫正（perspective.rectify） | 122.68 | 1.52 | -121.16 ms (-98.8%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.02 | 0.01 | -0.01 ms (-41.2%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `v001` | LPRNet 识别（recognize） | 2.83 | 0.68 | -2.16 ms (-76.0%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 18.18 | 2.51 | -15.67 ms (-86.2%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p001` | 端到端 wall（含全流程+原图质量） | 5.06 | 2.13 | -2.93 ms (-58.0%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p001` | 核心推理 total（检测+透视+增强+识别） | 2.89 | 0.73 | -2.16 ms (-74.6%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p001` | YOLO 检测（detector.detect） | 0.00 | 0.00 | — | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p001` | 透视矫正（perspective.rectify） | 0.10 | 0.10 | +0.00 ms (+1.0%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | -0.00 ms (-26.7%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p001` | LPRNet 识别（recognize） | 2.77 | 0.62 | -2.15 ms (-77.6%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.57 | 0.41 | -1.17 ms (-74.2%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p031` | 端到端 wall（含全流程+原图质量） | 3.75 | 2.19 | -1.56 ms (-41.7%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p031` | 核心推理 total（检测+透视+增强+识别） | 2.21 | 0.77 | -1.45 ms (-65.4%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p031` | YOLO 检测（detector.detect） | 0.00 | 0.00 | — | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p031` | 透视矫正（perspective.rectify） | 0.06 | 0.09 | +0.03 ms (+53.6%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.01 | 0.01 | +0.00 ms (+0.0%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p031` | LPRNet 识别（recognize） | 2.15 | 0.67 | -1.48 ms (-68.8%) | 旧=旧代码 3 次重复；新=final 100 次 |
| GPU | `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.06 | 0.41 | -0.66 ms (-61.9%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `v001` | 端到端 wall（含全流程+原图质量） | 230.84 | 53.55 | -177.30 ms (-76.8%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `v001` | 核心推理 total（检测+透视+增强+识别） | 209.90 | 51.10 | -158.80 ms (-75.7%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `v001` | YOLO 检测（detector.detect） | 55.81 | 43.41 | -12.40 ms (-22.2%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `v001` | 透视矫正（perspective.rectify） | 147.20 | 1.84 | -145.36 ms (-98.8%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `v001` | 增强（质量分析+增强，enhancement_time_ms） | 0.03 | 0.01 | -0.01 ms (-44.0%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `v001` | LPRNet 识别（recognize） | 6.87 | 5.84 | -1.03 ms (-15.0%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `v001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 19.73 | 3.26 | -16.47 ms (-83.5%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p001` | 端到端 wall（含全流程+原图质量） | 8.37 | 7.19 | -1.18 ms (-14.1%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p001` | 核心推理 total（检测+透视+增强+识别） | 6.06 | 5.54 | -0.52 ms (-8.5%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p001` | YOLO 检测（detector.detect） | 0.00 | 0.00 | — | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p001` | 透视矫正（perspective.rectify） | 0.10 | 0.11 | +0.01 ms (+14.3%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p001` | 增强（质量分析+增强，enhancement_time_ms） | 0.02 | 0.01 | -0.01 ms (-36.4%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p001` | LPRNet 识别（recognize） | 5.94 | 5.42 | -0.52 ms (-8.8%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p001` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.63 | 0.50 | -1.12 ms (-69.1%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p031` | 端到端 wall（含全流程+原图质量） | 9.04 | 7.18 | -1.86 ms (-20.6%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p031` | 核心推理 total（检测+透视+增强+识别） | 6.76 | 5.53 | -1.24 ms (-18.3%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p031` | YOLO 检测（detector.detect） | 0.00 | 0.00 | — | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p031` | 透视矫正（perspective.rectify） | 0.09 | 0.10 | +0.01 ms (+17.6%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p031` | 增强（质量分析+增强，enhancement_time_ms） | 0.03 | 0.01 | -0.01 ms (-48.0%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p031` | LPRNet 识别（recognize） | 6.65 | 5.41 | -1.24 ms (-18.6%) | 旧=旧代码 3 次重复；新=final 100 次 |
| CPU | `p031` | 质量分析合计（原图+矫正车牌，quality_time_ms） | 1.46 | 0.47 | -0.99 ms (-67.9%) | 旧=旧代码 3 次重复；新=final 100 次 |

（旧逐图来源：`results/experiments/_archive/baseline_v1_16h43/exp11/{gpu,cpu}_per_sample.csv`；旧 exp11 的 wall 未显式加 `torch.cuda.synchronize()` 外部同步，但 detector/recognizer 内部已同步；新基准外部再加同步，口径更严格。）

### 7.3 「10 ms 目标」对照

用户诉求为「识别时间没能到 10 ms」。本表把最近一次基准的 `wall`、核心推理 `total_inference` 与 10 ms 直接对照（单位 ms）：

| 设备 | 样本 | wall mean | wall median | total_inference mean | total_inference median | 与 10ms 差距（total mean） | 与 10ms 差距（wall mean） |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| GPU | `v001` | 7.62 | 7.53 | 5.99 | 5.93 | 低于 10 ms（5.99） | 低于 10 ms（7.62） |
| GPU | `p001` | 2.13 | 2.05 | 0.73 | 0.71 | 低于 10 ms（0.73） | 低于 10 ms（2.13） |
| GPU | `p031` | 2.19 | 2.11 | 0.77 | 0.75 | 低于 10 ms（0.77） | 低于 10 ms（2.19） |
| CPU | `v001` | 53.55 | 53.82 | 51.10 | 51.40 | 超出 41.10 ms（5.11×） | 超出 43.55 ms（5.35×） |
| CPU | `p001` | 7.19 | 7.25 | 5.54 | 5.59 | 低于 10 ms（5.54） | 低于 10 ms（7.19） |
| CPU | `p031` | 7.18 | 7.25 | 5.53 | 5.59 | 低于 10 ms（5.53） | 低于 10 ms（7.18） |

**判定规则（如实）**：`total_inference`（检测+透视+增强+识别）是「识别时间」最接近的口径；`wall` 另含原图质量分析（20 ms 量级）与公共开销。若 `total_inference` mean > 10 ms，则「10 ms 目标」**未达成**；优化后仍高于 10 ms 时，本报告如实写「未达成 + 差距与主要瓶颈」，不用 median 或裁剪快捷路径替代车辆图主口径。裁剪图（`p001`/`p031`）因跳过检测/透视，其耗时另列于 §4，不能代表车辆图端到端。

**瓶颈分解（以最近一次 `v001` 的 `final` 为准，读 §4 表）**：主要耗时项按 `total_inference` 内各阶段 mean 排序；`detection` 与 `perspective` 为车辆图两大项，`quality_total`（原图+车牌质量分析）与 `enhancement` 在 `wall` 中另占一截。

## 8. 局限与注意事项

1. **单图微基准**：固定 `v001`/`p001`/`p031`，不代表全量 400 张的平均（C2 旋转、C4 雾天、C6 反光等困难图耗时不同）；全量场景均值以重跑后的 exp11/exp12 为准。
2. **CPU 线程数**：未显式 `torch.set_num_threads`，各次运行记录的实际线程数见 §3；CPU 与 GPU 对比、baseline 与 final 对比的线程数若不同，会引入噪声，属实验局限。
3. **cv2 线程**：基线运行前/运行中 `cv2.getNumThreads()` 见 §3；若优化引入 `CV2_NUM_THREADS` 恢复，前后差异属于优化内容之一，报告中一并记录。
4. **系统噪声**：本机同时有 GUI 截图/其他进程、Windows 调度、GPU 时钟波动；正式循环取 100 次统计并给 P95/max，单次离群点不改变结论。
5. **未做**：batch 推理、ONNX/OpenVINO/TensorRT、量化、FP16 检测混精（若未启用）、其他硬件；结论仅限本机默认配置。
6. **与准确率的关系**：本基准只计时；优化若改变检测/透视/增强行为，准确率变化由重跑后的 exp01–exp12 报告，二者合并解读才完整。

## 9. 复现命令与产物

```bash
# 环境变量（与最终重跑一致；CPU 基准/实验固定 BLAS/OpenMP 线程为 8）
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
# 基线（优化前代码状态；沿用当前仓库状态，建议先 `git status` 记录 HEAD/未提交改动）
python scripts/benchmark.py --tag baseline --device cuda:0
python scripts/benchmark.py --tag baseline --device cpu
# 优化后
python scripts/benchmark.py --tag final --device cuda:0
python scripts/benchmark.py --tag final --device cpu
# 仅重建汇总表/JSON/本报告
python scripts/benchmark.py --report-only
```

- 环境变量：最终重跑（`scripts/experiments/run_final.sh` / `scripts/run_experiments.py`）设置 `OPENBLAS_NUM_THREADS=8`、`OMP_NUM_THREADS=8`（`MKL` 未单独设置；PyTorch 线程数未显式固定，见 §3 各次运行记录），复现时请同样设置。

- 产物：`results/benchmark.csv`（长表：tag×device×sample×stage）、`results/benchmark/<tag>_<gpu|cpu>_per_call.csv`（逐次调用）、`results/benchmark/<tag>_<gpu|cpu>_meta.json`（环境/代码状态/统计）、`results/reports/benchmark_summary.json`（图表数据）、`results/reports/performance_report.md`（本文件）。
- 图表数据字段：`benchmark_summary.json → runs[]`，每条含 `tag/device/sample_id/kind/shape/stages{stage:{mean_ms,median_ms,p95_ms,max_ms,min_ms,std_ms}}`；`speedup[tag][sample][stage]`；`deltas[device][sample][stage]`；`old_exp11`。可直接画 `perf_timing_stages.png` / `perf_speedup.png` / 优化前后对比图（与 `scripts/make_report_figures.py` 中 `perf_*.png` 协作）。

