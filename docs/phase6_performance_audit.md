# 第六阶段：10ms 极限性能优化 — 阶段 1 只读性能审计

- 日期：2026-12-24
- 分支：`feat/round5-traceability`
- 当前 HEAD：`6513505`（阶段五最后一次报告修复提交）
- 审计性质：**只读审计 + 实验计划**，未修改 `src/`、`tests/`、模型权重、数据集、GT、E1/CTC/区域规则。
- 工作区说明：审计开始时工作区已有上一阶段遗留的未提交数据标注修改、已暂存删除的 HTML 文档和大量未跟踪临时目录；本次未触碰、未提交这些内容。本文件为阶段六新增审计文档。

---

## 0. 结论摘要

1. **此前“10ms”确实存在，但不是“全量端到端 10ms”**。
   - 它来自 E2-E 的 dev 280 单轮 profile：`FAST_VEH`（常规车辆快速路径，161 张）的 **wall 中位数 = 10.15ms**；对应的核心推理 `total_inference_time_ms` 中位数仅 **6.41ms**。
   - 同一轮全量 280 张的 wall 中位数为 10.43ms，但 **均值 164.20ms、P95 1279.31ms、P99 1708.06ms**；56 张扫描/兜底样本中位数 777.04ms，均值 774.92ms，0 张 ≤10ms。
   - 因此“10ms”是**已经预热后的快速路径中位数**，不是全量平均、不是 P95，也不是“每张图都在 10ms 内”。它没有使用缓存，也没有用异步 CUDA 少计时。

2. **当前系统的主要矛盾仍然是扫描路径，而不是普通模型微优化**。
   - 当前 400 张新鲜基线（阶段五 `baseline_runtime` Round 1）中：
     - 89 张裁剪直通：wall 中位 6.13ms，全部 ≤10ms。
     - 226 张纯 `yolo_fast` 快速车辆图：wall 中位 11.42ms，core inference 中位 7.08ms，P95 18.66ms。
     - 8 张 `low_conf`：wall 均值 15.69ms。
     - 23 张 `high_res_960`：wall 均值 135.39ms，包含 1 张可靠 GT 正确。
     - 5 张旋转重试：wall 均值 184.25ms，包含 1 张可靠 GT 正确。
     - 49 张触发 `recognition_scan`：wall 均值 1317.3ms，0 张 success；其中 46 张产出 warning/failed 候选，3 张无候选，42 张触发 legacy。
   - 仅关闭 `recognition_scan` 的静态估算：全量 wall 均值从约 180.8ms 降到约 **29.55ms**，但 P95 仍约 **113.73ms**、P99 约 **240.67ms**——因为扫描前的高分辨率/旋转重试仍要先付出平均约 70ms 的前置成本；且纯快速路径自身 P95 仍约 18.66ms。**关闭扫描还不够，必须同时重审重试、快速路径预处理和后处理。**

3. **阶段五报告中“351 张快速路径”的表述需要纠正**。
   - `400 - 49 = 351` 实际是“非扫描触发”，其中仍包含 23 张高分辨率重试、5 张旋转重试和 8 张低阈值重试。
   - 真正无兜底的快速路径是 **315 张**：89 张裁剪直通 + 226 张 `yolo_fast` 车辆图。阶段六按互斥路径分桶统计，避免混淆。

4. **扫描关闭的已知准确率代价（静态估算，仍需 E6-01 实测确认）**。
   - 49 张扫描触发样本中有 10 张 reliable GT，当前仅 `v138`（`MP2622`）1 张整牌正确，字符命中 7/61。
   - 若完全关闭扫描且不引入替代检测：预期 33 张 warning 变为 failed；整牌 `226/282=80.14%` → 约 `225/282=79.79%`，字符 `1775/1960=90.56%` → 约 `1768/1960=90.20%`；`success` 仍为 104/400（扫描输出没有 success）。
   - 若同时关闭高分辨率重试与旋转重试，已知还会损失 `v292`（`MX3055`，high_res）和 `v288`（`MR1697`，rotate）两张 reliable GT 正确，需在 E6-03/E6-04 中实测并完整报告。

5. **要达到全量 P95≤10ms，A 版必须删除或替换的不只是扫描**：
   - 扫描 49 张（12.25%）和重试 28 张（7%）都会使 P95 无法落在 10ms 内；
   - 即使只保留 315 张纯快速路径，当前快速车辆 wall 中位 11.59ms（优化版）、P95 19.19ms，也还需要继续降低约 2–9ms；
   - 可行方向是：删除/后置原图质量分析、关闭增强、`UPSCALE=3→1`、关闭双几何、必要时替换轻量检测模型/推理引擎。所有方向必须以完整 400 张实测为准，不凭推测采用。

---

## 1. 审计范围与证据来源

### 1.1 本次检查的代码与报告

- 主流程：`src/pipeline.py`
- 检测器与重试：`src/detector.py`
- 识别器与 CUDA Graph：`src/recognizer.py`
- 扫描候选：`src/scan_candidates.py`
- 配置：`src/config.py`
- 阶段五基线/优化结果：`results/reports/phase5_performance_baseline_runtime.json`、`results/reports/phase5_performance_optimized.json`
- 历史 10ms 证据：`docs/e2_e_perf10_optimization.md`、`tools/tmp/perf10_profile.py`、`tools/tmp/perf10_profile.json`、`tools/tmp/perf10_bench161.py`、`docs/full_chain_defense_guide.md`（Q12）
- 历史扫描/legacy 证据：`docs/e2_b1_fine_ablation.md`、`docs/e2_b2_legacy_dependency_audit.md`、`docs/e2_d_autonomous_optimization.md`
- 现有环境：RTX 5060 Laptop、`.venv`、PyTorch `2.9.1+cu128`、CUDA 可用、OpenCV；`models/yolov11-pose.pt` 参数约 9,715,447（PoseModel），`LPRnet.pt` 约 4.1MB，`LPRnet_intl.pt` 约 3.9MB。

### 1.2 本次审计做了什么

- 读取 Git 状态、提交历史、权重文件、阶段五基准 JSON、历史 10ms profile 脚本与结果。
- 用纯只读 Python 脚本从现有 JSON 中重算路径分桶、分位数、扫描窗口/legacy 耗时、可靠 GT 正确数、字符命中数、关闭扫描的静态耗时与准确率影响。
- 未启动新的完整 400 张正式实验；E6 实验将在阶段 2 按本计划执行。

---

## 2. “此前 10ms”的来源核查

### 2.1 证据链

1. **实验代码**：`tools/tmp/perf10_profile.py`
   - 加载 `tools/tmp/e2d_baseline_5r.json` 中的 dev 280 行；
   - 构造 `PlateRecognitionPipeline(device="auto", auto_warmup=True)`；
   - 用 `v121_c3_night.jpg` 预热 1 次；
   - 对 280 张逐张调用：
     ```python
     t = time.perf_counter()
     res = pipe.recognize_vehicle(path, return_images=False)
     wall = (time.perf_counter() - t) * 1000.0
     ```
   - 结果写入 `tools/tmp/perf10_profile.json`，字段包含 `wall_ms`、`status`、`plate_text`、`input_mode`、`fallback`、`detection_source`、`stage.detection/perspective/quality/enhancement/recognition/total_inference`。

2. **实验报告**：`docs/e2_e_perf10_optimization.md`（提交 `02f195b`，E2-E）
   - 明确记录：
     - ALL n=280：优化前中位/均值 13.21/166.29ms → 10.43/164.20ms，P95 1279.31ms；
     - FAST_VEH n=161：优化前 13.29/15.31ms → **10.15/12.15ms**，P95 15.86ms；
     - CROP n=63：9.79/9.90ms；
     - 兜底/扫描 n=56：777.04/774.92ms，P95 1711.58ms。
   - 报告结论原文：“在保持全部识别结果/状态/地区判定/准确率完全不变的前提下，常规车辆图 FAST_VEH 中位从 13.29ms 降到约 10.15ms，但尚未稳定压到 10ms 以内”。

3. **答辩说明**：`docs/full_chain_defense_guide.md` Q12
   - “10 毫秒说的是常规车辆图快路径（FAST_VEH 中位 10.15 ms，全量中位 10.43 ms）；YOLO 找不到牌时会走滑窗兜底……33 张左右约 0.8 秒，所以全量均值约 164 ms。我们没有为了指标砍掉兜底，也没有说全量都 10 ms。”

4. **重复测量脚本**：`tools/tmp/perf10_bench161.py`
   - 仅对 161 张快速图重复 `perf_counter` 计时，可多轮运行；用于验证稳定性，不包含扫描图。

### 2.2 对 `tools/tmp/perf10_profile.json` 的独立重算

| 分组 | n | wall 中位 | wall 均值 | P90 | P95 | P99 | max | ≤10ms 张数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL | 280 | 10.43ms | 164.20ms | 774.11ms | 1279.31ms | 1708.06ms | 1979.57ms | 109/280 |
| FAST_VEH（无 fallback 车辆图） | 161 | **10.15ms** | 12.15ms | 14.06ms | 15.86ms | 60.53ms | 77.62ms | 73/161 |
| CROP（裁剪直通） | 63 | 9.79ms | 9.90ms | 11.23ms | 12.10ms | 12.90ms | 13.40ms | 36/63 |
| SCAN/FALLBACK | 56 | 777.04ms | 774.92ms | 1632.90ms | 1711.58ms | 1907.14ms | 1979.57ms | 0/56 |

FAST_VEH 阶段中位数：

| 阶段 | 中位耗时 |
|---|---:|
| detection（含 fast detect + 后处理，无扫描） | 3.16ms |
| perspective | 1.31ms |
| quality（后台线程，wall 中包含 join） | 1.59ms |
| enhancement | 0.69ms |
| recognition | 0.96ms |
| `total_inference_time_ms`（检测+透视+增强+识别） | **6.41ms** |

### 2.3 口径判断

- **是真实同步计时**：`perf_counter` 包住 `recognize_vehicle`；检测 `_fast_decode` 的 `pred[0].detach().cpu().numpy()`、LPRNet 的 `.cpu().numpy()` 和 CUDA Graph 后的同步都会阻塞 CPU，未发现通过异步 CUDA 少计时。
- **没有使用缓存预测**：脚本新建 pipeline，按顺序逐张真实调用；`return_images=False` 只避免返回可视化数组，不跳过检测/识别。
- **不是单模型 forward**：wall 包含读图、原图质量线程 join、检测/透视/增强/识别、校验与后处理；但 `total_inference_time_ms` 明确不含原图质量和读图，因此 6.41ms 与 10.15ms 的差异主要来自外部开销和质量线程。
- **不是全量**：161 张 FAST_VEH 是从 280 张 dev 中筛出的无 fallback 车辆图；扫描/兜底组 56 张全部远高于 10ms。
- **不是 ≤10ms 保证**：FAST_VEH 仅 73/161（45.3%）的 wall ≤10ms，P95 为 15.86ms。
- **与当前数字不矛盾**：阶段五优化版全量 400 张 `total_inference` 中位 7.18ms、均值 145.96ms、P95 1150.39ms；中位数和均值被长尾扫描拉开的分布形态与 E2-E 完全一致。只是当前 HEAD 纯 `yolo_fast` 快速车辆路径 wall 中位变为 11.59ms（阶段五优化版 round 1），较早期 10.15ms 有约 1.4ms 漂移；可能来自阶段五前后环境/系统负载/链路差异，需在阶段六统一多轮重测确认，不能拿旧 10.15ms 直接当现基线。

**结论：此前 10ms 是真实存在的快速路径中位数成绩，但它既不是全量端到端 10ms，也不是 P95≤10ms；阶段六的目标必须重新按全量 400 张和统一口径从零测量。**

---

## 3. 当前调用链与可实验开关

### 3.1 当前主链路（`src/pipeline.py`）

```text
recognize_vehicle(path)
  ├─ _load_input：读图（imdecode）
  ├─ 后台线程：analyze_quality(原图缩至 <=900k 像素)
  ├─ 判断 plate_crop（高<=240 且 aspect>=1.8 → 候选直通）
  │    └─ 直通前仍用 detector.detect(allow_retry=False) 复核小目标
  ├─ 车辆图：detector.detect(img)  [allow_retry=True]
  │    ├─ fast 路径：固定 480×288 letterbox → CUDA Graph/ traced YOLO forward
  │    ├─ fast_decode：一次 D2H + NumPy NMS/坐标还原
  │    ├─ 无检出 → 同预测张量低阈值 fallback_conf 再解码（low_conf）
  │    └─ 仍无检出 → _retry_for_missing_detection：
  │          ├─ high_res_960（ultralytics predict, DET_RETRY_IMGSZ=960）
  │          └─ rotate ±15°/±30°（640 predict）
  ├─ 若 raw_candidates 为空且 intl_recognizer 存在：
  │    └─ _scan_plate_with_intl(image)  [recognition_scan]
  │         ├─ 工作图长边 960 → 粗扫 adaptive 4 档宽度 + 细化
  │         ├─ intl LPRNet batch 16 + CUDA Graph batch16
  │         └─ legacy：低分辨率或新候选为空时 _scan_plate_with_intl_legacy
  ├─ E1 evaluate_detection_candidates（几何质量校验，允许删除的功能之外，阶段六继续保留原规则）
  ├─ perspective：validate_corners + rectify_with_fallback（UPSCALE=3）
  ├─ plate quality：analyze_quality(rectified)
  ├─ enhancement：none / adaptive / legacy_fixed（默认 adaptive）
  ├─ 地区/样式判断 + LPRNet 识别（mainland/intl；CUDA Graph batch1/2/16）
  ├─ 7.5 双几何：TILT_DUAL_GEOMETRY 触发时 rectprior 再跑一遍质量/增强/识别
  └─ 后处理/校验/状态/保存（不参与 total_inference，但参与 wall）
```

### 3.2 关键事实

- 扫描只在 **YOLO fast、low_conf、high_res、rotate 全都没找到候选之后**才触发；因此扫描样本在进入扫描前已经付过一次高分辨率/旋转重试成本。
- `recognition_scan` 中 legacy 触发条件是：
  ```python
  if (not detections) or max(h0, w0) <= 720:
      legacy = self._scan_plate_with_intl_legacy(image)
  ```
- `legacy` 不是独立于扫描的功能，仅存在于 `_scan_plate_with_intl` 内；关闭整个 `recognition_scan` 时 legacy 自动不会执行。
- 当前阶段五改动已包括：`SCAN_BATCH_SIZE=16`、`SCAN_LEGACY_BATCH_SIZE=16`、`infer_batch` numpy buffer、`compute_text_support` 唯一文本聚合、LPRNet CUDA Graph batch16、warmup 预热 batch16。阶段六不重复做这些微优化。
- 当前默认配置（`src/config.py`）：
  - `DET_FAST=True`，`DET_FAST_HW=(480, 288)`
  - `UPSCALE=3`
  - `TILT_DUAL_GEOMETRY=True`
  - `DET_RETRY_IMGSZ=960`、`DET_RETRY_ROTATE_ANGLES=(15,-15,30,-30)`
  - `SCAN_TOP_K=5`、`SCAN_STRATEGY=adaptive_v1`
  - 当前 `models/yolov11-pose.pt` 为 9.72M 参数的单类别 PoseModel；仓库内没有已训练的轻量 YOLO 车牌检测权重，只有原始权重和阶段五 LPRNet ONNX 实验产物。

---

## 4. 当前 400 张真实路径分桶与耗时

数据来源：阶段五 `phase5_performance_baseline_runtime.json` Round 1（与优化版 Round 1 对比）；`wall_measured_ms` 为 `perf_counter` 端到端 wall，含读图/质量线程 join/后处理；`core` 为 `total_inference_time_ms`。路径按互斥规则划分。

| 互斥路径 | n | wall 中位 | wall 均值 | wall P95 | wall max | core 中位 | 状态 S/W/F | reliable GT 正确 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `crop_passthrough`（裁剪直通） | 89 | 6.13ms | 6.36ms | 8.08ms | 8.60ms | 1.27ms | 47/42/0 | 51/71 |
| `fast_vehicle_yolo_fast`（纯车辆快速路径） | 226 | 11.42ms | 13.48ms | 18.66ms | 89.69ms | 7.08ms | 56/170/0 | 169/196 |
| `low_conf`（低阈值重检） | 8 | 16.63ms | 15.69ms | 18.19ms | 18.21ms | 9.74ms | 0/8/0 | 3/3 |
| `retry_high_res`（高分辨率重试） | 23 | 117.73ms | 135.39ms | 324.37ms | 345.20ms | 112.32ms | 1/22/0 | 1/1 |
| `retry_rotate`（旋转重试） | 5 | 119.02ms | 184.25ms | 333.71ms | 336.59ms | 113.02ms | 0/5/0 | 1/1 |
| `scan_output`（扫描产出候选） | 46 | 1366.01ms | 1398.14ms | 2097.04ms | 2242.61ms | 1360.62ms | 0/33/13 | 1/7 |
| `scan_no_candidate`（扫描触发但无候选） | 3 | 63.28ms | 78.22ms | 106.82ms | 111.66ms | 62.50ms | 0/0/3 | 0/3 |
| **合计** | **400** | **11.39ms** | **180.80ms** | **1381.17ms** | **2242.61ms** | **7.05ms** | **104/280/16** | **226/282** |

阶段五优化版 Round 1 对照（验证阶段五后状态）：

| 路径 | n | wall 中位 | wall 均值 | wall P95 | 备注 |
|---|---:|---:|---:|---:|---|
| `crop_passthrough` | 89 | 5.96ms | 6.27ms | 7.70ms | 89/89 ≤10ms |
| `fast_vehicle_yolo_fast` | 226 | 11.59ms | 14.46ms | 19.19ms | 仅 14/226 ≤10ms |
| `scan_output` | 46 | 1114.20ms | 1161.09ms | 1854.75ms | 扫描优化后 |
| `scan_no_candidate` | 3 | 62.80ms | 70.20ms | 92.39ms | |
| 全部 400 | 400 | 11.56ms | 154.09ms | 1132.10ms | 官方两轮 core 均值 145.96ms / P95 1150.39ms |

### 4.1 扫描规模细节（49 张触发样本）

- 触发 49 张：开发测试 34、独立测试 11、最终盲测 4；`C4=22, C7=13, C3=6, P3=5, P4=2, P5=1`。
- 产出候选 46 张：warning 33、failed 13；无候选 3 张：failed。
- legacy 触发 42 张，legacy 候选 42 张；legacy 耗时均值 513.1ms、中位 477.7ms。
- 49 张扫描总窗口：粗扫 89,265、细化 25,400、legacy 78,542；`scan.elapsed_ms` 均值 1234.7ms、中位 1280.1ms（含 legacy，不含扫描前 retry）。
- 扫描前 retry 成本（`detection_time_ms - scan.elapsed_ms`）：均值 70.2ms、中位 63.6ms、P95 117.2ms。即关闭扫描但保留 retry 时，这 49 张仍会先花约 70ms 才失败。

### 4.2 当前纯快速车辆路径的 wall 构成

优化版 Round 1 中 226 张 `yolo_fast` 车辆图，中位数：

| 分项 | 中位数 |
|---|---:|
| `wall_measured_ms` | 11.59ms |
| `total_inference_time_ms` | 7.25ms |
| `detection_time_ms` | 3.53ms |
| `perspective_time_ms` | 1.55ms |
| `enhancement_time_ms` | 0.73ms |
| `recognition_time_ms` | 1.10ms |
| `quality_time_ms`（原图质量后台线程 + 车牌质量） | 1.96ms |
| `wall - core` 差额（读图、质量 join、校验/后处理等） | 4.39ms |

注：`quality_time_ms` 是后台线程计时，不直接等于 wall 增量；wall-core 差额 4.39ms 包含读图、质量线程等待、检测/识别后处理与最终校验等，阶段六需要通过细粒度计时拆分，不能简单把 4.39ms 全部算成读图。

### 4.3 关闭扫描的静态估算（非实测，E6-01 将验证）

从现有 Round 1 每图数据中，仅把 49 张扫描触发的 `wall - scan.elapsed_ms` 视为关闭扫描后的耗时（仍保留扫描前 retry 和失败后处理）：

| 方案 | wall 均值 | P50 | P95 | P99 | max | ≤10ms |
|---|---:|---:|---:|---:|---:|---:|
| 基线实测 | 180.80ms | 11.39ms | 1381.17ms | 2016.51ms | 2242.61ms | 122/400 |
| 仅关闭扫描静态估算 | **29.55ms** | 11.39ms | **113.73ms** | 240.67ms | 345.20ms | 122/400 |
| 优化版实测 | 154.09ms | 11.56ms | 1132.10ms | 1801.54ms | 1885.43ms | 103/400 |
| 仅关闭扫描静态估算（优化版） | 30.44ms | 11.56ms | 117.06ms | 224.70ms | 356.36ms | 103/400 |

**估算结论**：关闭扫描会把均值从约 154–181ms 降到约 30ms，但 P95 仍在约 114–117ms，因为 23 张 high_res、5 张 rotate 以及 49 张扫描样本的 retry 前置成本仍在；且 226 张纯快速车辆图当前 P95 是 19.19ms。要冲击 P95≤10ms，必须在 E6-01 之后继续做 E6-03/E6-04 和快速路径优化，不能停在“只关扫描”。

### 4.4 关闭扫描的已知准确率影响（静态）

49 张扫描触发样本的 reliable GT 共 10 张：

- 正确 1 张：`v138`（`MP2622`，warning，正确）。
- 错误 3 张：`v140`（GT `MP8657`，输出 `BAHH`）、`v287`（GT `MT2210`，输出 `32266N`）、`v289`（GT `MQ7917`，输出 `皖AS17`）。
- 失败 6 张：`p055`、`p056`、`p057`、`p062`、`p067`、`p096`。

若直接关闭扫描且不替代：

- 整牌：`226 → 225 / 282`（约 `80.14% → 79.79%`）。
- 字符：扫描 reliable GT 共命中 7/61 字符；`1775 → 1768 / 1960`（约 `90.56% → 90.20%`）。
- 状态：33 张扫描 warning 将变为 failed；success 不变（104/400）；failed 16 → 49。
- 自动覆盖率（success/400）不变 26.0%；自动成功准确率（reliable 中 success 且正确 / reliable 中 success）当前 87/93 = 93.55%，关闭扫描后不变（扫描无 success）。
- 如果同时关闭 high_res 和 rotate，已知还会损失 `v292`（`MX3055`，highres，reliable 正确）和 `v288`（`MR1697`，rotate，reliable 正确）；A 版需在 E6-12 中完整列出每一张受影响图片、GT、原结果、新结果和耗时变化。

---

## 5. 瓶颈判断与 10ms 可行性结论

1. **P50≤10ms**：当前全量 P50 已约 11.4–11.6ms；纯裁剪直通 89 张全部 ≤10ms。只要改善快速车辆路径约 1.5–2ms（或去掉其质量/增强/高倍率透视），P50≤10ms 是现实目标。
2. **P95≤10ms**：仅关闭扫描不够，因为 retry 28 张（7%）>5% 尾部预算，且快速车辆 P95 19.19ms。必须同时处理 retry 与快速路径；E6-03/E6-04/E6-06 是 P95 的关键。
3. **均值≤10ms / P99≤10ms**：需要 A 版把全部长尾路径删除或压缩到 10ms 内；若快速路径删除低收益环节后仍无法达到 P95≤10ms，必须测试轻量 YOLO（E6-07）或 ONNX/FP16/INT8 推理（E6-08/09/10），不能仅靠 Python 微优化。
4. **当前架构的硬下限**：
   - YOLO 检测 fast forward 约 3–4ms（含预处理/后处理约 3.5ms），LPRNet 约 0.7–1.1ms，透视约 1.5ms，增强/质量/后处理/读图合计数毫秒。
   - 若保留当前模型与 `UPSCALE=3`、质量分析、自适应增强、双几何，纯快速车辆 P95 19ms；A 版必须删除或后置其中低收益部分，并实测准确率变化。
   - 当前 `yolov11-pose.pt` 9.72M 参数对单张 480×288 输入并非轻量；替换为 `yolo11n-pose` 级别（需独立训练车牌权重，不能直接拿人体姿态预训练模型代替）或 ONNX/FP16/INT8 是达到更低延迟的主要候选。

---

## 6. 阶段六实验矩阵（E6-01 ~ E6-12）

所有实验均通过 `experiments/phase6/` 的 Shadow/运行时 monkeypatch 实现，不直接改 `src/` 正式代码；实验使用同一 400 张、282 reliable GT、同一环境、同一计时起止点。若某实验涉及新权重/ONNX/INT8，产物只放在 `experiments/phase6/models/`，不覆盖 `models/` 原始权重。

| 编号 | 改动 | Shadow 实现建议 | 预期影响范围/已知证据 | 必测指标 |
|---|---|---|---|---|
| **E6-01** | 禁用 `recognition_scan` | 运行时令 `PlateRecognitionPipeline._scan_plate_with_intl` 返回 `None`；legacy 随之不执行 | 49 张扫描触发（46 有候选 + 3 无候选）；33 warning→failed；静态均值约 30ms、P95 约 117ms；可靠 GT 预期 -1 整牌、-7 字符 | 400 张多轮耗时、P50/P95/P99、各路径、状态计数、完整受影响图片清单 |
| **E6-02** | 仅禁用 legacy（保留新滑窗） | 运行时令 `_scan_plate_with_intl_legacy` 返回 `None` | 42 张 legacy 触发；旧 E2-B2 在 33 样本上禁用全部 legacy 有 20 张结果变化（含 v262/v272/v275），本阶段需在新 400 上重测 | 扫描子集 + 全量、legacy 候选/最终文本差异、可靠 GT/关键样本 |
| **E6-03** | 禁用高分辨率重试 `high_res_960` | 包装 `_retry_for_missing_detection`，跳过 960 阶段、保留旋转阶段 | 23 张 high_res 输出（1 success、22 warning；含 reliable 正确 v292）；若保留扫描，23 张可能进一步落入 scan，需分别测“开扫描/关扫描” | 全量耗时、23 张受影响明细、v292 等 GT、E1 是否仍执行 |
| **E6-04** | 禁用旋转重试 `rotate ±15/±30` | 包装 `_retry_for_missing_detection`，跳过旋转阶段、保留 highres | 5 张 rotate 输出（均 warning；含 reliable 正确 v288）；同上区分扫描开/关 | 全量耗时、5 张明细、v288、GT/字符变化 |
| **E6-05** | 减少候选数量 | 运行时调整 `pipeline.SCAN_TOP_K`（5→3、5→1 两个子实验）；若 E6-01 关闭扫描则该实验只对保留扫描的 B/C 版有意义 | 只影响扫描候选 TopK；阶段五已知 `SCAN_TOP_K` 影响 E1 输入；不得绕开 E1 | 扫描样本候选数、E1 决策、最终结果、scan 耗时、v262/v272/v275/v138/v295 |
| **E6-06** | 简化图像预处理/低收益处理 | 子实验分别做：(a) `enhancement_mode="none"`（`enable_enhancement=False`）；(b) `UPSCALE=1`（包装 `rectify_with_fallback`/`rectify_plate` 传 `upscale=1`）；(c) `TILT_DUAL_GEOMETRY=False`；(d) 跳过原图质量分析（仅影响原图线程，不跳 E1/最终校验） | 纯快速路径 wall 差额 4.39ms、perspective 1.55ms、enhancement 0.73ms、quality 1.96ms；这些子项最可能压缩快速路径到 ≤10ms；但会改变状态/质量触发/增强结果，必须逐项报告 | 每子项全量耗时/准确率/状态/增强触发率；不能以 E1 放宽换取收益 |
| **E6-07** | 轻量 YOLO 替换 | 在 `experiments/phase6/models/` 训练/保存轻量 Pose 检测器（优先 `yolo11n-pose` 级，基于现有 CCPD Pose 数据集/蒸馏），原权重不动；记录参数量、FLOPs、显存、forward、召回、IoU、端到端 | 当前 YOLO 9.72M 参数；无现成轻量车牌权重；需确认训练数据/训练脚本可用；不可拿人体姿态模型直接替代 | 检测召回/IoU、整牌/字符准确率、单张 forward、端到端 P50/P95/P99 |
| **E6-08** | YOLO ONNX | 将当前 YOLO Pose 导出到 `experiments/phase6/models/`（保留原始 `.pt`），ONNX Runtime CUDA/CPU 对比；必须接回完整后处理/E1/识别 | 当前 fast 路径为 traced+CUDA Graph；ONNX 可能因 Pose 输出/后处理不匹配或 ORT 开销不占优；阶段五 LPRNet ORT 已证明可能更慢，仍需测 YOLO 全链路而非只看 forward | 完整检测结果（框/角点/置信度）、端到端、准确率、模型加载/显存 |
| **E6-09** | YOLO FP16 | 在 Shadow 实验单独构造 FP16 权重/推理路径；检测 forward 与结果与 FP32 对比 | E2-E 曾否决 detector FP16（输出变化/收益不足）；阶段六允许报告准确率损失，但仍需完整 400 实测 | FP16 vs FP32：forward、端到端、框/文本变化、准确率 |
| **E6-10** | YOLO INT8 | 独立导出/量化模型到实验目录，使用 dev 图像做校准（不能用最终盲测调参）；对比完整检测结果 | 需确认 onnxruntime 量化工具/算子支持；INT8 可能明显掉准确率；若质量差必须如实拒绝 | 量化耗时、产物大小、检测召回/IoU、端到端、准确率损失 |
| **E6-11** | 轻量 LPRNet | 仅当 A 版仍 >10ms 才投入；可测 TorchScript/ONNX/FP16/更小通道网络，CTC 保持原规则 | 当前 LPR 端到端占比约 1.1ms，优先级低于扫描/检测；阶段五已否决 ORT LPR 与 FP16 | LPR forward、CTC 文本/置信度差异、全链路、准确率 |
| **E6-12** | 最佳方案组合 | 将 E6-01~11 中真正满足测量规则、且速度/准确率可接受的方案组合，形成 A/B 最终候选；独立多轮全量 400 | 最终三版本 A/B/C 对比，输出所有报告 JSON | 全部指标 + 每张受影响图片 + 关键样本 + 回滚 |

**每项实验必须记录**：实验编号、修改内容、修改文件/Shadow 入口、修改前耗时、修改后耗时、均值/P50/P95/P99/max、整牌/字符准确率、检测召回率（有 GT bbox 的子集）、分场景识别率、失败/受影响图片、关键样本变化、是否采用。

---

## 7. 三个实验版本定义

### A. 极限速度版（优先冲 10ms）

默认候选组合（最终以 E6 实测决定）：

- 关闭 `recognition_scan`（E6-01；legacy 自然不执行）。
- 关闭 `high_res_960` 与 `rotate` 重试（E6-03/E6-04）。
- 关闭双几何、关闭自适应增强、`UPSCALE=1`、跳过原图质量分析（E6-06 子实验逐项验证）。
- 保留 E1 原规则、CTC 原规则、原权重不动；保留低阈值 `low_conf` 视 P95/P99 预算决定（8 张，3/3 reliable 正确，成本较小）。
- 若上述仍不能达到全量 P95≤10ms：再合入轻量 YOLO（E6-07）或 ONNX/FP16/INT8（E6-08~10）。
- **明确接受并报告**：夜间/雨雾/小图/港澳外国牌扫描兜底覆盖损失；不隐瞒 failed 增加与准确率下降。

### B. 速度与准确率平衡版

- 保留经过实测证明有价值、且成本可控的功能：
  - `low_conf`（8 张，3/3 reliable 正确，wall 均值约 15.7ms）；
  - `high_res_960`（23 张，含 v292 reliable 正确，但均值 135ms）；
  - `rotate`（5 张，含 v288 reliable 正确，均值 184ms）；
  - 小图 legacy/scan 的历史保护样本（v262/v272/v275 等）需实测其成本后决定是否仅保留小图触发；
- 删除低收益部分：优先验证大图无效 scan/legacy、双几何、增强/质量分析；不改变 E1 规则。
- 该版本目标不是强行全量 10ms，而是在准确率接近当前基线的前提下显著降低均值/P95/P99；最终以 E6 结果冻结 B0/B1 候选并报告准确率损失。

### C. 原始功能保留版

- 当前 HEAD `6513505` 的阶段五优化代码（`SCAN_BATCH_SIZE=16`、numpy `infer_batch`、`compute_text_support` 优化、LPRNet CUDA Graph batch16）。
- 保留扫描、legacy、highres、rotate、双几何、增强、质量分析、E1/CTC/区域判断全部原功能。
- 作为阶段六公平对比基线；阶段五官方结果：400 张两轮 `total_inference` 均值 145.96ms、P50 7.18ms、P95 1150.39ms、P99 1751.26ms；整牌 80.14%、字符 90.56%；pytest 541 passed。

---

## 8. 测量与准确率评估规则

### 8.1 耗时测量

- 设备/环境固定：同一台 RTX 5060 Laptop、同一个 `.venv`、同一 PyTorch/CUDA 环境；关闭无关后台负载。
- 预热：模型 load 完成后，先运行固定 8 张覆盖快速车辆/裁剪/扫描代表样本，再按方案选择完整 warmup 轮；正式测量前 CUDA Graph 已捕获、cuDNN 已热身。
- 单张输入：逐张读取路径并调用 `recognize_vehicle(path, return_images=False)`，**不跨图片批量、不用预测缓存、不跳过模型 forward**。
- 计时边界：使用 `time.perf_counter()` 包住单张调用得到 wall；内部继续使用现有字段记录 detection/perspective/enhancement/recognition/total_inference；新增微基准记录：
  - 模型加载时间（一次性，不混入单张延迟）；
  - 图像读取时间；
  - 图像预处理时间；
  - 检测 forward（单独 `torch.cuda.synchronize` 前后计时）；
  - 检测后处理/NMS/坐标还原；
  - 车牌裁剪/透视；
  - LPRNet forward（同步）；
  - CTC 解码；
  - 质量检查/校验；
  - 端到端核心推理（`total_inference_time_ms`）；
  - 端到端 wall（含读图/质量 join/后处理）。
- 多轮：A/B 无扫描方案至少 5 轮；C/保留扫描方案至少 3 轮；报告每轮指标、跨轮均值/标准差，不用单次运行判断。
- 分布：输出 P50/P90/P95/P99/max、≤10ms 占比，并按 `crop_passthrough / yolo_fast / low_conf / high_res / rotate / scan / scan_no_candidate` 分桶输出 `phase6_latency_distribution.json`。禁止用批量吞吐除以张数冒充单张延迟。

### 8.2 准确率与受影响明细

- 同一 400 张、282 reliable GT；整牌准确率、字符准确率、自动覆盖率（success/400）、自动成功准确率（reliable 中 success 且正确 / reliable 中 success）、错误自动放行率（1 - 自动成功准确率）、待复核率。
- 分 split（开发测试 280 / 独立测试 90 / 最终盲测 30）和场景 `C1–C7/P1–P5` 报告；最终盲测集已经查看过，不作为全新盲测集，正式方案冻结后再新建独立盲测集。
- 对 E6-01/E6-02/E6-03/E6-04/E6-12 输出每张受影响图片：id、文件名、split、场景、GT、原状态/原文本、新状态/新文本、原/新耗时、差异原因。
- 关键样本保护/报告：v262、v272、v275、v138、v295 必须逐张列出变化；B 版若保留 legacy，需证明仍找回原有有效候选；A 版若删除则如实接受并记录。
- E1 规则、CTC 解码逻辑保持原样；所有错误候选仍走 E1，不能直接输出未经质量检查的候选。

---

## 9. 风险控制与回滚

- 阶段六全部实验代码放入 `experiments/phase6/`，报告放入 `results/reports/phase6_*.json`，文档放入 `docs/phase6_*.md`；不改 `src/` 直至某方案满足准入并另行独立提交。
- 不修改 `dataset/annotations/ground_truth.csv`、不修改原始权重、不覆盖 `models/`；轻量训练/ONNX/量化产物只放 `experiments/phase6/models/`。
- 每个实验都是运行时 monkeypatch 或独立实验脚本，可随时撤销；不自动覆盖正式版本。
- 每次实验前后记录 Git 状态；不纳入工作区已有未提交数据标注修改、已暂存删除 HTML 文档和未跟踪临时目录。
- 若后续采用某方案，独立提交并写明回滚 commit/文件清单；原始权重 SHA-256 与阶段五保持一致。

---

## 10. 阶段 1 结论与下一步执行顺序

### 10.1 对“此前 10ms”的最终回答

- **确实存在真实的快速路径 10ms 级成绩**：E2-E dev 280 的 FAST_VEH 中位数 wall 10.15ms、core 6.41ms。
- **但它不是全量端到端 10ms**：同轮全量 280 均值 164.20ms、P95 1279.31ms；扫描组 56 张均值 774.92ms。
- **当前 HEAD 也没有“全量 10ms”实现**：当前 400 张阶段五优化版均值 145.96ms、P95 1150.39ms；纯快速车辆 wall 中位 11.59ms、P95 19.19ms。旧 10.15ms 不能直接当作阶段六基线，必须用统一口径重测。

### 10.2 建议的阶段 2 执行顺序（先易后难，先拿速度-准确率曲线）

1. **第一步：E6-01 全量 400 关闭 `recognition_scan`**（legacy 自动不执行）——直接验证用户最关心的“删除扫描”曲线，按本文件 4.3/4.4 的静态预测核对实际耗时与准确率变化；至少 3 轮。
2. **第二步：E6-03 + E6-04**（关闭 high_res / rotate，保留低阈值）——消除扫描前 28 张 retry 长尾，观察 P95 能否从约 115ms 降到 20ms 级；同步输出 v288/v292 等受影响样本。
3. **第三步：E6-06**（增强/UPSCALE=3→1/双几何/原图质量分析逐项）——把纯快速车辆路径从 wall 中位 11.6ms、P95 19.2ms 压向 ≤10ms；每项单独跑全量并记录准确率。
4. **第四步：E6-02/E6-05**（legacy 关闭、候选数减少）——只在需要保留扫描的 B/C 版上做，量化 B 版要保哪些功能、代价多少。
5. **第五步：E6-07~E6-11**——仅当上述组合仍达不到 A 版 10ms 目标时，进入轻量 YOLO/ONNX/FP16/INT8/轻量 LPRNet 实验；先做 YOLO ONNX/FP16 低成本验证，再决定是否训练轻量 Pose 模型。
6. **第六步：E6-12 固化 A/B/C 三版本**，生成阶段六 6 个最终交付文件并独立提交，附回滚方案。

阶段 1 只读审计至此完成；未修改正式代码，下一步从 E6-01 开始。