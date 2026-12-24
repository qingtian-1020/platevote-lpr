# 阶段六：LPR 极限低延迟重构最终报告

> 日期：2026-12-24　环境：Windows + NVIDIA GeForce RTX 5060 Laptop + Python 3.13.14 + torch 2.9.1+cu128 + onnxruntime 1.22.0  
> 口径：**core E2E = 已解码图像进入 `recognize_vehicle(...)` 到返回结果**，不含磁盘读图；单张真实模型推理、无缓存、无跳过 CUDA 同步；模型加载与读图单独统计。  
> 数据：同一 400 张图片、282 张 reliable GT；A/B/C 正式配置与全部 Shadow 实验均为此数据。

---

## 一、最终结论摘要

### 1. 是否实现单张 10ms 以内？

**是，但仅 A 版（极限速度版）在平均意义上满足 P50 / P95 / 均值 ≤ 10ms；P99 平均 10.01ms，处于边界（1/3 轮 ≤10ms）。**

| 版本 | 配置等价 | 轮次 | core 均值 | P50 | P90 | P95 | P99 | ≤10ms 张数 | 是否达标 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A 极限速度版** | E6 | 3 | **4.94ms** | **4.92ms** | 6.08ms | **7.76ms** | 10.01ms | **396/400 (99.0%)** | **P50/P95/均值达标；P99 边界** |
| **B 平衡版** | E4Q | 3 | 6.02ms | 6.09ms | 9.21ms | 10.05ms | 12.70ms | 378/400 (94.5%) | P95 平均 10.05ms，未稳定≤10ms |
| **C 完整功能对照版** | E0 | 1 | 139.29ms | 8.50ms | 660.34ms | 1063.98ms | 1581.30ms | 259/400 (64.8%) | 不满足（长尾扫描） |

A 版各轮 P95：8.17ms / 8.10ms / 7.00ms；各轮 ≤10ms 张数：395 / 395 / 398。A 版单轮最小统计见 `results/reports/phase6_latency_distribution.json`。

> 更严格的“含磁盘读图”口径：A 版 `wall_with_read_mean = 9.13ms`，但 `wall_with_read_p95 = 16.07ms`（读图均值 4.19ms、P95 10.71ms，包含文件系统抖动）。因此 **10ms 达标结论仅适用于已解码图像进入 pipeline 的 core E2E 口径**，不适用于含磁盘 IO 的端到端。

### 2. 三个最终版本

| 版本 | 核心行为 | 相对 C 的取舍 | 主要适用 |
|---|---|---|---|
| **A 极限速度版** | YOLO 快速检测 + 低置信度回退 → 透视矫正（`upscale=1`）→ LPRNet → CTC → 基础格式校验 | 删除扫描/legacy、高分辨率/旋转重试、自适应增强、原图/车牌质量分析、倾斜双几何；透视放大 3x→1x | 常规车辆稳定低延迟优先；接受困难场景掉点 |
| **B 平衡版** | A 基础 + **保留完整透视几何 + 倾斜双几何** | 仅删除扫描/legacy、重试、增强、质量分析 | 准确率优先于极致速度；P95≈10ms 附近 |
| **C 完整功能对照版** | 阶段五全部功能（扫描/legacy/重试/增强/质量/几何） | 无删除；与阶段五签名逐图一致 | 对照/回滚基准 |

代码入口：`src/phase6_profiles.py`，三套独立类与工厂/独立入口：

- `ProfileAPipeline` / `ProfileBPipeline` / `ProfileCPipeline`
- `create_pipeline("A"|"B"|"C")`
- `get_profile_pipeline(profile)`（默认 B；`PLATE_PROFILE` 环境变量可覆盖）
- `get_default_pipeline()` / `recognize_vehicle_default(image)`（GUI/应用默认入口）
- `recognize_vehicle_profile(image, profile=None)`（默认 B）
- CLI：`python -m src.phase6_profiles --profile B --image <path>`（省略 `--profile` 也是 B）

C 版保留原 `PlateRecognitionPipeline` 全部默认行为；A/B 的差异通过独立子类和少量默认关闭的钩子实现，不把三套配置混入大量条件分支。

### 3. 准确率下降多少？

| 版本 | 整牌正确/可靠GT | 整牌准确率 | 字符准确率 | 自动覆盖(400) | 自动成功率* | 错误自动放行率* | 状态 S/W/F |
|---|---:|---:|---:|---:|---:|---:|---|
| C | 226/282 | **80.14%** | **90.56%** | 26.0% | 93.55% | 6.45% | 104/280/16 |
| B | 225/282 | 79.79%（**净少 1 张**） | 90.10% | 66.75% | 91.29% | 8.71% | 267/56/77 |
| A | 221/282 | 78.37%（**净少 5 张**） | 88.57% | 67.0% | 90.46% | 9.54% | 268/55/77 |

\* 自动成功率/错误放行率按 `status="success"` 的可靠 GT 子集统计。**A/B 关闭原图与车牌质量分析后，quality=None，更多图片落入 success，自动覆盖显著上升，但错误自动放行率也从 6.45% 上升到 9.54%（A）/8.71%（B）**；不要把 A/B 的 success 直接当作原质量门下的可信绿标。A/B 仍完整保留 E1 几何校验规则。

**逐图变化（相对 C）：**

- A 版：250 张预测/状态相对 C 变化；其中 **11 张由正确变错误（regressed）**、**6 张由错误变正确（improved）**、126 张两者都正确、25 张两者都错、82 张无可靠 GT 但文本/状态变化。
- B 版：241 张变化；其中 **8 张退化、7 张改善**、126 张两对、19 张两错、81 张无可靠 GT 变化。
- 完整 250/241 张逐图清单（含 GT、原结果、新结果、状态、路径、C 与新版耗时）在 `results/reports/phase6_accuracy_comparison.json` 的 `affected_vs_C`；单图全部字段在 `experiments/phase6/per_image_results.csv`。

### 4. 达到 A 版目标删除了哪些功能？

A 版（E6）明确关闭/删除：

1. `recognition_scan` 全图滑窗扫描兜底（含 TopK 候选生成、细化、OCR 批处理）与 `legacy` 扫描；
2. `high_res_960` 高分辨率重试与 `rotate` 旋转重试；
3. 自适应图像增强（E4 实验表明关增强反而比 E3 多正确 2 张且更快）；
4. 原图质量分析后台线程与矫正车牌/双几何备选质量分析（`quality=None`，`quality_time_ms=0`）；
5. 倾斜车牌双几何候选（`TILT_DUAL_GEOMETRY=False`）；
6. 透视矫正高倍放大：`UPSCALE 3 → 1`（A）；B 保留 3x 与双几何。

**没有删除**：YOLO 检测与 `low_conf` 0.10 阈值回退、E1 几何质量校验、车牌样式/地区/格式校验、LPRNet（大陆+国际双权重）、CTC 解码、后处理 8 位修复、GUI 与结果契约。

### 5. 历史“10ms”来源核查

此前 10ms 来自 `docs/e2_e_perf10_optimization.md`、`tools/tmp/perf10_profile.py`、`tools/tmp/perf10_profile.json`：

- 对应 **E2-E 在 dev 280 上的 FAST_VEH 常规车辆路径（161 张）**：wall 中位数 **10.15ms**，其中 `total_inference_time_ms` 中位数 **6.41ms**；
- 同一轮全量 280 张：wall 中位 10.43ms，但**均值 164.20ms、P95 1279.31ms**；扫描/兜底 56 张均值 774.92ms；
- 历史脚本用 `perf_counter` 包住 `recognize_vehicle`，包含读图、质量与后处理；`.cpu()` 存在同步；未发现缓存预测或异步少计时。

结论：**此前 10ms 是“常规车辆快速路径的中位数”，不是全量端到端 10ms，也不是 P95≤10ms**，并非缓存或计时错误。

---

## 二、实验平台与计时纪律

- GPU：RTX 5060 Laptop；Python 3.13.14；torch 2.9.1+cu128；CUDA 可用。
- 每个方案：同一权重、同一 400 张、同一 GT；模型先 `load()` + 3 次 warmup + 8 张代表图预热；每轮独立计时；Benchmark 串行执行，避免 GPU 互相污染。
- 主计时：`time.perf_counter()` 包住 `pipeline.recognize_vehicle(img, return_images=False)`（已解码 BGR 图像进入）；读图另用 `read_ms`。
- CUDA 同步：模型/检测微基准显式 `torch.cuda.synchronize()`；快路径 CUDA Graph 的 `.cpu()` 会同步等待，`det_forward_est_ms`（仅包住 replay）接近 0 属于异步假象，**不当作真实前向耗时**。
- 模型加载/预热（单进程顺序冷测，`experiments/phase6/profile_load_times.json`）：

| Profile | 冷加载 | warmup | 预热后 CUDA peak |
|---|---:|---:|---:|
| A | 20691ms（首个进程含 CUDA 上下文/首次加载开销） | 212ms | 254.8 MB |
| B | 4819ms | 86ms | 325.0 MB |
| C | 4876ms | 363ms | 437.9 MB |

加载时间不计入 core E2E；A 首次明显偏大是进程首个 CUDA 上下文初始化，不代表稳态推理。

### 分阶段耗时（A 版，round 1 单图统计，ms）

| 阶段 | 均值 | P50 | P95 | 说明 |
|---|---:|---:|---:|---|
| 磁盘读图 `read_ms` | 4.18 | 2.12 | 10.71 | 不计入 core E2E |
| 检测总 `detection_time_ms` | 2.58 | 2.98 | 4.13 | 含预处理+Graph 前向+解码同步 |
| 　检测预处理 `det_prepare_ms`（E6 Shadow） | 0.42 | 0.41 | — | letterbox/归一化/拷贝 |
| 　检测解码 `det_decode_ms`（E6 Shadow） | 2.81 | 2.69 | — | 含 `.cpu()` 等待 GPU + NMS + 坐标还原 |
| 　检测同步前向（微基准） | **2.50** | 2.47 | 2.81 | 单独 replay + `cuda.synchronize()` |
| 透视/裁剪 `perspective_time_ms` | 0.25 | 0.36 | 0.47 | A 版 upscale=1 |
| 增强 `enhancement_time_ms` | 0.00 | 0.00 | 0.00 | 关闭 |
| LPRNet/CTC `recognition_time_ms` | 0.74 | 0.62 | 1.43 | 含识别预处理+Graph 前向+CTC+后处理 |
| 　LPR preprocess / forward / CTC（Shadow） | 0.040 / 0.044 / 0.055 | 0.038 / 0.043 / 0.054 | — | CUDA Graph 异步，forward 数值被低估，仅参考 |
| 质量分析 `quality_time_ms` | 0.00 | 0.00 | 0.00 | A 关闭 |
| 校验 `validation_ms`（E6 Shadow） | 0.30 | 0.34 | — | `validate_plate` |
| 样式 `style_ms`（E6 Shadow） | 0.35 | 0.38 | — | `assess_plate_style` |
| **core E2E** | **4.98** | **4.89** | **8.17** | 目标主指标（round 1） |

C 版（round 1，P50）：detection 3.21ms、perspective 1.43ms、enhancement 0.63ms、recognition 1.06ms、quality 1.96ms、core E2E 8.50ms；但 49 张扫描样本把均值拉到 139.29ms、P95 1063.98ms。A 版把扫描长尾彻底移除。

A 版最慢 5 张（round 1）：v266 11.02ms、v175 10.95ms、v230 10.74ms、v207 10.58ms、v200 10.39ms；均为 `fast_vehicle_yolo_fast` 或 `low_conf`，是偶发系统抖动/大图预处理，不是扫描。B 版最慢 v070 17.03ms、v162 14.10ms（透视+双几何路径）。

---

## 三、消融实验 E0–E6 / E4Q / E6D

全部 400 张，Shadow 运行时 monkeypatch 不修改正式代码；正式 A/B/C 与 E6/E4Q/E0 逐图签名 **0 差异**（验证正式实现等价）。

| 配置 | 改动 | 轮次 | core 均值 | P50 | P95 | P99 | 整牌 | 字符 | 是否采用 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| E0 | 全功能（C 对照） | 2 | 144.90 | 8.75 | 1105.28 | 1641.71 | 80.14% | 90.56% | C 基准 |
| E1 | 关 recognition_scan（legacy 自动关） | 2 | 23.11 | 8.83 | 89.78 | 159.48 | 79.79% | 90.20% | 否（隔离项） |
| E2 | + 关高分辨率重试 | 2 | 20.61 | 8.97 | 64.61 | 150.23 | 79.43% | 90.15% | 否 |
| E3 | + 关旋转重试 | 2 | 8.45 | 7.63 | 14.78 | 25.72 | 79.08% | 89.59% | 否 |
| E4 | + 关自适应增强 | 2 | 7.76 | 7.45 | 12.87 | 20.57 | 79.79% | 90.10% | 中间项 |
| E5 | + 精简几何（upscale=1、关双几何） | 2 | 6.47 | 5.97 | 11.33 | 18.33 | 78.37% | 88.57% | 中间项 |
| **E6** | **+ 真跳过原图/车牌质量分析** | 3 | **5.42** | 5.49 | **7.35** | **9.25** | 78.37% | 88.57% | **A 版** |
| **E4Q** | E4 + 跳质量（保留完整几何/双几何） | 3 | 6.50 | 6.64 | 10.29 | 11.93 | **79.79%** | 90.10% | **B 版** |
| E6D | E5 + bbox 直裁（跳透视） | 3 | 5.39 | 5.29 | 7.27 | 9.81 | **54.96%** | 75.61% | **否决** |

关键发现：

- 仅关闭扫描（E1→E3 前）就把均值 144.9→23.1ms，但高分辨率/旋转/质量线程仍使 P95 89.8ms；**只关扫描不能达标**。
- E4 关增强反而比 E3 多正确 2 张且更快，说明自适应增强在本数据上无收益。
- E5 精简几何（upscale=1 + 关双几何）使 P95 11.33ms，但整牌从 79.79%→78.37%，其中倾斜/小牌损失（见受影响表）。
- E6 真正跳过质量分析（同时跳过 `_quality_input_image` 大图 INTER_AREA 缩放与 `analyze_quality`）才把 P95 压到 7.35ms；早期 bug 仅替换 `analyze_quality` 但参数先求值，已修复并弃用旧冒烟结果。
- E6D bbox 直裁虽快（P95 7.27ms）但整牌暴跌到 54.96%，证明透视/角点几何不能省。
- E4Q（完整几何 + 跳质量）比 E6 准确率高 1.42pt，代价 P95 +2.94ms，是 B 版最优折中。

### E6-01 ~ E6-12 对照

| 编号 | 改动 | 结果摘要 | 采用 |
|---|---|---|---|
| E6-01 | 禁用 recognition_scan | E1：均值 23.11ms / P95 89.78ms，整牌 79.79% | 否（仅隔离） |
| E6-02 | 禁用 legacy | legacy 仅在 scan 内部触发，关 scan 自动关；E1 已覆盖 | 随 E6-01 关闭 |
| E6-03 | 禁用高分辨率重试 | E2：P95 64.61ms，整牌 79.43% | 否 |
| E6-04 | 禁用旋转重试 | E3：P95 14.78ms，整牌 79.08% | 否 |
| E6-05 | 减少候选/精简几何 | E5：P95 11.33ms，整牌 78.37%；快速路径仅用 top1，不单独削减 topK | A 采用精简几何 |
| E6-06 | 简化图像预处理 | E4/E4Q/E6：关增强+跳质量；B 采用 E4Q | B 采用 |
| E6-07 | 轻量 YOLO 替换 | **不可行**：CCPD train/val 各仅 1 张，无 `yolo11n-pose.pt` 权重；未伪造/未采用 | 否 |
| E6-08 | YOLO ONNX FP32 | 均值 11.08ms / P95 13.67ms（ORTCUDA EP），整牌 78.01% | 否（更慢） |
| E6-09 | YOLO FP16 | PyTorch FP16 Graph：均值 4.61ms / P95 6.43ms，整牌 76.60%（较 A 少 5 张正确）；ONNX FP16 12.76ms/P95 16.03ms | 否（掉点/ONNX更慢） |
| E6-10 | YOLO INT8 | 量化预处理 `quant_pre_process` 在本机 Windows 报 `WinError 145`，未产出可用 INT8 模型；未验证准确率，不采用 | 否 |
| E6-11 | 轻量 LPRNet | 未采用：LPRNet 阶段约 0.6–0.8ms，非瓶颈；已有 CUDA Graph（batch 1/2/16），无验证过的轻量权重 | 否 |
| E6-12 | 最佳方案组合 | **A = E6（formal_A）**；**B = E4Q（formal_B）**；C = formal_C | 是 |

---

## 四、检测器与推理后端评估

微基准在同一张 `v074_c2_tilt.jpg` 上先预热，显式 `torch.cuda.synchronize()`，30 次；400 张检测比较见 `experiments/phase6/backend_detection_eval.json`。

| 后端 | 参数量 | 模型文件 | 参数/FLOPs | 同步前向均值/P50/P95 | 400张检测率 | 相对原YOLO召回* | 框IoU均值/最小 | E6 端到端均值/P95 | 整牌/字符 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 当前 PyTorch FP32 Graph | 9,715,447 | 19.75MB `.pt` | FLOPs 未可靠取得（`get_flops` 返回 0） | **2.50 / 2.47 / 2.81ms** | 81.75% (327/400，含重试) | 100% | 1.000 / 1.000 | **4.94 / 7.76ms**（formal A） | **78.37% / 88.57%** |
| PyTorch FP16 Graph | 9,715,447 | 19.75MB `.pt` | 同上 | **1.74 / 1.72 / 2.05ms** | 74.75% (299/400，无重试) | 91.44%（少 28 张重试召回） | 0.997 / 0.953 | 4.61 / 6.43ms | 76.60% / 88.16% |
| ONNX Runtime CUDA FP32 | 9,715,447 | 38.97MB | 同上 | 8.80 / 5.97 / 12.57ms | 74.75% (299) | 91.44% | 1.000 / 0.9998 | 11.08 / 13.67ms | 78.01% / 88.72% |
| ONNX Runtime CUDA FP16 | 9,715,447 | 19.53MB | 同上 | 6.15 / 6.15 / 6.59ms | 74.75% (299) | 91.44% | 0.995 / 0.944 | 12.76 / 16.03ms | 78.01% / 88.57% |

\* “相对原 YOLO 召回”是相对当前 `PlateDetector` 在有重试情况下的检测结果；快后端缺少 23 张 high_res + 5 张 rotate 的兜底，因此为 91.44%。检测框与当前实现平均 IoU≈0.997，说明 FP16/ONNX 本身框定位基本一致，掉点主要来自重试关闭与数值/后处理差异。

- **TensorRT 不可用**：本机无 `C:\TensorRT`、无 `trtexec`；`onnxruntime` 列出 `TensorrtExecutionProvider`，初始化缺 `cublas64_12.dll`/TensorRT 库并回退 CUDA EP。
- **ONNX 更慢原因**：ORT CUDA EP 每次 `session.run` 的 host↔device 拷贝/执行调度开销明显；本机实测其同步前向 6–9ms，远高于 PyTorch CUDA Graph 2.5ms，因此 E6-08/09 ONNX 路线不采用。
- **FP16 取舍**：PyTorch FP16 确实把前向从 2.50→1.74ms（-30%），但端到端只快 0.33ms（A 已达标），且整牌从 221→216/282（-1.77pt）。按“满足速度目标下准确率最高”的优先级不采用。
- **轻量检测模型**：本地数据不足以训练/验证；没有可用预训练 `yolo11n-pose.pt`；未拿人体姿态预训练模型冒充车牌检测器。

---

## 五、准确率评估与受影响图片

### 1. 分场景准确率（可靠 GT 子集）

| 场景 | C 整牌 | B 整牌 | A 整牌 | C 字符 | B 字符 | A 字符 |
|---|---:|---:|---:|---:|---:|---:|
| 正常光照、正面 (50) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 不同角度、倾斜 (50) | 74.0% | 76.0% | **68.0%** | 88.57% | 89.43% | 82.00% |
| 夜间、暗光 (22) | 81.8% | 77.3% | 77.3% | 94.08% | 90.13% | 90.13% |
| 模糊、远距离 (40) | 87.5% | 90.0% | 92.5% | 96.07% | 98.21% | 98.57% |
| 遮挡、反光 (30) | 90.0% | 93.3% | 90.0% | 98.57% | 99.05% | 96.67% |
| 粤港澳及外国车辆 (10) | 70.0% | 40.0% | 40.0% | 76.67% | 45.00% | 45.00% |
| 大陆蓝牌 (30) | 86.7% | 86.7% | 86.7% | 97.14% | 97.14% | 97.14% |
| 大陆绿牌 (20) | 50.0% | 50.0% | 50.0% | 72.50% | 72.50% | 72.50% |
| 香港、澳门车牌 (20) | 50.0% | 60.0% | 60.0% | 59.32% | 68.64% | 68.64% |
| 模糊、反光、特殊角度 (10) | 60.0% | 40.0% | 40.0% | 85.71% | 78.57% | 78.57% |

“雨天、雾天”和“外国车牌”无 reliable GT（0 张），只统计状态：C 分别 34 warning + 6 failed；A/B 多数因无检测直接 failed（33 failed + 6 warning +1 success）。

### 2. A 版退化图片（C 正确 → A 错误，11 张）

| ID | 文件 | GT | C 结果 | A 结果 | 状态变化 | C 耗时(均) | A 耗时(均) | 原因 |
|---|---|---|---|---|---|---:|---:|---|
| p091 | p091_p5_blur_reflect_angle.jpg | 皖AL2Z58 | 皖AL2Z58 | 皖AL2258 | warning→success | 6.22 | 4.13 | 关增强/质量，字符误识 |
| p097 | p097_p5_blur_reflect_angle.jpg | 皖A320D9 | 皖A320D9 | 皖AA3209 | warning→success | 7.36 | 4.22 | 关增强/质量 |
| v074 | v074_c2_tilt.jpg | 皖M3B488 | 皖M3B488 | 皖M3H400 | success→success | 10.75 | 5.06 | upscale=1+关双几何 |
| v075 | v075_c2_tilt.jpg | 皖AR552Y | 皖AR552Y | 皖AR55Y1 | warning→success | 8.57 | 4.99 | 同上 |
| v083 | v083_c2_tilt.jpg | 渝F288K3 | 渝F288K3 | 京L1KK81 | warning→warning | 11.48 | 4.90 | 同上 |
| v090 | v090_c2_tilt.jpg | 皖AWR228 | 皖AWR228 | 皖AWT10 | warning→warning | 12.82 | 6.24 | 同上 |
| v138 | v138_c3_night.jpg | MP2622 | MP2622 | (空) | warning→failed | 660.12 | 4.28 | 关扫描 |
| v240 | v240_c6_challenge.jpg | 浙JNC535 | 浙JNC535 | 浙J1NC535 | warning→warning | 8.52 | 5.72 | 关增强/质量 |
| v288 | v288_c7_hkmacao_foreign.jpg | MR1697 | MR1697 | (空) | warning→failed | 68.28 | 2.92 | 关旋转重试 |
| v291 | v291_c7_hkmacao_foreign.jpg | MP5784 | MP5784 | 豫MP57B4 | warning→warning | 9.66 | 6.10 | 关增强/质量 |
| v292 | v292_c7_hkmacao_foreign.jpg | MX3055 | MX3055 | (空) | warning→failed | 75.70 | 3.15 | 关高分辨率重试 |

A 版改善（C 错→A 对，6 张）：p054 MY3631（皖MY3631→MY3631）、p060 MX3055（皖MX8055→MX3055）、v099 鲁R689A5（粤R689A5→鲁R689A5）、v194 皖AL5A80（皖AL5480→皖AL5A80）、v198 皖NMX103（皖ANMX103→皖NMX103）、v250 冀A09370（皖A09370→）。这些多为关闭增强/质量后文本更干净或几何简化反而减少误校正。

### 3. B 版退化/改善

B 退化 8 张：p091 皖AL2Z58→皖AL2258、p097 皖A320D9→皖AA3209、v075 皖AR552Y→皖AR55Y1、v138 MP2622→空（关扫描）、v240 浙JNC535→浙J1C535、v288 MR1697→空（关旋转）、v291 MP5784→豫MP57B4、v292 MX3055→空（关高分辨率）。
B 改善 7 张：p054、p060、v064 闽AB3635、v099 鲁R689A5、v194、v232 皖AHS091、v250 冀A09370。B 相对 A 多保住 v074/v083/v090 三张倾斜车牌（完整几何/双几何价值）。

### 4. 重点困难样本（v262/v272/v275/v138/v295/v298/v122）

| ID | GT | C 结果/状态/路径/耗时 | B 结果/状态/路径/耗时 | A 结果/状态/路径/耗时 |
|---|---|---|---|---|
| v262 | 无可靠GT | MMH02CB4545 / warning / scan_output / 1172ms | 空 / failed / failed_fast / 2.77ms | 空 / failed / failed_fast / 2.72ms |
| v272 | 无可靠GT | TN21BC6225 / warning / scan_output / 1005ms | 空 / failed / failed_fast / 2.88ms | 空 / failed / failed_fast / 2.71ms |
| v275 | 无可靠GT | MH12MR0613 / warning / scan_output / 1507ms | 空 / failed / failed_fast / 2.94ms | 空 / failed / failed_fast / 2.75ms |
| v138 | MP2622 | MP2622 / warning / scan_output / 660ms | 空 / failed / failed_fast / 4.92ms | 空 / failed / failed_fast / 4.18ms |
| v295 | 无可靠GT | SB4650 / warning / scan_output / 643ms | 空 / failed / failed_fast / 3.17ms | 空 / failed / failed_fast / 3.04ms |
| v298 | 无可靠GT | 空 / failed / scan_no_candidate / 966ms | 空 / failed / failed_fast / 3.11ms | 空 / failed / failed_fast / 3.00ms |
| v122 | 无可靠GT | 空 / failed / scan_no_candidate / 925ms | 空 / failed / failed_fast / 3.21ms | 空 / failed / failed_fast / 3.16ms |

说明：49 张扫描触发样本中只有 10 张有可靠 GT，当前仅 1 张（v138）整牌正确；其余 c7 无可靠 GT 的扫描文本（v262 等）只作为可解释输出，不计入 282 张准确率；关闭扫描后这些输出变为 failed，不再产生高耗时，这是 A/B 长尾消失的主要来源。

---

## 六、最终选择与下一步

### 自动择优结果

- **A 版选 E6（formal_A）**：满足 P50≤10ms、P95≤10ms、均值≤10ms；P99 均值 10.01ms 边界；准确率 78.37%/88.57%。在满足速度目标的配置中整牌最高（FP16 更快但 76.60%，E6D 54.96%）。
- **B 版选 E4Q（formal_B）**：整牌 225/282（79.79%），仅比 C 少 1 张；均值 6.02ms、P95 10.05ms，P95 未稳定≤10ms（三轮 9.65/9.64/10.86ms），是准确率/速度 Pareto 折中。
- **C 版保持 formal_C**：与阶段五正式行为逐图签名 0 差异，用于对照与回滚。

### 答辩采用决定（2026-12-24）

用户最终选择 **B 平衡版** 作为项目默认配置：`src/phase6_profiles.py` 的 `DEFAULT_PROFILE="B"`，GUI 预热/识别线程与 `run.py` 默认走 `get_default_pipeline()` / `recognize_vehicle_default()`；A/C 保留独立类与显式入口，可通过环境变量 `PLATE_PROFILE=A|C` 或 `create_pipeline("A"|"C")` 切换，无需改代码。`src/pipeline.py` 的 `get_pipeline()` 仍保持完整 C 版行为，保证旧脚本与实验可复现；B 默认化只改应用入口与文档口径，不改变权重、GT 或 C 版代码。

### 剩余瓶颈

1. **检测 forward + 解码同步**：A 版检测总 P50 2.98ms（同步前向 2.50ms + 解码含 GPU 同步/NMS 2.69–2.81ms 有部分重合）；是剩余最大项。
2. **少量低置信度回退/大图预处理/系统抖动**：A 版最慢 5 张 10.4–11.0ms；P99 10.01ms 卡边界。
3. **LPRNet/透视/后处理**：recognition P50 0.62ms、perspective 0.36ms、校验+样式 ~0.65ms；不是首要瓶颈，但若 P99 要稳≤10ms 仍需与检测一起压。
4. **困难场景能力**：扫描/重试是 v138、v288、v292 等 3 张正确样本的唯一召回路径；本地无可靠 GT 的 49 张扫描样本仅 1 张正确，投入产出比低。

### 下一步建议

- 若继续压 A 版 P99/均值：**优先补足轻量车牌检测器训练数据与可用权重**（当前 CCPD 本地 train/val 各 1 张，无法训练），再用本机实测整牌/召回/IoU；其次完善 TensorRT/INT8 环境（当前 NT 不可用、量化预处理失败）。
- 不建议继续对扫描算法或现有 YOLOv11-Pose 做 Python 层微优化。
- 项目默认已采用 B；C 保留为完整功能对照/回滚基准（需要时 `PLATE_PROFILE=C`）；若业务把硬性 P95≤10ms 放在准确率之前，可切 A 并接受 5 张整牌损失与自动放行率上升。

---

## 七、回滚与交付文件

### 回滚说明

- C 版代码/权重/GT 未改动；A/B 仅新增 `src/phase6_profiles.py` 与 `src/pipeline.py` 中默认保持 C 行为的钩子。项目默认入口已切换为 B，`src.pipeline.get_pipeline()` 仍返回完整 C 版。
- 运行时回滚完整版：设置环境变量 `PLATE_PROFILE=C` 后启动 GUI/`run.py`，或代码中 `create_pipeline("C")` / `get_profile_pipeline("C")`；无需回退提交即可恢复全功能识别。
- 回滚阶段六代码：使用 Git 找到本阶段独立提交后 `git revert <phase6_commit>`；或直接调用 `PlateRecognitionPipeline`（C 版）。
- 未修改原始权重/数据；阶段六期间 GT 未改（最新人工复核标注的 282 reliable 分层不变，详见 `dataset/annotations/README.md`）。ONNX 导出与量化实验文件只写入 `experiments/phase6/models/`（独立输出，可再生产物，不随公开仓库分发，不覆盖原始 `.pt`）。
- 回滚后验证：`pytest -q` 全量通过、C 版 400 张签名与阶段五一致。

### 阶段六交付物

- `docs/phase6_performance_audit.md`（只读审计与 10ms 来源核查）
- `docs/phase6_final_report.md`（本报告）
- `experiments/phase6/benchmark.csv`
- `experiments/phase6/per_image_results.csv`
- `experiments/phase6/ablation_comparison.csv`
- `experiments/phase6/accuracy_comparison.csv`
- `results/reports/phase6_speed_comparison.json`
- `results/reports/phase6_accuracy_comparison.json`
- `results/reports/phase6_ablation_summary.json`
- `results/reports/phase6_latency_distribution.json`
- 正式入口：`src/phase6_profiles.py`（A/B/C 独立类、工厂、`get_default_pipeline`、`recognize_vehicle_default`、`recognize_vehicle_profile`、CLI）；`tests/test_phase6_profiles.py`
- 实验脚本：`experiments/phase6/shadow_variants.py`、`benchmark_phase6.py`、`benchmark_formal.py`、`detector_backends.py`、`benchmark_backends.py`、`backend_detection_eval.py`、`export_yolo_onnx.py`、`quantize_yolo_onnx.py`、`measure_load_times.py`、`aggregate_phase6.py`
- 聚合结果：`experiments/phase6/benchmark.csv`、`per_image_results.csv`、`ablation_comparison.csv`、`accuracy_comparison.csv`、`backend_detection_eval.json`、`int8_quantization_report.json`、`profile_load_times.json`；汇总 JSON 见 `results/reports/phase6_*.json`。中间逐轮原始 JSON（`raw_*.json` / `formal_*.json`）与 ONNX/量化模型体积大、可由脚本重新生成，不作为公开仓库交付物。

### 回归验证

- 全量 pytest：**547 passed, 11 warnings**（含新增 6 个阶段六 profile 单测；原有 541 个全部通过）。
- A/B/C 400 张逐图签名与 Shadow E6/E4Q/E0 **0 差异**。
- ONNX 模型输出与权重未被正式流程引用；原始 `.pt` 权重 SHA-256 未变。