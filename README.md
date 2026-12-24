# 基于 YOLOv11-Pose 与 LPRNet 的多场景智能车牌识别系统

> 数据结构课程设计 · 技术报告与交付仓库
> YOLOv11-Pose 检测 + 透视矫正 + 质量感知自适应增强 + LPRNet 识别 + 可解释校验 + PySide6 桌面端

**最新默认（2026-12-24 晚起）：M 多地区自适应检测版**——检测权重换为 `models/multiregion/yolo11n_multiregion_best.pt`（YOLO11n Detect，2.6M 参数，公开多地区数据训练）+ `AdaptivePlateDetector` 分级重试（640 → 960 → ±15° 旋转 → 3 个裁剪，仅无检出时升级）；外部 val 538 张 P 0.9908 / R 0.9758 / mAP50 0.9883，test90 检测召回 0.9589（70/73），快速路径 P50 8.8ms / P95 9.7ms；未达标项见 `docs/final_acceptance_report.md`、`docs/experiment_log.md`。A/B/C 三套配置仍可用 `PLATE_PROFILE` 切换，下面的阶段六结论保留作对照。

**一句话（阶段六默认 B 平衡版）**：同一 400 张图片 / 282 张 reliable GT 上，阶段六 B 平衡版整牌 **225/282（79.79%）**、字符 **90.10%**；单张真实推理 core E2E 均值 **6.02ms**、P50 **6.09ms**、P95 **10.05ms**、P99 **12.70ms**（已解码图像进入 pipeline，不含磁盘读图；P95 处于 10ms 边界、未稳定≤10ms）。A 版 P95 **7.76ms**、整牌 **221/282（78.37%）**；C 版完整功能整牌 **226/282（80.14%）**、P95 **1063.98ms**（扫描长尾）。完整逐图与消融证据见 `docs/phase6_final_report.md`、`experiments/phase6/`。

---

## 0. 当前默认版本与答辩速查（阶段六）

> 2026-12-24 晚起项目默认使用 **M 多地区自适应检测版**（`src/phase6_profiles.py` 的 `DEFAULT_PROFILE="M"`，实现见 `src/phase7_multiregion.py`）；A/B/C 保留，用 `PLATE_PROFILE` 切换。同日早些时候的 **B 平衡版**说明与阶段一至五实验记录保留为历史过程，其中旧版 72.4% 等数字是早期口径；阶段六性能/准确率结论以本节和 `docs/phase6_final_report.md` 为准。

### 0.1 A/B/C 三套配置

| 版本 | 等价实验 | 核心开关 | core E2E 均值 / P50 / P95 / P99 | 整牌（282 reliable GT） | 字符 | 定位 |
|---|---|---|---:|---:|---:|---|
| **A 极限速度版** | E6 | 关闭扫描/legacy、高分辨率重试、旋转重试、增强、质量分析、倾斜双几何；透视 upscale=1 | 4.94 / 4.92 / **7.76** / 10.01 ms | 221/282（78.37%） | 88.57% | 硬性低延迟优先 |
| **B 平衡版（默认）** | E4Q | 关闭扫描/legacy、高分辨率重试、旋转重试、增强、质量分析；保留完整透视几何、倾斜双几何、low_conf 回退 | 6.02 / 6.09 / **10.05** / 12.70 ms | **225/282（79.79%）** | **90.10%** | 准确率—延迟折中 |
| **C 完整功能版** | E0 | 阶段五全部功能（扫描/legacy、重试、质量、自适应增强、完整几何） | 139.29 / 8.50 / **1063.98** / 1581.30 ms | **226/282（80.14%）** | **90.56%** | 对照与回滚基准 |

> 口径：**core E2E** = 已解码图像进入 `recognize_vehicle(...)` 到返回结果，单张真实推理、不缓存预测、不跳过 CUDA 同步；不含磁盘读图、模型加载与落盘。C 版 P50 只有 8.50ms，但 49 张扫描样本（均值约 1317ms）把均值/P95 拉成 139.29/1063.98ms，这正是 A/B 移除的长尾。

### 0.2 入口、切换与回滚

```bash
# GUI/默认启动：自动使用 M 多地区自适应检测版
.venv/Scripts/python.exe run.py

# 答辩现场对照 A/B/C：用环境变量切换，无需改代码
$env:PLATE_PROFILE = "A"; .venv/Scripts/python.exe run.py      # PowerShell：极限速度
$env:PLATE_PROFILE = "C"; .venv/Scripts/python.exe run.py      # PowerShell：完整功能/回滚基准
PLATE_PROFILE=C .venv/Scripts/python.exe run.py                # Git Bash 写法

# 命令行单张（--profile 省略时默认 M）
.venv/Scripts/python.exe -m src.phase6_profiles --profile M --image dataset/images/vehicles/dev/v001_c1_normal.jpg
```

- 代码入口：`src/phase6_profiles.py` 中 `DEFAULT_PROFILE="M"`、`create_pipeline(profile)`、`get_profile_pipeline(profile)`、`get_default_pipeline()`、`recognize_vehicle_default(image)`；A/B/C/M 是独立子类（M = `src/phase7_multiregion.py` 的 `AdaptiveProfilePipeline`），不是大量运行时条件分支。
- GUI 预热与识别线程统一走 `get_default_pipeline()` / `recognize_vehicle_default()`，保证预热与识别使用同一 profile；结果附带 `profile` 字段供追溯。
- `src.pipeline.get_pipeline()` / `recognize_vehicle()` 保留完整 C 版行为，不破坏旧脚本、实验复现和逐图对照；回滚到 C 版可用 `PLATE_PROFILE=C` 或 `create_pipeline("C")`，原始权重/GT/C 代码均未改。

### 0.3 答辩常见问题提示

1. **之前的 10ms 到底对应哪条路径？** 来自阶段二 `docs/e2_e_perf10_optimization.md` 的 E2-E `FAST_VEH` 常规车辆路径**中位数**：wall 中位 10.15ms、`total_inference_time_ms` 中位 6.41ms；同一轮全量 280 张 wall 均值 164.20ms、P95 1279.31ms，扫描/兜底 56 张均值 774.92ms。它不是全量端到端 10ms，也不是 P95≤10ms，且不是缓存或计时错误。
2. **当前是否真正实现 P95≤10ms？** 在 core E2E 口径下：A 版三轮均值 P95=**7.76ms**（均值 4.94ms、P50 4.92ms，P99 10.01ms 边界），达到均值/P50/P95≤10ms；B 版 P95=**10.05ms**（三轮 9.65/9.64/10.86ms），未稳定≤10ms。含磁盘读图口径更严格：A 版 wall 均值 9.13ms、P95 为 16.07ms，因此 10ms 结论只适用于已解码图像进入 pipeline 的 core E2E，不能拿读图/落盘后的 GUI wall 冒充。
3. **为什么最终默认选 B 而不是 A 或 C？** B 比 A 多 4 张整牌正确（225 vs 221，+1.42pt 整牌、+1.53pt 字符），主要多保住 v074/v083/v090 等倾斜车牌，代价是 P95 增加约 2.3ms；B 相对 C 只净少 1 张整牌（8 张退化、7 张改善），却把均值 139.29ms→6.02ms、P95 1063.98ms→10.05ms。C 作为完整功能对照与回滚基准保留。
4. **删除了哪些功能、损失多少准确率？** B 关闭：`recognition_scan` 全图滑窗 + `legacy` 扫描、高分辨率 960 重试、±15°/±30° 旋转重试、自适应图像增强、原图/车牌质量分析；保留完整透视几何（3x）、倾斜双几何、low_conf=0.10 回退、YOLO/LPRNet/CTC/格式校验。相对 C：整牌 -1 张（225/226），字符 90.10% vs 90.56%。A 额外关闭倾斜双几何并把透视改为 upscale=1：相对 C 整牌 -5 张（221/226），字符 88.57%。**注意**：A/B 跳过质量分析后 `quality=None`，success 自动覆盖从 26.0% 升到 66.75%（B）/67.0%（A），错误自动放行率从 6.45% 升到 8.71%（B）/9.54%（A），success 不能直接当作原质量门的可信绿标；逐图退化/改善清单见 `results/reports/phase6_accuracy_comparison.json`。
5. **怎么证明没有缓存预测、没有少算 CUDA？** 400 张每张都执行真实前向；CUDA Graph 只减少 kernel launch 固定开销，`detector._fast_decode` 的 `.cpu()` 与 `recognizer` 的 D2H 都会同步等待 GPU；`core E2E` 包含各阶段真实耗时与后台质量线程 join，不含模型加载。B/C/A 的正式实现与 Shadow E6/E4Q/E0 逐图签名 0 差异（详见 `docs/phase6_final_report.md` §2/§6）。
6. **剩余瓶颈与下一步？** A/B 首要瓶颈是检测前向 + 解码同步（同步前向约 2.50ms、解码含同步/NMS 约 2.69–2.81ms，部分重合），其次是少量 low_conf/大图预处理抖动；LPRNet P50 0.62ms、透视 0.36ms、校验+样式约 0.65ms，不是首要项。下一步优先补足轻量车牌检测器训练数据与可用权重（本地 CCPD train/val 各仅 1 张），其次完善 TensorRT/INT8 环境（本机 TensorRT 不可用、INT8 预处理失败）；不建议继续对扫描或现有 YOLO 做 Python 层微优化。

---

## 1. 项目简介

本项目面向「多场景车牌识别」课程设计：以开源 YOLOv11-Pose（车牌检测 + 4 角点）与 LPRNet（字符识别）为**基础模型**，团队自主完成推理流水线、三项创新模块、桌面 GUI、12 项实验与全部文档。

> **必须区分的三套口径**（报告与文档全程遵守，勿混用）：
> 1. **原仓库 README 自述**：LPRNet 99.1% / 整牌 95.37% 等——来自原仓库 `yolov11-lprnet-ccpd/README.md`，**不是本项目实测**，原仓库未提供可复现脚本/测试集；
> 2. **权重内嵌指标**：`models/LPRnet.pt` 的 `val_acc=0.9393`；`models/yolov11-pose.pt` 的 `mAP50=0.99408 / mAP50-95=0.78325`（README 自述 0.99424 / 0.78494），均来自权重文件内嵌训练记录，只作模型来源说明；
> 3. **本项目实测**：`results/reports/experiment_results.json`（2026-12-22 16:43:55 生成），全部数字可追溯到 `results/experiments/` 下的逐样本 CSV 与原始输出。
>
> 本仓库**未重新训练**检测/识别权重，不宣称「全场景通用准确率」。支持面：大陆 7 位蓝牌（车辆图 + 裁剪图）为主；8 位绿牌仅 **P2 裁剪 20 张**验证（10/20），车辆图上的绿牌检测**未验证**；港澳/外国车牌**不支持自动识别**（仅格式/地区校验框架与参考样本演示）；C4 雨雾、C7 无可靠真值，只报流程/状态/质量/耗时。

**分工与来源**（详见 `docs/repository_analysis.md`）：开源模型与原仓库（权重、训练、推理脚本、README 自述）不是本团队成果；`src/` 流水线与创新模块、`gui/` 桌面端、`scripts/` 数据/实验/构建脚本、`tests/`、12 项实验、本仓库全部文档为团队自主开发。

---

## 2. 亮点与创新

1. **质量感知自适应增强（创新一）**：先诊断（亮度/对比度/锐度/噪声四指标 + 质量分），再对症（去噪→Gamma→CLAHE→非锐化），**正常图零改动**。触发 122/280（43.6%）vs 固定增强 227/280（81.1%）；增强分量 1.57 ms（触发样本 3.59 ms）vs 133.53 ms（触发样本 164.71 ms）；三臂整牌 126/125/128 差异**不显著**（p≥0.60）——不宣称提准确率，价值在条件触发/可解释/低耗时。
2. **地区-格式-可信度校验（创新二）**：地区判定（32 省 + 港澳/外国/特殊）→ 7/8 位格式规则 → 颜色分类 → 检测/角点几何校验 → `trust_score` 加权分 → 三态（success/warning/failed）与复核建议。`trust < 0.80` 的 35 行 **0 行正确**；港澳/外国/特殊 **0 行 success**；4 张 success 假通过如实列出。
3. **人工复核闭环（创新三）**：warning/failed → 待复核 → 编辑号码 → 确认修正（`compare_correction`，Levenshtein 编辑距离）→ 已复核 → CSV 24 列留痕；GUI 冒烟 321/321 断言通过，C7 修正闭环实测。
4. **工程与实验可复现**：单例流水线 + 结构化失败；`run.py` 统一入口；12 项实验 + BGR/RGB 消融 + 增强 A/B + CPU/GPU + 400 张两遍稳定性（逐图预测 400/400 一致）；417 项 pytest；实验/图表/报告全部由脚本生成。
5. **诚实的边界**：三套指标口径分开、小样本报分子/分母、盲测 30 单列（18 张可评大陆：13/18）、失败 73 行按原因拆解、扫描件/参考值人工判读成分明确标注。

---

## 3. 结果速览

> 数字来源：`results/reports/experiment_results.json`（16:43:55）；逐样本 CSV 在 `results/experiments/exp*/`、`results/experiments/master/`、`results/experiments/exp12/`；完整表见 `docs/experiments.md`、报告第 9 章；图见 `docs/figures/exp*.png`、`perf_*.png`。

**主结果（exp12 pass1 全量 400 行；大陆可靠真值 250 行；failed 计错不剔除）**

| 场景 | 可评 n | 整牌正确 | 字符 micro |
|---|---|---|---|
| C1 正常光照车辆 | 50 | 50/50（100.0%） | 350/350（100.0%） |
| P1 蓝牌裁剪（含盲测 9） | 30 | 25/30（83.3%） | 204/210（97.1%） |
| C2 倾斜（Rotate 25 + Tilt 25） | 50 | 21/50（42.0%） | 222/350（63.4%） |
| C3 夜间（CCPD-DB） | 20 | 15/20（75.0%） | 129/140（92.1%） |
| C5 模糊/远距（Blur 20 + FN 20） | 40 | 31/40（77.5%） | 265/280（94.6%） |
| C6 反光/遮挡（CCPD-Challenge） | 30 | 25/30（83.3%） | 191/210（91.0%） |
| P2 绿牌 8 位裁剪（仅裁剪） | 20 | 10/20（50.0%） | 136/160（85.0%） |
| P5 模糊/远距/旋转裁剪（含盲测 3） | 10 | 4/10（40.0%） | 58/70（82.9%） |
| **合计（exp12 pass1）** | **250** | **181/250（72.4%）** | **1555/1770（87.8%）** |

- **状态分布**（400 行）：success 90 / warning 237 / failed 73；复核率 77.5%。`failed` 73 = 未检测到车牌 70 + 透视矫正失败 3。
- **盲测 30**（只在 pass1 计一次）：整牌 30 中 18 张可评大陆 → **13/18（72.2%）**，字符 121/132（91.7%）；P1 8/9、P2 4/6、P5 1/3；P3 6 行、P4 6 行不报大陆准确率；状态 success 11 / warning 19 / failed 0。
- **检测阶段**（221 行有图像坐标 GT 框）：TP 203 / FP 5 / FN 18，Precision 97.6%、Recall 91.9%、F1 94.6%（exp01–exp09 汇总；AMVD 95/61/75 单列）。
- **增强 A/B（dev 大陆 175 配对）**：none 126/175（72.0%）、adaptive 125/175（71.4%）、legacy_fixed 128/175（73.1%）；McNemar p=1.000 / 0.7905 / 0.6072，**均不显著**；触发 122/280（43.6%），增强分量全量均值 1.57 ms（触发样本 3.59 ms）vs 133.53 ms（触发样本 164.71 ms）。
- **BGR/RGB 消融**：BGR 30/175（17.1%）vs RGB 125/175（71.4%），McNemar p≈0.0；**最终配置必须 `channel_order="rgb"`**。
- **CPU/GPU（dev 280，RTX 5060 Laptop）**：端到端 wall 124.75 ms（GPU）vs 159.54 ms（CPU），加速 **1.28×**；核心 total 111.73 vs 145.36 ms（1.30×）；检测 10.27 vs 36.41 ms（3.55×）、LPRNet 2.25 vs 5.16 ms（2.29×）、透视 89.01 vs 92.76 ms（1.04×）；CPU 默认 8 线程（未调优）。
- **批量稳定性（400 张 × 2 遍）**：pass1 wall 均值 153.71 ms，pass2 130.10 ms；逐图预测一致 400/400、状态一致 400/400；内存工作集 1330–1415 MB、峰值 2050 MB、commit 峰值 3591.5 MB；未观察到累积性劣化（分段差异主要来自场景构成）。
- **校验标定**（大陆可靠真值 250 行，盲测 30 行中大陆 18 行只计一次）：success 90 行中 86 正确（95.6%）、warning 156 行中 95 正确（60.9%）、failed 4 行全错；`trust<0.80` 38 行 0 正确、`trust≥0.80` 212 行 85.4%；`recog<0.65` 13 行 0 正确；`needs_review` 77.5%。
- **三套口径**：README 自述 95.37% / 权重内嵌 93.93% / **本项目实测 72.4%（250 张大陆可靠真值）**——本仓库结论一律用第三套。

---

## 4. 环境要求

| 项 | 要求 / 本机实测 |
|---|---|
| 操作系统 | Windows 11 x64（开发/测试环境）；Linux 理论可运行但未验证 |
| Python | 3.13.14（`.venv` 虚拟环境；`python-docx`/`lxml` 需 3.9+） |
| 依赖 | 见 `requirements.txt`（torch 2.9.1+cu128、torchvision 0.24.1+cu128、ultralytics 8.4.253、PySide6 6.12.1、opencv-python 5.1.0.95、numpy 2.5.5、pandas 3.1.2、matplotlib 3.11.2、python-docx 1.2.0、openpyxl 3.1.5、pytest 9.2.0、onnx/onnxruntime 等） |
| GPU | 可选；本机 NVIDIA GeForce RTX 5060 Laptop GPU（CUDA 12.8，torch 2.9.1+cu128）；无 GPU 自动回退 CPU（端到端约 160 ms/张） |
| CPU | 本机 AMD Ryzen 9 7845HX（PyTorch 默认 8 线程）；未做线程/批处理/ONNX 调优 |
| 内存 | ≥ 4 GB 可用（批量 400 张工作集约 1.4 GB、峰值约 2.1 GB） |
| 其他 | 首次模型加载/预热约 19 s（冷启动）；构建 DOCX 用 python-docx；更新目录域需本机 Word（可选，未成功也可交付，见 §6.6） |
| 数据集 | 已随仓库提供 `dataset/`（400 图 + 标注 + `manifest.csv`）与 `datasets/multiregion_v1/`（2765 图 + YOLO 标签，train 2227 / val 538）；来源/配额/标注限制见 `docs/dataset_analysis.md`、`docs/dataset_audit.md` |

---

## 5. 安装

本机已有 `.venv`（Python 3.13.14）与全部依赖，可直接跳到 §6。全新环境：

```bash
# 1) 创建虚拟环境（本机已有 .venv，可跳过）
python -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip

# 2) 安装 PyTorch（GPU 版，CUDA 12.8 源；CPU 环境改用 https://download.pytorch.org/whl/cpu）
.venv/Scripts/python.exe -m pip install "torch>=2.9.1,<2.10" "torchvision>=0.24.1,<0.25" --index-url https://download.pytorch.org/whl/cu128

# 3) 安装其余依赖（版本以 requirements.txt 为准）
.venv/Scripts/python.exe -m pip install -r requirements.txt

# 4) 验证
.venv/Scripts/python.exe -c "import torch,ultralytics,PySide6,cv2;print(torch.__version__, torch.cuda.is_available())"
```

PowerShell 等价命令把 `.venv/Scripts/python.exe` 换成 `.venv\Scripts\python.exe`、续行符换成反引号即可；逐条执行同样有效。离线环境：`tools/wheels/` 存放本次离线安装的 wheel（**不入库**），可用 `pip install --no-index --find-links tools/wheels -r requirements.txt` 安装。

**模型权重**：`models/yolov11-pose.pt`（19,752,904 字节）与 `models/LPRnet.pt`（4,106,181 字节）**已随仓库提供**，来自原仓库 `yolov11-lprnet-ccpd/inference/weights/`（来源/校验和/许可见 `docs/repository_analysis.md §3`、`THIRD_PARTY_LICENSES.md`）。不需要另行下载，也**不需要重新训练**。

**数据**：`dataset/` 已包含 400 张图像、标注与 `manifest.csv`；`datasets/multiregion_v1/` 已包含多地区检测训练集（2765 图 + YOLO 标签：train 2227 / val 538，来自 CCPD 1k（Apache-2.0）与 Roboflow Vehicle Registration Plates（CC BY 4.0），见 `docs/dataset_audit.md`）。`scripts/prepare_dataset.py`、`experiments/multiregion/scripts/build_dataset.py` 用于从原始来源重建（需另行下载原始压缩包），日常运行/测试/实验**不需要**重新准备。

---

## 6. 运行方式

> 以下命令均在仓库根目录执行（Windows Git Bash 路径；PowerShell 将 `/` 换成 `\`）。所有脚本用 `.venv/Scripts/python.exe` 运行，避免误用系统 Python。

### 6.1 GUI（最终启动方式）

```bash
.venv/Scripts/python.exe run.py                          # 启动桌面端（默认 M 多地区自适应版；切 A/B/C 见 §0.2）
.venv/Scripts/python.exe run.py --image dataset/images/vehicles/dev/v001_c1.jpg --image dataset/images/vehicles/dev/v051_c2.jpg   # 预载图片
.venv/Scripts/python.exe run.py --offscreen-smoke        # 离屏冒烟（自动设置 QT_QPA_PLATFORM=offscreen；321 断言 + 截图 + CSV）
```

- 界面：顶部工具栏；左侧原图画布（缩放/平移/适应/计数/上一张下一张）；右侧检测叠加 + 矫正车牌 + 增强对比 + 结果区（5 段耗时、三项评分、状态徽章、提示条、可编辑号码、确认修正）；底部状态栏 + 进度条 + 历史表 + 四类计数。截图与交互见 `docs/gui_design.md`、`docs/figures/gui_*.png`。
- **裁剪图直通**：把 `dataset/plates/dev/p001_p1_blue.jpg` 这类车牌裁剪图直接打开/拖入也可识别——pipeline 自动进入 `crop_passthrough`（跳过 YOLO 检测、无检测框叠加、给出「裁剪图直通模式」提示，状态可为 success）；实测 `p031_p2_green.jpg` → 皖AF07376（trust 0.8822）、`p001_p1_blue.jpg` → 皖A8J058（trust 0.9054）。GUI 冒烟只覆盖车辆图，裁剪图直通由 `src.pipeline`/CLI 验证（`recognize_plate_crop`）。
- 已知界面约束：无「选择文件夹」与「按状态筛选」；状态栏只显示「就绪 · 模型已加载（19.7 s）」，设备/权重路径在终端日志；历史记录仅当前会话内存（CSV 是持久化载体）。

### 6.2 命令行单张识别（`src.pipeline`）

```bash
.venv/Scripts/python.exe -m src.pipeline dataset/images/vehicles/dev/v001_c1.jpg
.venv/Scripts/python.exe -m src.pipeline dataset/images/vehicles/dev/v251_c7.jpg --region-hint foreign
.venv/Scripts/python.exe -m src.pipeline dataset/plates/dev/p001_p1_blue.jpg --plate-crop on
.venv/Scripts/python.exe -m src.pipeline dataset/images/vehicles/dev/v051_c2.jpg --mode legacy_fixed --save-dir results/predictions/single_custom
```

参数：`--mode {adaptive,legacy_fixed,none}`、`--no-enhance`、`--region-hint {mainland,hongkong,macau,foreign}`、`--save-dir`、`--device {auto,cpu,cuda:0}`、`--no-warmup`、`--plate-crop {auto,on,off}`。输出为结构化 JSON（`status/level/needs_review/plate_text/trust_score/warnings/issues/suggestion/timings/...`），失败返回 `failed` 而不抛异常。

### 6.3 批量识别

- **GUI**：点「批量识别」多选图片，或一次拖入多张图片；后台线程按顺序逐张识别，单张失败不中断整批；自动落盘到 `results/predictions/batch_*`，历史表/计数实时刷新，完成后可导出 CSV。
- **脚本批处理**：实验批由 `scripts/run_experiments.py` 完成（见 §6.4）；自用批量可调用 `src.pipeline.recognize_vehicle` 循环：

```python
import cv2, numpy as np
from pathlib import Path
from src.pipeline import get_pipeline, recognize_vehicle
p = get_pipeline(); p.warmup()
for img in sorted(Path("dataset/images/vehicles/dev").glob("*.jpg")):
    r = recognize_vehicle(cv2.imdecode(np.fromfile(str(img), dtype=np.uint8), cv2.IMREAD_COLOR), pipeline=p)
    print(img.name, r["status"], r["plate_text"], round(r["trust_score"], 3))
```

### 6.4 实验（12 项 + 消融）

```bash
.venv/Scripts/python.exe scripts/run_experiments.py --all        # 全量：exp01–exp12 + 消融 + analysis + 图 + 实验报告（约 30–45 分钟，依赖 GPU）
.venv/Scripts/python.exe scripts/run_experiments.py --exp 1,10   # 指定实验（逗号分隔；--list 查看步骤与依赖）
.venv/Scripts/python.exe scripts/run_experiments.py --smoke      # 冒烟探针（快速验证环境/权重）
.venv/Scripts/python.exe scripts/run_experiments.py --ablation   # BGR/RGB 通道消融 + 重算 analysis/图/报告
.venv/Scripts/python.exe scripts/experiments/analysis.py         # 仅重新汇总：results/reports/experiment_results.json 等
.venv/Scripts/python.exe scripts/experiments/make_figures.py     # 仅重画 docs/figures/exp*.png
```

- 实验编号：exp01 正常光照（C1+P1）、exp02 夜间/极暗（C3）、exp03 雨雾（C4，无 GT）、exp04 倾斜（C2）、exp05 模糊/远距（C5）、exp06 反光/遮挡（C6）、exp07 绿牌 8 位（P2）、exp08 港澳（P3+C7）、exp09 外国（P4+C7）、exp10 增强 A/B（none/adaptive/legacy_fixed）、exp11 CPU vs GPU、exp12 批量稳定性（400×2 遍）。主批（exp01–exp09）在 dev 280 行上运行、盲测 30 行单列；exp12 在全量 400 行上计指标。
- 主产物：`results/experiments/exp01..exp12/`、`results/experiments/ablation/`、`results/experiments/detection/`、`results/experiments/master/`、`results/reports/experiment_results.json`、`results/reports/analysis_summary.txt`、`docs/figures/exp*.png`、`docs/experiment_report.md`（实验实现与运行细节）、`docs/experiments.md`（结果整理与口径）、`docs/performance.md`（性能专题）。
- **重跑注意**：`--all` 会覆盖 `results/experiments/` 与聚合 JSON（`results/experiments/_archive/` 保留历史）；不要与 GPU 上的 GUI/其它实验并行，否则耗时与 `exp11` 结论会受竞争影响；`exp12` 的 `slowest5` 等长尾对系统负载敏感。

### 6.5 测试

```bash
.venv/Scripts/python.exe -m pytest tests/ -q          # 全量 417 项（test_core 27 + test_innovation 368 + test_experiments 22）
.venv/Scripts/python.exe -m pytest tests/test_innovation.py -q   # 仅创新模块（368 项）
```

> 务必带 `tests/` 路径：直接在仓库根跑 `pytest` 会收集 `tools/` 下的临时脚本并报错。`tests/conftest.py` 已把临时目录指向 `tools/tmp`；缺数据集时相关用例 `pytest.skip`。实测 417 passed（16:43 复跑，~90 s）。

### 6.6 报告与交付文档构建

```bash
.venv/Scripts/python.exe scripts/assemble_report.py    # parts/p0..p7 → docs/technical_report.md（含章节/图表/表格自检）
.venv/Scripts/python.exe scripts/make_report_figures.py  # report_*.png + perf_*.png（图表数据来自 results/reports/experiment_results.json）
.venv/Scripts/python.exe scripts/build_report.py --no-word   # technical_report.md → technical_report.docx（python-docx，约 16 s）
.venv/Scripts/python.exe scripts/build_report.py             # 额外尝试用本机 Word 刷新目录域/统计页数（本机两次失败：COM 事件/超时，非必需）
```

- 构建校验：`docs/reports/report_build_log.json`（可打开、32 表、21 图、10 章、79 条目录域缓存条目、正文字数 7.6 万、TOC 域、页眉页脚）；`docs/technical_report.docx` 已由负责人独立校验通过（40 entries / 21 media / 32 tables / 21 drawings / TOC 域 / 页眉页脚）。**无 PDF**；目录域已写入并带缓存条目，在 Word 中打开后右键「更新域」即可刷新页码。
- 中间稿与元数据：`docs/reports/parts/p0_front.md … p7_refs.md`（分章草稿）、`docs/reports/report_meta.json`（封面/页眉信息）、`docs/reports/report_build_log.json`。
- 修改报告请改 `docs/reports/parts/` 后重新 `assemble_report.py` + `build_report.py`，不要只改 `technical_report.md`（会被覆盖）。

### 6.7 复现原仓库 Demo（对照用）

```bash
.venv/Scripts/python.exe scripts/repro_original_demo.py --n 5
```

调用 `yolov11-lprnet-ccpd/inference/` 的原演示流程，输出到 `results/repo_repro/`，仅作「原仓库能力基线」对照，不参与本项目指标。

### 6.8 多地区检测（阶段七 · 默认 M 版）复现

所需数据与权重均已随仓库提供：`datasets/multiregion_v1/`（训练/验证集）、`models/multiregion/yolo11n.pt`（官方 Detect 预训练）、`models/multiregion/yolo11n_multiregion_best.pt`（E2 微调权重）、`dataset/`（域内验收集来源）。

```bash
# 默认即 M：命令行单张 / 桌面端直接验证（无需训练）
.venv/Scripts/python.exe -m src.phase6_profiles --profile M --image dataset/images/vehicles/dev/v001_c1.jpg
.venv/Scripts/python.exe run.py

# 重新训练 E2（YOLO11n Detect，20 epoch @640 batch32，RTX 5060 实测约 395 s；产物在 experiments/multiregion/runs/）
.venv/Scripts/python.exe experiments/multiregion/scripts/train_runner.py --name E2_yolo11n_640 --epochs 20 --imgsz 640 --batch 32 --lr0 0.001 --optimizer AdamW

# 从 dataset/ 重建域内验收集（dev210_bbox / dev_c7 / test90_bbox_SEALED，写入 experiments/multiregion/eval/，不会污染训练集）
.venv/Scripts/python.exe experiments/multiregion/scripts/build_eval_sets.py

# 检测评估：dev210_bbox + dev_c7（Ultralytics val 口径 + P50/P95 延迟）
.venv/Scripts/python.exe experiments/multiregion/scripts/eval_models.py --model models/multiregion/yolo11n_multiregion_best.pt --tag e2

# 冻结后最终验收（含 test90 封存集，只应评估一次；输出 experiments/multiregion/audit/final_eval_<tag>.json）
.venv/Scripts/python.exe experiments/multiregion/scripts/final_eval.py --detect-model models/multiregion/yolo11n_multiregion_best.pt --tag final
```

- `datasets/multiregion_v1/data.yaml` 的 `path` 写的是仓库根相对路径；`train_runner.py` 运行时会自动解析成本机绝对路径再交给 Ultralytics，换目录/换机器无需改文件。
- 已有结果底稿：`experiments/multiregion/audit/`（数据集统计、基线、E2、冻结终评 JSON 与困难样本 CSV）、`experiments/multiregion/runs/`（E2/E3 的 `args.yaml`、`results.csv`、`train_meta.json` 与训练日志）；文档见 `docs/multiregion_audit.md`、`docs/dataset_audit.md`、`docs/experiment_log.md`、`docs/model_comparison.md`、`docs/hard_example_mining.md`、`docs/final_acceptance_report.md`。

---

## 7. 目录结构

```text
.
├── run.py                       # 统一入口：桌面端 / --image 预载 / --offscreen-smoke
├── README.md                    # 本文件
├── requirements.txt             # 依赖（pip freeze + 安装说明）
├── THIRD_PARTY_LICENSES.md      # 第三方许可与合规说明
├── src/                         # 团队自主开发：推理流水线与创新模块
│   ├── config.py                # 路径、65 字符集、检测/可信度/质量阈值、权重
│   ├── pipeline.py              # PlateRecognitionPipeline（检测→校验→矫正→质量→增强→识别→校验）、CLI
│   ├── detector.py              # YOLOv11-Pose 推理：框 + 4 角点 + 置信度
│   ├── perspective.py           # 角点校验/透视变换（3× 放大 → 440×140）/bbox 回退
│   ├── image_quality.py         # 创新一：四指标 + 标签 + level + 质量分
│   ├── image_enhancement.py     # 创新一：自适应算子 + legacy_fixed 固定增强
│   ├── recognizer.py            # LPRNet 前向 + CTC 贪心解码 + 字符/识别评分
│   ├── plate_region.py          # 创新二：地区/格式/颜色/特殊车牌规则
│   ├── plate_validator.py       # 创新二：检测/可信度/三态状态机/建议/人工修正比较
│   ├── adaptive_detector.py     # 阶段七：AdaptivePlateDetector 分级自适应检测（640→960→旋转→裁剪）
│   ├── phase7_multiregion.py    # 阶段七：AdaptiveProfilePipeline（默认 M 版）
│   └── visualize.py             # 中文路径读写、检测叠加、增强对比图
├── gui/                         # 团队自主开发：PySide6 桌面端
│   ├── main.py                  # 主窗口、交互、槽函数
│   ├── widgets.py / theme.py    # 自定义控件 / QSS 深色主题
│   ├── worker.py                # QThread：Warmup/Recognition/Batch/Save
│   └── records.py               # 历史记录、CSV 24 列、compare_texts
├── scripts/                     # 团队自主开发：构建/数据/实验/冒烟
│   ├── prepare_dataset.py       # 从来源重建 dataset/（日常不需要）
│   ├── repro_original_demo.py   # 原仓库 Demo 复现（对照）
│   ├── gui_smoke.py             # 离屏冒烟（真实启动 MainWindow + 注入图片 + 321 断言 + 截图/CSV）
│   ├── run_experiments.py       # 12 项实验总控
│   ├── experiments/             # 实验实现：run_batch / run_timing / run_stability / detection_pass /
│   │                            #   eval_lib / analysis / make_figures / build_experiment_report / check_health 等
│   ├── assemble_report.py       # parts → technical_report.md（自检）
│   ├── make_report_figures.py   # report_*.png / perf_*.png
│   ├── build_report.py          # technical_report.md → .docx + 校验日志
│   └── word_update_toc.ps1      # Word COM 更新目录域（本机未成功，可选）
├── tests/                       # 417 项：test_core(27) + test_innovation(368) + test_experiments(22)
├── dataset/                     # 400 张图像 + 标注 + manifest.csv（见 dataset/README.md）
├── datasets/multiregion_v1/     # 多地区检测训练集：images/{train,val} + labels/{train,val} + data.yaml（2765 图）
├── models/                      # yolov11-pose.pt、LPRnet.pt（原仓库权重，未重训）与 multiregion/（yolo11n.pt、yolo11n_multiregion_best.pt）
├── experiments/multiregion/     # 阶段七：scripts/（建集/训练/评估）、audit/（统计与终评 JSON）、runs/（E2/E3 训练记录）、eval/eval_manifest.json
├── results/                     # 实验产物（experiments/、reports/、gui_smoke/、predictions/ 运行后生成）
├── docs/                        # 契约、分析、设计、实验、报告（见 §13）
│   ├── figures/                 # report_*.png、exp*.png、perf_*.png、gui_*.png（23 张）
│   └── reports/                 # parts/ 分章草稿、report_meta.json、report_build_log.json
├── yolov11-lprnet-ccpd/         # 原仓库（上游参考，权重/训练/README 自述来源；不用于本项目实测）
├── tools/                       # 临时/辅助脚本与离线 wheel（不入库：tools/tmp、tools/wheels、tools/*.log）
└── docs/demo_guide.md           # 5 分钟演示脚本与录屏说明
```

> 说明：`results/predictions/`（单张/批量保存的叠加图，约 6 MB）与 `results/gui_records.csv` 为最近演示/冒烟运行的真实产物，随仓库保留作为 GUI 输出证据（可随时由 `run.py`/GUI 重新生成）；`results/gui_smoke/` 保留冒烟产物（记录 CSV、`smoke_summary.json`、日志）。`tools/tmp/`、`tools/wheels/`、`logs/`、`yolov11-lprnet-ccpd/` 已在 `.gitignore` 中排除。

---

## 8. 交付清单对照（工作流 §十五）

| # | 交付物（工作流要求） | 本仓库位置 | 状态 |
|---|---|---|---|
| 1 | 系统源代码（检测/矫正/增强/识别/校验/GUI） | `src/`、`gui/`、`run.py` | ✅ |
| 2 | 技术报告（DOCX + MD，十章，含图/表/实验/失败案例） | `docs/technical_report.docx`、`docs/technical_report.md` | ✅ 10 章、32 表、21 图；构建日志 `docs/reports/report_build_log.json` |
| 3 | 创新模块设计与对照实验 | `docs/innovation.md`、`docs/innovation_spec.md`；代码 `src/image_quality.py` 等 | ✅ A/B + 消融 + 标定；`tests/test_innovation.py` 368 项 |
| 4 | 多场景实验数据与结果 | `results/experiments/`、`results/reports/experiment_results.json`、`docs/experiments.md`、`docs/experiment_protocol.md`、`docs/experiment_report.md` | ✅ 12 项 + 消融；逐样本 CSV 可追溯 |
| 5 | 性能与稳定性分析（CPU/GPU、耗时、内存、重复一致） | `docs/performance.md`、`docs/figures/perf_*.png`、`docs/figures/exp04_timing.png`、`exp07_stability.png` | ✅ |
| 6 | GUI 桌面端与运行截图 | `gui/`、`docs/gui_design.md`、`docs/figures/gui_*.png`（6 张）、`results/gui_smoke/` | ✅ 冒烟 321/321 |
| 7 | 数据集说明与标注 | `dataset/`、`dataset/README.md`、`docs/dataset_analysis.md` | ✅ 400 张/配额/限制/参考值人工判读成分 |
| 8 | 演示脚本 / 录屏说明 | `docs/demo_guide.md` | ✅ 5 分钟分镜 + 截图清单（录屏文件为提交时可选项，未入库） |
| 9 | 测试用例与结果 | `tests/`（417 项）、`results/gui_smoke/pytest_after_gui.log` | ✅ 417 passed |
| 10 | 项目说明与复现（README、依赖、许可） | `README.md`、`requirements.txt`、`THIRD_PARTY_LICENSES.md` | ✅ |
| 11 | 原仓库对照与三套口径 | `docs/repository_analysis.md`、`scripts/repro_original_demo.py`、`yolov11-lprnet-ccpd/` | ✅ README 95.37% / 权重 93.93% / 实测 72.4% 分开 |
| 12 | 实验协议与可复现命令 | `docs/experiment_protocol.md`、`scripts/run_experiments.py`、`results/reports/experiment_results.json` | ✅ 生成时间 16:43:55；重跑命令见 §6.4 |
| 13 | 图表（架构/流程/实验/性能/GUI） | `docs/figures/report_*.png`（6）、`exp*.png`（8）、`perf_*.png`（3）、`gui_*.png`（6） | ✅ 共 23 张，均脚本生成 |
| 14 | 创新说明 + 局限 + 失败案例 | `docs/innovation.md`、报告 9.7/10.3、`docs/experiments.md §9` | ✅ 4 张假通过、73 行失败、C2 29/69 等 |
| 15 | Git 提交记录 | `.git/`、`docs/reports/git_log.txt` | ✅ 已提交至 `main`：9 个交付提交 + 记录回填提交（见 §10）；`git_log.txt` 含 `git log --stat --decorate` 全量输出 |
| 16 | 演示/答辩材料 | `docs/demo_guide.md`、`docs/figures/gui_*.png`、`docs/technical_report.docx` | ✅ 演示脚本可照读；PPT 未在交付范围（工作流未要求） |

> 未纳入交付：PDF 版报告（本机 Word 自动化未成功，不伪造）；录屏视频文件（`docs/demo_guide.md` 给出录制步骤与分镜，可按其录制）。

---

## 9. 演示与录屏说明

**5 分钟演示脚本**（完整分镜、旁白、时间点见 `docs/demo_guide.md`）：

1. **0:00–0:40 开场**：`run.py` 启动，主界面全貌（`gui_main.png`），说明模型就绪与界面分区。
2. **0:40–1:50 单张**：打开 C1 正常车 `v001` → 检测框 + 四角点、矫正车牌、增强对比（正常图不触发）、识别结果、三项评分与 5 段耗时（`gui_result.png`）；再打开 C2 倾斜 `v051` 展示失败/回退或弱结果。
3. **1:50–3:10 批量**：多选/拖入 5–6 张（C1、C2 倾斜、C5 模糊、C7 港澳/外国、P2 绿牌裁剪 `p031`）→ 进度条、历史表多行、四类计数；C7 黄色「待人工复核」；`p031` 裁剪图走直通模式（无检测框、带直通提示）；`gui_batch.png`。
4. **3:10–4:30 人工复核闭环**：选中 C7 待复核记录 → 编辑为人工判读值「MH01AY8866」→ 确认修正 → 徽章变蓝「已复核」、提示条显示修改前后、历史表状态「已复核」、计数「已复核 1」（`gui_correction.png`）；导出 CSV 并展示 24 列字段。
5. **4:30–5:00 实验与报告**：展示 `exp01_recognition.png`、`exp03_enhancement_ab.png`、`perf_*.png` 与报告第 9 章主表；口播三套口径与能力边界（不宣称全场景通用、港澳/外国不支持、8 位绿牌仅裁剪验证）。

**截图清单**（均 `scripts/gui_smoke.py` 在 offscreen 下真实启动 `MainWindow`、注入真实图片后 `QWidget.grab()` 离屏渲染，**非合成、非画图**；窗口 1480×920）：`docs/figures/gui_main.png`（初始）、`gui_result.png`（v001 单张成功）、`gui_batch.png`（批量 5 张：3×C1 + v051 C2 + v251 C7）、`gui_failed.png`（失败态）、`gui_c7_foreign_pending.png`（C7 待复核）、`gui_correction.png`（C7 修正 → 已复核）。**录屏**：按 `docs/demo_guide.md` 用系统录屏（OBS/PowerPoint 录屏）录制 16:9 1080p、5 分钟内；本仓库不附带视频文件。

---

## 10. Git 记录说明

**当前状态**：仓库已提交到 `main` 分支，`git status --short` 干净；完整记录见 `docs/reports/git_log.txt`（`git log --stat --decorate --date=iso` 输出）。交付采用「按模块分组提交」而非一次大提交，9 个交付提交如下（均可用 `git log --oneline` 复核；提交时间 2026-12-22 17:19）：

| # | commit | 说明 | 主要内容 |
|---|---|---|---|
| 1 | `d636290` | `chore: 初始化仓库、依赖、许可与离线安装辅助` | `.gitignore`、`requirements.txt`、`THIRD_PARTY_LICENSES.md`、`models/`（权重与说明）、`tools/` 辅助脚本 |
| 2 | `519a90d` | `feat: 数据集复制清点与仓库/架构分析` | `dataset/`（400 图 + `ground_truth.csv` + `README.md`）、`scripts/prepare_dataset.py`、`docs/dataset_analysis.md`、`docs/repository_analysis.md`、`docs/repo_notes/`、`docs/architecture_contract.md` |
| 3 | `68a3266` | `feat: 车牌识别核心流水线与三项创新模块` | `src/`（pipeline、矫正、质量/增强/地区/校验等）、`tests/conftest.py`、`tests/test_core.py`、`tests/test_innovation.py` |
| 4 | `00f5d0c` | `feat: PySide6 桌面端、run.py 与离屏冒烟` | `gui/`、`run.py`、`scripts/gui_smoke.py`、`docs/gui_design.md`、`docs/figures/gui_*.png`（6）、`results/gui_smoke/`、`results/gui_smoke_run2.log`、`results/gui_records.csv`、`results/predictions/` |
| 5 | `cb1843f` | `feat: 12 项实验、BGR/RGB 消融与性能/稳定性分析` | `scripts/run_experiments.py`、`scripts/repro_original_demo.py`、`scripts/experiments/`、`tests/test_experiments.py`、`results/experiments/`、`results/reports/`、`docs/experiment_protocol.md`、`docs/experiments.md`、`docs/performance.md`、`docs/experiment_report.md`、`docs/figures/exp*.png`（8）、`docs/figures/perf_*.png`（3） |
| 6 | `02d31ea` | `docs: 创新模块规格与对照说明` | `docs/innovation_spec.md`、`docs/innovation.md` |
| 7 | `d32bc9b` | `docs: 技术报告（十章 MD + DOCX）与插图` | `docs/technical_report.md`、`docs/technical_report.docx`、`docs/reports/`、`scripts/assemble_report.py`、`scripts/build_report.py`、`scripts/make_report_figures.py`、`scripts/word_update_toc.ps1`、`docs/figures/report_*.png`（6） |
| 8 | `17a99bf` | `docs: README、演示指南与交付清单` | `README.md`、`docs/demo_guide.md` |
| 9 | `e19d229` | `chore: 补齐 scripts 包初始化` | `scripts/__init__.py` |

**记录回填提交**（本表之后）：`chore: 回填 Git 提交记录与交付校验` 回填 README §10/§8、报告附录 E 的 Git 行，重新组装 `docs/technical_report.md`、重建 `docs/technical_report.docx` 与 `report_build_log.json`，并生成 `docs/reports/git_log.txt`；其后 `chore: 刷新 git_log.txt` 仅刷新日志以包含回填提交本身。这两个提交的 hash 以 `git log --oneline` 为准（`git_log.txt` 含回填提交；最终提交 hash 见 `git log -1`）。

**提交前检查**：`git status --short` 无未预期文件；`tools/tmp/`、`tools/wheels/`、`logs/`、`yolov11-lprnet-ccpd/`、`.venv/`、`tools/*.log` 不入库（见 `.gitignore`）；`dataset/` 图像（103 MB）与 `models/` 权重（23 MB）按课程要求随仓库交付；`results/predictions/`（约 6 MB）、`results/gui_records.csv`、`results/gui_smoke_run2.log`、`results/gui_smoke/pytest_after_gui.log` 作为 GUI/测试运行证据保留入库。**不提交**：`results/repo_repro/` 临时输出、`~$*.docx` 临时文件、`nohup.out`、`tools/zz_*/`（本机 ACL 异常残留）。

---

## 11. 已知限制

1. **场景**：C2 倾斜（21/50）与 C4 雨雾（无 GT，仅 0/40 成功、状态/耗时）是明显短板；C2 瓶颈在四角点不稳定导致矫正偏差与字符识别；C6 反光/遮挡 25/30；C3 夜间 CCPD-DB 15/20、adverse Night 17 行无真值。
2. **8 位绿牌**：仅 P2 裁剪 20 张（10/20，长度不稳定是主因）；**车辆图 8 位绿牌检测未验证**；C7/CCPD-Green 车辆图不在检测评估范围。
3. **港澳/外国/特殊**：字符集与训练域仅大陆；一律 warning/failed、0 行 success；港澳 39 行（参考 30）与外国 51 行（参考 51）仅作地区/格式框架与参考样本；C7 自动识别可能落入大陆合法串（如「皖A18866」），不宣称能自动判为外国牌。
4. **C4/C7 无可靠真值**：只报流程、状态、质量、增强、耗时与定性；不报准确率。
5. **检测**：221 行有图像坐标 GT（C3 仅 CCPD-DB 20、AMVD 31 为 VOC 框；C2/C5/C6 为人工/原标注框）；检测是端到端上界（73 行 failed 中 70 行未检测到车牌）。
6. **增强**：不显著提升整牌（126/125/128，p≥0.60）；γ 上限 4.0、强模糊不可恢复、暗+噪噪声放大；阈值在真实数据上部分未触发（`is_noisy` 0 次）。
7. **可信度**：`trust_score` 是启发式评分非校准概率；0.80–0.90 灰区 28.6%；warning 中 95/156 实际正确（保守误报）；4 张假通过（裁剪直通、合法 7/8 位）。
8. **人工复核**：未做真实用户实验，复核收益未量化；复核成本代理 160/250 = 64.0%（warning 156 + failed 4；`needs_review` 比例 77.5%）；`compare_correction` 只度量编辑距离、不判断对错。
9. **性能**：GPU 端到端 124.75 ms 中透视矫正 89 ms + 质量分析 20.8 ms 在 CPU/OpenCV 侧，Amdahl 限制整体加速 1.28×；CPU 未调优（默认 8 线程、无批处理/ONNX）；GPU 未用 TensorRT/半精度；耗时随系统负载波动。
10. **数据/模型**：单权重、未重训；样本量有限（dev 280 + 盲测 30 + 全量 400）；标注与参考值含人工判读成分；`dataset/` 部分来源有许可限制（见 `THIRD_PARTY_LICENSES.md`）。
11. **工程**：GUI 无文件夹选择/状态筛选、历史仅内存、offscreen 截图字体依赖系统字体、首次加载约 19 s；报告目录域本机未能自动刷新（Word COM 失败），交付 docx 带缓存目录条目、无 PDF。
12. **合规**：原仓库 Ultralytics 代码/权重为 AGPL-3.0，若对外分发/商用需评估开源义务；DAWN 数据 CC BY-NC-SA 4.0 仅非商用；CCPD 学术用途。课程/学习用途可，商用需另行处理（见 `THIRD_PARTY_LICENSES.md`）。

---

## 12. 许可

- **第三方**：Ultralytics YOLO（AGPL-3.0）、LPRNet 原仓库（MIT，Copyright 2025，无作者名）、CCPD（学术用途）、AMVD、DAWN（CC BY-NC-SA 4.0，非商用）、香港/澳门图片人工辨读、PySide6（LGPL-3.0）、OpenCV（Apache-2.0）、PyTorch（BSD-3）等，详见 `THIRD_PARTY_LICENSES.md`（含权重来源/校验和、数据许可、合规注意）。
- **本项目代码**：团队自主开发部分建议以 **MIT** 或课程要求许可发布；因依赖/权重涉及 AGPL-3.0 组件，**对外分发二进制或网络服务前请先阅读 `THIRD_PARTY_LICENSES.md §5` 的合规提示**。课程设计/学习用途下按学校要求标注来源与分工。

---

## 13. 引用文档索引

| 文档 | 内容 |
|---|---|
| `docs/technical_report.md` / `.docx` | **技术报告定稿**（十章；摘要 + 参考文献 + 附录 A–E；32 表 21 图） |
| `docs/reports/parts/p0..p7` | 报告分章草稿（p0 摘要、p1 第 1–2 章、p2 第 3 章、p3 第 4–6 章、p4 第 7–8 章、p5 第 9 章、p6 第 10 章 + 附录、p7 参考文献）；改稿后 `assemble_report.py` 重组 |
| `docs/architecture_contract.md` | 全项目契约：pipeline 字段、创新模块接口、GUI、实验、写作与写作用域 |
| `docs/repository_analysis.md` | 原仓库与开源模型分析（权重、README 自述、训练/推理、三套口径、能力边界、B1–B19 问题） |
| `docs/dataset_analysis.md` | 数据来源、配额、标注、参考值人工判读成分、许可与限制（400 张：C1–C7、P1–P5、blind 30） |
| `docs/experiment_protocol.md` | 实验协议：指标定义、盲测 30 单列、小样本口径、统计方法、运行环境与命令 |
| `docs/experiments.md` | 实验数据整理：12 项结果表、分子/分母、消融、A/B、CPU/GPU、稳定性、盲测、失败案例、产物索引 |
| `docs/experiment_report.md` | 实验实现细节与运行记录（experiment-dev 主笔，1099 行） |
| `docs/performance.md` | 性能专题：CPU/GPU 阶段耗时、加速比、400 张两遍漂移/内存/重复一致、口径与局限 |
| `docs/innovation_spec.md` | 创新模块设计规格：参数标定、公式、阈值依据、单测口径（897 行） |
| `docs/innovation.md` | 创新说明（读者向）：三项创新的设计、公式、对照实验、失败与局限 |
| `docs/gui_design.md` | GUI 设计：界面结构、交互流程、线程模型、CSV 24 列、6 张截图说明、已知限制（13 条） |
| `docs/demo_guide.md` | 5 分钟演示脚本、录屏步骤、截图与话术、常见问题 |
| `THIRD_PARTY_LICENSES.md` | 第三方许可、权重/数据来源、合规注意 |
| `docs/reports/report_build_log.json`、`report_meta.json` | 报告构建校验日志、封面/页眉元数据 |
| `docs/figures/` | `report_*.png`（架构/流程/模块/线程/功能/结果总览 6 张）、`exp01..exp08*.png`（8 张）、`perf_*.png`（3 张）、`gui_*.png`（6 张） |

---

**最后更新**：2026-12-22 17:08（数据截至 `results/reports/experiment_results.json` 16:43:55；文档/实验/截图/构建产物路径已核对）。Git 提交由负责人执行后，回填 §10 与 §8 第 15 行。
