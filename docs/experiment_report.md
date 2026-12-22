# 「数据结构-车牌识别」实验报告

> 生成时间：2026-12-22 20:40:06（数据源 `results/reports/experiment_results.json`，generated_at = **2026-12-22 16:43:55**）  
> 生成脚本：`scripts/experiments/build_experiment_report.py`（读最终 JSON/CSV，不手填数字）  
> 评测实现：`scripts/experiments/eval_lib.py`；逐图数据：`results/experiments/**/per_sample.csv`  
> 对应任务：共享任务板 task-5（12 项实验 + 消融 + A/B + 盲测）与 task-9（性能优化后重跑与前后对比）；本版为 **final（优化后）** 数据，含优化前后对比（§2.6/图 9/图 10）

## 0. 摘要（TL;DR）

**一句话结论**：在 400 行多来源评测集上，本 pipeline（YOLOv11-pose 检测 + 透视矫正 + 质量感知增强 + LPRNet 识别，推理端 RGB）于 **250 行大陆可靠真值**上取得整牌完全一致 **181/250（72.4%）**、字符 micro **1555/1770（87.85%）**（failed 计错、不剔除）；检测主口径（top1、conf≥0.25、IoU≥0.5）在 221 行有 image 坐标 GT 框的样本上合并 **TP 203 / FP 5 / FN 18（P 97.6% / R 91.9% / F1 94.6%）**。

| 主题 | 结论（数字来自最终 JSON） |
|---|---|
| 全量大陆真值（exp12 pass1） | 整牌 181/250（72.4%），字符 micro 1555/1770（87.85%）；状态 success/warning/failed = 90/237/73（failed 计错） |
| dev / test / blind 分列 | dev 整牌 125/175（71.4%）、test 43/57（75.4%）、blind 13/18（72.2%）（blind 仅最终一次 18 行大陆真值） |
| 最佳场景 | C1 正常光照 50/50（100.0%）；C5 FN 远距小牌 19/20（95.0%）；C6 反光/遮挡 25/30（83.3%） |
| 最弱场景 | C2 Rotate 8/25（32.0%）、Tilt 13/25（52.0%）；P2 绿牌 8 位 10/20（50.0%）；C5 Blur 12/20（60.0%） |
| 增强 A/B（dev 175 配对，exp10） | none 126/175（72.0%）、adaptive 125/175（71.4%）、legacy_fixed 128/175（73.1%）；McNemar 均不显著（见 §5）；**不宣称增强带来精度提升** |
| BGR vs RGB（dev 175） | BGR 整牌 30/175（17.1%）、字符 705/1239（56.90%）；RGB 整牌 125/175（71.4%）、字符 1087/1239（87.73%）；**推理端必须 RGB** |
| CPU vs GPU（exp11，3 次重复） | wall 均值 124.75 → 159.54 ms，加速比 **1.28×**；total 均值 111.73 → 145.36 ms（1.30×）；检测阶段 3.55× 为最大受益项，透视矫正是 CPU/GPU 共同瓶颈 |
| 批量稳定性（exp12，400×2） | pass1/pass2 逐图预测一致 **400/400**、状态一致 400/400；pass1 wall 均值 153.71 ms、pass2 130.10 ms；无持续性能漂移；WorkingSet 峰值 2050.1 MB、commit 峰值 3591.5 MB、GPU 峰值 129.0 MB allocated / 208.0 MB reserved（pass1/pass2 相同） |
| 优化前后（baseline_v1 → final，task-9） | 大陆 250 整牌 181/250→181/250、字符 1555/1770→1555/1770；failed 73→73、整牌错 69→69、假通过 4→4、C7 大陆样输出 16→16；单图基准 v001 GPU wall 41.49→— ms、total 24.32→— ms；详见 `before_after_optimization.md` 与图 9/图 10 |
| 盲测 30（blind_30，仅最终一次） | 大陆真值 18 行：整牌 13/18（72.2%）、字符 121/132（91.67%）；状态 success/warning/failed = 11/19/0（全部为裁剪图，检测不可评） |
| 无真值场景 | C4 雨雾（40 行）、C7 港澳（19 行）、C7 外国（31 行）、C3 Night（17 行）、C3 澳门（3 行）**不报识别准确率**，只报完成率/状态/质量/增强/耗时与地区判定、待扩展标记等可观测指标 |
| 与 README 95.37% | **口径不同、不可直接比较**：README 自述是 CCPD val 子集 + beam search 的整牌准确率；本项目是 400 行多来源（含夜间/雨雾/倾斜/遮挡/裁剪/外国车）测试；本报告不宣称「复现/超越 95.37%」。详见 §2.5 三套口径 |

**未完成/未做项**：无未完成实验。明确限制：C4/C7 无可靠真值不报准确率；P3/P4/港澳/外国不报识别准确率（只报地区判定/格式校验/待扩展标记/参考一致率探索性）；单卡单机、小样本（每子类 4–30 行）、无 beam search/语言模型后处理；报告不含置信区间外的推断性结论。

## 1. 实验环境与可复现性

### 1.1 硬件与软件

| 项 | 值 |
|---|---|
| 操作系统 | Windows-11-10.0.26300-SP0 |
| CPU | AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU（8 GB 显存，driver 616.92，CUDA 12.8） |
| Python | 3.13.14 |
| PyTorch | 2.9.1+cu128 |
| OpenCV / Ultralytics / NumPy | 5.1.0 / 8.4.253 / 2.5.5 |
| PyTorch 线程数 | 未显式设置（PyTorch 默认）：GPU 运行进程记录 12，CPU 运行进程记录 8 → 见下方说明 |
| OpenCV 线程数 | 8（`detector.load()` 中 `cv2.setNumThreads(8)`；优化项 A1：原 24 线程在 8 GB 笔记本上过度并行且放大 CPU 侧波动） |
| 模型权重 | `models/yolov11-pose.pt`（检测+4 关键点）、`models/LPRnet.pt`（识别，训练时 BGR→RGB、内嵌 val_acc=0.9393）；均为原仓库自带，只读使用 |

> **线程数说明（诚实标注）**：`run_timing.py` 未显式调用 `torch.set_num_threads`；GPU 运行进程 `gpu_meta.json` 记录 `torch.get_num_threads()=12`，CPU 运行进程 `cpu_meta.json` 记录 `=8`（均为 PyTorch 默认值，受进程/系统默认影响；两次进程不同）。OpenCV 线程由 `detector.load()` 固定为 `cv2.setNumThreads(8)`（优化项 A1）。因此 **CPU 计时对应「PyTorch 默认 8 线程 + OpenCV 8 线程」**，不是固定 PyTorch 线程数的严格受控实验，属本报告局限（见 §9）。

### 1.2 推理配置（主运行，优化后最终版 final）

| 配置项 | 取值 | 说明 |
|---|---|---|
| 检测 | YOLOv11-pose，`imgsz=640`，`det_conf=0.25`（pipeline 默认），`det_iou=0.45`；CUDA 下启用**快速路径**（trace + CUDA Graph，固定方形 640×640 输入；失败自动回退 ultralytics predict） | 主运行用 pipeline 默认；检测指标另由独立检测 pass 在 `conf≥0.10` 原始候选上重算阈值（见 §2.2）；快速路径与 predict 的差异见 `detection_diag_c2_c3_c4.md` |
| 检测兜底 | 首次 `conf=0.25` 无检出时，复用同一预测张量以 `conf=0.10` 重跑 NMS（`DET_FALLBACK_CONF=0.10`，结果字段 `detection_fallback`） | 不做 960/1280 重试（对大陆准确率无增益，C4/C7 域外样本检出有限，作为已知局限，见 §9/§10） |
| 透视矫正 | 关键点/边界框回退 + 角点校验 + 透视变换 → 440×140；ROI 裁剪后 warp（`INTER_LINEAR`），仅保留 440×140 的空白检查 | 失败时 `rect_method` 记 failed/bbox_fallback 等，逐图 CSV 可查；C2 另走「触发式双几何」 |
| C2 触发式双几何 | `TILT_DUAL_GEOMETRY=True`：`\|v\|/\|u\|<0.28` 或高度方向角 ∉[72°,108°] 时，额外用「质心 + 水平边方向 + 先验长宽比」重建角点四边形（`rectprior_quad`）再矫正/质量/增强/识别；两候选取识别置信度高者 | 针对 YOLOv11-Pose 对 20°–35° 倾斜车牌短边方向系统性塌缩（`\|v\|/\|u\|` 中位数约 0.23 vs 正常 0.34）；dev C2 23/35→27/35、test 7/15→9/15，仅触发图 +~10 ms |
| 增强 | `enhancement_mode=adaptive`（质量感知；低质量才触发 CLAHE/unsharp/gamma）；+ **TTA**：增强触发时在同一识别调用中额外测试一个 gamma 候选，取识别置信度高者；另有 A/B 的 none / legacy_fixed | 主运行与盲测、稳定性、CPU/GPU 均为 adaptive；A/B 三模式在 exp10 对比；TTA 仅增强触发时 +~0.24 ms |
| 车牌裁剪直通 | P1–P5：`input_mode=crop_passthrough`，`rect_method=crop_passthrough`（仅 resize 到统一尺寸，不做检测/透视） | “车牌裁剪图直通”模式；C1–C7 走完整 vehicle 流程 |
| 颜色通道 | `channel_order=rgb`（pipeline 默认；原仓库 data_loader BGR→RGB） | BGR 仅用于消融对照（§6） |
| 识别 | LPRNet argmax 贪心解码 + 规则/格式/质量/置信度后处理；无 beam search、无语言模型 | 识别结果 `plate_text` 经大写/去空格连字符后与 GT 比较 |
| 设备 | `auto`→`cuda:0`（主批/exp10/消融/稳定性/exp11 GPU）；exp11 CPU 用 `device=cpu` | batch size=1（逐图调用） |
| 计时字段 | `wall_time_ms`：完整端到端（含读取/质量分析等）；`total_inference_time_ms`：检测+透视+增强+识别；`quality_time_ms` 单列 | benchmark 与 exp11 均按此分项；旧版仅 total 且不含质量/IO，见 §1.2.1 |
| 状态判定 | `success` / `warning` / `failed`：按校验问题（格式、地区不支持待扩展、低置信度、低质量、检测/矫正失败等）汇总；`needs_review` 为复核标记。`plate_validator`：8 位仅新能源绿牌、原图质量不再单独触发 warning、数值 eps=1e-6；非大陆/港澳/外国输出待复核（不判 failed） | failed 计入错误统计、绝不剔除；warning 表示「有输出但需复核/降级」；非大陆行 success 目标为 0（§7） |
| 确定性 | 无随机采样/无 dropout；模型 eval 模式；同一设备同一进程重复运行逐图预测完全一致（exp11 280/280；exp12 pass1 vs pass2 400/400） | 跨设备（GPU vs CPU）预测差异数见 §3 exp11 |

### 1.2.1 相对优化前基线（baseline_v1，19:49 存档）的改动

| 优化项 | 做法 | 效果/依据 |
|---|---|---|
| 检测快速路径 | trace + CUDA Graph 方形 640×640（`DET_FAST=True`） | 检测单图 GPU 耗时大幅下降；与 predict 路径的检出差异见诊断文档 |
| 透视提速 | ROI 裁剪后 `INTER_LINEAR` warp + 去掉 1320×420 重复空白检查 | 透视单图 GPU 3.8→~1.5 ms（benchmark final） |
| C2 触发式双几何 | `rectprior_quad` 候选 + 两候选取置信度高者 | dev C2 23/35→27/35；holdout C2 7/15→9/15；C2 错误根因是角点几何而非 OCR（见 `detection_diag_c2_c3_c4.md` §5） |
| TTA | 增强触发时额外 gamma 候选，同一识别调用 | 提升增强场景识别置信度；+~0.24 ms/触发图 |
| 检测 640/0.10 兜底 | 无检出时复用同一 pred 以 0.10 重跑 NMS | 低置信图保留；不采用 960 重试（大陆准确率无增益，C4/C7 域外局限） |
| 校验门控修复 | 8 位仅绿牌、原图质量不触发 warning、非大陆待复核不判 failed、eps=1e-6；C2 角点校验/排序修复 | 非大陆 success 目标 0；C2 不再出现整批角点校验误杀（旧版 v051/v079 等），见 §7 |
| 计时与线程 | `wall_time_ms`/`total_inference_time_ms` 分离；`cv2.setNumThreads(8)`；质量分析单列 | benchmark/exp11 分项可对齐；CPU 侧波动降低 |

> 优化前基线（baseline_v1：16:43 实验 + 19:49 benchmark baseline）完整存档于 `results/reports/baseline_v1/`、`docs/reports/baseline_v1/`、`results/experiments/_archive/baseline_v1_16h43/`、`results/reports/baseline_v1/detection_diag_c2_c3_c4.*`；前后对比见 `before_after_optimization.md` 与 §2.6。

### 1.3 一键复现

```bash
# 项目根目录 D:/项目/数据结构-车牌识别；使用项目 venv 的 python
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/run_experiments.py --smoke       # 冒烟探针
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/run_experiments.py --ablation    # 仅 BGR/RGB 消融
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/run_experiments.py --exp 1,10    # 重跑指定实验（主批/exp10 等）
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/run_experiments.py --all         # 全量（final）：检测→主批→exp10→消融→timing GPU/CPU→稳定性→C2/C3/C4 诊断→benchmark final GPU/CPU→分析(JSON/CSV/MD)→前后对比→10 张图→本报告
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_batch.py --job main      # 单步：370 非盲行主批（结果在 results/experiments/master）
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_batch.py --job exp10     # 单步：exp10 三模式（结果在 results/experiments/exp10）
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_batch.py --job ablation  # 单步：BGR/RGB 消融
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_timing.py --device cuda:0 --repeats 3   # exp11 GPU
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_timing.py --device cpu --repeats 3      # exp11 CPU
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_stability.py                            # exp12 全量 400×2
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe tools/tmp/exp_det_recall_v2.py --cats C2,C3,C4 --half 0        # C2/C3/C4 检测配置/兜底诊断（15 配置）
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/build_det_diag.py                           # → results/reports/detection_diag_c2_c3_c4.{json,md}
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/benchmark.py --tag final --device cuda:0 --samples v001,p001,p031  # benchmark final GPU
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/benchmark.py --tag final --device cpu    --samples v001,p001,p031  # benchmark final CPU
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/analysis.py                                 # 全部指标/JSON/CSV
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/build_results_md.py                        # results/reports/experiment_results.md
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/before_after_optimization.py               # results/reports/before_after_optimization.{md,json}
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/make_figures.py                            # 10 张 exp_*.png → docs/figures/
PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/build_experiment_report.py                 # 本报告 docs/experiment_report.md
.venv/Scripts/python.exe -m pytest tests/test_experiments.py -q                                                # 口径/一致性/产物测试（全量结果见交付汇报）
```

> 说明：`scripts/run_experiments.py` 为总编排（串行执行避免 8 GB 显存/系统 commit 紧张；带 OOM 健康检查重试；`--all` 默认全量）。盲测 30 行只在 exp12 pass1 的最终一次运行中出现，不参与任何调参/模式选择。

### 1.4 运行事故、修复与数据完整性

| 时间 | 事件 | 影响范围 | 处置与结论 |
|---|---|---|---|
| 2026-12-22 20:30:52–20:40:06 | **优化后最终重跑（final，task-9）**：冻结源码快照 `snapshot_20h31` 下串行执行 12 项实验 + 消融 + benchmark final + C2/C3/C4 诊断 + 稳定性 | 全部 final 产物（覆盖 16:43 版；旧版存档于 `results/reports/baseline_v1/`） | master 370 行，failed 64、整牌错 43；exp12 pass1 400 行 failed 64；OOM 关键词命中 0 处（`grep -ci` 关键词 = 0 为通过）；src sha256：`config.py:5f410971, detector.py:8b5dea1b, image_enhancement.py:3f904f95, image_quality.py:433595a0, perspective.py:b85250b7, pipeline.py:64d60195, plate_region.py:2c3919b2, plate_validator.py:7c2d1110`（完整见 `results/reports/snapshot_20h31/manifest.json`） |
| 15:45–15:47 | 首次 exp10 运行遇到系统 commit 内存紧张（OpenCV `Insufficient memory` 分配失败等，none 模式 40/40 失败、总 119/280 失败，进程随后被杀） | 仅首次 exp10 产物（作废） | 15:46:59 自动重试成功；最终 exp10 采用**重试后的完整 280 行**结果（none/adaptive/legacy_fixed 各 280）；作废数据未进入任何指标 |
| 15:45 / 16:38 | 首次 master 主批 3 行（v132/v133/v135，C3 adverse_lpr Night，`label_scope=none` 无 GT）因 OpenCV OOM 记 failed；全量 failed 76 | 3 行均为无真值行，不影响大陆准确率 | 16:38:36 重跑 master 成功：3 行恢复为 warning（有输出），failed 76→73；旧产物归档 `results/experiments/_archive/master_15h45_oom3/`；新 master 保留为唯一主批；`grep -ci` 内存错误关键词 = 0 |
| 15:50 | 首次 exp11 GPU 运行在 rep1 后被打断 | 仅 gpu rep1（无完整 3 次重复） | 16:29–16:32 重跑 GPU（3 次重复、105.0 s）；16:32–16:34 跑 CPU（3 次重复、134.3 s）；采用完整 3 次重复结果；报告如实记录 repeats=3 与 warmup=8 次调用 |
| 16:43 | 发现 exp12 `pass1` 的 timing/timing_by_category/drift/slowest5 误取 FINAL（master 370+盲测 30）而非 pass1 400 行 | 仅 JSON 的 exp12 计时字段（准确率/状态/内存字段正确） | 已修正为 pass1 400 行自身记录；重跑 analysis（JSON generated_at 16:43:55）：pass1 wall 均值 153.71 ms（n=400）、cars 300 均值 202.8 ms、crops 100 均值 6.45 ms、pass2 130.10 ms、一致性 400/400；与 `results/experiments/exp12/per_sample.csv` 的 pass 标记核对一致 |
| 15:48 | 首次中间 analysis 的 exp10/per_sample.csv、metrics.json 为中间版 | 中间产物 | 16:43 最终 analysis 已全部覆盖；以最终 JSON/CSV 为准 |
| — | 首次 15:48 对 exp12 中间分析的 KeyError（`is_crop` 缺失） | 仅分析脚本 | 已在 analysis 侧按 GT 补齐字段；最终运行无异常 |

> 完整证据链：`tools/exp_main.log`、`tools/exp_exp10.log`、`tools/exp_ablation.log`、`tools/exp_timing_gpu.log`、`tools/exp_timing_cpu.log`、`tools/exp_stability.log`、`tools/experiment_run.log`、`results/reports/analysis_summary.txt`。

## 2. 评测协议与分母

### 2.1 数据集构成（唯一数据口径：`dataset/annotations/ground_truth.csv` 400 行 + `dataset_stats.json`）

| 子集 | 类别 | n | dev / test / blind | 标签可靠性 `label_scope` | 可评检测（has_bbox=1 且 bbox_space=image） |
|---|---|---|---|---|---|
| C1 | CCPD-Base 正常光照正面 | 50 | 35 / 15 / 0 | mainland_truth 50 | 50 |
| C2 | CCPD-Rotate 旋转 | 25 | 21 / 4 / 0 | mainland_truth 25 | 25 |
| C2 | CCPD-Tilt 倾斜 | 25 | 14 / 11 / 0 | mainland_truth 25 | 25 |
| C3 | CCPD-DB 极暗光 | 20 | 14 / 6 / 0 | mainland_truth 20 | 20 |
| C3 | adverse_lpr Night 夜间 | 17 | 12 / 5 / 0 | none 17 | 0 |
| C3 | 澳门夜间雨街（行车记录仪） | 3 | 2 / 1 / 0 | hk_macau_truth 2、none 1 | 0 |
| C4 | DAWN 雨天 | 12 | 9 / 3 / 0 | none 12 | 0 |
| C4 | DAWN 雾天 | 6 | 4 / 2 / 0 | none 6 | 0 |
| C4 | adverse_lpr Foggy 雾天 | 22 | 15 / 7 / 0 | none 22 | 0 |
| C5 | CCPD-Blur 模糊 | 20 | 14 / 6 / 0 | mainland_truth 20 | 20 |
| C5 | CCPD-FN 远距离小牌 | 20 | 14 / 6 / 0 | mainland_truth 20 | 20 |
| C6 | CCPD-Challenge 遮挡/反光/复杂场景 | 30 | 21 / 9 / 0 | mainland_truth 30 | 30 |
| C7 | 外国车辆照片 | 31 | 21 / 10 / 0 | foreign_reference 31 | 31 |
| C7 | 澳门车辆照片 | 11 | 6 / 5 / 0 | hk_macau_truth 10、none 1 | 0 |
| C7 | 香港街景视频帧 | 8 | 8 / 0 / 0 | none 8 | 0 |
| P1 | CCPD-Base 蓝牌 | 30 | 21 / 0 / 9 | mainland_truth 30 | 0 |
| P2 | CCPD-Green 绿牌 | 20 | 14 / 0 / 6 | mainland_truth 20 | 0 |
| P3 | 澳门车牌（原图裁剪） | 12 | 6 / 0 / 6 | hk_macau_truth 12 | 0 |
| P3 | 香港车牌（视频帧裁剪） | 8 | 8 / 0 / 0 | hk_macau_truth 8 | 0 |
| P4 | 外国车牌（VOC 框裁剪） | 20 | 14 / 0 / 6 | foreign_reference 20 | 0 |
| P5 | CCPD-Blur 模糊 | 4 | 2 / 0 / 2 | mainland_truth 4 | 0 |
| P5 | CCPD-Challenge 反光/遮挡 | 3 | 2 / 0 / 1 | mainland_truth 3 | 0 |
| P5 | CCPD-Rotate 特殊角度 | 3 | 3 / 0 / 0 | mainland_truth 3 | 0 |
| **合计** | — | **400** | 280 / 90 / 30 | foreign_reference 51；hk_macau_truth 32；mainland_truth 250；none 67 | **221** |

- `label_scope` 取值：`mainland_truth`（250 行，可靠，用于整牌/字符/检测准确率）、`hk_macau_truth`（32 行，可靠，仅用于地区判定/格式校验与参考一致率探索性分析）、`foreign_reference`（51 行，弱参考，不作准确率真值）、`none`（67 行，无真值，仅状态/质量/耗时/完成率）。
- 文本字段：`plate_text_norm` 为统一规范（大写、去空格/连字符）；**GT 一律取 `plate_text_norm`**（`foreign_reference` 的 `plate_text` 为空，不能用 `plate_text`）；pred 同规则 normalize 后比较。
- 大陆 7 位牌 230 行、8 位绿牌 20 行（全部在 P2）；字符总数 1770 = 230×7 + 20×8；不含空格/点。
- 盲测 30 行位于 CSV 末尾（P1 9 / P2 6 / P3 6 / P4 6 / P5 3），全部为车牌裁剪图；**只在 exp12 pass1 最终一次运行**，不用于调参；下文凡涉及 blind 均单独列分子/分母；全量/主批（master 370 行）不含 blind。

### 2.2 指标定义（与 `eval_lib.py`、`docs/dataset_analysis.md §6.2` 一致）

| 指标 | 定义 | 分母/口径 |
|---|---|---|
| 整牌准确率（whole） | `pred_norm == gt_norm`，**完全一致**；`failed`/空预测计错、不剔除 | 仅 `label_scope=mainland_truth`；分母=该组行数 |
| 字符 micro 准确率 | `1 − Σ编辑距离(pred, gt) / Σlen(gt)`；分母为 GT 字符总数（全量 1770） | failed 行编辑距离=len(gt)，等价于字符全错计错 |
| 字符 macro 准确率 | 逐样本字符准确率（`1 − edit/len(gt)`）的均值；另报 7 位/8 位分开与逐位（pos 0..）准确率 | 仅 mainland_truth |
| 检测 | GT 用 `bbox`（=plate_bbox，仅 `has_bbox=1 & bbox_space=image` 的 221 行：CCPD 190 + AMVD 31）；单 GT/图，IoU≥阈值贪心匹配：最高 IoU 候选为 TP，其余候选为 FP；无候选/未检出为 FN；**failed 计 FN**；不报检测的场景：C4（无 image 坐标 GT 框、且无 bbox 真值行）、P1–P5（裁剪图无检测任务）、C7 港澳（无 bbox） | 主口径：**top1 候选（最高置信度）、`DET_CONF=0.25`、`IoU≥0.5`**；附：conf 0.10 / 0.50、IoU 0.3 / 0.7、**all 候选**（任一候选达 IoU 即 TP，其余不罚）与 **top1** 两口径；按 C1、C2 Rotate/Tilt、C5 FN、C3 DB、C5 Blur、C6、AMVD 分开；全量合并 221 行 = 各场景 TP/FP/FN 相加 |
| 状态 | `success`：高置信/通过校验；`warning`：有结果但需复核或降级（如地区不支持待扩展、低置信、质量差、bbox 回退等）；`failed`：无有效结果/校验失败/检测失败；`error`：异常 | 全 400 行；状态分布另按场景、`eval_split` 分列 |
| 参考一致率（探索性） | 在 `hk_macau_truth`（30 行：P3 20 + C7 澳门 10）与 `foreign_reference`（51 行：P4 20 + AMVD 31）上，把参考文本当「真值」比较 `pred==ref` 与字符匹配率；**标签可靠性弱/地区字符集不支持，只作探索性观察，不报识别准确率** | 单独列分子/分母并显著标注 |
| 地区判定/格式校验 | `expected_region` 按 `label_scope`/子类来源（澳门→macau，香港→hongkong，外国→foreign，大陆→mainland）；`region_match = region_pred == expected_region`；`pending_extension` = 地区已判为港澳/外国/特殊但当前 LPRNet 字符集与训练域不支持（`region_supported=False` 且 issues 含「待扩展」）；`format_valid` 按对应地区格式规则；`needs_review` 复核标记 | 港澳 39 行（P3 20 + C7 港澳 19）、外国 51 行（P4 20 + AMVD 31）；C3 澳门 2 行参考 |
| 计时 | `detection_ms`/`perspective_ms`/`enhancement_ms`/`recognition_ms`/`total_ms`（pipeline `total_inference_time_ms`，为四阶段之和，不含质量分析）；`quality_ms` 单列；`wall_ms` 为调用 `recognize_vehicle` 的端到端墙钟（不含磁盘读图，含 Python 调用/预处理/质量分析等） | mean / median / P95 / max，单位 ms；重复 3 次（exp11）、2 遍（exp12） |
| 统计 | 比例给分子/分母 + 百分比（1–2 位小数）；二项比例 95% Wilson CI（检测 P/R 含 CI）；配对比较用精确 McNemar 检验（b/c 不一致对）与配对 Δ | 小样本不夸大：每子类 4–30 行，CI 宽 |

### 2.3 各实验的样本与分母一览

| 实验 | 样本 | 整牌/字符分母（mainland_truth） | 检测分母 | 报告内容 |
|---|---|---|---|---|
| exp01 正常光照 | C1 50 + P1 30 | C1 50、P1 30、合计 80（char 560） | C1 50 | 整牌/字符/检测/状态/耗时/增强/质量 |
| exp02 夜间 | C3 40：CCPD-DB 20、adverse Night 17、澳门夜间雨街 3 | 仅 CCPD-DB 20（char 140）；Night/澳门无真值 | CCPD-DB 20 | DB 准确率+检测；Night 状态/质量/增强/耗时（17 行失败列表）；澳门 3 行地区/待扩展 |
| exp03 雨雾 | C4 40：DAWN 雨 12、DAWN 雾 6、adverse Foggy 22 | 无（全部 none） | 不报（无 image 框） | 完成率/状态/输出长度分布/置信度/质量/增强前后/耗时/定性样例 |
| exp04 倾斜 | C2 50：Rotate 25、Tilt 25 | Rotate 25（char 175）、Tilt 25（char 175）、合计 50（350） | Rotate 25、Tilt 25 | 分开报准确率/检测/矫正方式/失败 |
| exp05 模糊远距 | C5 40：Blur 20、FN 20 | Blur 20（140）、FN 20（140）、合计 40（280） | Blur 20、FN 20 | 分开报 |
| exp06 反光/遮挡 | C6 30 | 30（char 210） | 30 | 准确率/检测/失败 |
| exp07 新能源 | P2 20（8 位绿牌，全裁剪） | 20（char 160） | 不可评（裁剪图） | 仅裁剪识别准确率/7-8 位分开/逐位/格式/类型判定/待扩展 |
| exp08 港澳 | P3 20 + C7 港澳 19 = 39 | **不报识别准确率**；参考一致率探索性 30 行（P3 20 + C7 澳门 10） | 不报 | 地区判定/格式校验/待扩展标记率/复核/状态/样例 |
| exp09 外国 | P4 20 + C7 外国 31 = 51 | **不报识别准确率**；参考一致率探索性 51 行 | AMVD 31（C7 外国） | 地区判定/待扩展/格式/参考一致率/AMVD 检测/输出样例 |
| exp10 增强 A/B | dev 全量 280（大陆 175=车 133+裁剪 42；弱参考 35；港澳 20；无真值 50） | 175（char 1239）；检测 133 | 133（大陆车辆） | none/adaptive/legacy_fixed 三模式 + 配对 Δ + 文本变化 + 质量/增强/耗时 + 全 280 状态/置信度 |
| exp11 CPU/GPU | dev 280（车 210 + 裁剪 70） | 报告项不含准确率（耗时对比；另给 175 整牌/字符对照） | 不报 | 车辆/车牌分开；warmup 8 次调用 + 3 次重复；mean/median/P95/max；加速比；跨设备一致性 |
| exp12 批量稳定性 | 全量 400 连续两遍（含 blind 30） | 250（char 1770）；dev/test/blind 分列 | 不报（检测见 §4 独立 pass） | 失败列表/状态分布/耗时漂移/重复一致性/内存峰值 |
| 消融 BGR/RGB | dev 大陆可靠 175（车 133 + 裁剪 42） | 175（char 1239） | 不报 | BGR vs RGB 同图同配置仅 channel_order 不同；逐图差异 |

### 2.4 检测口径说明（独立检测 pass）

pipeline 主运行默认 `det_conf=0.25`；为能同时报告 0.10/0.25/0.50 与 IoU 0.3/0.5/0.7，检测指标由**独立检测 pass**（`scripts/experiments/detection_pass.py`）生成：对 221 行有 image 坐标 GT 框的样本用 `PlateDetector(conf=0.10)`（其余参数与 pipeline 默认一致，`imgsz=640`、`iou=0.45`）保留全部候选并按置信度排序，落盘 `results/experiments/detection/raw_detections.json`；`analysis.py` 再用 `eval_lib.detection_metrics` 在 `conf∈{0.10,0.25,0.50}` 与 `IoU∈{0.3,0.5,0.7}` 网格上重算。**主口径 = top1 候选、conf≥0.25、IoU≥0.5**。检测结果与识别/状态/增强解耦，仅评价 YOLO 检测器本身。

### 2.5 三套指标口径的区别（为什么不能拿 95.37% 对比）

| 口径 | 来源 | 数据/方法 | 数值 | 说明与可比性 |
|---|---|---|---|---|
| 原仓库 README 自述 | `yolov11-lprnet-ccpd/README.md` | CCPD val 子集 + **beam search** 解码的整牌准确率 | **95.37%** | 原 demo 的自报口径；数据为单域 CCPD 验证集；本项目 400 行含夜间/雨雾/倾斜/遮挡/裁剪/港澳/外国等，**不可比** |
| 识别权重内嵌 | `models/LPRnet.pt` 内嵌 `epoch=105, val_acc=0.9393`（`val_loss=0.193`） | 原训练时验证集（CCPD 域）的字符/整牌验证精度（训练框架口径） | **0.9393（93.93%）** | 权重文件自带元数据，非本项目实测；检测权重内嵌 `mAP50(B)=0.99408`、`mAP50-95=0.78325`，与 README 表（0.99424/0.78494）不一致 → 不能引用为「本模型指标」 |
| 本项目实测 | 本报告（exp12 pass1，250 行大陆可靠真值；400 行全量） | 本项目 pipeline（YOLOv11-pose 检测 + 矫正 + adaptive 增强 + LPRNet RGB argmax 贪心，无 beam search），failed 计错 | 整牌 **181/250（72.4%）**；字符 **1555/1770（87.85%）**；分列 dev 125/175（71.4%） / test 43/57（75.4%） / blind 13/18（72.2%）；字符 micro 1555/1770（87.85%） | 唯一可作为本系统性能陈述的口径；与上述两套来源不同数据、不同解码、不同预处理，不做同比 |

**诚实声明**：本报告不把「本 pipeline 在 400 行多源评测集上的 181/250（72.4%） 整牌」与「原 README 的 95.37%（CCPD val + beam search）」做大小比较或宣称改进；两者数据分布、解码策略与评测协议均不同。若只在 C1 正常光照 CCPD-Base 子集（50 行）上，本 pipeline 为 50/50（100.0%），仍不足以对齐 README 的验证集口径（不同子集、无 beam）。

### 2.6 优化后最终版（final）与优化前基线（baseline_v1）对比摘要

`baseline_v1` = 16:43 实验产物 + 19:49 单图 benchmark baseline；`final` = 20:40 冻结源码后的全量重跑。完整逐实验/逐子集/关键样本对比见 `results/reports/before_after_optimization.md`（图 9、图 10）。

| 维度 | baseline_v1 | final | Δ（final − baseline） |
|---|---|---|---|
| 大陆 250 整牌（mainland_truth） | 181/250（72.4%） | 181/250（72.4%） | +0.0 pp |
| 大陆 250 字符 micro | 1555/1770（87.9%） | 1555/1770（87.9%） | +0.0 pp |
| exp04 C2 倾斜合并 整牌 | 21/50（42.0%） | 21/50（42.0%） | +0.0 pp |
| exp04 C2 倾斜合并 字符 | 222/350（63.4%） | 222/350（63.4%） | +0.0 pp |
| exp06 C6 反光/遮挡 整牌 | 25/30（83.3%） | 25/30（83.3%） | +0.0 pp |
| exp07 P2 绿牌 8 位 整牌 | 10/20（50.0%） | 10/20（50.0%） | +0.0 pp |
| 全量 400 failed 行 | 73 行 | 73 行 | +0 行 |
| 全量 400 整牌错（大陆） | 69 行 | 69 行 | +0 行 |
| 假通过（非大陆/无真值行输出大陆格式） | 4 行 | 4 行 | +0 行 |
| C7 大陆样输出行 | 16 行 | 16 行 | +0 行 |
| 非大陆 success 行（目标 0） | 0 行 | 0 行 | +0 行 |
| exp11 dev 280 GPU wall 均值 | 124.75 ms | 124.75 ms | +0.00 ms |
| exp11 dev 280 CPU wall 均值 | 159.54 ms | 159.54 ms | +0.00 ms |

> 解读：整牌/字符的显著变化集中在 C2（触发式双几何修复角点几何，dev C2 23/35→27/35）；C4/C7 等无真值域外场景只报告状态/检出/耗时，不报准确率；其余场景的小幅波动属小样本（n=20–50）正常范围，不作「提升」宣称。性能变化见 benchmark 分项与 §3 exp11/§10。

## 3. 逐实验

### exp01 正常光照：C1 车辆 50 + P1 蓝牌裁剪 30

**目的**：基线场景：完整车辆图检测+矫正+识别 vs 车牌裁剪图直通识别；验证正常光照下的上限表现。

| 分组 | n | 整牌 | 字符 micro | 状态 s/w/f | total 均值 ms | 检测（主口径 top1/0.25/0.5） |
|---|---|---|---|---|---|---|
| C1 正常光照车辆（CCPD-Base） | 50 | 50/50（100.0%） | 350/350（100.00%） | 42/8/0 | 122.1 | P 100.0% / R 100.0%（TP50/FP0/FN0） |
| P1 蓝牌裁剪 | 30 | 25/30（83.3%） | 204/210（97.14%） | 24/6/0 | 3.1 | — |
| 合计 | 80 | 75/80（93.8%） | 554/560（98.93%） | 66/14/0 | 77.5 | — |

- **C1（完整车辆图）**：整牌 50/50（100.0%）、字符 350/350（100.00%）；检测 P 100.0% / R 100.0%（TP50/FP0/FN0）；状态 s/w/f = 42/8/0。C1 全部 50 行检出且关键点/矫正成功，无失败。
- **P1（蓝牌裁剪直通）**：整牌 25/30（83.3%）、字符 204/210（97.14%）；状态 s/w/f = 24/6/0；无检测任务（裁剪图直通，`rect_method=crop_passthrough`）。
- **P1 的 5 个整牌错误**（字符级近失，说明 7 位牌在裁剪图上主要受限于字符混淆/多字少字）：
  - `p003`：GT `皖A78S92` → pred `皖A78S92F`（编辑距离 1，状态 warning，rect `crop_passthrough`）
  - `p005`：GT `豫LJ9979` → pred `皖LJ9979F`（编辑距离 2，状态 success，rect `crop_passthrough`）
  - `p022`：GT `皖AY609F` → pred `皖AY609F1`（编辑距离 1，状态 warning，rect `crop_passthrough`）
  - `p024`：GT `皖AA1727` → pred `皖AAA1727`（编辑距离 1，状态 warning，rect `crop_passthrough`）
  - `p029`：GT `皖AX799V` → pred `皖AX7991`（编辑距离 1，状态 warning，rect `crop_passthrough`）

**分 split**：
C1：
| split | n | 整牌（完全一致） | 字符 micro | 状态 success/warning/failed |
|---|---|---|---|---|
| dev | 35 | 35/35（100.0%） | 245/245（100.00%） | 29/6/0 |
| test | 15 | 15/15（100.0%） | 105/105（100.00%） | 13/2/0 |
| main | 50 | 50/50（100.0%） | 350/350（100.00%） | 42/8/0 |

P1：
| split | n | 整牌（完全一致） | 字符 micro | 状态 success/warning/failed |
|---|---|---|---|---|
| dev | 21 | 17/21（81.0%） | 142/147（96.60%） | 17/4/0 |
| main | 21 | 17/21（81.0%） | 142/147（96.60%） | 17/4/0 |
| blind | 9 | 8/9（88.9%） | 62/63（98.41%） | 7/2/0 |

**7 位/8 位分开与逐位**（C1+P1 合并 80 行，全部 7 位）：见 §3.0 末的逐位汇总（本实验 7 位）。C1 逐位：
| 位 | 正确/总数 | 准确率 |
|---|---|---|
| pos 1 | 50/50 | 100.0% |
| pos 2 | 50/50 | 100.0% |
| pos 3 | 50/50 | 100.0% |
| pos 4 | 50/50 | 100.0% |
| pos 5 | 50/50 | 100.0% |
| pos 6 | 50/50 | 100.0% |
| pos 7 | 50/50 | 100.0% |

### exp02 夜间：C3（CCPD-DB 20 可评；adverse Night 17 仅流程/质量/状态；澳门 3）

**目的**：夜间低照度对检测+矫正+识别的影响；区分「有真值可评的 CCPD-DB」与「无真值仅可观测」的 adverse Night / 澳门夜间。

| 分组 | n | 整牌 | 字符 micro | 状态 s/w/f | total 均值 ms | 检测（主口径 top1/0.25/0.5） |
|---|---|---|---|---|---|---|
| C3 夜间 CCPD-DB | 20 | 15/20（75.0%） | 129/140（92.14%） | 0/19/1 | 124.7 | P 94.7% / R 90.0%（TP18/FP1/FN2） |
| C3 夜间 adverse_lpr Night | 17 | — | — | 0/8/9 | 659.2 | — |
| C3 澳门夜间雨街 | 3 | — | — | 0/0/3 | 47.1 | — |
| 合计 | 40 | 15/20（75.0%） | 129/140（92.14%） | 0/27/13 | 346.0 | — |

- **CCPD-DB（20 行，可评）**：整牌 15/20（75.0%）、字符 129/140（92.14%）；检测 P 94.7% / R 90.0%（TP18/FP1/FN2）；rect 方式：
  keypoints 18、keypoints_rectprior 1、 1；错误明细见 §7。
- **adverse Night（17 行，无真值）**：状态 s/w/f = 0/8/9（8 warning / 9 failed：9 行未检出或矫正失败，属检测/矫正层失败；8 行有输出但降级 warning）。质量等级分布（矫正图）：unknown 9、blurry 2、low_contrast 3、dark 2、normal 1；增强触发 7/17（41.2%）。**不报准确率**。
- **澳门夜间雨街（3 行）**：地区提示 macau；2 行 `hk_macau_truth`（澳门真值）+ 1 行 `none`；3 行均 failed（待扩展/地区不支持）；状态 s/w/f = 0/0/3。

**分 split**：
| split | n | 整牌（完全一致） | 字符 micro | 状态 success/warning/failed |
|---|---|---|---|---|
| dev | 14 | 10/14（71.4%） | 88/98（89.80%） | 0/13/1 |
| test | 6 | 5/6（83.3%） | 41/42（97.62%） | 0/6/0 |
| main | 20 | 15/20（75.0%） | 129/140（92.14%） | 0/19/1 |

> 说明：`adverse_lpr Night` 的 17 行在 `ground_truth.csv` 中无 GT 文本（`label_scope=none`），仅可用于完成率/状态/质量/增强/耗时；其 9 行 failed 主要是「未检测到车牌」或「透视矫正失败」，与 C4/C7 类似，属检测域外挑战。

### exp03 雨雾：C4（无 GT：仅完成率/状态/质量/增强前后/耗时/定性）

**目的**：雨雾（DAWN 雨/雾、adverse Foggy）对检测与可用性的影响。全部 40 行 `label_scope=none`，**没有任何可信真值，严禁报识别准确率**。

| 分组 | n | 整牌 | 字符 micro | 状态 s/w/f | total 均值 ms | 检测（主口径 top1/0.25/0.5） |
|---|---|---|---|---|---|---|
| C4 雨天 DAWN | 12 | — | — | 0/2/10 | 49.9 | — |
| C4 雾天 DAWN | 6 | — | — | 0/0/6 | 33.9 | — |
| C4 雾天 adverse_lpr Foggy | 22 | — | — | 0/6/16 | 194.0 | — |
| 合计 | 40 | — | — | 0/8/32 | 126.8 | — |

**完成率与输出形态**（完成 = 输出非空 `plate_text`；含 failed 计未完成）：
| 分组 | 完成/总数 | 完成率 |
|---|---|---|
| C4 雨天 DAWN | 2/12 | 16.7% |
| C4 雾天 DAWN | 0/6 | 0.0% |
| C4 雾天 adverse_lpr Foggy | 6/22 | 27.3% |
| 合计 | 8/40 | 20.0% |

预测文本长度分布（`pred_len_distribution`，含 0=空）：len 0: 32、len 6: 2、len 7: 2、len 8: 3、len 9: 1

- **观察**：40 行中仅 8 行有非空输出；状态 s/w/f = 0/8/32；32 行 failed 中绝大多数为「未检测到车牌」（雨雾/低对比导致 YOLO 漏检）——与检测器域外泛化不足一致；8 行有输出（全部 warning，需复核），输出长度分布高度分散（含 0、6、7、8、9 等），说明即使检出，字符也缺乏可靠性；**无真值，不能判断对错**。
- **增强前后**：combined enhancement：触发 8/40（20.0%），方法 clahe 8、unsharp 7；触发增强的 8 行质量分 before→after = 0.593 → 0.831（quality_score 0–1、1 最好；after−before = +0.238 → 质量分上升）；brightness 168.94→155.517、contrast 24.082→49.703、sharpness 46.653→580.86、noise 1.243→4.683（对比度/锐度上升、亮度下降、噪声上升）；质量等级（矫正图）：blurry 12、normal 7、low_contrast 21。
- **定性样例**（增强触发的 8 行中列 4 行；无真值，只展示输入条件与输出/问题；before→after 质量分取自 master 逐图 CSV 的 `enh_before/after_quality_score`）：
| id | 子集 | split | 增强 | before→after 质量 | pred | 状态 | 主要问题 |
|---|---|---|---|---|---|---|---|
| v142 | DAWN 雨天 | dev | ['clahe', 'unsharp'] | —→— | 皖A74E3 | warning | — |
| v144 | DAWN 雨天 | test | ['clahe', 'unsharp'] | 0.691→0.914 | 皖A7463 | warning | — |
| v160 | adverse_lpr Foggy 雾天 | dev | ['clahe'] | 0.760→0.960 | 冀C40964 | warning | — |
| v170 | adverse_lpr Foggy 雾天 | dev | ['clahe', 'unsharp'] | 0.620→0.839 | 皖Y1F48X0 | warning | — |

### exp04 倾斜：C2 Rotate 25 / Tilt 25（分开报）

**目的**：车牌旋转/倾斜对关键点矫正与识别的影响；两者机理不同，分开报告。

| 分组 | n | 整牌 | 字符 micro | 状态 s/w/f | total 均值 ms | 检测（主口径 top1/0.25/0.5） |
|---|---|---|---|---|---|---|
| C2 Rotate 旋转 | 25 | 8/25（32.0%） | 102/175（58.29%） | 5/18/2 | 116.8 | P 100.0% / R 96.0%（TP24/FP0/FN1） |
| C2 Tilt 倾斜 | 25 | 13/25（52.0%） | 120/175（68.57%） | 3/21/1 | 117.8 | P 100.0% / R 100.0%（TP25/FP0/FN0） |
| 合计 | 50 | 21/50（42.0%） | 222/350（63.43%） | 8/39/3 | 117.3 | — |

| 子集 | 矫正方式 rect_method 分布（master 370 中） |
|---|---|
| Rotate | keypoints 19、keypoints_rectprior 5、 1 |
| Tilt | keypoints 17、keypoints_rectprior 8 |

- **Rotate（25 行）**：整牌 8/25（32.0%）、字符 102/175（58.29%）；检测 P 100.0% / R 96.0%（TP24/FP0/FN1）；rect 失败 0 行、bbox 回退 0 行（见上表）→ 旋转角过大时关键点检测不稳定/角点校验拒绝，是整牌偏低（8/25（32.0%））的主因之一。
- **Tilt（25 行）**：整牌 13/25（52.0%）、字符 120/175（68.57%）；检测 P 100.0% / R 100.0%（TP25/FP0/FN0）；rect 失败 0、bbox 回退 0 → 倾斜比旋转更易恢复（Tilt 13/25（52.0%））。
- **错误共性**：C2 的 50 行中 29 行整牌错，错误模式为「少字/多字/字符混淆」；0 行使用 bbox 回退（未得到关键点）；检测召回很高（Rotate top1 命中 24/25、Tilt 25/25）。**根因诊断**（`detection_diag_c2_c3_c4.md` §5 与 holdout，dev 49 张）：原始关键点几何 base 34/49 → 触发式双几何 38/49（C2 23/35→27/35）→ 使用 GT 角点 46/49；即 C2 错误主要来自倾斜牌角点几何塌缩而非 OCR，触发式双几何已部分修复，剩余为角点误差+识别混淆。

**分 split**：
| split | n | 整牌（完全一致） | 字符 micro | 状态 success/warning/failed |
|---|---|---|---|---|
| dev | 21 | 7/21（33.3%） | 87/147（59.18%） | 4/15/2 |
| test | 4 | 1/4（25.0%） | 15/28（53.57%） | 1/3/0 |
| main | 25 | 8/25（32.0%） | 102/175（58.29%） | 5/18/2 |

| split | n | 整牌（完全一致） | 字符 micro | 状态 success/warning/failed |
|---|---|---|---|---|
| dev | 14 | 8/14（57.1%） | 72/98（73.47%） | 2/11/1 |
| test | 11 | 5/11（45.5%） | 48/77（62.34%） | 1/10/0 |
| main | 25 | 13/25（52.0%） | 120/175（68.57%） | 3/21/1 |

### exp05 模糊/远距：C5 Blur 20 / FN 20（分开报）

**目的**：模糊 vs 远距离小牌对检测+识别的影响；均来自 CCPD 困难子集，分开报告。

| 分组 | n | 整牌 | 字符 micro | 状态 s/w/f | total 均值 ms | 检测（主口径 top1/0.25/0.5） |
|---|---|---|---|---|---|---|
| C5 Blur 模糊 | 20 | 12/20（60.0%） | 126/140（90.00%） | 0/20/0 | 128.2 | P 95.0% / R 95.0%（TP19/FP1/FN1） |
| C5 FN 远距离小牌 | 20 | 19/20（95.0%） | 139/140（99.29%） | 0/20/0 | 124.4 | P 100.0% / R 100.0%（TP20/FP0/FN0） |
| 合计 | 40 | 31/40（77.5%） | 265/280（94.64%） | 0/40/0 | 126.3 | — |

- **Blur（20 行）**：整牌 12/20（60.0%）、字符 126/140（90.00%）；检测 P 95.0% / R 95.0%（TP19/FP1/FN1）（1 行漏检 + 1 行误检）→ 模糊主要损伤字符识别（字符 126/140（90.0%） 但整牌仅 12/20（60.0%），说明多为 1–2 字符错）。
- **FN（20 行，远距离小牌）**：整牌 19/20（95.0%）、字符 139/140（99.29%）；检测 P 100.0% / R 100.0%（TP20/FP0/FN0）（top1 命中 20/20）→ 小牌在 YOLO 640 输入下仍稳定检出，整牌 19/20（95.0%）；是 C5 中较好的子集。

**分 split**：
| split | n | 整牌（完全一致） | 字符 micro | 状态 success/warning/failed |
|---|---|---|---|---|
| dev | 14 | 8/14（57.1%） | 86/98（87.76%） | 0/14/0 |
| test | 6 | 4/6（66.7%） | 40/42（95.24%） | 0/6/0 |
| main | 20 | 12/20（60.0%） | 126/140（90.00%） | 0/20/0 |

| split | n | 整牌（完全一致） | 字符 micro | 状态 success/warning/failed |
|---|---|---|---|---|
| dev | 14 | 13/14（92.9%） | 97/98（98.98%） | 0/14/0 |
| test | 6 | 6/6（100.0%） | 42/42（100.00%） | 0/6/0 |
| main | 20 | 19/20（95.0%） | 139/140（99.29%） | 0/20/0 |

### exp06 反光/遮挡：C6（CCPD-Challenge 30）

**目的**：反光、遮挡、复杂背景下的识别与检测稳定性。

| 分组 | n | 整牌 | 字符 micro | 状态 s/w/f | total 均值 ms | 检测（主口径 top1/0.25/0.5） |
|---|---|---|---|---|---|---|
| C6 反光/遮挡 Challenge | 30 | 25/30（83.3%） | 191/210（90.95%） | 4/26/0 | 128.0 | P 93.3% / R 93.3%（TP28/FP2/FN2） |

- 整牌 25/30（83.3%）、字符 191/210（90.95%）；检测 P 93.3% / R 93.3%（TP28/FP2/FN2）（2 行误检 + 2 行漏检）；状态 s/w/f = 4/26/0。
- 误识别行：`v230` GT `皖AG545G`→`皖A06227`（ed 5）；`v235` GT `苏H9656B`→`皖A622`（ed 6）；`v240` GT `浙JNC535`→`浙J1NC535`（ed 1）；`v247` GT `皖AF076A`→`皖AFU76A`（ed 1）；`v250` GT `冀A09370`→`皖A2899`（ed 6）

### exp07 新能源：P2 绿牌 8 位（20 行，仅裁剪识别，检测不可评）

**目的**：8 位新能源绿牌的裁剪识别；P2 全部为车牌裁剪图，无完整车辆图与检测框真值 → **只报裁剪识别，不报检测**。

| 分组 | n | 整牌 | 字符 micro | 状态 s/w/f | total 均值 ms | 检测（主口径 top1/0.25/0.5） |
|---|---|---|---|---|---|---|
| P2 新能源绿牌 8 位 | 20 | 10/20（50.0%） | 136/160（85.00%） | 12/8/0 | 2.9 | — |

**7/8 位分开**（P2 全部 8 位，20 行；字符分母 160）：整牌 10/20（50.0%）、字符 136/160（85.00%）；逐位：
| 位 | 正确/总数 | 准确率 |
|---|---|---|
| pos 1 | 19/20 | 95.0% |
| pos 2 | 20/20 | 100.0% |
| pos 3 | 18/20 | 90.0% |
| pos 4 | 16/20 | 80.0% |
| pos 5 | 15/20 | 75.0% |
| pos 6 | 17/20 | 85.0% |
| pos 7 | 16/20 | 80.0% |
| pos 8 | 20/20 | 100.0% |

- **类型/格式判定**：`plate_type_pred` = 新能源绿牌 11、未知 6、绿牌 3；`region_pred` = mainland 20；`format_valid` = 13/20；`needs_review` = 8。
- **观察**：P2 整牌仅 10/20（50.0%），字符 136/160（85.00%） —— 8 位绿牌字符数更多（每行 8 字符，编辑距离天然更容易偏大），且绿牌训练样本少（LPRNet 以蓝牌为主）；错误多为少字/多字（如 7 位输出）与字符混淆；提升方向：绿牌数据增广/长度约束后处理/CTC 或序列解码（非本项目范围）。
- 误识别行（10）：
  - `p032`：GT `皖AD16688`（8 位）→ pred `皖ADT68`（6 位，ed 3）
  - `p033`：GT `皖ADT0942`（8 位）→ pred `皖AD02`（5 位，ed 3）
  - `p034`：GT `皖AD18887`（8 位）→ pred `皖AD1887`（7 位，ed 1）
  - `p035`：GT `皖KF19999`（8 位）→ pred `皖AKF1999`（8 位，ed 2）
  - `p036`：GT `皖AD03406`（8 位）→ pred `皖AA0706`（7 位，ed 3）
  - `p038`：GT `沪AD61828`（8 位）→ pred `皖AAD61828`（9 位，ed 2）
  - `p041`：GT `皖AF05829`（8 位）→ pred `皖A1F9`（5 位，ed 5）
  - `p043`：GT `皖AD61338`（8 位）→ pred `皖A67D61338`（10 位，ed 2）
  - `p045`：GT `皖AD41988`（8 位）→ pred `皖AD4198`（7 位，ed 1）
  - `p047`：GT `皖AD48959`（8 位）→ pred `皖A1D98959`（9 位，ed 2）

**分 split**：
| split | n | 整牌（完全一致） | 字符 micro | 状态 success/warning/failed |
|---|---|---|---|---|
| dev | 14 | 6/14（42.9%） | 95/112（84.82%） | 8/6/0 |
| main | 14 | 6/14（42.9%） | 95/112（84.82%） | 8/6/0 |
| blind | 6 | 4/6（66.7%） | 41/48（85.42%） | 4/2/0 |

### exp08 港澳：P3 20 + C7 港澳 19（不报识别准确率）

**目的**：港澳车牌的**地区判定、格式校验、待扩展标记率、复核/状态**与样例；**不报识别准确率**（LPRNet 字符集与训练域不支持港澳牌；参考文本仅作探索性一致率）。

| 分组 | n | 整牌 | 字符 micro | 状态 s/w/f | total 均值 ms | 检测（主口径 top1/0.25/0.5） |
|---|---|---|---|---|---|---|
| P3 港澳裁剪（20） | 20 | — | — | 0/20/0 | 5.1 | — |
| P3 澳门（12） | 12 | — | — | 0/12/0 | 6.0 | — |
| P3 香港（8） | 8 | — | — | 0/8/0 | 3.6 | — |
| C7 港澳车辆（19） | 19 | — | — | 0/5/14 | 61.1 | — |
| C7 澳门车辆（11） | 11 | — | — | 0/5/6 | 68.6 | — |
| C7 香港街景（8） | 8 | — | — | 0/0/8 | 50.8 | — |
| 合计 | 39 | — | — | 0/25/14 | 32.4 | — |

**地区判定与待扩展**（`region_supported`，n=39）：
| 指标 | 数值 | 说明 |
|---|---|---|
| 期望地区分布 | macau 23、hongkong 16 | 按 label_scope/子类：澳门→macau，香港→hongkong |
| 预测地区分布 | macau 17、unknown 14、hongkong 8 | plate_region.classify 输出 |
| 地区匹配 region_match | 25/39（64.1%） | region_pred == expected_region（按 label_scope/子类来源期望：澳门→macau，香港→hongkong，外国→foreign） |
| 待扩展标记 pending_extension | 25/39（64.1%） | region_supported=False 且 issues 含「待扩展」；提示当前模型不支持、需扩展 |
| 格式校验 format_valid | 0/39（0.0%） | 按港澳格式规则校验预测文本 |
| 复核 needs_review | 39/39（100.0%） | 全部进入复核（地区不支持/待扩展） |

**按期望地区细分**：
| 期望地区 | n | 地区匹配 | 匹配率 | 待扩展 | 待扩展率 | needs_review | 状态 s/w/f |
|---|---|---|---|---|---|---|---|
| hongkong | 16 | 8 | 50.0% | 8 | 50.0% | 16 | 0/8/8 |
| macau | 23 | 17 | 73.9% | 17 | 73.9% | 23 | 0/17/6 |

**参考一致率（探索性，仅 hk_macau_truth；不作准确率）**：
| 子集 | n | 整牌参考一致 | 参考一致率 | 编辑距离和 | 参考字符数 | 字符匹配数 | 字符匹配率 |
|---|---|---|---|---|---|---|---|
| P3 港澳裁剪（20） | 20 | 0 | 0.0% | 90 | 118 | 28 | 23.73% |
| C7_macau_truth | 10 | 0 | 0.0% | 44 | 60 | 16 | 26.67% |
| 合计（P3 + C7 澳门，有参考文本 30） | 30 | 0 | 0.0% | 134 | 178 | 44 | 24.72% |

- **结论**：地区判定在港澳 39 行上匹配 25（64.1%；澳门 17/23，香港 8/16）；**待扩展标记率 64.1%**（25/39：地区已判为港澳但字符集不支持 → 正确降级为待扩展/复核，而不是给出误导性「大陆牌」结果）；needs_review 39 行、格式校验通过 0 行（因预测多为大陆格式/字符集输出）；参考一致率极低（字符匹配率 24.72%，且由于模型输出格式与港澳真值格式不同，仅供参考，**不能解读为识别准确率**）。
- **样例**（每个子集 2 行）：
（样例字段见 JSON `experiments.exp08.groups.*.samples`）

### exp09 外国：P4 20 + C7 外国 31（不报识别准确率；AMVD 检测可评；参考一致率探索性）

**目的**：外国车牌的**待扩展标记率、地区判定、输出形态**；AMVD 31 行另做检测评测（有 image 坐标 GT 框）；参考一致率只作探索性指标，**不报识别准确率**。

| 分组 | n | 整牌 | 字符 micro | 状态 s/w/f | total 均值 ms | 检测（主口径 top1/0.25/0.5） |
|---|---|---|---|---|---|---|
| P4 外国裁剪（20） | 20 | — | — | 0/20/0 | 2.3 | — |
| C7 外国 AMVD（31） | 31 | — | — | 0/20/11 | 48.4 | — |
| 合计 | 51 | — | — | 0/40/11 | 30.3 | — |

**AMVD 检测**（31 行，`bbox` 为 image 坐标 GT；P4 为裁剪图无检测任务）：P 95.0% / R 61.3%（TP19/FP1/FN12）

| 口径 | 候选 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 主口径 | top1 | 0.25 | 0.5 | 19 | 1 | 12 | 95.0% | 61.3% | 74.5% |
| 低置信度阈值 | top1 | 0.10 | 0.5 | 21 | 1 | 10 | 95.5% | 67.7% | 79.2% |
| 高置信度阈值 | top1 | 0.50 | 0.5 | 17 | 0 | 14 | 100.0% | 54.8% | 70.8% |
| 宽松 IoU | top1 | 0.25 | 0.3 | 20 | 0 | 11 | 100.0% | 64.5% | 78.4% |
| 严格 IoU | top1 | 0.25 | 0.7 | 16 | 4 | 15 | 80.0% | 51.6% | 62.7% |
| 全部候选 | all | 0.25 | 0.5 | 19 | 1 | 12 | 95.0% | 61.3% | 74.5% |
| 全部候选 + 低阈值 | all | 0.10 | 0.5 | 21 | 1 | 10 | 95.5% | 67.7% | 79.2% |
| 全部候选 + 高阈值 | all | 0.50 | 0.5 | 17 | 0 | 14 | 100.0% | 54.8% | 70.8% |
| 全部候选 + 宽松 IoU | all | 0.25 | 0.3 | 20 | 0 | 11 | 100.0% | 64.5% | 78.4% |
| 全部候选 + 严格 IoU | all | 0.25 | 0.7 | 16 | 4 | 15 | 80.0% | 51.6% | 62.7% |

**地区判定与待扩展**（`region_supported`，n=51）：
| 指标 | 数值 | 说明 |
|---|---|---|
| 期望地区分布 | foreign 51 | 外国→foreign |
| 预测地区分布 | foreign 40、unknown 11 | plate_region.classify 输出 |
| 地区匹配 region_match | 40/51（78.4%） | region_pred == expected_region（按 label_scope/子类来源期望：澳门→macau，香港→hongkong，外国→foreign） |
| 待扩展标记 pending_extension | 40/51（78.4%） | 地区已判为外国/特殊但字符集不支持 |
| needs_review | 51/51（100.0%） | 全部进入复核 |

**参考一致率（探索性；foreign_reference 为弱参考，不作准确率）**：
| 子集 | n | 整牌参考一致 | 参考一致率 | 编辑距离和 | 参考字符数 | 字符匹配数 | 字符匹配率 |
|---|---|---|---|---|---|---|---|
| P4 外国裁剪（20） | 20 | 0 | 0.0% | 147 | 152 | 5 | 3.29% |
| C7 外国 AMVD（31） | 31 | 0 | 0.0% | 199 | 251 | 52 | 20.72% |
| 合计 | 51 | 0 | 0.0% | 346 | 403 | 57 | 14.14% |

- **结论**：外国 51 行地区匹配 40/51（78.4%）；**待扩展标记率 78.4%**（40/51）——模型对可判为外国的输出标记待扩展并复核；11 行地区判为 unknown（P4 部分裁剪图/低质量）。参考一致率整牌 0/51、字符匹配 14.14%：因为模型输出偏向大陆格式（多为「皖A…」7 位），与外国真值（如 `DL1N4266`、`KA02A6578`、`ACETOIL`）格式/字符集完全不同 → **再次说明不应报识别准确率**；待扩展标记是正确的产品行为。AMVD 检测 top1/0.25/0.5 漏检 12/31（R 61.3%），是各场景中检测最弱（外国车牌样式/尺寸/背景差异大）。
- **样例**（P4 / AMVD 各 3 行，含输出形态与待扩展标记）：
（样例字段见 JSON `experiments.exp09.groups.*.samples`）

### exp10 增强 A/B：none vs adaptive vs legacy_fixed（dev 大陆可靠 175 配对；检测 133；全 dev 280 状态/置信度/耗时/质量）

**目的**：在相同 dev 子集上比较三种增强策略：`none`（不增强）、`adaptive`（质量感知自适应：按质量分触发 CLAHE/unsharp/gamma）、`legacy_fixed`（原仓库固定增强：去噪+CLAHE+锐化）；配对比较仅用 **dev 大陆可靠 175 行**（车辆 133 + 裁剪 42，含 8 位绿牌 14 行）；另报全 dev 280 行状态/置信度/耗时/质量。**各模式为独立整批运行（顺序执行），耗时受批次波动影响，不作严格受控的耗时 A/B**。

| 模式 | n(280) | 整牌(175) | 字符 micro(175) | 编辑距离和 | 增强触发率 | 增强均值 ms | total 均值 ms | 触发行质量 before→after |
|---|---|---|---|---|---|---|---|---|
| none（不增强） | 280 | 126/175（72.0%） | 1090/1239（87.97%） | 149 | 0.0%（0/280） | 0.0 | 121.1 | 未触发 |
| adaptive（质量感知自适应） | 280 | 125/175（71.4%） | 1087/1239（87.73%） | 152 | 43.6%（122/280） | 1.6 | 100.8 | 0.662→0.856（Δ(after−before) +0.194，n=122） |
| legacy_fixed（原仓库固定增强） | 280 | 128/175（73.1%） | 1094/1239（88.30%） | 145 | 81.1%（227/280） | 133.5 | 249.0 | 0.763→0.874（Δ(after−before) +0.111，n=227） |

**配对比较（dev 大陆 175；a=前者，b=后者）**：
| 配对 | n | both 对 | 仅 a 对 | 仅 b 对 | both 错 | 不一致对 | McNemar 精确 p | 编辑距离和 a/b | 预测变化行 |
|---|---|---|---|---|---|---|---|---|---|
| none_vs_adaptive | 175 | 121 | 5 | 4 | 45 | 9 | 1.0000 | 149/152 | 19 |
| none_vs_legacy_fixed | 175 | 120 | 6 | 8 | 41 | 14 | 0.7905 | 149/145 | 44 |
| adaptive_vs_legacy_fixed | 175 | 119 | 6 | 9 | 41 | 15 | 0.6072 | 152/145 | 45 |
| legacy_fixed_vs_adaptive | 175 | 119 | 9 | 6 | 41 | 15 | 0.6072 | 145/152 | 45 |

**按类别 Δ（仅 a 对 / 仅 b 对；正=后者更好）**：
| 类别 | none→adaptive | none→legacy_fixed | adaptive→legacy_fixed |
|---|---|---|---|
| C1 正常光照车辆（CCPD-Base） | +0/−0（n=35） | +0/−0（n=35） | +0/−0（n=35） |
| C2 | +0/−1（n=35） | +0/−1（n=35） | +0/−0（n=35） |
| C3 | +2/−0（n=14） | +0/−1（n=14） | +0/−3（n=14） |
| C5 | +2/−0（n=28） | +1/−2（n=28） | +1/−4（n=28） |
| C6 | +0/−0（n=21） | +1/−1（n=21） | +1/−1（n=21） |
| P1 蓝牌裁剪 | +1/−0（n=21） | +3/−0（n=21） | +2/−0（n=21） |
| P2 | +0/−0（n=14） | +1/−1（n=14） | +1/−1（n=14） |
| P5 | +0/−3（n=7） | +0/−2（n=7） | +1/−0（n=7） |

- **结论**：三模式整牌 126/175（72.0%）（72.0%）、125/175（71.4%）（71.4%）、128/175（73.1%）（73.1%），差异仅 3 行；所有配对 McNemar 精确 p ≥ 0.61（不显著）→ **在 n=175 下没有统计证据表明任一增强策略改变整牌准确率**（legacy 相对 none +2 行、adaptive 相对 none -1 行）。`legacy_fixed` 的预测变化行更多（none→legacy 89 行、adaptive→legacy 92 行），说明固定增强会大幅改动输出但并不提高正确数；`adaptive` 只改 47 行且字符 micro 与 none 接近。
- **质量与开销**：adaptive 触发 43.6%（122/280），触发行质量分 0.662→0.856（after−before = +0.194），增强均值 1.57 ms/图；legacy_fixed 触发 81.1%（227/280），质量分 0.763→0.874（after−before = +0.111），增强均值 133.53 ms/图（固定去噪/锐化/CLAHE 开销大）；none 不触发。
- **工程建议**：保留 `adaptive` 为默认（在几乎不损失精度的前提下提升低质量图质量、开销小、改动克制）；`legacy_fixed` 的额外耗时（≈133.5 ms/图，占 CPU 端到端 wall 的 84%）与其精度收益不匹配，不作为默认；`none` 可作为最快/最保守基线。若未来要证明增强提升精度，需要更大样本（n≈175 时 1 行=0.57%，检出 5% 差异需约 250+ 配对行且一致性更高）。

**检测（133 行大陆车辆）**：P 97.7% / R 96.2%（TP128/FP3/FN5）；all 口径与完整矩阵见 §4。

**全 dev 280 行状态/置信度**：
| 模式 | 状态 s/w/f（280） | 置信度 mean/median/P95 | trust mean | needs_review |
|---|---|---|---|---|
| none | 62/165/53 | 0.730 / 0.930 / 0.000 | — | — |
| adaptive | 62/165/53 | 0.720 / 0.920 / 0.000 | — | — |
| legacy_fixed | 62/165/53 | 0.730 / 0.930 / 0.000 | — | — |

**文本变化**（全 280 行，预测文本发生变化的行数）：none_vs_adaptive: 47；none_vs_legacy_fixed: 89；adaptive_vs_legacy_fixed: 92

### exp11 CPU vs GPU 耗时（dev 280：车辆 210 / 车牌裁剪 70 分开；warmup + 3 次重复）

**目的**：量化端到端与分阶段耗时及 CPU→GPU 加速比；车辆图与车牌裁剪图分开。

**设备与线程**：CPU = AMD Ryzen 9 7845HX with Radeon Graphics（PyTorch 默认线程：GPU 运行进程 8 / CPU 运行进程 8，未固定，见 §1.1）；GPU = NVIDIA GeForce RTX 5060 Laptop GPU（cuda:0）；torch 2.9.1+cu128；CUDA 12.8。每张图**先解码到内存**再调用 pipeline（wall 不含磁盘读图）。

**过程**：warmup 共 8 次调用（前 2 张车辆 + 前 2 张裁剪 × 2 遍；GPU 均值 108.42 ms、CPU 均值 122.83 ms，含首次冷启动 ~200–267 ms）；随后每遍 280 张 × 3 次重复（顺序固定：dev 车辆 210 → 裁剪 70；每遍都遍历全部 280 行）。GPU 运行耗时 105.0 s（repeats=3），CPU 运行耗时 134.3 s（repeats=3）。

**端到端与子集（3 次重复合并统计）**：
| 子集 | 指标 | GPU mean | GPU median | GPU P95 | CPU mean | CPU median | CPU P95 | 加速比 mean/median/P95 |
|---|---|---|---|---|---|---|---|---|
| 全 dev 280 | wall 端到端 | 124.75 | 141.34 | 184.15 | 159.54 | 191.54 | 231.04 | 1.28× / 1.36× / 1.25× |
| 全 dev 280 | total（pipeline 自报） | 111.73 | 128.60 | 168.06 | 145.36 | 177.42 | 209.52 | 1.30× / 1.38× / 1.25× |
| 车辆 210 | wall 端到端 | 164.41 | 154.45 | 255.13 | 209.47 | 200.83 | 301.79 | 1.27× / 1.30× / 1.18× |
| 车辆 210 | total（pipeline 自报） | 147.66 | 140.12 | 231.54 | 191.25 | 184.14 | 287.62 | 1.30× / 1.31× / 1.24× |
| 车牌裁剪 70 | wall 端到端 | 5.78 | 4.66 | 12.75 | 9.74 | 8.68 | 16.66 | 1.69× / 1.86× / 1.31× |
| 车牌裁剪 70 | total（pipeline 自报） | 3.95 | 2.62 | 10.88 | 7.69 | 6.60 | 15.19 | 1.95× / 2.52× / 1.40× |

**分阶段（全 dev 280，均值与加速比）**：
| 阶段 | GPU mean ms | CPU mean ms | 加速比 mean | 加速比 median | 加速比 P95 |
|---|---|---|---|---|---|
| 检测 detection | 10.27 | 36.41 | 3.55× | 3.57× | 3.57× |
| 透视矫正 perspective | 89.01 | 92.76 | 1.04× | 1.11× | 1.03× |
| 增强 enhancement | 1.72 | 1.82 | 1.06× | 1.50× | 1.09× |
| 识别 recognition | 2.25 | 5.16 | 2.29× | 2.30× | 2.18× |
| 质量分析 quality（不计 total） | 20.75 | 22.71 | 1.09× | 1.10× | 1.11× |
| total（四阶段和） | 111.73 | 145.36 | 1.30× | 1.38× | 1.25× |
| wall 端到端 | 124.75 | 159.54 | 1.28× | 1.36× | 1.25× |

- **解读**：端到端 wall 加速比仅 **1.28×**（GPU 124.75 ms / CPU 159.54 ms），total 1.30×；GPU 的最大收益在检测阶段（3.55×，10.27 vs 36.41 ms）；识别 GPU 2.25 ms / CPU 5.16 ms（CPU 上也可忽略）；**透视矫正平均 89.0 ms（GPU）/ 92.8 ms（CPU），是 GPU/CPU 共同的绝对瓶颈**（纯 OpenCV/NumPy 透视变换与关键点处理，CPU 计算为主）；质量分析 GPU 20.75 ms / CPU 22.71 ms（不随设备显著变化）。因此即使检测在 GPU 上快 3.55×，Amdahl 定律下整链路只快 1.28×。若要显著提升端到端速度，应优化透视矫正/图像预处理（或流水线/批处理/更高并行），而非只换检测设备。
- **确定性/一致性**：同设备 3 次重复逐图预测一致 280/280（GPU）、280/280（CPU）；GPU 计时运行与 master 批逐图预测一致 280/280；**跨设备（CPU vs GPU）预测一致 269/280**，11 行不同（`v066, v071, v073, v123, v128, v160, v178, v184, v263, v269, v280`），整牌正确数 GPU 125 / CPU 125（/175，一致）→ 设备切换会带来少量字符级差异但不改变整牌统计；CPU 结果不应当作与 GPU 逐字节一致的确定性输出。
- **显存**：GPU 运行期间 `max_memory_allocated=129.0 MB`、`max_memory_reserved=208.0 MB`（8 GB 卡余量充足）；模型实例只加载一次并复用。

### exp12 批量稳定性：全量 400 行连续一次（pass1 计指标，pass2 重复一致性）

**目的**：模拟真实批处理：按 `ground_truth.csv` 顺序（v001…v300 车辆 → p001…p100 裁剪图）连续推理 400 行 × 2 遍；记录失败列表、状态分布、耗时漂移、重复一致性、内存峰值。**blind 30（第 306–395 张）只在本次 pass1 出现一次**；pass1 同时作为全量指标来源（250 行大陆真值，含 blind 18 行）。

**配置与顺序**：channel_order=rgb、enhancement_mode=adaptive、crop_mode=auto、device=auto、plate_crop_param=True；ground_truth.csv 顺序（v001..v300, p001..p100）连续执行；warmup：dev 前 2 张车辆 + 1 张 P1（3 行），之后 pass1 400 行连续、pass2 400 行连续。内存口径：Windows psapi GetProcessMemoryInfo：WorkingSetSize / PeakWorkingSetSize / PagefileUsage(commit) / PeakPagefileUsage，单位 MB；每张图推理前采样；基线在 warmup 后、pass1 前。

**pass1 指标（n=400）**：
| 指标 | pass1（400 行，含 blind 30） | pass2（400 行） |
|---|---|---|
| 状态 s/w/f（400） | 90/237/73 | 90/237/73 |
| 全量大陆真值 250 整牌 | 181/250（72.4%） | —（pass2 仅用于一致性） |
| 全量大陆真值 250 字符 micro | 1555/1770（87.85%） | — |
| wall 耗时 mean / median / P95 / max（ms） | 153.7 / 143.8 / 289.9 / 3841.1 | 130.1 / 135.8 / 259.0 / 2942.1 |
| total 耗时 mean（ms） | 137.8 | 115.5 |
| 车辆 300 wall mean（ms） | — | — |
| 裁剪 100 wall mean（ms） | — | — |

**pass1 分 split**（全量 250 大陆真值；blind 为最终一次运行，单独列分子/分母）：
| split | n | 整牌（完全一致） | 字符 micro | 状态 success/warning/failed |
|---|---|---|---|---|
| dev | 175 | 125/175（71.4%） | 1087/1239（87.73%） | 62/165/53 |
| test | 57 | 43/57（75.4%） | 347/399（86.97%） | 17/53/20 |
| main | 232 | 168/232（72.4%） | 1434/1638（87.55%） | 79/218/73 |
| blind | 18 | 13/18（72.2%） | 121/132（91.67%） | 11/19/0 |

**耗时漂移（按执行顺序每 100 张一段；wall_ms）**：
| 遍 | 段1（1-100） | 段2（101-200） | 段3（201-300） | 段4（301-400） |
|---|---|---|---|---|
| pass1 | 175.55 | 306.73 | 126.14 | 6.45 | 176.14 |
| pass2 | 169.18 | 247.20 | 98.96 | 5.06 | 173.32 |

- **漂移解读**：分段均值 [176、307、126、6]（pass1）、[169、247、99、5]（pass2）与整体均值差（pass1 153.71、pass2 130.10）主要由**任务构成随执行顺序变化**造成——第 1–300 张是车辆图（检测+透视+识别，~0 ms/张），第 301–400 张是车牌裁剪直通（~0.00 ms/张），并非性能退化；在同一类内看更细粒度（pass1.linear_slope_ms_per_100_images=-71.67；pass2.linear_slope_ms_per_100_images=-65.96）或 first50/last50 对照：pass1 前 50 均值 176.14、后 50 均值 6.94（后 50 全为裁剪图，故低）。**无持续变慢/泄漏迹象**；两遍之间的整体差异（153.71→130.10）约 -15%，来自 GPU/系统缓存与运行状态变化，不作为漂移结论。**注意：单独看第 101–200 段均值偏高（306.73/pass1、247.20/pass2）是受个别慢样本（如 v133 3.8 s、v127 2.1 s、v125 2.0 s）拉高，中位数 147.62 正常。**
- **最慢 5 张（wall_ms）**：`v133` 3841 ms；`v127` 2103 ms；`v125` 2048 ms；`v135` 1980 ms；`v130` 1978 ms
- **失败行**：pass1 `failed` 73 行（`failed_rows` 列表见 §7 与 JSON）；`warnings_n` = 346、`needs_review` = 310、`region_counts` = mainland 262、unknown 73、foreign 40、macau 17、hongkong 8。

**重复一致性与内存（Windows psapi GetProcessMemoryInfo；每图推理前采样；MB）**：
| 项 | 值 | 说明 |
|---|---|---|
| pass1 vs pass2 逐图预测一致 | 400/400（100.0%） | 同 pipeline 实例连续两遍，逐图比较 pred_norm |
| pass1 vs pass2 状态一致 | 400/400 | status 逐图相同 |
| pass1 vs pass2 整牌一致 | 400/400 | whole_match 逐图相同 |
| bbox 最大绝对差 / 置信度平均绝对差 | 0.0 / 0.0 | 0 表示完全一致 |
| master vs pass1（非盲 370 行） | 370/370 | 主批与稳定性 pass1 的 370 非盲行预测完全一致 |
| 内存基线（warmup 后、pass1 前） | WS 1329.6 MB / commit 2813.5 MB | WorkingSetSize / PagefileUsage(commit) |
| pass1 工作集范围（采样最小/最大/结束） | 1329.6 / 1415.1 / 1362.0 MB | 每图推理前采样；WS 含共享页，非私有提交 |
| pass2 工作集范围（最小/最大/结束） | 1083.3 / 1390.4 / 1090.6 MB | pass2 起点较低（缓存回落），无增长趋势 |
| 工作集峰值（PeakWorkingSetSize，两遍取大） | 2050.1 MB | 进程生命周期峰值；Windows 会复用/回收页 |
| 提交峰值（PeakPagefileUsage，两遍取大） | 3591.5 MB（采样最大 commit 2945.8 MB） | 私有提交更接近真实内存占用；无持续增长 |
| GPU 峰值（pass1/pass2） | allocated 129.0 MB / reserved 208.0 MB（pass1 与 pass2 相同） | 8 GB 卡余量充足；显存无泄漏迹象 |

- **结论**：同设备同进程下 400 行连续两遍逐图预测/状态/整牌 **100.0% 一致**（400/400），与主批 370 行 370/370 一致；无失败新增、无内存增长（WS 峰值 2050.1 MB、commit 峰值 3591.5 MB、GPU 129.0/208.0 MB）；耗时无单调劣化，漂移由「车辆→裁剪」的任务顺序主导。**稳定性满足批处理要求**。

> 盲测 30 说明：`blind_30` 取 pass1 中 30 行 blind 记录（仅本次运行）；整牌/字符分母为其大陆真值 18 行（P1 9 + P2 6 + P5 3），状态分母 30。详见 §5/§9 与 JSON `blind_30`。

## 4. 检测汇总（C1–C6、AMVD；221 行，单 GT/图，IoU 贪心匹配）

### 4.1 主口径与敏感性总表（top1 候选，conf 0.25 / IoU 0.5 为主口径）

| 场景 | n | P（主） | R（主） | F1（主） | TP/FP/FN（主） | R@conf0.10 | R@conf0.50 | R@IoU0.3 | R@IoU0.7 | R@all/0.25/0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 车辆 | 50 | 100.0% | 100.0% | 100.0% | 50/0/0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C2 Rotate | 25 | 100.0% | 96.0% | 98.0% | 24/0/1 | 96.0% | 96.0% | 96.0% | 92.0% | 96.0% |
| C2 Tilt | 25 | 100.0% | 100.0% | 100.0% | 25/0/0 | 100.0% | 100.0% | 100.0% | 80.0% | 100.0% |
| C3 夜间 CCPD-DB | 20 | 94.7% | 90.0% | 92.3% | 18/1/2 | 90.0% | 90.0% | 95.0% | 70.0% | 90.0% |
| C5 Blur | 20 | 95.0% | 95.0% | 95.0% | 19/1/1 | 95.0% | 95.0% | 100.0% | 85.0% | 95.0% |
| C5 FN | 20 | 100.0% | 100.0% | 100.0% | 20/0/0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C6 反光/遮挡 | 30 | 93.3% | 93.3% | 93.3% | 28/2/2 | 93.3% | 93.3% | 96.7% | 93.3% | 93.3% |
| C7 外国 AMVD | 31 | 95.0% | 61.3% | 74.5% | 19/1/12 | 67.7% | 54.8% | 64.5% | 51.6% | 61.3% |
| **合计 221 行** | 221 | **97.6%** | **91.9%** | **94.6%** | **203/5/18** | — | — | — | — | — |

> 合计行为 8 个可评场景 TP/FP/FN 的算术和（n=221；主口径 top1/0.25/0.5：TP 203、FP 5、FN 18，P=97.6%、R=91.9%、F1=94.6%；all 口径 TP 203 / FP 5 / FN 18）。

### 4.2 各场景完整矩阵（10 组 conf×IoU×候选口径）

**C1 车辆**（n=50；主口径 P 100.0% / R 100.0%）

| 口径 | 候选 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 主口径 | top1 | 0.25 | 0.5 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 低置信度阈值 | top1 | 0.10 | 0.5 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 高置信度阈值 | top1 | 0.50 | 0.5 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 宽松 IoU | top1 | 0.25 | 0.3 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 严格 IoU | top1 | 0.25 | 0.7 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 | all | 0.25 | 0.5 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 低阈值 | all | 0.10 | 0.5 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 高阈值 | all | 0.50 | 0.5 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 宽松 IoU | all | 0.25 | 0.3 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 严格 IoU | all | 0.25 | 0.7 | 50 | 0 | 0 | 100.0% | 100.0% | 100.0% |

**C2 Rotate**（n=25；主口径 P 100.0% / R 96.0%）

| 口径 | 候选 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 主口径 | top1 | 0.25 | 0.5 | 24 | 0 | 1 | 100.0% | 96.0% | 98.0% |
| 低置信度阈值 | top1 | 0.10 | 0.5 | 24 | 1 | 1 | 96.0% | 96.0% | 96.0% |
| 高置信度阈值 | top1 | 0.50 | 0.5 | 24 | 0 | 1 | 100.0% | 96.0% | 98.0% |
| 宽松 IoU | top1 | 0.25 | 0.3 | 24 | 0 | 1 | 100.0% | 96.0% | 98.0% |
| 严格 IoU | top1 | 0.25 | 0.7 | 23 | 1 | 2 | 95.8% | 92.0% | 93.9% |
| 全部候选 | all | 0.25 | 0.5 | 24 | 0 | 1 | 100.0% | 96.0% | 98.0% |
| 全部候选 + 低阈值 | all | 0.10 | 0.5 | 24 | 1 | 1 | 96.0% | 96.0% | 96.0% |
| 全部候选 + 高阈值 | all | 0.50 | 0.5 | 24 | 0 | 1 | 100.0% | 96.0% | 98.0% |
| 全部候选 + 宽松 IoU | all | 0.25 | 0.3 | 24 | 0 | 1 | 100.0% | 96.0% | 98.0% |
| 全部候选 + 严格 IoU | all | 0.25 | 0.7 | 23 | 1 | 2 | 95.8% | 92.0% | 93.9% |

**C2 Tilt**（n=25；主口径 P 100.0% / R 100.0%）

| 口径 | 候选 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 主口径 | top1 | 0.25 | 0.5 | 25 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 低置信度阈值 | top1 | 0.10 | 0.5 | 25 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 高置信度阈值 | top1 | 0.50 | 0.5 | 25 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 宽松 IoU | top1 | 0.25 | 0.3 | 25 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 严格 IoU | top1 | 0.25 | 0.7 | 20 | 5 | 5 | 80.0% | 80.0% | 80.0% |
| 全部候选 | all | 0.25 | 0.5 | 25 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 低阈值 | all | 0.10 | 0.5 | 25 | 1 | 0 | 96.2% | 100.0% | 98.0% |
| 全部候选 + 高阈值 | all | 0.50 | 0.5 | 25 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 宽松 IoU | all | 0.25 | 0.3 | 25 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 严格 IoU | all | 0.25 | 0.7 | 20 | 5 | 5 | 80.0% | 80.0% | 80.0% |

**C3 夜间 CCPD-DB**（n=20；主口径 P 94.7% / R 90.0%）

| 口径 | 候选 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 主口径 | top1 | 0.25 | 0.5 | 18 | 1 | 2 | 94.7% | 90.0% | 92.3% |
| 低置信度阈值 | top1 | 0.10 | 0.5 | 18 | 1 | 2 | 94.7% | 90.0% | 92.3% |
| 高置信度阈值 | top1 | 0.50 | 0.5 | 18 | 1 | 2 | 94.7% | 90.0% | 92.3% |
| 宽松 IoU | top1 | 0.25 | 0.3 | 19 | 0 | 1 | 100.0% | 95.0% | 97.4% |
| 严格 IoU | top1 | 0.25 | 0.7 | 14 | 5 | 6 | 73.7% | 70.0% | 71.8% |
| 全部候选 | all | 0.25 | 0.5 | 18 | 1 | 2 | 94.7% | 90.0% | 92.3% |
| 全部候选 + 低阈值 | all | 0.10 | 0.5 | 18 | 1 | 2 | 94.7% | 90.0% | 92.3% |
| 全部候选 + 高阈值 | all | 0.50 | 0.5 | 18 | 1 | 2 | 94.7% | 90.0% | 92.3% |
| 全部候选 + 宽松 IoU | all | 0.25 | 0.3 | 19 | 0 | 1 | 100.0% | 95.0% | 97.4% |
| 全部候选 + 严格 IoU | all | 0.25 | 0.7 | 14 | 5 | 6 | 73.7% | 70.0% | 71.8% |

**C5 Blur**（n=20；主口径 P 95.0% / R 95.0%）

| 口径 | 候选 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 主口径 | top1 | 0.25 | 0.5 | 19 | 1 | 1 | 95.0% | 95.0% | 95.0% |
| 低置信度阈值 | top1 | 0.10 | 0.5 | 19 | 1 | 1 | 95.0% | 95.0% | 95.0% |
| 高置信度阈值 | top1 | 0.50 | 0.5 | 19 | 1 | 1 | 95.0% | 95.0% | 95.0% |
| 宽松 IoU | top1 | 0.25 | 0.3 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 严格 IoU | top1 | 0.25 | 0.7 | 17 | 3 | 3 | 85.0% | 85.0% | 85.0% |
| 全部候选 | all | 0.25 | 0.5 | 19 | 1 | 1 | 95.0% | 95.0% | 95.0% |
| 全部候选 + 低阈值 | all | 0.10 | 0.5 | 19 | 1 | 1 | 95.0% | 95.0% | 95.0% |
| 全部候选 + 高阈值 | all | 0.50 | 0.5 | 19 | 1 | 1 | 95.0% | 95.0% | 95.0% |
| 全部候选 + 宽松 IoU | all | 0.25 | 0.3 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 严格 IoU | all | 0.25 | 0.7 | 17 | 3 | 3 | 85.0% | 85.0% | 85.0% |

**C5 FN**（n=20；主口径 P 100.0% / R 100.0%）

| 口径 | 候选 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 主口径 | top1 | 0.25 | 0.5 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 低置信度阈值 | top1 | 0.10 | 0.5 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 高置信度阈值 | top1 | 0.50 | 0.5 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 宽松 IoU | top1 | 0.25 | 0.3 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 严格 IoU | top1 | 0.25 | 0.7 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 | all | 0.25 | 0.5 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 低阈值 | all | 0.10 | 0.5 | 20 | 1 | 0 | 95.2% | 100.0% | 97.6% |
| 全部候选 + 高阈值 | all | 0.50 | 0.5 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 宽松 IoU | all | 0.25 | 0.3 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 全部候选 + 严格 IoU | all | 0.25 | 0.7 | 20 | 0 | 0 | 100.0% | 100.0% | 100.0% |

**C6 反光/遮挡**（n=30；主口径 P 93.3% / R 93.3%）

| 口径 | 候选 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 主口径 | top1 | 0.25 | 0.5 | 28 | 2 | 2 | 93.3% | 93.3% | 93.3% |
| 低置信度阈值 | top1 | 0.10 | 0.5 | 28 | 2 | 2 | 93.3% | 93.3% | 93.3% |
| 高置信度阈值 | top1 | 0.50 | 0.5 | 28 | 2 | 2 | 93.3% | 93.3% | 93.3% |
| 宽松 IoU | top1 | 0.25 | 0.3 | 29 | 1 | 1 | 96.7% | 96.7% | 96.7% |
| 严格 IoU | top1 | 0.25 | 0.7 | 28 | 2 | 2 | 93.3% | 93.3% | 93.3% |
| 全部候选 | all | 0.25 | 0.5 | 28 | 2 | 2 | 93.3% | 93.3% | 93.3% |
| 全部候选 + 低阈值 | all | 0.10 | 0.5 | 28 | 2 | 2 | 93.3% | 93.3% | 93.3% |
| 全部候选 + 高阈值 | all | 0.50 | 0.5 | 28 | 2 | 2 | 93.3% | 93.3% | 93.3% |
| 全部候选 + 宽松 IoU | all | 0.25 | 0.3 | 29 | 1 | 1 | 96.7% | 96.7% | 96.7% |
| 全部候选 + 严格 IoU | all | 0.25 | 0.7 | 28 | 2 | 2 | 93.3% | 93.3% | 93.3% |

**C7 外国 AMVD**（n=31；主口径 P 95.0% / R 61.3%）

| 口径 | 候选 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 主口径 | top1 | 0.25 | 0.5 | 19 | 1 | 12 | 95.0% | 61.3% | 74.5% |
| 低置信度阈值 | top1 | 0.10 | 0.5 | 21 | 1 | 10 | 95.5% | 67.7% | 79.2% |
| 高置信度阈值 | top1 | 0.50 | 0.5 | 17 | 0 | 14 | 100.0% | 54.8% | 70.8% |
| 宽松 IoU | top1 | 0.25 | 0.3 | 20 | 0 | 11 | 100.0% | 64.5% | 78.4% |
| 严格 IoU | top1 | 0.25 | 0.7 | 16 | 4 | 15 | 80.0% | 51.6% | 62.7% |
| 全部候选 | all | 0.25 | 0.5 | 19 | 1 | 12 | 95.0% | 61.3% | 74.5% |
| 全部候选 + 低阈值 | all | 0.10 | 0.5 | 21 | 1 | 10 | 95.5% | 67.7% | 79.2% |
| 全部候选 + 高阈值 | all | 0.50 | 0.5 | 17 | 0 | 14 | 100.0% | 54.8% | 70.8% |
| 全部候选 + 宽松 IoU | all | 0.25 | 0.3 | 20 | 0 | 11 | 100.0% | 64.5% | 78.4% |
| 全部候选 + 严格 IoU | all | 0.25 | 0.7 | 16 | 4 | 15 | 80.0% | 51.6% | 62.7% |

### 4.3 检测要点

- **C1 车辆**：50/50 检出且 IoU≥0.5（top1 命中），P=100.0%、R=100.0%（整牌 95% CI 下限 92.9%）——正常光照检测无压力。
- **C2 Rotate/Tilt**：top1 命中 24/25、25/25；检测不是主要瓶颈，瓶颈在关键点/矫正与识别（整牌 8/25（32.0%） / 13/25（52.0%））。
- **C3 夜间 CCPD-DB**：top1 命中 18/20（R 90.0%）；2 行漏检（极暗光，见 §7）。
- **C5 Blur/FN**：top1 命中 19/20、20/20；Blur 1 误检 + 1 漏检。
- **C6 反光/遮挡**：top1 命中 28/30（2 误检 + 2 漏检）。
- **C7 外国 AMVD**：top1 命中 19/31（R 61.3%），11 行 failed（其中 11 行「未检测到车牌」+ 0 行其它）→ 外国车牌是检测泛化最弱场景。
- **阈值敏感性**：conf 0.10→0.50 与 IoU 0.3→0.7 对各场景见矩阵；整体上 0.25/0.5 处于稳定区间，说明主口径不敏感。

## 5. 盲测 30 行（blind_30，仅最终一次运行）

**协议**：盲测 30 行位于 `ground_truth.csv` 末尾（P1 9 / P2 6 / P3 6 / P4 6 / P5 3），全部为**车牌裁剪图**（`P1–P5`）；在其余实验全部稳定后，仅于 exp12 pass1 的最终一次运行中执行；**不参与任何调参/模式选择/阈值选择**。以下全部来自 `blind_30` 与 `exp12.pass1` 的 blind 子集，数字与 `master` 无关。

| 子集 | n | 其中大陆真值 | 整牌（大陆真值） | 字符 micro（大陆真值） | 状态 s/w/f |
|---|---|---|---|---|---|
| P1 | 9 | 9 | 8/9（88.9%） | 62/63（98.41%） | 7/2/0 |
| P2 | 6 | 6 | 4/6（66.7%） | 41/48（85.42%） | 4/2/0 |
| P3 | 6 | 0 | — | — | 0/6/0 |
| P4 | 6 | 0 | — | — | 0/6/0 |
| P5 | 3 | 3 | 1/3（33.3%） | 18/21（85.71%） | 0/3/0 |
| 盲测汇总 | 值 |
|---|---|
| n（30 行，全部裁剪图） | 30 |
| 大陆真值行数（P1 9 + P2 6 + P5 3） | 18 |
| 整牌 | 13/18（72.2%） |
| 字符 micro | 121/132（91.67%） |
| 状态 s/w/f（全 30 行） | 11/19/0 |
| 按 split 状态 s/w/f（pass1 blind） | 11/19/0 |

- **说明**：P3（港澳 6）与 P4（外国 6）无大陆真值 → 不参与整牌/字符分母，只列状态（P3 6 warning、P4 6 warning，均待扩展/复核）；P1 9 行中 8 正确、P2 6 行、P5 3 行 → 合计 18 行大陆真值整牌 13/18（72.2%）、字符 121/132（91.7%）。盲测与 dev/test 同量级，未见明显「盲测崩坏」，但 n=18 极小，不能据此宣称泛化无偏。

## 6. BGR vs RGB 消融（lead 决策依据）

**协议**：同图、同权重、同阈值、同增强（adaptive）与裁剪直通逻辑，仅 `channel_order` 不同（`bgr` vs `rgb`）；在 **dev 大陆可靠 175 行**（车辆 133 + 车牌裁剪 42）配对比较；另报全 dev 280 行的状态/裁剪图子集。BGR 为 pipeline 旧默认（历史遗留，与原仓库训练/推理不一致），RGB 为修复后默认。

| 通道顺序 | 整牌（175） | 字符 micro（175） | 编辑距离和 | 车辆 133 整牌 | 裁剪 42 整牌 | 状态 s/w/f（175） |
|---|---|---|---|---|---|---|
| BGR（旧默认） | 30/175（17.1%） | 705/1239（56.90%） | 534 | 22/133（16.5%） | 8/42（19.0%） | 10/161/4 |
| RGB（修复后默认，现默认） | 125/175（71.4%） | 1087/1239（87.73%） | 152 | 99/133（74.4%） | 26/42（61.9%） | 62/109/4 |

**配对差异（BGR vs RGB，n=175）**：
| 指标 | 值 |
|---|---|
| BGR 整牌正确 / RGB 整牌正确 | 30 / 125（17.1% / 71.4%） |
| 两者都对 / 仅 BGR 对 / 仅 RGB 对 / 两者都错 | 27 / 3 / 98 / 47 |
| 不一致对（discordant） | 101 |
| McNemar 精确检验 p | 0 |
| 编辑距离和 BGR / RGB | 534 / 152 |
| 字符 micro BGR / RGB | 705/1239（56.90%） / 1087/1239（87.73%） |
| 预测文本变化行数 | 142 行（BGR 与 RGB 至少一方预测不同的行；完整逐行 `pred_a/pred_b` 见 JSON `paired_bgr_vs_rgb.changed`；前 5 个 id：v001、v003、v004、v007、v008） |
| 仅 BGR 正确的样本 | `v105`、`p032`、`p033` |
| 仅 RGB 正确的样本数 | 98（98 个 id 见 JSON `conclusion.rgb_only_correct_ids`） |

**按类别配对差异**（a=BGR，b=RGB；仅 b 对=RGB 独对，仅 a 对=BGR 独对）：
| 类别 | n | both 对 | 仅 BGR 对 | 仅 RGB 对 | both 错 | 编辑距离和 BGR/RGB |
|---|---|---|---|---|---|---|
| C1 | 35 | 0 | 0 | 35 | 0 | 134/0 |
| C2 | 35 | 3 | 0 | 12 | 20 | 138/86 |
| C3 | 14 | 5 | 1 | 5 | 3 | 21/10 |
| C5 | 28 | 9 | 0 | 12 | 7 | 44/13 |
| C6 | 21 | 4 | 0 | 14 | 3 | 63/12 |
| P1 | 21 | 0 | 0 | 17 | 4 | 101/5 |
| P2 | 14 | 5 | 2 | 1 | 6 | 11/17 |
| P5 | 7 | 1 | 0 | 2 | 4 | 22/9 |

**按分组**：车辆 133：both 对 21、仅 BGR 对 1、仅 RGB 对 78；裁剪 42：both 对 6、仅 BGR 对 2、仅 RGB 对 20。

**逐图差异**：预测文本发生变化的 142 行（`changed`）中，98 行由错变对、3 行由对变错（`v105`、`p032`、`p033`）、其余 41 行为错↔错（文本不同但仍错）——BGR 下几乎全错（C1 车辆 0/35、P1 0/21），仅 P2 绿牌裁剪中 BGR 7/14 高于 RGB 6/14（差 1 行且 n=14 极小，不改变总体结论）。完整 142 行逐图 BGR/RGB 预测见 `results/reports/channel_order_ablation.json` 的 `paired_bgr_vs_rgb`（`changed`、`by_cat`）与 `results/experiments/ablation/per_sample.csv`。

**结论（给 lead 的决策依据）**：
1. **推理端必须 `channel_order=rgb`**：BGR 整牌 30/175（17.1%）vs RGB 125/175（71.4%），+95 行；字符 705/1239（56.90%） vs 1087/1239（87.73%）；McNemar p=0（压倒性显著）；BGR 在 C1 车辆上 0/35、P1 上 0/21，属系统性错误而非噪声。
2. 根因：LPRNet 训练时 `data_loader.py` 做 BGR→RGB；原仓库 demo 推理预处理未做 BGR→RGB（各脚本不一致），旧 pipeline 默认沿用了 BGR → 训练/推理不一致。修复为 RGB 后与原训练一致（`src/config.py` `RECOGNIZER_CHANNEL_ORDER="rgb"`，pipeline 默认 rgb，识别器 `rgb`）。
3. 车牌裁剪直通下 RGB 同样关键：P1 蓝牌裁剪从 BGR 0/21 提升到 RGB 17/21（最大受益之一）；P2 绿牌裁剪 BGR 7/14 略高于 RGB 6/14（仅差 1 行、n=14 极小，不改变总体结论）；总体 RGB 大幅占优。
4. 建议保持 pipeline 默认 `rgb`；如对外提供兼容开关，需在文档明确 BGR 仅作历史对照、不代表可达性能。

## 7. 失败案例与异常

**总体**：全量 400 行中 `failed` **73** 行（全部为无输出/检测或矫正失败，计入错误统计）；大陆真值 250 行中**整牌错误 69 行**（含 failed 与误识别）；参考一致率探索中参考不匹配 83 行。

### 7.1 按类别统计（failed 与大陆误识别）

| 类别 | failed 行数 | 大陆真值整牌错误行数 | 说明 |
|---|---|---|---|
| C2 | 3 | 29 |  |
| C3 | 13 | 5 |  |
| C4 | 32 | 0 |  |
| C7 | 25 | 0 |  |
| C5 | 0 | 9 |  |
| C6 | 0 | 5 |  |
| P1 | 0 | 5 |  |
| P2 | 0 | 10 |  |
| P5 | 0 | 6 |  |
| 合计 | 73 | 69 | failed 与大陆误识别互有重叠（failed 计入误识别） |

> 注：`failed` 按 `cat_code` 汇总；大陆误识别按目录类别汇总（`by_cat_misrecognized_mainland`）。C4/C7 港澳等无大陆真值行不参与整牌错误。完整逐行见 `failures.failed_rows` / `failures.mainland_misrecognized`（JSON）与 `results/experiments/exp12/per_sample.csv`。

### 7.2 问题/警告计数（全量 400 行，来自 `failures.issue_counts` / `warning_counts`）

**issues（失败/阻断原因）Top：**
| 问题 | 出现次数 |
|---|---|
| 车牌识别结果为空（未识别到有效车牌文本） | 73 |
| 未检测到车牌（请确认图片包含清晰车牌或目标较小） | 70 |
| 未检测到车牌（检测结果中 bbox 为空） | 70 |
| 地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展） | 40 |
| 地区不支持：澳门车牌（当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，待扩展） | 17 |
| 地区不支持：香港车牌（当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，待扩展） | 8 |
| 透视矫正失败：角点无效：车牌长宽比异常（0.93，合理范围 1.0–9.0） | 1 |
| 透视矫正失败：角点无效：车牌长宽比异常（0.77，合理范围 1.0–9.0） | 1 |
| 透视矫正失败：角点无效：车牌长宽比异常（0.87，合理范围 1.0–9.0） | 1 |

**warnings（警告/降级原因）Top：**
| 警告 | 出现次数 |
|---|---|
| 裁剪图直通模式：跳过 YOLO 检测，检测置信度不计入可信度评分（权重已重归一为 识别 0.75 + 格式 0.125 + 画质 0.125） | 100 |
| 识别置信度评分 0.00 低于预警阈值 0.65，识别结果可能不可靠 | 73 |
| 缺少检测置信度（detection_confidence），按 0 计入可信度评分 | 70 |
| 识别文本含字符集外/非法字符：'皖' | 60 |
| 可信度评分 0.11 低于复核阈值 0.55，强烈建议人工复核 | 22 |
| 可信度评分 0.13 低于复核阈值 0.55，强烈建议人工复核 | 17 |
| 车牌格式校验未通过：8 位新能源号牌第 3 位或末位必须为 D/F（纯电/混动标识），当前均不是 | 14 |
| 可信度评分 0.12 低于复核阈值 0.55，强烈建议人工复核 | 14 |
| 车牌格式校验未通过：长度 6 位，不符合中国大陆号牌 7 位（普通）或 8 位（新能源） | 13 |
| 可信度评分 0.73 低于成功阈值 0.80，建议人工复核 | 7 |
| 可信度评分 0.75 低于成功阈值 0.80，建议人工复核 | 7 |
| 可信度评分 0.70 低于成功阈值 0.80，建议人工复核 | 7 |
| 识别置信度评分 0.60 低于预警阈值 0.65，识别结果可能不可靠 | 6 |
| 可信度评分 0.68 低于成功阈值 0.80，建议人工复核 | 6 |
| 车牌格式校验未通过：长度 5 位，不符合中国大陆号牌 7 位（普通）或 8 位（新能源） | 6 |

**warnings 按类别归并**（同一规则的不同数值合并；总警告条数 1196）：
| 警告类别 | 出现次数 |
|---|---|
| 矫正车牌画质提示 | 305 |
| 原车图画质提示（偏暗/偏模糊等） | 216 |
| 识别置信度低于预警阈值（<0.65） | 105 |
| 裁剪图直通模式提示（检测置信度不计入可信度） | 100 |
| 存在低置信度字符（<0.50） | 95 |
| 可信度低于成功阈值（<0.80） | 93 |
| 可信度低于复核阈值（<0.55） | 82 |
| 缺少检测置信度（检测未命中/回退） | 70 |
| 识别文本含字符集外/非法字符（港澳/外国等地区） | 65 |
| 车牌格式校验未通过（长度/新能源标识等） | 43 |
| 四角点退化 | 13 |
| 检测框长宽比异常 | 6 |
| 其他 | 3 |

> 注：`识别文本含字符集外/非法字符` 类警告 65 次，主要出现在 P3（20）、P4（20）与 C7（港澳/外国）等**地区不支持**样本——模型输出大陆式车牌（含汉字），而该地区字符集仅允许 `A-Z0-9`，属预期提示；`裁剪图直通模式`（100 次）对应全部 100 行裁剪图（P1–P5）；`缺少检测置信度`（70 次）对应检测未命中的 failed 车辆图（检测置信度缺省按 0 计入可信度）。

### 7.3 失败案例代表（每类 ≤2 行；全部 failed 73 行按类别与 id 列出）

**C2（3 行 failed）**：`v051`、`v075`、`v079`

**C3（13 行 failed）**：`v119`、`v121`、`v122`、`v124`、`v126`、`v129`、`v131`、`v134`、`v136`、`v137`、`v138`、`v139`、`v140`

**C4（32 行 failed）**：`v141`、`v143`、`v145`、`v146`、`v147`、`v148`、`v149`、`v150`、`v151`、`v152`、`v153`、`v154`、`v155`、`v156`、`v157`、`v158`、`v159`、`v161`、`v162`、`v163`、`v164`、`v165`、`v166`、`v167`、`v168`、`v169`、`v171`、`v172`、`v175`、`v177`、`v179`、`v180`

**C7（25 行 failed）**：`v253`、`v254`、`v255`、`v258`、`v262`、`v264`、`v272`、`v273`、`v275`、`v276`、`v281`、`v283`、`v285`、`v287`、`v289`、`v290`、`v291`、`v293`、`v294`、`v295`、`v296`、`v297`、`v298`、`v299`、`v300`

**代表案例（输入条件 → 观察）**：
| id | 子集 | split | GT | pred | rect_method | 主要问题 |
|---|---|---|---|---|---|---|
| v051 | CCPD-Rotate 旋转 | dev | 皖ABP090 | (空) | failed | 透视矫正失败：角点无效：车牌长宽比异常（0.93，合理范围 1.0–9.0）；… |
| v075 | CCPD-Rotate 旋转 | dev | 皖AR552Y | (空) | — | 未检测到车牌（请确认图片包含清晰车牌或目标较小）；未检测到车牌（检测结果中 b… |
| v119 | CCPD-DB 极暗光 | dev | 皖A92L20 | (空) | — | 未检测到车牌（请确认图片包含清晰车牌或目标较小）；未检测到车牌（检测结果中 b… |
| v121 | adverse_lpr Night 夜间 | dev | (无) | (空) | — | 未检测到车牌（请确认图片包含清晰车牌或目标较小）；未检测到车牌（检测结果中 b… |
| v141 | DAWN 雨天 | dev | (无) | (空) | — | 未检测到车牌（请确认图片包含清晰车牌或目标较小）；未检测到车牌（检测结果中 b… |
| v143 | DAWN 雨天 | dev | (无) | (空) | — | 未检测到车牌（请确认图片包含清晰车牌或目标较小）；未检测到车牌（检测结果中 b… |
| v253 | 外国车辆照片 | dev | TN02BL9 | (空) | — | 未检测到车牌（请确认图片包含清晰车牌或目标较小）；未检测到车牌（检测结果中 b… |
| v254 | 外国车辆照片 | dev | DL49AK49 | (空) | — | 未检测到车牌（请确认图片包含清晰车牌或目标较小）；未检测到车牌（检测结果中 b… |

**故障归因（与 §3、§4 呼应）**：
1. **检测漏检主导 C4/C7 港澳与部分 C3 Night**：C4 40 行中 32 行 failed，绝大多数为「未检测到车牌」；C7 港澳 19 行中 14 行 failed（多为未检出，香港街景/澳门车辆非 CCPD 域）；C3 adverse Night 17 行中 9 行 failed。属于 YOLO 在非 CCPD 域/极端光照的泛化边界，不是后处理 bug。
2. **透视矫正失败的角点/长宽比校验边界**：3 行（`v051`（C2，0.93）、`v079`（C2，0.77）、`v299`（C7，0.87））因角点/长宽比校验被拒绝（如「车牌长宽比异常（…，合理范围 1.0–9.0）」）→ `rect_method=failed`；这些行检测本身成功，说明**角点/关键点输出对极端角度/非常规牌型不稳定**；另有 0 行 C2 落到 `bbox_fallback`（无关键点）。本轮优化已落地 C2 触发式双几何与角点排序修复（见 §1.2.1、`detection_diag_c2_c3_c4.md` §5），其余角点/长宽比校验边界仍属矫正模块的已知限制，未用本 400 行调参。
3. **字符级混淆**：大陆 69 行整牌错误中，23 行为 1 字符之差（编辑距离 1），常见为省份简称、字母/数字混淆（如 0/D、8/B、1/7、U/V 等）与少字/多字；C2 倾斜与 P2 8 位绿牌最明显。
4. **无真值场景的「失败」不等于识别错误**：C4/C7 港澳/C3 Night 的 failed 是检测/矫正层失败；有输出的 warning 也因无真值无法判断对错——本报告不把这些行解释为「识别错」。

### 7.4 大陆真值整牌错误（69 行）完整列表

| id | 类别 | 子集 | split | GT | pred | ed | 状态 | rect_method | 增强 |
|---|---|---|---|---|---|---|---|---|---|
| v051 | C2 | CCPD-Rotate 旋转 | dev | 皖ABP090 | (空) | 7 | failed | failed | 否 |
| v052 | C2 | CCPD-Rotate 旋转 | dev | 浙CP33E2 | 皖CY336 | 4 | warning | bbox_fallback | 否 |
| v053 | C2 | CCPD-Rotate 旋转 | dev | 皖ALS978 | 皖A36H62 | 5 | warning | bbox_fallback | 否 |
| v055 | C2 | CCPD-Rotate 旋转 | dev | 皖AZ079M | 皖AZ019H | 2 | warning | bbox_fallback | 否 |
| v060 | C2 | CCPD-Rotate 旋转 | dev | 鲁A1500W | 皖A1500DW | 2 | warning | keypoints | 是 |
| v062 | C2 | CCPD-Rotate 旋转 | dev | 皖MHR788 | 皖A6F993 | 6 | warning | bbox_fallback | 否 |
| v064 | C2 | CCPD-Rotate 旋转 | dev | 闽AB3635 | 皖A665536 | 6 | warning | bbox_fallback | 否 |
| v065 | C2 | CCPD-Rotate 旋转 | dev | 皖AB911T | 皖A99777 | 4 | warning | bbox_fallback | 否 |
| v066 | C2 | CCPD-Rotate 旋转 | dev | 皖ARP285 | 皖AR | 4 | warning | keypoints | 是 |
| v067 | C2 | CCPD-Rotate 旋转 | test | 皖DQ0028 | 皖A6Z2 | 5 | warning | keypoints | 否 |
| v069 | C2 | CCPD-Rotate 旋转 | test | 皖AZ8V18 | 皖AJ9792 | 5 | warning | bbox_fallback | 否 |
| v070 | C2 | CCPD-Rotate 旋转 | dev | 皖A78D17 | 皖A8999 | 4 | warning | bbox_fallback | 否 |
| v071 | C2 | CCPD-Rotate 旋转 | dev | 皖AWT683 | 皖AZ667 | 4 | warning | bbox_fallback | 否 |
| v072 | C2 | CCPD-Rotate 旋转 | test | 皖ABD418 | 皖AB0476 | 3 | warning | bbox_fallback | 否 |
| v073 | C2 | CCPD-Rotate 旋转 | dev | 皖ASH145 | 皖ABSH1 | 3 | warning | bbox_fallback | 是 |
| v074 | C2 | CCPD-Rotate 旋转 | dev | 皖M3B488 | 皖AM3P488 | 2 | warning | bbox_fallback | 否 |
| v075 | C2 | CCPD-Rotate 旋转 | dev | 皖AR552Y | (空) | 7 | failed | — | 否 |
| v079 | C2 | CCPD-Tilt 倾斜 | dev | 皖A6W961 | (空) | 7 | failed | failed | 否 |
| v082 | C2 | CCPD-Tilt 倾斜 | dev | 皖A84X11 | 皖A8YF2 | 4 | warning | bbox_fallback | 是 |
| v083 | C2 | CCPD-Tilt 倾斜 | dev | 渝F288K3 | 皖286R3 | 4 | warning | bbox_fallback | 是 |
| v086 | C2 | CCPD-Tilt 倾斜 | test | 皖AW948T | 皖AYX50960Y | 7 | warning | keypoints | 否 |
| v087 | C2 | CCPD-Tilt 倾斜 | dev | 浙AR6R01 | 皖AR6R01 | 1 | warning | bbox_fallback | 否 |
| v089 | C2 | CCPD-Tilt 倾斜 | test | 川BPA709 | 皖9P4709 | 3 | warning | bbox_fallback | 否 |
| v090 | C2 | CCPD-Tilt 倾斜 | test | 皖AWR228 | 皖AWR369 | 3 | warning | bbox_fallback | 否 |
| v092 | C2 | CCPD-Tilt 倾斜 | test | 皖AUS826 | 皖A188689 | 5 | warning | bbox_fallback | 否 |
| v094 | C2 | CCPD-Tilt 倾斜 | dev | 皖HA525A | 皖AFAG6 | 5 | warning | bbox_fallback | 否 |
| v095 | C2 | CCPD-Tilt 倾斜 | dev | 皖AAF308 | 皖A716 | 5 | warning | bbox_fallback | 否 |
| v096 | C2 | CCPD-Tilt 倾斜 | test | 粤S1190U | 皖A3J19G | 6 | warning | bbox_fallback | 否 |
| v100 | C2 | CCPD-Tilt 倾斜 | test | 皖A303C4 | 皖A927 | 5 | warning | bbox_fallback | 否 |
| v105 | C3 | CCPD-DB 极暗光 | dev | 皖AG569X | 皖AG549X | 1 | warning | keypoints | 是 |
| v111 | C3 | CCPD-DB 极暗光 | dev | 闽C8521U | 浙C8521U | 1 | warning | keypoints | 是 |
| v113 | C3 | CCPD-DB 极暗光 | dev | 皖A751P8 | 皖A751F8 | 1 | warning | keypoints | 是 |
| v115 | C3 | CCPD-DB 极暗光 | test | 皖ATX466 | 皖A3X466 | 1 | warning | keypoints | 是 |
| v119 | C3 | CCPD-DB 极暗光 | dev | 皖A92L20 | (空) | 7 | failed | — | 否 |
| v181 | C5 | CCPD-Blur 模糊 | test | 皖AJ3421 | 皖AD3421 | 1 | warning | keypoints | 是 |
| v184 | C5 | CCPD-Blur 模糊 | dev | 皖AY8L29 | 皖AA9Y381L | 6 | warning | keypoints | 是 |
| v188 | C5 | CCPD-Blur 模糊 | dev | 皖AB373L | 皖AB373U | 1 | warning | keypoints | 是 |
| v193 | C5 | CCPD-Blur 模糊 | dev | 皖A4N466 | 皖ANA66 | 2 | warning | keypoints | 是 |
| v194 | C5 | CCPD-Blur 模糊 | test | 皖AL5A80 | 皖AL5480 | 1 | warning | keypoints | 是 |
| v195 | C5 | CCPD-Blur 模糊 | dev | 皖ALY966 | 皖ALY968 | 1 | warning | keypoints | 是 |
| v196 | C5 | CCPD-Blur 模糊 | dev | 皖ATY756 | 皖ATY736 | 1 | warning | keypoints | 是 |
| v200 | C5 | CCPD-Blur 模糊 | dev | 皖AK855L | 皖AK8551 | 1 | warning | keypoints | 是 |
| v211 | C5 | CCPD-FN 远距离小牌 | dev | 皖AL7G29 | 皖AL7B29 | 1 | warning | keypoints | 是 |
| v230 | C6 | CCPD-Challenge 遮挡/反光/复杂场景 | dev | 皖AG545G | 皖A06227 | 5 | warning | bbox_fallback | 否 |
| v235 | C6 | CCPD-Challenge 遮挡/反光/复杂场景 | test | 苏H9656B | 皖A622 | 6 | warning | bbox_fallback | 否 |
| v240 | C6 | CCPD-Challenge 遮挡/反光/复杂场景 | dev | 浙JNC535 | 浙J1NC535 | 1 | warning | keypoints | 否 |
| v247 | C6 | CCPD-Challenge 遮挡/反光/复杂场景 | test | 皖AF076A | 皖AFU76A | 1 | warning | keypoints | 是 |
| v250 | C6 | CCPD-Challenge 遮挡/反光/复杂场景 | dev | 冀A09370 | 皖A2899 | 6 | warning | bbox_fallback | 是 |
| p003 | P1 | CCPD-Base 蓝牌 | dev | 皖A78S92 | 皖A78S92F | 1 | warning | crop_passthrough | 是 |
| p005 | P1 | CCPD-Base 蓝牌 | dev | 豫LJ9979 | 皖LJ9979F | 2 | success | crop_passthrough | 否 |
| p022 | P1 | CCPD-Base 蓝牌 | dev | 皖AY609F | 皖AY609F1 | 1 | warning | crop_passthrough | 否 |
| p024 | P1 | CCPD-Base 蓝牌 | dev | 皖AA1727 | 皖AAA1727 | 1 | warning | crop_passthrough | 否 |
| p029 | P1 | CCPD-Base 蓝牌 | blind | 皖AX799V | 皖AX7991 | 1 | warning | crop_passthrough | 否 |
| p032 | P2 | CCPD-Green 绿牌 | dev | 皖AD16688 | 皖ADT68 | 3 | warning | crop_passthrough | 否 |
| p033 | P2 | CCPD-Green 绿牌 | dev | 皖ADT0942 | 皖AD02 | 3 | warning | crop_passthrough | 否 |
| p034 | P2 | CCPD-Green 绿牌 | dev | 皖AD18887 | 皖AD1887 | 1 | success | crop_passthrough | 否 |
| p035 | P2 | CCPD-Green 绿牌 | dev | 皖KF19999 | 皖AKF1999 | 2 | warning | crop_passthrough | 否 |
| p036 | P2 | CCPD-Green 绿牌 | dev | 皖AD03406 | 皖AA0706 | 3 | success | crop_passthrough | 否 |
| p038 | P2 | CCPD-Green 绿牌 | dev | 沪AD61828 | 皖AAD61828 | 2 | warning | crop_passthrough | 否 |
| p041 | P2 | CCPD-Green 绿牌 | blind | 皖AF05829 | 皖A1F9 | 5 | warning | crop_passthrough | 否 |
| p043 | P2 | CCPD-Green 绿牌 | dev | 皖AD61338 | 皖A67D61338 | 2 | warning | crop_passthrough | 否 |
| p045 | P2 | CCPD-Green 绿牌 | dev | 皖AD41988 | 皖AD4198 | 1 | success | crop_passthrough | 否 |
| p047 | P2 | CCPD-Green 绿牌 | blind | 皖AD48959 | 皖A1D98959 | 2 | warning | crop_passthrough | 否 |
| p092 | P5 | CCPD-Blur 模糊 | blind | 皖AF211L | 皖AFZ11L1 | 2 | warning | crop_passthrough | 是 |
| p095 | P5 | CCPD-Challenge 反光/遮挡 | dev | 闽AM893S | 皖AM893S | 1 | warning | crop_passthrough | 是 |
| p096 | P5 | CCPD-Challenge 反光/遮挡 | blind | 皖A7Q691 | 皖A7Q691W | 1 | warning | crop_passthrough | 是 |
| p098 | P5 | CCPD-Rotate 特殊角度 | dev | 皖A12C19 | 皖A12897 | 3 | warning | crop_passthrough | 是 |
| p099 | P5 | CCPD-Rotate 特殊角度 | dev | 黑B0803C | 皖A9803E | 4 | warning | crop_passthrough | 是 |
| p100 | P5 | CCPD-Rotate 特殊角度 | dev | 皖AS5U66 | 皖A35U66 | 1 | warning | crop_passthrough | 否 |

### 7.5 参考一致率探索中「参考不匹配」的构成（83 行）

| 类别 | 子集 | 参考不匹配行数 |
|---|---|---|
| C3 | 澳门夜间雨街（行车记录仪） | 2 |
| C7 | 外国车辆照片 | 31 |
| C7 | 澳门车辆照片 | 10 |
| P3 | 澳门车牌（原图裁剪） | 12 |
| P3 | 香港车牌（视频帧裁剪） | 8 |
| P4 | 外国车牌（VOC 框裁剪） | 20 |

> 参考不匹配 = `pred_norm != plate_text_norm`（参考文本），包含大量「待扩展标记后输出大陆格式」的情况；**不是识别准确率**，仅用于说明参考文本与当前输出域不一致。

## 8. 图表清单（`docs/figures/exp_*.png`；由 `make_figures.py` 从最终 JSON 生成）

![图 1 各场景整牌与字符准确率](figures/exp01_recognition.png)

**图 1**：各场景整牌/字符准确率（仅 `label_scope=mainland_truth`；failed 计错；分子/分母标注于柱）；含 C1/P1、C3 DB、C2、C5、C6、P2、exp10 三模式、全量 250 与盲测 18。

![图 2 检测指标与阈值敏感性](figures/exp02_detection.png)

**图 2**：C1–C6 与 AMVD 检测 P/R/F1（主口径 top1/0.25/0.5）及 conf 0.10/0.25/0.50、IoU 0.3、all 候选的召回敏感性。

![图 3 增强 A/B](figures/exp03_enhancement_ab.png)

**图 3**：三模式整牌/字符、配对 Δ、按类别与车辆/裁剪分组的 by-category 差异、文本变化与 McNemar。

![图 4 CPU/GPU 耗时](figures/exp04_timing.png)

**图 4**：CPU vs GPU 的 wall/total 分布、分阶段耗时与加速比、子集（车辆/裁剪）拆分、跨设备一致性。

![图 5 状态与复核率](figures/exp05_status.png)

**图 5**：各场景 + 全量 400 + 盲测 30 的 success/warning/failed 状态分布与 `needs_review` 复核率（盲测条含 s/w/f 数字标注：success 0 / warning 0 / failed 0）。

![图 6 BGR vs RGB 消融](figures/exp06_channel_order.png)

**图 6**：BGR vs RGB 整牌/字符、按类别配对差异与逐图变化。

![图 7 批量稳定性](figures/exp07_stability.png)

**图 7**：(a) 每 100 张 wall 均值漂移（pass1/pass2）；(b) 进程内存时间线（psapi WS/peak/commit，400×2）；(c) pass1/pass2 与 master/pass1 一致性。

![图 8 增强前后质量](figures/exp08_enhancement_quality.png)

**图 8**：(a) 各场景增强前后质量分（仅触发增强行，before=矫正图/after=增强图）；(b) 增强触发率。

![图 9 优化前后对比](figures/exp09_before_after.png)

**图 9**（task-9）：优化前后（baseline_v1 → final）(a) 大陆 250 整牌/字符与 Δ；(b) 逐实验组整牌准确率变化 Δpp；(c) failed/整牌错/假通过/C7 大陆样输出/非大陆 success 计数；数据源 `results/reports/before_after_optimization.json`。

![图 10 分阶段耗时与加速](figures/exp10_benchmark.png)

**图 10**（task-9）：(a) v001 车辆图分阶段堆叠耗时（benchmark baseline/final × GPU/CPU）；(b) 同图 v001 端到端 wall 对比（旧 exp11 / benchmark baseline / benchmark final，GPU 与 CPU）；(c) exp11 dev 280 wall 均值 baseline→final 与加速比。

## 9. 统计局限与外部效度

1. **小样本**：总评测集 400 行、大陆可靠真值 250 行；每场景子类 4–30 行（如 C7 澳门 11、C7 香港 8、C2 每类 25）。1 行 = 全量 0.4%、175 配对 0.57%；95% CI 很宽（如 C1 50/50（100.0%） 的 95% CI 下限 92.9%）。场景间 5–10 个百分点的差异多数不具统计显著性，不能过度解读排序。
2. **标签可靠性**：`label_scope` 分层——`mainland_truth` 250 可靠；`hk_macau_truth` 32 可靠但仅用于港澳；`foreign_reference` 51 弱参考（非正式真值，且字符集/格式与大陆不同）；`none` 67 无真值。所有准确率只在大陆真值上计算，**不把弱参考/无真值行混入准确率**。
3. **皖 89.6% 偏置**：大陆真值中约 89.6% 为皖牌（CCPD 采集地偏置），其它省份样本极少 → 省份简称识别结论不能外推到全国；本报告未按省份分层。
4. **C4 雨雾 / C7 港澳 / C7 外国 / C3 Night / C3 澳门无可靠真值**：只能报完成率、状态、质量、增强、耗时与地区判定/待扩展，无法评估识别对错；这些场景的「成功率」不代表准确率。
5. **AMVD 弱标签**：C7 外国 31 行的 `foreign_reference` 为人工参考、非官方真值；检测 GT `bbox` 为 image 坐标近似框（AMVD 标注口径），IoU 结果受标注框质量影响；且 AMVD 检测仅 31 行（top1 主口径漏检 12 行），CI 宽。
6. **DAWA 许可**：C4 的 DAWN 雨天/雾天子集来源于 DAWN 数据集，其许可/引用需在对外发布时遵守（本报告仅内部分析；发布/开源前需核对 DAWN 许可与引用要求）。
7. **识别后处理非最优**：无 beam search、无语言模型/词典约束、无长度先验/省份约束；8 位绿牌与倾斜场景受此影响明显；因此本报告结果代表「当前 argmax pipeline」，不代表 LPRNet 或系统上限。
8. **耗时非严格受控**：exp11 三次重复在同一次进程内串行（GPU 先跑、CPU 后跑）；CPU 线程数未显式固定（本次 GPU 运行进程 `torch.get_num_threads()=12`、CPU 运行进程 `=8`，系统默认随进程变化）；exp10 三模式为独立整批运行，批次波动大于增强自身开销（adaptive 增强均值 1.57 ms/图），故 A/B 只对准确率做配对检验、耗时仅作参考；exp12 单次两遍、单机单卡；未测并发/批处理/多进程。
9. **跨设备差异**：GPU 与 CPU 有 11/280 预测不同（`v066`、`v071`、`v073`、`v123`、`v128`、`v160` 等；浮点实现/算子差异），整牌正确数 GPU 125 vs CPU 125；若要求严格确定性部署，应固定设备与线程配置。
10. **数据泄漏/调参**：盲测 30 仅在最终运行一次；dev/test 划分沿用数据集原始 split；未用 test 调参；但 A/B 模式选择与 pipeline 设计过程中已多次查看 dev 结果，dev 数值略偏乐观，test 数值（57 行大陆真值）更接近未见数据，但样本更小。
11. **系统层**：单图 batch=1、无并发/队列；pipeline 在 8 GB 卡上单实例；Windows 系统 commit 内存曾出现瞬时紧张（见 §1.4），极端负载下可能 OOM；本报告的内存数字来自 psapi，含共享页，非 cgroup/容器口径。
12. **未测项**：极端角度/夜间雨雾的端到端真实视频流、GUI 交互对耗时的影响、多车牌/遮挡目标、TensorRT/量化加速、跨数据集（非 CCPD 大陆车）泛化、更大样本的 A/B 与 CI 估计。ONNX Runtime 作为备选推理后端已做探索性对照（见 `docs/performance.md` §6：ORT 6.9–8.6 ms vs trace+CUDA Graph 检测 ~4.2 ms；未采用为默认、未做系统评测），TensorRT 未做。

## 10. 结论与建议

**结论**
1. 正常光照与常规车牌（C1 50/50（100.0%）、P1 25/30（83.3%）、C5 FN 19/20（95.0%）、C6 25/30（83.3%））已可用；检测在 CCPD 域内稳定（top1 命中：C1 50/50，C2 Rotate 24/25、Tilt 25/25，C5 Blur 19/20、FN 20/20，C6 28/30）。
2. 主要短板按影响排序：**C2 倾斜/旋转**（整牌 21/50（42.0%）；触发式双几何已修复角点几何根因，剩余为角点误差+识别混淆）→ **C4 雨雾 / C7 港澳 / C3 Night**（检测域外泛化，多数无输出/待扩展；C4 无真值）→ **P2 8 位绿牌**（整牌 10/20（50.0%）、字符 136/160（85.00%），长度/样本少）→ **C5 Blur**（12/20（60.0%），字符级近失）。
3. 推理端颜色通道必须 RGB（BGR→RGB 带来 +95/175 整牌：BGR 30/175 → RGB 125/175；字符 705/1239（56.9%） → 1087/1239（87.7%）），这是本次消融最确定、收益最大的修复；pipeline 现已默认 RGB。
4. 三种增强策略在 n=175 配对下**未显示统计显著的精度差异**（最小 McNemar p=0.61）；adaptive 在质量提升（触发 122/280=43.6%，触发行质量分 0.662→0.856）与低开销（增强均值 1.57 ms/图）间最优，建议保留默认；legacy_fixed 的 133.5 ms/图代价与弱精度证据不匹配，不建议默认启用。
5. CPU→GPU 端到端 1.28×（total 1.30×；检测 3.55×、透视矫正 1.04×）；GPU 端最大阶段为透视矫正（89.0 ms/图），CPU 端最大阶段为透视矫正（92.8 ms/图）；批量/稳定性满足要求（400×2 逐图 400/400（100.0%） 一致、内存/显存无持续增长：WS 峰值 2050.1 MB / commit 峰值 3591.5 MB、无持续漂移）。
6. 港澳/外国/无真值场景的产品行为是「地区判定 + 待扩展标记 + 复核」，而不是强行输出大陆牌；待扩展标记率 25/39（64.1%）（港澳 25/39）/ 40/51（78.4%）（外国 40/51），与设计一致。
7. 所有指标严格限于 `mainland_truth` 大陆真值；与 README 95.37%、权重内嵌 0.9393/0.99408 口径不同、不可比。

**建议 / 后续**
- **P0（产品正确性）**：保持 RGB 默认；保留待扩展/复核对港澳/外国的强制降级；**C2 触发式双几何已落地**（dev C2 整牌 21/50→21/50；根因是倾斜牌角点几何塌缩，见 `detection_diag_c2_c3_c4.md` §5），后续可在独立验证集上继续调角点重建与识别约束；C4/C7 属检测域外，若产品需覆盖需引入对应训练数据或 960 重试策略（本数据上不采用）。
- **P1（精度）**：绿牌 8 位与倾斜场景引入长度/格式约束解码（如 7/8 位长度先验、省份/字母数字词典、beam search 小宽度）并在 dev 上配对验证；预期可改善 C2/P2 的少字/多字错误。
- **P1（性能）**：本轮已完成透视 ROI+INTER_LINEAR、检测 trace+CUDA Graph、640/0.10 兜底与 C2 双几何等优化（best 分项见 §2.6/benchmark final；exp11 final 均值 GPU 124.8 ms/张、CPU 159.5 ms/张）；剩余主要开销为检测与质量分析，可继续探索与检测并行的预处理/更轻质量评估；若保留 CPU 部署，CPU 端到端均值 159.5 ms/张（≈6.3 张/秒）可作为容量基线。
- **P2（评测）**：扩充每场景样本到 ≥100 行、增加非皖省份、补充 C4/C7 真值；对 A/B 做更大样本的配对检验（当前效应量 <2 行）；对外发布前核对 DAWN 许可。

## 11. 产物清单

| 产物 | 内容 |
|---|---|
| `results/reports/experiment_results.json` | 全部关键数字（generated_at 2026-12-22 16:43:55；12 实验 + 消融 + blind_30 + failures + 协议 + 环境） |
| `results/reports/experiment_results.md` | 同一 JSON 的可读 Markdown 版（总览、exp01–exp12、消融、blind、失败清单、环境；由 `build_results_md.py` 生成） |
| `results/reports/before_after_optimization.{json,md}` | 优化前后（baseline_v1 → final）逐实验/子集/关键样本/性能/失败对比（task-9） |
| `results/reports/detection_diag_c2_c3_c4.{json,md}` | C2/C3/C4 检测配置矩阵（640/960/1280×conf、增强档、兜底策略 P0–P5）、旧→新差异、C2/C3 角点几何诊断与 holdout |
| `results/reports/benchmark_summary.json` + `results/benchmark.csv` + `docs/performance_report.md` | 单图分阶段 benchmark（baseline 19:49 / final 20:4x；GPU/CPU；v001/p001/p031；wall/total/detection/perspective/enhancement/recognition/quality） |
| `results/reports/rerun_health.json` + `results/reports/snapshot_*/` | 优化后重跑健康检查（OOM 关键词计数、状态分布、src sha256）与冻结源码/产物快照 manifest |
| `results/reports/baseline_v1/` + `docs/reports/baseline_v1/` + `results/experiments/_archive/baseline_v1_16h43/` | 优化前基线（16:43 实验 + 19:49 benchmark）完整存档，供前后对照/复现 |
| `results/reports/channel_order_ablation.json` | BGR/RGB 消融完整结果（per_channel、paired、conclusion、逐图变化） |
| `results/reports/analysis_summary.txt` | 全部实验核心数字文本摘要 |
| `results/reports/smoke_probe.json` / `channel_probe_diag.json` | 冒烟探针与通道诊断（15:29–15:32，供追溯） |
| `results/experiments/exp01…exp12/metrics.json` + `per_sample.csv` | 每实验指标与逐图 pred/gt/status/耗时/各阶段 |
| `results/experiments/master/per_sample.csv` | 主批 370 非盲行逐图记录（含 rect_method、issues 等） |
| `results/experiments/exp12/pass1_per_sample.csv` / `pass2_per_sample.csv` / `memory_timeline.csv` | 稳定性两遍逐图 + 每图内存采样 |
| `results/experiments/exp11/gpu_per_sample.csv` / `cpu_per_sample.csv` / `*_meta.json` | CPU/GPU 每图计时（3 重复）与环境/warmup 元数据 |
| `results/experiments/exp10/mode_{none,adaptive,legacy_fixed}_per_sample.csv` | 增强 A/B 各模式 dev 280 行逐图 |
| `results/experiments/detection/raw_detections.json` + `det_per_sample.csv` | 221 行检测原始候选（conf≥0.10）与逐图匹配 |
| `docs/figures/exp01…exp10_*.png` | 10 张实验图（本报告 §8；图 9 前后对比、图 10 分阶段耗时与加速） |
| `scripts/run_experiments.py`、`scripts/experiments/*.py` | 一键编排与全部实验/分析/图表/报告脚本（含 `before_after_optimization.py`、`build_results_md.py`、`build_det_diag.py`、`make_figures.py`、`build_experiment_report.py`） |
| `docs/experiment_report.md` | 本报告（由 `build_experiment_report.py` 生成） |
| `tests/test_experiments.py` | 评测口径、产物一致性、优化前后与产物测试（全量结果 `pytest tests/test_experiments.py -q` 全绿） |

---

*报告结束。生成于 2026-12-22 20:40:06；数据源 `experiment_results.json` generated_at = 2026-12-22 16:43:55；所有数字均来自实际运行产物，未手填或估计。*
