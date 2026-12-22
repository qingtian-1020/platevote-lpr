# 实验协议（Experiment Protocol）

> 适用项目：**基于 YOLOv11-Pose 与 LPRNet 的多场景智能车牌识别系统**
>
> 本文定义 12 项实验（exp01–exp12）、通道消融与检测阶段评估的**数据口径、指标定义、运行配置、执行顺序与产物位置**，是 `docs/experiments.md`、`docs/performance.md` 与 `results/reports/experiment_results.json` 中每一个数字的「测量说明书」。
>
> 口径以实际代码为准：`scripts/experiments/eval_lib.py`（指标与记录构造）、`scripts/experiments/run_batch.py`（主批/消融/exp10）、`scripts/experiments/run_timing.py`（exp11）、`scripts/experiments/run_stability.py`（exp12）、`scripts/experiments/detection_pass.py`（检测阶段单独评估）、`scripts/experiments/analysis.py`（汇总与 JSON 生成）。
>
> 最后核对：2026-12-22 15:55（与 `analysis.py` 写入 `protocol` 字段一致）。

---

## 1. 实验目标与边界

1. **回答的问题**：在固定权重（原仓库 YOLOv11-Pose + LPRNet，未重新训练）、固定默认配置下，本系统在 12 类场景（正常、倾斜、夜间、雨雾、模糊/远距、反光/遮挡、绿牌、港澳、外国）上的整牌与字符识别表现、三态校验与人工复核触发情况、增强 A/B 效果、通道顺序（BGR/RGB）敏感性、CPU/GPU 耗时与批量稳定性。
2. **不回答的问题**：不训练/不微调模型，不比较不同检测或识别网络结构，不声称「全场景通用准确率」；港澳/外国场景不报识别准确率（见 §2.4）；雨雾（C4）无真值，只统计检测与结构化输出覆盖；8 位绿牌只有裁剪图（P2），不验证车辆图检测。
3. **三套指标口径严格分开**（详见 `docs/repository_analysis.md` §8）：原仓库 README 自述 95.37%（未复现）、权重内嵌元数据/训练配置口径、**本项目实测口径（本文 + `docs/experiments.md`）**。报告中出现的准确率若未说明口径，一律指本项目实测。

---

## 2. 数据口径

### 2.1 唯一真值来源

- 唯一数据口径：`dataset/annotations/ground_truth.csv`（400 行）+ `dataset/annotations/dataset_stats.json`；样本清单与来源见 `docs/dataset_analysis.md`。
- 每行关键字段：`id`、`filename`、`rel_path`、`eval_split`（`dev` / `test` / `blind`）、`cat_code`（C1–C7、P1–P5）、`sub_name`、`source`、`plate_text_norm`（真值）、`label_basis`（`reliable` / `strict` / `weak` / `none`）、`label_scope`、`has_bbox`、`bbox_space`、`bbox`。

### 2.2 划分与用途

| 划分 | 行数 | 用途 | 是否进入主批 |
| --- | ---: | --- | --- |
| `dev` | 280 | 开发/调参（阈值与模式选择只在此划分上做） | 是 |
| `test` | 90 | 固定测试集，不参与调参 | 是 |
| `blind` | 30 | 最终一次运行（exp12 pass1），不参与任何调参/选型 | 否（仅 exp12 pass1 计入并单列） |
| **合计** | **400** | | 主批 = dev + test = **370 行** |

- 主批（`run_batch.py --job main`）跑 **非 blind 的 370 行**；`blind` 30 行只在 `run_stability.py` 的 pass1（最终配置）中出现一次，并在分析中**单列**（`blind_30` 小节），不混入主表。
- 逐类划分（`eval_split × cat_code`）：C1 50（dev 35/test 15）、C2 50（35/15）、C3 40（28/12）、C4 40（28/12）、C5 40（28/12）、C6 30（21/9）、C7 50（35/15）、P1 30（dev 21/blind 9）、P2 20（14/6）、P3 20（14/6）、P4 20（14/6）、P5 10（7/3）。

### 2.3 真值范围（`label_scope`）

| `label_scope` | 行数 | 含义 | 能否算识别准确率 |
| --- | ---: | --- | --- |
| `mainland_truth` | 250 | 大陆 7 位蓝牌（CCPD 250 行；皖牌 224 行，占 89.6%） | **可以**（整牌/字符指标仅在此范围计算） |
| `hk_macau_truth` | 32 | 港澳车牌人工辨读（香港 16 + 澳门 16；严格 27 行） | 不报准确率（仅参考一致率） |
| `foreign_reference` | 51 | AMVD 外国车牌弱参考标签 | 不报准确率（仅探索性参考一致率） |
| `none` | 67 | 无文本真值（含 C4 雨雾 40、adverse Night 部分、香港 8 等） | 否 |

- **整牌/字符指标只在 `label_scope == "mainland_truth"` 上计算**（250 行；其中 dev 175 / test 57 / blind 18）。其它行**不计入、不剔除**，避免把「无真值」当「识别错误」或反之。
- 大陆可靠真值 250 行中：7 位 175 行、8 位 75 行；字符总数 `Σlen(gt) = 1770`；真值文本与标准化方式见 `docs/dataset_analysis.md` §6。
- 8 位新能源绿牌（P2，20 行）**只有车牌裁剪图**，用于验证识别端 8 位格式与字符读取；**未验证车辆图上的绿牌检测**（C7 中无绿牌车辆图样本）。
- C4（雨雾 40 行，DAWN + adverse Foggy）**无文本真值**，只报检测阶段与三态/预警结构；C7（港澳/外国 50 行）不报识别准确率，只报地区判定、格式校验、`待扩展` 标记率与参考一致率。

### 2.4 文本标准化

- 预测文本取 pipeline 返回的 `plate_text`；真值取 `plate_text_norm`。
- 双方统一 `norm_text`：转大写、去除空格/连字符/间隔点；不做事后纠错、不做省份补全。
- `failed`（含调用异常 `error`）的预测视为空串：计入整牌错误与字符编辑距离，**不剔除**。

---

## 3. 指标定义

对应实现：`eval_lib.recognition_metrics()`、`eval_lib.detection_metrics()`、`eval_lib.status_summary()`、`eval_lib.timing_summary()`；定义同步写入 `experiment_results.json.metric_definitions`。

### 3.1 识别指标（仅 `mainland_truth`）

| 指标 | 定义 |
| --- | --- |
| 整牌正确率 `whole` | `pred_norm == gt_norm` 的样本数 / 可评样本数；同时报**分子/分母**（如 128/175）与 **Wilson 95% 置信区间**（二项比例，小样本更稳） |
| 字符准确率 `char_micro`（主口径） | `1 - Σ编辑距离(pred, gt) / Σlen(gt)`；`char_correct = Σlen(gt) - Σedit`、`char_total = Σlen(gt)` 一并报出 |
| 字符准确率 `char_macro` | 逐图 `1 - edit/len(gt)` 的算术平均（与 micro 一起看，避免长牌主导） |
| 逐位准确率 `per_position` | 按 GT 位置对齐（Levenshtein 回溯，`eval_lib.align`）统计第 1…8 位正确率；7/8 位样本分别计入各位置 |
| 7/8 位分开 `by_len` | `by_len["7"]` 与 `by_len["8"]` 的整牌/字符指标 |
| 状态分布 `status` | `success`（通过校验且无需复核）/ `warning`（有预警或待复核）/ `failed`（检测或透视失败、或调用异常） |

### 3.2 检测指标（仅 `has_bbox == 1` 且 `bbox_space == "image"`，共 221 行）

- GT：`bbox`（图像坐标系 x1,y1,x2,y2）；单 GT/图。覆盖 C1 50、C2 50、C3-DB 20、C5 40、C6 30、AMVD 31。其余 C4 40、adverse 夜间部分、港澳车辆 22 行无可用 bbox，不进入检测指标。
- 匹配：预测框与 GT 的 IoU ≥ `iou_thr` 判为匹配（贪心，单 GT/图）；`failed` 计 FN。
- 主口径：`DET_CONF = 0.25`，`IoU = 0.5`，同时报 **top-1** 与 **all** 两种口径：
  - `top1`：`conf ≥ 阈值` 的最高分候选；IoU ≥ 阈值 → TP，否则 FP+FN；无候选 → FN。
  - `all`：`conf ≥ 阈值` 的全部候选按 conf 降序贪心匹配；单 GT/图下最高分匹配者 TP，其余 FP；无 TP → FN。
- 敏感性：`conf ∈ {0.10, 0.25, 0.50}` × `IoU ∈ {0.3, 0.5, 0.7}` 的检测矩阵（`detection_matrix`）。
- 检测分组（`DET_GROUPS`）：C1、C2-Rotate、C2-Tilt、C3-DB、C5-Blur、C5-FN、C6、AMVD。

### 3.3 地区 / 格式 / 待扩展（港澳、外国）

- `pending_extension`：`region_supported == False` 且 `issues` 含「待扩展」的比例 —— 是**能力边界标记率**，不是识别准确率。
- `reference_consistency`（参考一致率，探索性）：`pred_norm` 与港澳人工辨读/AMVD 参考文本完全一致的比例；仅作方向性参考（`foreign_reference` 为弱标签；香港 8 行为 `none`，无参考）。
- 另报：地区判定分布 `region_counts`、车牌类型分布 `plate_type_counts`、格式合法率 `format_valid`、`issues`/`warnings` 计数、`needs_review` 触发率。

### 3.4 增强 A/B（exp10）

- 三种模式：`none`（不增强）、`adaptive`（质量感知自适应增强，默认）、`legacy_fixed`（原仓库固定增强：去噪 + CLAHE + 非锐化，全量施加）。
- 同一批 `dev` 280 行、同一权重与通道顺序；`adaptive` 复用主批（`master`）中该 280 行的记录，`none` 与 `legacy_fixed` 由 `run_batch.py --job exp10` 单独运行。对照采用**配对**方式：同一 `id` 在模式间比较（整牌对/错变化、字符编辑距离变化、增强前后质量分变化、`enhancement_applied` 比例）。
- 指标：整牌正确数/可评数（mainland_truth 175）、字符 micro/macro、增强触发率、增强前后质量指标（`quality_score`、亮度/对比度/锐度/噪声）均值变化、误增强（完好图被增强）与漏增强情况、耗时差。
- `adaptive` 的阈值与公式以 `src/image_quality.py`、`src/image_enhancement.py` 与 `docs/innovation_spec.md` 为准；本协议不重复定义。

### 3.5 耗时与稳定性（exp11 / exp12）

- **计时口径**（`run_timing.py`）：
  - 图像预先解码到内存（`E.read_image`），避免磁盘 IO 计入推理耗时。
  - `wall_ms` = 调用 `pipe.recognize_vehicle(img, ...)` 的端到端墙钟时间（不含读图、绘图、写盘）。
  - `total_ms` = pipeline 返回的 `total_inference_time_ms` = 检测 + 透视 + 增强 + 识别四项之和，**不含**原图/车牌质量分析、读图、绘图、写盘。
  - 各阶段单独计时：`detection_ms`、`perspective_ms`、`enhancement_ms`、`recognition_ms`；`quality_ms` 单列（不入总耗时）。
  - 预热：前 4 行（2 车辆 + 2 车牌）各跑 2 遍，共 8 次调用，不计入统计（默认 `--warmup-rows 4`）。
  - 重复：每个设备对 `dev` 280 行（车辆 210 + 车牌 70）重复 `--repeats 3` 遍（默认 3；以 `exp11/{gpu,cpu}_meta.json` 的 `repeats` 为准）；每设备独立进程运行（`--device cuda:0` / `--device cpu`），避免互相干扰与中断丢结果；GPU 侧记录峰值显存（`torch.cuda.max_memory_allocated/reserved`）。
  - 汇总：`exp11` 按样本先求每图 3 次均值，再报 mean / median / P95 / max / min / std；CPU/GPU 加速比 = 同口径均值之比（wall 与 total 分别报）。
- **稳定性**（`run_stability.py`）：全量 400 行连续两遍（pass1 用于指标，pass2 用于重复一致性），最终配置；记录 `failed`/状态分布、逐图 `wall_ms` 漂移（分段均值/斜率）、pass1 vs pass2 预测一致率、进程内存时间线（Windows `GetProcessMemoryInfo`：WorkingSetSize / PeakWorkingSetSize / PagefileUsage 等，每图推理前采样一次；基线在预热后、pass1 前）与 GPU 峰值显存。
- 设备环境以 `experiment_results.json.environment` 与 `exp11/*_meta.json` 为准（本机：Windows 11、Python 3.13.14、torch 2.9.1+cu128、NVIDIA GeForce RTX 5060 Laptop GPU、24 逻辑核、`torch.get_num_threads()=12`）。耗时与 GPU/驱动/批大小相关，换机不可直接比较。

---

## 4. 固定运行配置

| 项 | 值 | 依据 |
| --- | --- | --- |
| 检测权重 | `models/yolov11-pose.pt`（原仓库产物，未重训） | `src/config.py:YOLO_WEIGHTS` |
| 识别权重 | `models/LPRnet.pt`（原仓库产物，未重训） | `src/config.py` |
| 检测阈值 | `conf=0.25`、`iou=0.45`、`imgsz=640`、`max_det=4`（`src/config.py`） | 默认配置 |
| 识别通道顺序 | **RGB**（`channel_order="rgb"`，默认；BGR 仅用于消融对照） | `run_batch.py:CHANNEL="rgb"` |
| 增强模式 | **adaptive**（主批/消融/exp11/exp12）；exp10 另跑 `none` 与 `legacy_fixed` | `run_batch.py:ENH_MODE="adaptive"` |
| 裁剪图判定 | 自动：`高 <= 240 且 宽/高 >= 1.8` → 直通识别（`plate_crop` 参数显式传入时按 `cat_code` 以 P 开头判定） | `src/pipeline.py`、`run_batch.py:CROP_MODE="auto"` |
| 设备 | 主批/消融/exp10/exp12 用 `auto`（有 CUDA 用 GPU）；exp11 分别 `cuda:0` 与 `cpu` | `make_pipeline(device=...)` |
| 地区提示 | 按样本来源给出 `region_hint`（`eval_lib.hint_for`），模拟真实 UI 中用户选择/提示；未知则留空 | `run_batch.py` |
| 其它 | 批处理不保存预测图（`save_prediction=False`、`return_images=False`），单图异常捕获后记为 `error` 并继续，不中断批次 | `run_batch.py:run_rows` |

> 说明：`region_hint` 仅作为「已知来源」的提示输入，不改变识别结果；对无 hint 的样本（如纯图片直通）见 §7 限制。

---

## 5. 实验矩阵

| 编号 | 名称 | 样本选择 | 主要输出 |
| --- | --- | --- | --- |
| exp01 | 正常光照（C1 车辆 + P1 车牌裁剪） | C1 50 + P1 30（含 blind 9） | 整牌/字符、状态、检测（C1） |
| exp02 | 夜间（C3：CCPD-DB + 夜间 adverse + 澳门夜间） | C3 40 | 整牌/字符（可评部分）、状态、低照度质量标签 |
| exp03 | 雨雾（C4：DAWN 雨/雾 + adverse Foggy） | C4 40 | **无真值**：检测/去雾覆盖、三态与预警结构、待复核率 |
| exp04 | 倾斜（C2：Rotate / Tilt 分开） | C2 50 | 整牌/字符、透视矫正方法与回退、检测（Rotate/Tilt） |
| exp05 | 模糊与远距（C5：Blur / FN 分开） | C5 40 | 整牌/字符、清晰度/增强触发、检测（Blur/FN） |
| exp06 | 反光 / 遮挡 / 复杂场景（C6 CCPD-Challenge） | C6 30 | 整牌/字符、可信度/预警、检测 |
| exp07 | 新能源绿牌（P2，8 位，仅裁剪识别） | P2 20（含 blind 6） | 8 位整牌/字符、格式校验；**不验证检测** |
| exp08 | 港澳（P3 + C7 港澳） | P3 20 + C7 港澳 32 | 地区判定、格式校验、待扩展标记率、参考一致率；不报准确率 |
| exp09 | 外国（P4 + C7 AMVD） | P4 20 + C7 AMVD 31 | 待扩展标记率、参考一致率（探索性）；不报准确率 |
| exp10 | 增强 A/B（none / adaptive / legacy_fixed，dev 280） | dev 280 | 配对整牌/字符变化、增强触发率、增强前后质量、耗时差 |
| exp11 | CPU vs GPU 耗时（dev 280，车辆 210 / 车牌 70） | dev 280 × 3 遍 × 2 设备 | 各阶段 mean/median/P95、加速比、峰值显存 |
| exp12 | 批量稳定性（全量 400 × 2 遍 + 盲测单列） | 400（pass1 指标；blind 仅 pass1） | 状态分布、重复一致率、耗时漂移、内存/显存时间线 |
| 消融 | 通道顺序 BGR vs RGB（dev 大陆可靠 175） | dev 且 `label_scope=mainland_truth` 175 行（车辆 140 + 裁剪 35） | 整牌/字符差异、配对翻转样本、结论（`channel_order_ablation.json`） |
| 检测 | 检测阶段单独评估 | 221 行有 image bbox 的样本（含 blind 中 C1–C7 有 bbox 部分） | 召回/精确率（top1 与 all）、IoU/conf 敏感性、按组结果 |

> exp01–exp09 的指标在「最终记录集」上计算：非 blind 370 行来自 `master`（最终配置），blind 30 行来自 `exp12 pass1`；按 `cat_code` 与子组过滤（`eval_lib.EXP_DEFS` / `DET_GROUPS`）。因此 exp08/exp09 的港澳与外国 C7 样本包含 blind 行（其区域判定与参考一致率同样单列口径）。
>
> 检测评估使用 `detection_pass.py` 对全部有 bbox 样本单独收集的原始候选（`raw_detections.json`），与主批识别流水线解耦；`DET_CONF=0.25` 为分析端阈值，检测器实际推理阈值亦为 0.25。

---

## 6. 执行顺序与可复现命令

工作目录：`D:\项目\数据结构-车牌识别`；Python：`.venv/Scripts/python.exe`；建议设置 `TMP`/`TEMP` 到可写目录（本机为 `tools/tmp`）。**所有实验真实运行、结果落盘，禁止手填数字**。

```bash
# 0) 环境自检（可选）
.venv/Scripts/python.exe -c "import torch,cv2,ultralytics;print(torch.__version__, torch.cuda.is_available())"

# 1) 检测阶段单独评估（约 1 分钟）
.venv/Scripts/python.exe -u scripts/experiments/detection_pass.py

# 2) 主批：非 blind 370 行（最终配置）——exp01–exp09 的主来源
.venv/Scripts/python.exe -u scripts/experiments/run_batch.py --job main

# 3) 增强 A/B：dev 280 的 none 与 legacy_fixed（adaptive 复用主批）
.venv/Scripts/python.exe -u scripts/experiments/run_batch.py --job exp10

# 4) 通道消融：dev 大陆可靠 175 行，RGB 与 BGR 各一遍
.venv/Scripts/python.exe -u scripts/experiments/run_batch.py --job ablation

# 5) 耗时基准：GPU 与 CPU 分开运行（各 3 遍；按设备独立）
.venv/Scripts/python.exe -u scripts/experiments/run_timing.py --device cuda:0 --repeats 3
.venv/Scripts/python.exe -u scripts/experiments/run_timing.py --device cpu    --repeats 3

# 6) 批量稳定性：全量 400 行 × 2 遍 + 内存时间线（blind 仅 pass1 计入）
.venv/Scripts/python.exe -u scripts/experiments/run_stability.py

# 7) 汇总分析：生成 expNN/metrics.json、per_sample.csv、experiment_results.json 等
.venv/Scripts/python.exe -u scripts/experiments/analysis.py
```

- 运行顺序上：主批 → exp10 → 消融 → exp11 → exp12 → analysis；`analysis.py` 依赖上述产物全部存在（缺失项会以 `available: false` 或 `error` 显式标注，不静默补数）。
- 本机实际执行时主批、exp10、消融、exp11、exp12 由 `scripts/experiments/_retry.sh` 包装重试（日志在 `tools/exp_*.log`），每次 attempt 成功写入 `== OK @ <时间>`；具体完成时间与耗时见 `results/experiments/*/meta.json` 与 `docs/experiments.md` §1。
- 所有命令只读 `dataset/` 与 `models/`，只写 `results/experiments/` 与 `results/reports/`；不修改 `src/`、`gui/` 与数据集。

---

## 7. 产物位置与字段

| 产物 | 路径 | 说明 |
| --- | --- | --- |
| 机器可读总表 | `results/reports/experiment_results.json` | 顶层：`generated_at`、`protocol`、`environment`、`sources`、`experiments`（exp01–exp12）、`ablation_bgr_rgb`、`blind_30`、`failures`、`metric_definitions`、`artifacts` |
| 通道消融结论 | `results/reports/channel_order_ablation.json` | 同 `ablation_bgr_rgb`，含配对翻转样本与 `conclusion` |
| 分析摘要 | `results/reports/analysis_summary.txt` | 各实验一行摘要，便于快速核对 |
| 逐实验指标 | `results/experiments/expNN/metrics.json` | 每个实验的完整指标块 |
| 逐实验逐样本 | `results/experiments/expNN/per_sample.csv` | 每行一个样本的预测/真值/状态/耗时/质量 |
| 原始逐样本记录 | `results/experiments/{master,ablation,exp10,exp11,exp12}/…` | 见 `experiment_results.json.artifacts.raw` |
| 检测原始候选 | `results/experiments/detection/raw_detections.json`、`det_per_sample.csv` | 供检测指标重算与敏感性分析 |
| 解析产物 | `results/experiments/exp01..exp12/` | `analysis.py` 写出 |
| 实验图片 | `docs/figures/exp_*.png` | experiment-dev 产出（分场景对比、消融、A/B、耗时、稳定性等） |
| 性能图片 | `docs/figures/perf_*.png` | report-dev 基于 exp11/exp12 产物绘制（CPU/GPU 各阶段、稳定性/内存） |

常用逐样本字段（`eval_lib.build_record`）：`id`、`eval_split`、`cat_code`、`label_scope`、`gt_norm`、`pred_norm`、`whole_match`、`edit_distance`、`status`、`needs_review`、`issues`、`warnings`、`region_pred`、`region_supported`、`plate_type`、`format_valid`、`confidence`、`trust_score`、`quality_score`、`quality_level`、`enhancement_applied`、`enhancement_mode`、`rect_method`、`det_count`、`det_conf`、`iou`、`detection_ms`、`perspective_ms`、`enhancement_ms`、`recognition_ms`、`quality_ms`、`total_ms`、`wall_ms`、`channel_order`、`enhancement_mode` 等（完整列表以 `per_sample.csv` 表头为准）。

---

## 8. 一致性检查与偏差控制

`analysis.py` 在生成总表时做以下检查，结果写入 `experiment_results.json.sources.checks`：

1. **`master_vs_pass1_nonblind`**：非 blind 的 370 行在 `master` 与 `exp12 pass1` 两次独立运行中 `pred_norm` 逐样本一致数/差异数（用于验证推理确定性；差异样本 id 记录在 `diff_ids`）。
2. **`blind_source`**：blind 30 行是否全部来自 `exp12 pass1`；缺项记录 `missing_in_pass1`。
3. **`final_n` / `missing_ids`**：最终记录集应恰好 400 行；缺失 id 显式列出（正常应为空）。
4. 所有实验的 `n_gt` / 可评分母在 `metrics.json` 中单列；小样本一律报「分子/分母」，不报无分母的百分比。
5. 失败/异常不剔除：pipeline 单图异常记为 `error` 并在 `status` 中计 `failed`；整牌与字符指标分母保持不变。
6. 盲测隔离：`blind` 30 行不参与任何阈值/模式选择，仅在 exp12 pass1 出现一次并单列。

**已知偏差来源**：(a) 阈值选择在 dev 上完成，test 为固定测试集，blind 为最终一次，三者不混报；(b) 真值以 CCPD 官方标注 + 人工辨读为准，港澳为人工辨读、外国为弱参考；(c) 检测指标仅覆盖 221 行有 bbox 样本；(d) 8 位绿牌仅裁剪图；(e) `region_hint` 来自样本来源，非纯图像推断；(f) 耗时受本机 GPU/驱动/后台负载影响，exp11 与 exp12 分别独立测量。

---

## 9. 结果引用约定

- 正文中每个实验数字标注来源：`results/reports/experiment_results.json` 的 `experiments.expNN.*` 字段 / 对应 `metrics.json` / 对应 `per_sample.csv`；表格下方注明「数据来源」。
- `docs/experiments.md` 为实验结果的叙述与表格汇总；`docs/performance.md` 为性能（CPU/GPU、稳定性、内存）专章；`docs/technical_report.md` 第 9 章引用上述两文并标注表号。
- 数字以 `experiment_results.json` 为准；若文档与 JSON 不一致，以 JSON 与原始 CSV 为准并修正文档（`docs/technical_report.md` 附录给出核对清单）。
