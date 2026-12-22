# 创新模块说明：质量感知、可解释校验与人工复核闭环

> 本文面向读者与答辩，说明本项目三项创新的**设计动机、公式与阈值依据、对照实验、失败与局限**。
> 参数、标定过程与逐项测试口径见 `docs/innovation_spec.md`；实现见 `src/image_quality.py`、`src/image_enhancement.py`、`src/plate_region.py`、`src/plate_validator.py`；实验数字均来自 `results/reports/experiment_results.json`（2026-12-22 16:43:55 生成，与 `docs/experiments.md`、`docs/performance.md`、报告第 8/9 章同源），图见 `docs/figures/exp*.png`、`report_*.png`。
>
> 定位声明：**开源模型与原仓库**（YOLOv11-Pose 检测权重、LPRNet 字符识别权重与训练/推理代码）不是本项目的创新；**团队自主开发**的是 `src/` 推理流水线、三项创新模块、`gui/` 桌面端、12 项实验与全部文档。三项创新均属于「**后处理/增强/校验层**」的工程与算法设计，不改变检测/识别网络权重，不宣称提升 SOTA 准确率。

---

## 1. 一页速览

| 创新 | 一句话 | 可量化的证据（来源） | 不宣称什么 |
|---|---|---|---|
| 一：质量感知自适应增强 | 先用 4 个可解释指标给车牌图「体检」（暗/低对比度/模糊/噪声），**正常图零改动**，只对触发标签做对应算子：去噪→Gamma→CLAHE→非锐化 | 触发率 **122/280 = 43.6%**（固定增强 227/280 = 81.1%）；增强分量均值 **1.57 ms**（触发样本 3.59 ms）vs 固定增强 **133.53 ms**（触发样本 164.71 ms；全量 280 行；`exp10`）；C1 正常裁剪 **0/35 改动**；全量 3 臂整牌 126/125/128，**差异不显著**（McNemar p≥0.60） | 不宣称「提升整牌准确率」；价值在条件触发、可解释、低耗时、不破坏正常图 |
| 二：地区-格式-可信度校验 | 地区判定（32 省 + 港澳/外国/特殊）→ 格式规则 → 颜色分类 → 检测/角点几何校验 → `trust_score` 加权分 → 三态状态机（success/warning/failed）与复核建议 | 大陆可靠真值 250 行（pass1）：`trust < 0.80` 的 **38 行 0 行正确**；`0.80–0.90` 28 行仅 8 行正确（28.6%）；`≥ 0.90` 184 行 173 行正确（94.0%）；`recog < 0.65` 的 13 行 **0/13 正确**；港澳/外国/特殊 **0 行 success**（`innovation_spec §3.7` 的 master 232 非盲测子集为 35 行、27 行、170 行，结论同向；`exp12`） | 不宣称「识别准确率提升」；`trust_score` 是**启发式评分而非校准概率**；格式合法 ≠ 识别正确 |
| 三：人工复核闭环 | warning/failed 进入「待人工复核」，界面支持编辑号码→确认修正→记录修改前后与编辑距离→CSV 24 列留痕→历史回看；`compare_correction` 给出 Levenshtein 编辑距离与说明 | GUI 冒烟 **321/321 断言通过**，C7 待复核 → 修正 → 已复核闭环实测（`results/gui_smoke/smoke_summary.json`、`docs/figures/gui_correction.png`）；`compare_correction` 由 `tests/test_innovation.py::TestCompareCorrection` 覆盖 | 不宣称「人工复核提升准确率」；本轮未做真实用户复核实验，复核成本以需复核行占比代理（160/250 = 64.0%） |

---

## 2. 创新一：质量感知自适应增强

### 2.1 要解决的问题

原仓库演示（`yolov11-lprnet-ccpd/inference`）对**所有**输入车牌裁剪图做同一套固定增强（`legacy_fixed`：去噪 + CLAHE + 非锐化）。在真实数据上这有两个问题：

1. **过处理**：正常光照、清晰的车牌（C1、P1 大部分）也会被改变像素，引入不必要的锐度/噪声放大；
2. **不可解释、不可控**：无法回答「这张图为什么被增强、增强是否有效」。

我们的做法：把增强从「无条件流水线」改为「**先诊断、后对症**」的决策问题，并让每一步可度量、可落盘、可复现。

### 2.2 质量感知层（`src/image_quality.py`）

对 440×140 的矫正车牌（或 3× 放大后的原图）计算 4 个低开销、可解释指标：

| 指标 | 计算 | 含义 |
|---|---|---|
| `brightness` | 灰度均值 | 整体亮度，过暗/过亮都差 |
| `contrast` | 灰度标准差 | 字符与背景分离度 |
| `sharpness` | `cv2.Laplacian(gray, CV_64F).var()` | 字符边缘锐利度，模糊图趋近 0 |
| `noise` | 中值滤波残差的标准差（sigma 估计） | 高频噪声水平 |

**阈值（`src/config.py`，真实数据标定，见 `innovation_spec §2.3`）**：`QUALITY_DARK_BRIGHTNESS = 70`、`QUALITY_LOW_CONTRAST = 40`、`QUALITY_BLUR_SHARPNESS = 100`、`QUALITY_NOISE_SIGMA = 12`。低于/高于阈值即打标签 `is_dark / is_low_contrast / is_blurry / is_noisy`，多标签时取「主因」`level`（`dark / blurry / low_contrast / mixed / normal`）。

**质量分（0–1，启发式质量分，不是校准概率）**：

```
quality_score = 0.25·brightness_score + 0.25·contrast_score
              + 0.30·sharpness_score  + 0.20·noise_score
brightness_score = 1 − min(1, |brightness − 128| / 128)
contrast_score   = min(1, contrast / 60)                 # 60 = 1.5 × 40
sharpness_score  = min(1, log1p(sharpness) / log1p(600))  # 600 = 6 × 100，对数压缩数量级
noise_score      = 1 − min(1, noise / 30)                 # 30 = 2.5 × 12
```

权重依据：清晰度是字符可读性的第一要素（0.30），亮度/对比度次之（各 0.25），噪声作为抑制项（0.20）。`quality_score` 被三处复用：增强决策、`validate_plate` 的原车图质量分量、GUI 的「质量分」展示。

### 2.3 自适应决策与算子（`src/image_enhancement.py`）

按标签选择算子（只看布尔标签，多标签可叠加；顺序固定）：

| 标签 | 算子 | 参数 | 依据 |
|---|---|---|---|
| `is_noisy` | 双边滤波去噪 | `d=7, σ_color=45, σ_space=45`（mild） | 先抑噪，避免后续 Gamma/CLAHE 放大噪声 |
| `is_dark` | Gamma 校正 | 目标亮度 **110**，`gamma ∈ [1.0, 4.0]` 二分 18 次求解 | 110 比 115/120 更保守，避免暗图过曝；gamma 上限 4.0 防近全黑图失控 |
| `is_low_contrast` | CLAHE | `clipLimit=3.0`，`tileGridSize=(8,8)` | 3.0 在 C3/C5 上提升对比度且不放大噪声（2.0 偏弱、4.0 过强） |
| `is_blurry` | 非锐化掩模 | `amount=0.6, sigma=1.2` | 0.6 是「模糊可恢复」的边界：恢复字符边缘但不产生光晕 |
| `normal` | **不处理** | 逐像素原样返回 | 「正常图零改动」是硬约束（`TestAdaptiveEnhance` 对 P1/P2 32 张逐像素断言） |

**Gamma 求解**：`out = 255·(in/255)^(1/γ)`（γ>1 提亮），对候选 γ 构造 256 项 LUT，用直方图估算输出均值并二分逼近目标 110；γ=1 时逐像素恒等。

### 2.4 对照实验（A/B + 固定增强）

**实验设计**（`exp10`，dev 大陆可靠 175 行配对；同图、同权重、同通道顺序 rgb，仅 `enhance_mode` 不同；`experiment_results.json → experiments.exp10`）：

| 模式 | 整牌 | 字符 micro | 平均耗时（全量 280 行） | 触发/修改 |
|---|---|---|---|---|
| `none`（不增强） | 126/175（72.0%） | 1090/1239（88.0%） | — | 0 |
| `adaptive`（质量感知） | 125/175（71.4%） | 1087/1239（87.7%） | **1.57 ms** | 122/280（43.6%） |
| `legacy_fixed`（原仓库固定增强） | 128/175（73.1%） | 1094/1239（88.3%） | **133.53 ms** | 227/280（81.1%） |

**配对检验（McNemar 精确双侧）**：

| 对比 | 仅前者对 | 仅后者对 | 两者都对 | 两者都错 | p 值 |
|---|---|---|---|---|---|
| none → adaptive | 5 | 4 | 121 | 45 | **1.000** |
| none → legacy_fixed | 6 | 8 | 120 | 41 | **0.7905** |
| adaptive → legacy_fixed | 6 | 9 | 119 | 41 | **0.6072** |

**结论（必须克制）**：

1. 三臂整牌差异 1–3 行，**统计上不显著**（p 均 > 0.6），不能宣称「自适应增强显著提升了识别准确率」；adaptive 相对 none 净变化 −1 行（4 行由错变对、5 行由对变错），相对 legacy_fixed 为 −3 行。
2. 可辩护的收益在**选择性**：触发率 43.6% vs 81.1%，增强分量均值 1.57 ms vs 133.53 ms（约 85 倍；全量 280 行均值口径），且对质量合格图像保持逐像素不变。按触发样本摊薄，adaptive 单次触发约 3.59 ms（`exp10` 触发样本均值），legacy 触发样本均值 164.71 ms，仍约 46 倍差距（`innovation_spec §2.5` 微基准：正常图 0.46/1.30 ms、C3 极暗 6.16 ms、C5 模糊 3.05 ms、legacy 195.8 ms）。
3. 按场景拆解（`exp03_enhancement_ab.png` (c)）：adaptive 在 C3 夜间 2/0、C5 模糊/远距 2/0 占优，在 C2 0/1、P5 0/3 落后；legacy_fixed 在 P5 相对 none 为 0/3。**对极难裁剪样本（P5），任何增强都可能破坏本已脆弱的笔画**；对夜间/模糊车辆图，自适应增强有正向迹象但样本量（C3 14 行、C5 28 行）不足以显著。
4. 增强「做了什么」：adaptive 触发 122/280（clahe 72、unsharp 105、gamma 45，可叠加）；对触发行统计前后质量分：0.662 → 0.856；触发样本四项细项（`exp10.modes.adaptive.quality`）：亮度 97.76→123.67、对比度 37.06→52.90、清晰度 71.56→464.33、噪声 0.85→2.64——**清晰度约 6.5 倍，但噪声约升至 3.1 倍**，这是非锐化/CLAHE 的代价，也是 P5 上可能变差的原因。
5. 增强质量与触发率按场景的可视化见 `docs/figures/exp08_enhancement_quality.png`：C3 约 95%、C5 100%、C2 约 41–48%、C1 10%、P2 5% 触发，触发率与退化程度一致。

![增强 A/B 对照](figures/exp03_enhancement_ab.png)

*图 1 增强 A/B（`exp03_enhancement_ab.png`）：三模式准确率、逐图配对列联与按场景净胜图数。*

### 2.5 失败与局限（创新一）

- **不显著**：见上，三臂差异在噪声范围内；受单次运行与样本量（175 配对）限制。
- **能力边界**：γ 上限 4.0 使极近全黑图（C3 v107/v112）残留 dark；强模糊（Laplacian 方差 < 40，C5 的 9 张、σ≥1.35）不可恢复；「暗+高噪」合成图噪声被 Gamma/CLAHE 放大（触发样本 0.85→2.64、合成图 19→39），未做去噪强度自适应；增强不改变几何/分辨率，超低分辨率无解（`innovation_spec §6.5`）。
- **阈值风险**：`is_noisy`（>12）在真实数据 0 触发（C1/C3/C5 噪声 ≤3.6、P1/P2 ≤6.3），属保护性阈值，未在真实高 ISO 数据上验证。
- **耗时口径**：微基准受系统负载影响（legacy 112–196 ms 波动）；端到端 `enhancement_ms` 为可控分量；`total_ms` 受运行顺序/预热影响。

---

## 3. 创新二：地区-格式-可信度校验

### 3.1 要解决的问题

识别网络给出一个字符串，但「是不是车牌」「是哪个地区」「格式是否合法」「这个结果能不能信」是**另一层问题**：

- 港澳/外国车牌与大陆车牌字符集/格式不同，LPRNet 只能输出大陆字符集，可能把外国牌硬读成大陆牌（实测 C7 自动识别为「皖A18866」这类合法大陆串）；
- 新能源 8 位牌漏认一位会变成合法的 7 位牌，纯格式规则拦不住（4 张假通过见 §3.5）；
- 人工复核需要可解释的「为什么需要复核」，而不是只给一个总分。

因此设计「**地区判定 → 格式规则 → 颜色分类 → 几何校验 → 加权可信度 → 三态状态机**」的校验层，全部规则在 `src/plate_region.py` 与 `src/plate_validator.py`，阈值集中在 `src/config.py`。

### 3.2 地区判定（`classify_region`）

- **省份集合 32 个**：大陆 31 个省级简称 + 「藏」（`config.CHARS` 仍 31 个不含藏，模型不会输出藏；校验层接受藏，只为避免「藏A…」被误判为外国牌）。
- **判定顺序**：显式 `hint`（`foreign / hk_macau / hongkong / macau / mainland`，由 GUI 地区提示或数据集类别给出）→ 文本规则 → 缺省 `mainland`；澳门规则先于香港，`hk_macau` 回退 `foreign`；`region_supported` 仅大陆为真。
- **特殊车牌**：首位属「使领警学挂港澳试超」、`WJ` 前缀、或省简称 + 特殊字符 → `special`，不支持自动识别。

### 3.3 格式规则（`validate_region_format`）

| 地区 | 规则 | 示例/说明 |
|---|---|---|
| 大陆 7 位 | 第 1 位省份简称；第 2 位字母；第 3–7 位字母或数字（**不含 I、O**）；新能源 8 位：第 3 位 D/F 或第 8 位 D/F（`皖AD12345`、`皖A12345D`） | 逐位给出 `reason` 与 `expected`，如「第 5 位 '#' 应为字母或数字（不含 I、O）」 |
| 港澳/外国 | 仅做长度/字符集提示，格式一律不视为合法；`region_supported=False` | 港澳 8 位/7 位、外国多种格式仅作参考 |
| 特殊 | 不支持 | 直接 warning |

此外提供 `find_illegal_chars`（字符集外字符）与 `classify_plate_color`（HSV 蓝/绿/黄/白/黑/unknown，仅作展示标签，不参与 `trust` 与格式判定）。

### 3.4 几何与检测校验（`validate_detection`）

对 YOLOv11-Pose 输出的 bbox 与 4 个角点做：bbox 有效/面积占比（过小/过大）/长宽比/越界；角点是否退化（共线、面积过小、越界）；检测置信度两档（`DET_WARN_MIN = 0.30` 低、`DET_LOW_CONF = 0.35` 偏低）；缺失分量按 0 计入并给出 warning。角点无效时由 `perspective.py` 回退到检测框四角（`bbox_fallback`）并记录 warning。

### 3.5 可信度评分（`trust_score`）

```
detected（正常检测）:
  trust = 0.60·recognition_score + 0.20·detection_confidence
        + 0.10·format_score       + 0.10·quality_score

crop_passthrough（车牌裁剪图直通，跳过检测）:
  trust = 0.75·recognition_score + 0.125·format_score + 0.125·quality_score
```

- `recognition_score`：显式 `recognition_score` 优先，否则字符评分均值；缺失按 0 并 warning。
- `detection_confidence`：显式值优先，否则检测结果中的置信度；直通模式不读检测、不报缺失。
- `format_score`：地区不支持/未知 → **0.4**；支持且格式合法 → **1.0**；非法 → **0.0**。
- `quality_score`：**原车图**质量分（0–1）；缺省 0.7 并 warning；矫正后车牌质量 `plate_quality` **不计入** trust，其 issues 并入 warnings。
- 分量统一截断到 [0,1]；阈值比较用 `x < 阈值 − 1e-9`，避免浮点边界（如 0.7999999999999999）误判；`trust_score` 不四舍五入。

**权重依据**：识别置信度是直接证据（0.60）；检测置信度反映定位质量（0.20）；格式与画质是先验/辅助约束（各 0.10）；直通模式无检测分量，把 0.20 按比例分给识别（0.75）、格式（0.125）、画质（0.125）。权重为工程启发式，**未经大规模数据拟合/校准**。

### 3.6 三态状态机与阈值

| 状态 | 条件（任一命中） | 含义 |
|---|---|---|
| **failed（红）** | 无检测框 / bbox 无效 / 文本为空 / 规范化后无字母数字汉字 | 硬失败，不给出可用号码 |
| **warning（黄）** | 地区不支持；格式非法；`trust < 0.80`（`TRUST_SUCCESS_MIN`）；`trust < 0.55`（`TRUST_REVIEW_MIN`，强烈建议复核）；`recog < 0.65`（`RECOG_WARN_MIN`）；`det < 0.30 / 0.35`；几何 warning；原车图/矫正车牌画质 issues；低置信字符（`< 0.50`，最多列 3 个）；缺识别/检测置信度；非法字符 | 需人工复核，不伪装成成功 |
| **success（绿）** | 以上均不触发 | 可直接使用；`needs_review=False` |

`needs_review = (status != "success")`，`level = green/yellow/red`；`suggestion` 按「failed → 地区不支持 → 格式非法 → trust < 0.55 → trust < 0.80 → recog < 0.65 → det < 0.35 → 低置信字符 → 兜底」优先级取第一条。

**阈值在大陆可靠真值 250 行上的实测（pass1；盲测 30 行中大陆 18 行只计一次；`innovation_spec §3.7` 的 master 232 行非盲测子集为 75/79、93/149，结论同向）**：

| 维度 | 分箱 | 行数 | 整牌正确 | 准确率 |
|---|---|---|---|---|
| 状态 | success | 90 | 86 | **95.6%** |
| 状态 | warning | 156 | 95 | 60.9% |
| 状态 | failed | 4 | 0 | 0% |
| trust | [0, 0.55) | 4 | 0 | 0% |
| trust | [0.55, 0.65) | 7 | 0 | 0% |
| trust | [0.65, 0.80) | 27 | 0 | **0%** |
| trust | [0.80, 0.90) | 28 | 8 | 28.6%（灰区） |
| trust | [0.90, 1.01] | 184 | 173 | 94.0% |

- `trust < 0.80` 的 38 行 **0 行正确** → 成功阈值 0.80 的切分合理；`0.80–0.90` 仍是灰区（28.6%），当前靠画质/直通/格式 warning 把这 28 行中的 24 行降为 warning（保守）。
- `recog < 0.65` 的 13 行 **0/13 正确**，`≥ 0.65` 的 237 行 181/237 = 76.4% → 阈值有明确判别力；success 行 `recog` 最低 0.861、均值 0.976，`trust` 最低 0.882、均值 0.954。
- `DET_WARN_MIN=0.30 / DET_LOW_CONF=0.35`：全量 400 行中触发 3 次，均非大陆行（v173、v265、v266，均为 C4/C7 弱检测，其中 v266 < 0.30）；大陆 250 行中 188 个 detected 行检测置信度 0.607–0.928，0 行误伤 → 阈值主要起拦截弱检测作用，大陆场景由单测边界覆盖。
- **港澳/外国/特殊 0 行 success**（`hk_macau_truth` 32 行 warning 25/failed 7；`foreign_reference` 51 行 warning 40/failed 11）→ 「地区不支持 → 不报成功」的硬约束成立。

### 3.7 失败与局限（创新二）

1. **格式合法 ≠ 识别正确（4 张假通过，均为裁剪直通、高置信、合法 7/8 位）**：

| id | 来源 | 预测 | 真值 | 识别置信度 | trust | 原因 |
|---|---|---|---|---|---|---|
| p005 | crop_passthrough | 皖LJ9979F | 豫LJ9979 | 0.972 | 0.970 | 省简称误读 + 多认一位，构成合法 8 位 NEV |
| p034 | crop_passthrough | 皖AD1887 | 皖AD18887 | 0.999 | 0.993 | 漏认一位（8 位 NEV → 7 位合法） |
| p036 | crop_passthrough | 皖AA0706 | 皖AD03406 | 0.884 | 0.903 | 字符替换（仍 7 位合法） |
| p045 | crop_passthrough | 皖AD4198 | 皖AD41988 | 0.883 | 0.891 | 漏认一位（8 位 NEV → 7 位合法） |

→ 新能源 8 位漏认一位变成合法 7 位、省简称误读，是当前格式校验拦不住的典型模式；后续可加「省简称 + 位序字符集约束 + 车型/颜色一致性」或置信度校准。

2. **`trust_score` 是启发式评分而非校准概率**：0.80–0.90 灰区准确率仅 28.6%；warning 156 行中 95 行实际正确（60.9%，偏保守）。当前以「零漏放、可复核」为目标，误报率偏高；若要降低人工量，可对画质 warning 分级或引入第二档「自动通过」。
3. **误报构成**（大陆 250 行 warning 156 行，一行可多条；`warnings` 计次）：矫正车牌画质 218、原车图画质 112、低置信字符 34 行、格式校验未通过 32 行、裁剪直通 24 行、`trust < 0.80` 34 行、`recog < 0.65` 9 行 → 黄灯主要由**画质保守预警**触发而非识别错误。
4. **阈值覆盖有限**：黄牌无真值样本（仅合成验证）；`藏` 仅校验层支持（模型不输出）；`is_noisy` 真实数据 0 触发；颜色分类受反光/过曝/夜间偏色影响（仅展示标签，不参与 trust/格式）。
5. **跨行口径**：本文、报告与 README 统一采用大陆可靠真值 250 行口径（success 90→86，95.6%；warning 156→95，60.9%）；`innovation_spec §3.7` 的 master 232 行（非盲测子集）为 75/79（94.9%）、93/149（62.4%），差异来自盲测 30 行中的 18 行大陆样本，结论方向一致。

---

## 4. 创新三：人工复核闭环

### 4.1 闭环流程

```
自动识别 → validate_plate（status / trust / warnings / suggestion / needs_review）
   ├─ success：徽章绿「识别成功」，可直接使用；仍允许人工改写
   ├─ warning：徽章黄「待人工复核」，提示条展示首要原因；可编辑号码
   └─ failed：徽章红「识别失败」，禁止保存；可人工录入
        ↓ 人工确认或改写
compare_correction(auto_text, corrected_text)
        ↓
状态「已复核」（蓝）/ 历史表留痕 / 统计「成功·待复核·失败·已复核」/ CSV 24 列导出
```

- **GUI 落地**：结果区号码可编辑 +「确认修正」；`CompareView` 展示修改前后；徽章/提示条/评分条（可信度、识别置信度、检测置信度）；历史表含「状态」「复核状态」「复核时间」；`导出 CSV` 24 列（UTF-8-SIG），字段含自动识别号码、最终号码、是否人工修正、可信度/识别/检测评分、5 段耗时、增强模式、预警/问题信息等（`gui/records.py:CSV_FIELDS`）。
- **实测**：`scripts/gui_smoke.py` 在 `QT_QPA_PLATFORM=offscreen` 下启动真实 `MainWindow` 并注入真实图片，**321/321 断言通过**（16:45:44–16:46:11，含 warmup 19.71 s）；批量 5 张（3×C1 + v051 C2 倾斜 + v251 C7）→ 成功 2、待复核 2、失败 1；C7 自动识别「皖A18866」→ 人工修正为「MH01AY8866」→ 徽章变蓝「已复核」、CSV 7 行 24 列、保存 8 个产物文件；截图 6 张：`gui_main.png`、`gui_result.png`、`gui_batch.png`、`gui_failed.png`、`gui_c7_foreign_pending.png`、`gui_correction.png`（`docs/gui_design.md`、`results/gui_smoke/smoke_summary.json`）。
- **修正度量**：`compare_correction(auto_text, corrected_text)` 返回 `{corrected, before, after, changed_chars, note}`；两侧先 `normalize_text`（去空格/分隔符、大写），`changed_chars` 为 **Levenshtein 编辑距离**（插入/删除/替换各 1），不是逐位比较；规范化后相等 → `corrected=False, changed=0`，note「人工确认：修正文本与自动识别一致（规范化后无差异）」；`corrected_text` 为空/None → 视为未修正并说明；类型错误抛 `TypeError`。**局限**：编辑距离只度量「改了多少字符」，不判断「改后是否正确」——正确性需与 GT 比对（实验/报告层），`corrected=False` 且 `before != gt` 表示「人工确认了错误结果」，演示中应避免。

### 4.2 复核成本与收益（可引用的口径）

- 需复核行 = warning + failed = 156 + 4 = **160/250 = 64.0%**（大陆可靠真值 250 行，pass1 口径；`needs_review` 比例 77.5% 含港澳/外国等）；这是「保守策略」的代价：用较高复核量换取 `failed` 0 正确、`trust < 0.80` 0 正确、港澳/外国 0 放行。
- 收益侧：`success` 组 86/90（95.6%）正确、`trust ≥ 0.90` 组 173/184（94.0%）正确；`trust < 0.80` 的 38 行全部被拦下且全部错误 → 复核优先级的排序是有效的。
- 本轮**未做真实用户复核实验**：复核「准确率提升」未测；GUI 的修正闭环用 C7 样本做流程验证（修正为人工判读值，非模型识别值），报告中不将人工修正计入自动识别准确率。
- 后续可做：在 400 张上模拟「按 trust 排序的复核预算—错误拦截率」曲线；比较「仅 trust 阈值」「trust + 画质」两种复核策略；记录真实用户修正耗时与修正字符数分布（`compare_correction` 已可汇总 `changed_chars`）。

---

## 5. 测试覆盖与可复现性

- `tests/test_innovation.py`：17 个测试类、150 个测试函数（参数化展开 **368 项**），覆盖质量指标/标签/质量分公式、自适应算子与零改动、`legacy_fixed` 逐像素一致、Gamma/CLAHE/非锐化/去噪分量、耗时约束、地区/格式/颜色/提示映射、真实 P1/P2/C1/C3/C5 分布与逐图断言、`validate_detection`/`validate_plate` 状态机与文案、`trust` 公式与浮点边界、直通权重、`compare_correction` 的 Levenshtein 与类型错误。
- `tests/test_core.py` 27 项 + `tests/test_experiments.py` 22 项 → 全量 **417 passed**（`pytest tests/ -q`，16:43 复跑；`pytest` 直接在仓库根跑会收集 `tools/` 下的临时脚本，务必带 `tests/`）。
- 复现：`.venv/Scripts/python.exe -m pytest tests/test_innovation.py -q`；实验数据 `results/experiments/exp10/`、`results/experiments/ablation/`、`results/experiments/master/`、`results/reports/experiment_results.json`；参数标定见 `docs/innovation_spec.md §2.3`、`§3.7`。

---

## 6. 诚实边界汇总

| 事项 | 结论 |
|---|---|
| 自适应增强是否提升整牌准确率 | **未证明**；175 配对下 126/125/128，p≥0.60，只能称「不显著、不退化 + 条件触发/可解释/低耗时」 |
| 自适应增强是否省时 | 是：增强分量 1.57 ms vs 133.53 ms（全量 280 行均值；触发样本 3.59 vs 164.71 ms）；触发率 43.6% vs 81.1% |
| `trust_score` 能否当概率用 | **不能**；启发式加权分，0.80–0.90 灰区仅 28.6% 正确 |
| 校验层能否拦住所有错误 | 不能；4 张 success 假通过均为裁剪直通的高置信合法 7/8 位串；省简称误读与 8 位漏认是典型漏网模式 |
| 港澳/外国/特殊车牌 | 不支持自动识别；一律 warning/failed、0 行 success；不宣称识别正确 |
| 人工复核闭环收益 | 流程与留痕已验证（GUI 321/321 断言）；「复核提升准确率」未做真实用户实验，不宣称 |
| 8 位绿牌 | 仅 P2 裁剪 20 张验证（10/20）；**车辆图上的 8 位绿牌检测未验证** |
| 数据规模 | dev 280 + 盲测 30 + 全量 400；结论仅限本数据集与单权重 |
