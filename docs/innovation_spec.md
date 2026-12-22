# 创新模块设计规格（Innovation Spec）

> **文档定位**：本文件是三个创新模块（质量感知自适应增强 / 地区-格式-可信度校验 / 人工复核闭环）的
> **实现依据与标定记录**，供 `docs/innovation.md`、`docs/technical_report.md` 第 8 章及第 9 章引用。
> 数值以本文为准；与旧草稿不一致处见 §7「给 report-dev 的同步清单」。
>
> **数据快照**：`tests/test_innovation.py` 15:50 版（368 项全绿，16:29 复跑）；`results/experiments/exp10`、
> `results/experiments/ablation`、`results/reports/experiment_results.json` 为 16:39 重跑版；
> `results/experiments/master/per_sample.csv` 为 15:45 版（最终配置 adaptive/rgb）；质量/耗时标定审计
> 16:36–16:45 由 `.venv/Scripts/python.exe`（OpenCV 5.1.0、NumPy 2.x）实测。
> 标定原始输出在 `tools/tmp/innovation_audit_calib.txt`、`tools/tmp/innovation_audit_exp_final.txt`、
> `tools/tmp/innovation_audit_master_final.txt`（本机临时目录，不随仓库交付）。

---

## 0. 一页速览（结论先行）

| 创新 | 一句话 | 关键实测证据 |
|---|---|---|
| 创新一：质量感知自适应增强 | 先用 4 个可解释指标给车牌图"体检"（暗/低对比度/模糊/噪声），**正常图零改动**，只对触发标签做对应算子（去噪→Gamma→CLAHE→非锐化） | 440×140 单张耗时：正常图 **0.46 ms**（传入 quality）/ 1.30 ms（含分析）；C3 极暗 **6.16 ms**；C5 模糊 **3.05 ms**；对照 legacy 固定增强 195.8 ms（本机微基准）／端到端 enhancement 分量 133.5 ms。C3 极暗裁剪 14/14 触发（增强后 normal 7 / low_contrast 5 / dark 2），C5 模糊裁剪 28/28 触发（normal 14 / blurry 9 / low_contrast 5），C1 正常裁剪 **0/35 改动**。整牌/字符准确率三臂差异不显著（见 §2.7），价值在条件触发、可解释、低耗时 |
| 创新二：地区-格式-可信度校验 | 地区判定（32 省+港澳+外国+特殊）→ 格式规则 → 颜色分类 → YOLO 检测/角点几何校验 → `trust_score` 加权分 → 三态状态机（success/warning/failed）与建议 | P1 蓝牌 21/21、P2 绿牌 14/14；`trust_score` 在 master 232 行可靠大陆真值上：`<0.80` 的 35 行 **0 行正确**、`0.80–0.90` 仅 8/27=29.6%、`≥0.90` 160/170=94.1%；`RECOG_WARN_MIN=0.65` 以下 0/13、以上 168/219=76.7%；warning 中 93 张其实正确（偏保守） |
| 创新三：人工复核闭环 | 三态分流 → 黄/红转人工核对 → 记录人工修正 → `compare_correction` 量化"改了多少字符、是否改对"；`needs_review` 与建议文案指导操作 | `compare_correction` 用 Levenshtein 编辑距离；规范化等价（空格/大小写/分隔符）不算修正；`changed=0` 表示人工确认一致 |

**对外口径参数表（report-dev 可直接引用）**

| 项 | 口径值 | 出处 |
|---|---|---|
| 质量阈值 | 偏暗 `brightness<70`；低对比度 `contrast<40`；模糊 `sharpness<100`；噪声 `noise>12` | `src/config.py` `QUALITY_*` |
| 质量分权重 | 亮度 0.25 / 对比度 0.25 / 锐度 0.30 / 噪声 0.20；理想亮度 128；对比度参考 60（1.5×40）；锐度参考 600（6×100，对数归一）；噪声参考 30（2.5×12） | `src/image_quality.py` |
| level 主导项 | 单标签→该标签；多标签按严重度（暗 `(70-b)/70`、模糊 `(100-s)/100`、噪声 `(n-12)/24`；**暗触发时低对比度不参与主导项竞争**）；最重项 ≥1.5×次重项→取最重项，否则 `mixed` | 同上 |
| 自适应目标亮度 | **110**（Gamma 后若再经 CLAHE，最终约 110–125）；Gamma 搜索范围 **[1.0, 4.0]**，18 次二分 | `src/image_enhancement.py` `ADAPTIVE_TARGET_BRIGHTNESS`、`ADAPTIVE_GAMMA_RANGE` |
| CLAHE | **clipLimit=3.0**，tile **8×8**（LAB 的 L 通道） | `ADAPTIVE_CLAHE_CLIP`、`ADAPTIVE_CLAHE_TILE` |
| 非锐化 | amount **0.6**，sigma **1.2** | `ADAPTIVE_UNSHARP_*` |
| 自适应去噪 | 轻度双边滤波 **d=7, sigmaColor=45, sigmaSpace=45**（`strength="mild"`）；对照图不用 fastNlMeans | `ADAPTIVE_DENOISE_STRENGTH`、`_DENOISE_PRESETS` |
| 算子顺序 | 去噪 → Gamma → CLAHE → 非锐化；正常图不处理并逐像素原样返回 | `adaptive_enhance` |
| legacy 固定增强 | `fastNlMeansDenoisingColored(img,None,6,6,7,21)` → LAB L 通道 CLAHE(clip=2.0, 4×4) → `addWeighted(enhanced,1.6,GaussianBlur(sigma=1.5),-0.6,0)`；与原 demo **逐像素一致（最大差 0）** | `legacy_fixed_enhance` |
| 地区 | `MAINLAND_PROVINCES` = 31 省简称 +「藏」= **32** 个（`config.CHARS` 仍 31 个、无「藏」，模型不可输出藏；校验层接受真实西藏牌）；港澳/外国/特殊车牌 `supported=False` | `src/plate_region.py` |
| 号码格式 | 7 位：`^[省][A-HJ-NP-Z][A-HJ-NP-Z0-9]{5}$`；8 位新能源：第 3 位或末位为 `D/F`（其余为字母数字，字母不含 I/O）；特殊：首位∈使领警学挂港澳试超，或 `WJ` 前缀，或省简称+含特殊字符 | 同上 |
| 颜色分类 | HSV：蓝 H∈[95,130],S≥70,V≥50；绿 H∈[35,95],S≥55,V≥50；黄 H∈[15,35],S≥70,V≥70；白 S≤45,V≥150；黑 V≤60；去四周 4%；色度色≥0.10、白/黑≥0.30；白/黑为主时若色度色<0.35 且白/黑>2×色度色→判白/黑，否则判色度色；否则 unknown | 同上 |
| 检测/几何阈值 | 框面积比 ∈[0.1%, 85%]；宽高比 ∈[1.0, 9.0]；四角点多边形面积 ≥0.05% 图像且 ≥35% 检测框；角点越界容差 5%；置信度 0.30/0.35 两档 | `src/plate_validator.py` |
| trust 公式（detected） | `0.60·识别 + 0.20·检测 + 0.10·格式 + 0.10·原车图质量`；格式分：合法 1.0 / 地区不支持或未知 0.4 / 非法 0.0；原车图质量缺省 0.7 | `src/config.py` `TRUST_WEIGHTS`；`src/plate_validator.py` |
| trust 公式（裁剪图直通） | `0.75·识别 + 0.125·格式 + 0.125·质量`；跳过检测；固定说明性 warning（不触发黄灯），不报"缺少检测置信度" | `config.CROP_PASSTHROUGH_TRUST_WEIGHTS` |
| 状态阈值 | `TRUST_SUCCESS_MIN=0.80`；`TRUST_REVIEW_MIN=0.55`；`RECOG_WARN_MIN=0.65`；`DET_WARN_MIN=0.30`；`DET_LOW_CONF=0.35`；`CHAR_LOW_CONF=0.50`；比较统一用 `< 阈值 − 1e-9`（`_THRESHOLD_EPS`） | `src/config.py`；`src/plate_validator.py` |
| 三态 | `success`（绿）/`warning`（黄）/`failed`（红）；`needs_review = (status != "success")`；`level = green/yellow/red` | `src/plate_validator.py` |
| 人工修正 | `compare_correction`：规范化后 Levenshtein 编辑距离；空/None→未修正；一致→`corrected=False, changed=0` | 同上 |

---

## 1. 模块与接口

### 1.1 文件清单（创新模块，均为本人工件）

| 文件 | 行数/大小 | 职责 |
|---|---|---|
| `src/image_quality.py` | 238 行 / 11 KB | 质量感知层：`analyze_quality(image_bgr)` 输出 4 指标 + 标签 + 质量分 + issues |
| `src/image_enhancement.py` | 435 行 / 20 KB | 增强层：`adaptive_enhance`、`legacy_fixed_enhance` 及 5 个可单测算子 |
| `src/plate_region.py` | 792 行 / 35 KB | 地区/格式/颜色：`MAINLAND_PROVINCES`、`REGION_SPECS`、`classify_region`、`validate_region_format`、`classify_plate_color`、`normalize_text`、`hint_from_category`、`register_region`/`get_region_spec`、`find_illegal_chars` |
| `src/plate_validator.py` | 812 行 / 39 KB | 校验/评分/状态机：`validate_detection`、`validate_plate`、`compare_correction` |
| `tests/test_innovation.py` | 2625 行 / 129 KB | 17 个测试类、150 个测试函数（参数化展开 368 项） |
| `docs/innovation_spec.md` | 本文件 | 规格与标定记录 |

依赖：仅 `src/config.py`、NumPy、OpenCV、标准库。

### 1.2 公开接口（以当前实现为准）

```python
# image_quality.py
analyze_quality(image_bgr, *, dark_threshold=None, low_contrast_threshold=None,
                blur_threshold=None, noise_threshold=None) -> dict
# 返回键：brightness, contrast, sharpness, noise, is_dark, is_low_contrast, is_blurry,
#         is_noisy, level, issues, quality_score, elapsed_ms

# image_enhancement.py
adaptive_enhance(image_bgr, quality=None) -> (enhanced_bgr, info)
legacy_fixed_enhance(image_bgr) -> (enhanced_bgr, info)
gamma_correct(image, gamma) -> ndarray
clahe_enhance(image, clip_limit=2.0, tile_grid=(8, 8)) -> ndarray   # 独立算子默认 2.0；adaptive 内部传 3.0
unsharp_mask(image, amount=0.6, sigma=1.2) -> ndarray
denoise_image(image, strength="mild") -> ndarray
solve_gamma_for_brightness(image, target=110.0) -> float

# plate_region.py
MAINLAND_PROVINCES: frozenset[str]          # 32 个
REGION_SPECS: dict[str, RegionSpec]          # mainland / hongkong / macau / foreign / unknown
normalize_text(text) -> str
classify_region(text, hint=None, plate_bgr=None) -> dict
validate_region_format(text, region) -> dict   # {"format_valid", "reason", "expected"}
classify_plate_color(plate_bgr) -> dict        # {"color", "plate_type", "ratios", "method"}
hint_from_category(cat_code, sub_name=None) -> str | None
find_illegal_chars(text, region) -> list[str]
register_region(key, spec) -> None
get_region_spec(key) -> RegionSpec

# plate_validator.py
validate_detection(bbox, keypoints, image_shape, detection_confidence) -> dict
validate_plate(plate_text, *, region="mainland", hint=None, detection_confidence=None,
               recognition_score=None, char_scores=None, quality=None,
               detection=None, plate_bgr=None, plate_quality=None,
               image_shape=None, source_mode="detected") -> dict
compare_correction(auto_text, corrected_text) -> dict
```

`validate_plate` 返回键：`status, level, is_empty, length_ok, illegal_chars, format_valid, region,
region_supported, plate_type, plate_type_cn, trust_score, recognition_score, detection_confidence,
issues, warnings, needs_review, suggestion`（`plate_type_cn` 与 `plate_type` 同值，为契约扩展字段）。

### 1.3 与 `docs/architecture_contract.md` 的差异（均为向后兼容扩展，需在报告/契约注记）

1. **`MAINLAND_PROVINCES` 为 32 个（31 省简称 +「藏」）**：契约 §3.6 写 31 个。原因：`config.CHARS`
   是 LPRNet 的 65 类字符表（含「西」不含「藏」），**绝不修改**；但真实西藏车牌（藏A…）若被拒绝会
   造成明显误判。折中：**校验层接受「藏」，模型仍只能输出 31 省简称**；「藏」不会出现在 LPRNet 输出中，
   因此对现网 pipeline 行为零影响（已用 `tests/test_core.py` 与 v001/v101/v182/p001/p031 端到端
   抽检确认；master 15:45 数据无任何「藏」样本或预测）。`classify_region` 判定仍把「藏」当作省简称；
   `validate_region_format("藏A12345","mainland")→True`。
2. **`validate_plate` 新增关键字参数**：`plate_quality`（矫正后车牌质量，仅用于画质预警）、
   `image_shape`（图像 (H,W)，也可放 `detection["image_shape"]`）、`source_mode`（`"detected"` |
   `"crop_passthrough"`）。均有默认值，不传时等价于契约签名；pipeline 已按新参数接线。
3. **`validate_plate` 返回多一个 `plate_type_cn` 键**（与 `plate_type` 值相同）。
4. **`region` 参数语义**：`region` 默认 `"mainland"` 视为"自动判定地区"；当 `hint` 为 None/"auto"
   且 `region` 为 hongkong/macau/foreign/hk_macau 时作为地区提示；需强制按大陆处理请传 `hint="mainland"`。
5. **`detection` 可传 None**：无检测信息时回退到显式 `detection_confidence` 参数（兼容旧调用）。
6. **`validate_plate` 不返回 `region_hint`**（契约 §2 该字段属于 pipeline 返回）；`region_hint` 由
   `hint_from_category` 计算后保留在 pipeline 结果中。

---

## 2. 创新一：质量感知自适应增强

### 2.1 质量感知层（`image_quality.py`）

#### 2.1.1 四项指标（均为可解释、低开销、逐图计算）

| 指标 | 定义 | 计算 |
|---|---|---|
| `brightness` | 灰度均值（0–255） | `gray = BGR2GRAY`（0.114B+0.587G+0.299R）；`mean(gray)` |
| `contrast` | 灰度标准差 | `std(gray)`（总体标准差） |
| `sharpness` | 清晰度（越大越清晰） | `cv2.Laplacian(gray, CV_64F).var()`；对焦准确/字符边缘越锐利越大，模糊图趋近 0 |
| `noise` | 鲁棒噪声 sigma 估计 | `lap = 3×3 拉普拉斯([0,1,0;1,-4,1;0,1,0])`；`sigma = median(|lap|) / (0.6745·√20)`；用中位数抵抗字符边缘等少量强响应 |

#### 2.1.2 阈值与标签（全部来自 `config`，可在调用时覆盖）

| 标签 | 条件 | 默认阈值 | 物理含义 |
|---|---|---|---|
| `is_dark` | `brightness < T_b` | 70 | 平均亮度低于 70 视为偏暗（夜间/背光） |
| `is_low_contrast` | `contrast < T_c` | 40 | 灰度标准差低于 40 视为低对比度（雾天/过曝/逆光） |
| `is_blurry` | `sharpness < T_s` | 100 | Laplacian 方差低于 100 视为模糊（字符边缘不锐利） |
| `is_noisy` | `noise > T_n` | 12 | 估计噪声 sigma 大于 12 视为噪声偏大 |

#### 2.1.3 `level` 主导项规则（多标签时的"主因"）

- 无标签 → `normal`；仅一个标签 → 该标签。
- 多标签：按归一化严重度排序：暗 `(T_b−b)/T_b`、模糊 `(T_s−s)/T_s`、噪声 `(n−T_n)/(2T_n)`；
  **`is_dark` 触发时低对比度不参与主导项竞争**（偏暗图几乎必然低对比度，低对比度是伴随现象，
  避免夜间图被判成 `mixed` 掩盖"先提亮"主因；`is_low_contrast` 标志位与 issues 仍照实给出）。
- 最严重项严重度 ≥ `DOMINANCE_RATIO(1.5)` × 次严重项 → 取最严重项为 `level`；否则 `mixed`。
- `issues` 列出全部触发项，中文短句（可直接显示在 GUI）：
  `图像偏暗（平均亮度 40.6 < 70）`、`对比度偏低（灰度标准差 16.1 < 40）`、
  `图像偏模糊（Laplacian 方差 87.7 < 100）`、`噪声偏大（估计 sigma 20.2 > 12）`。

#### 2.1.4 `quality_score`（0–1，启发式质量分，不是校准概率）

```
quality_score = 0.25·brightness_score + 0.25·contrast_score
              + 0.30·sharpness_score + 0.20·noise_score
brightness_score = 1 − min(1, |brightness − 128| / 128)
contrast_score   = min(1, contrast / (1.5·40))            # 参考 60
sharpness_score  = min(1, log1p(sharpness) / log1p(6·100))  # 参考 600；跨数量级用对数
noise_score      = 1 − min(1, noise / (2.5·12))            # 参考 30
```
子分参考值由阈值派生（1.5×/6×/2.5×），保证"刚过阈值"的图质量分约在 0.6–0.8、正常图 0.85–0.97。
`quality_score` 被三处复用：增强决策、`validate_plate` 的 `quality_score` 分量（原车图质量）、
GUI/报告展示。

#### 2.1.5 输入与异常

接受 uint8 的 BGR（H×W×3），兼容灰度（H×W）、单通道（H×W×1）、BGRA（H×W×4）；`None`/非 ndarray/
空图/非 uint8/通道数非法/尺寸 <3×3 → `ValueError`（中文文案，测试覆盖）。阈值为非正数或非有限值 →
`ValueError`。

### 2.2 自适应决策与算子（`image_enhancement.py`）

#### 2.2.1 标签 → 算子（仅对触发的标签执行对应算子）

| 触发标签 | 算子 | 参数 | 说明 |
|---|---|---|---|
| `is_dark` | Gamma 校正 | 目标灰度均值 **110**，gamma∈[1.0, 4.0] 二分 18 次 | 提亮；近全黑图在 gamma=4.0 截断 |
| `is_low_contrast` | LAB 的 L 通道 CLAHE | **clipLimit=3.0**，tile **8×8** | 局部对比度增强，避免全局拉伸过曝 |
| `is_noisy` | 轻度保边去噪 | 双边滤波 **d=7, σ_color=45, σ_space=45**（`"mild"`） | 保字符边缘、耗时可控 |
| `is_blurry` | 非锐化掩模 | **amount=0.6, sigma=1.2** | 限制强度避免过冲/光晕 |
| 无触发（正常） | 不处理 | — | **逐像素原样返回**（`applied=False, methods=[]`） |

注意：`is_dark` 与 `is_low_contrast` 可同时为 True（如合成暗图对比度 16.1 < 40）→ 同时触发 Gamma 与
CLAHE；`level=dark` 只表示"主因是暗"，不表示"只做 Gamma"。实现中算子执行只看各标签布尔值。

#### 2.2.2 Gamma 求解（`solve_gamma_for_brightness`）

`out = 255·(in/255)^(1/gamma)`（gamma>1 提亮）。对候选 gamma 构造 256 项 LUT，用各通道直方图估算
变换后的灰度均值（0.114B+0.587G+0.299R，无需逐像素变换），在 [1.0, 4.0] 上二分 18 次逼近目标 110。
超大图估算时按步长抽样（`pixels > 4M` 时 `step = ceil(sqrt(pixels/4M))`），避免 bincount 内存峰值
（24 MP 整帧曾因此出现内存压力）。

#### 2.2.3 各算子

- **`gamma_correct(image, gamma)`**：256 项 LUT 查表（`round` 取整），gamma=1 时逐像素恒等；
  非法 gamma（≤0 或 >10）→ `ValueError`；灰度/非 ndarray → `ValueError`。
- **`clahe_enhance(image, clip_limit=2.0, tile_grid=(8,8))`**：BGR→LAB，仅对 L 通道做 CLAHE，再合回 BGR
  （直接对 BGR 三通道分别做 CLAHE 会引入色偏）。独立算子默认 `clip_limit=2.0`（与原 demo 一致）；
  `adaptive_enhance` 内部以 `ADAPTIVE_CLAHE_CLIP=3.0` 调用。clip_limit ≤0 或 tile 非正 → `ValueError`。
- **`unsharp_mask(image, amount=0.6, sigma=1.2)`**：`out = img + amount·(img − GaussianBlur(img, σ))`，
  `amount=0` 时逐像素恒等；`amount<0` 或 >3、`sigma` ≤0 或 >10 → `ValueError`。
- **`denoise_image(image, strength="mild")`**：`mild` → 双边滤波 d=7/45/45；`medium` →
  `fastNlMeansDenoisingColored(h=4,hColor=4,7,15)`；`strong` → h=6,hColor=6,7,21（与 legacy 同）。
  仅 `mild` 用于自适应路径（毫秒级）；`fastNlMeans` 留给 legacy 对照与手动强去噪。
- **`legacy_fixed_enhance`**：见 §2.6。

#### 2.2.4 链式顺序与"正常图零改动"

顺序固定 **去噪 → Gamma → CLAHE → 非锐化**（先抑噪避免 Gamma/CLAHE 放大噪声；Gamma 在 CLAHE 前
保证亮度目标；非锐化最后做，避免被后续滤波抹掉）。只调用触发标签对应的算子；无触发时返回输入副本
（`allowed` 的逐像素相等，测试 `np.array_equal` 与 `(out==in).all()` 双重断言）。
`adaptive_enhance` 不改变尺寸/长宽比/dtype；输入校验同 `analyze_quality`（非 BGR uint8 → `ValueError`）。

#### 2.2.5 返回的 `info`

`{"mode": "adaptive", "applied": bool, "methods": [...], "params": {...}, "before_quality": {...},
"after_quality": {...}, "elapsed_ms": float, "note": str}`；正常图 `note="原图质量正常，未做增强（原样返回，像素不变）"`，
`after_quality` 与 `before_quality` 数值一致（拷贝）。`methods` 按执行顺序；`params` 记录实际生效参数
（如 `{'gamma': 2.25, 'clahe': {'clip_limit': 3.0, 'tile_grid': [8, 8]}}`），便于实验复现。
`legacy_fixed_enhance` 的 `info`：`mode="legacy_fixed"`、`applied=True`、`methods=["denoise","clahe","unsharp"]`、
`params` 含 `h=6,hColor=6,7,21`、`clip_limit=2.0, tile_grid=[4,4]`、`unsharp amount=0.6, sigma=1.5, weight=1.6/-0.6`。

### 2.3 参数标定记录（在哪里、为什么这样定）

标定数据：合成图 7 张（暗/低对比度/轻模糊/重模糊/噪声/暗+噪/正常，配方见附录 A）+ 真实图
（P1 21 张蓝牌裁剪、P2 14 张绿牌裁剪、C1 35 张正常、C3 14 张极暗 CCPD-DB 裁剪、C5 28 张模糊 CCPD-Blur/FN
裁剪；C3/C5 裁剪按 `plate_bbox` 从原图裁剪后 resize 440×140，即 pipeline 实际输入口径；完整分布见 §2.4）。

#### 2.3.1 目标亮度 `target=110`（而非 115/120）

- 合成暗图（b=40.6）：γ=2.25 → 亮度 **120.5**（最终落点还受 CLAHE 抬升影响），对比度 16.1→23.1。
- C3 极暗裁剪（中位 b=21.8）：增强后亮度中位 **115.2**（范围 64.6–196.2；仅 2 张过暗残留）。
- 若 γ 后还触发 CLAHE，亮度会再抬升约 5–10：取 110 使最终落在 **110–125** 合理曝光带。
- 在 clip=2.0 下对 target=110/115 做过对照，C3/C5 的水平分布接近；取更保守的 110（避免已较亮图过曝、
  减少噪声放大）。注意最终 CLAHE 调到 3.0 后亮度抬升更明显，110 更合适。
- 局限：γ∈[1.0,4.0] 上限使极近全黑图（C3 的 v107 b=9.0、v112 b=9.5）增强后亮度仅约 65（仍 <70，
  判 `dark`）；继续抬 γ 会放大噪声与误码，故接受 2/14 残留。

#### 2.3.2 CLAHE `clip=3.0`（2.0→3.0→4.0 对比）

| clip | 合成/真实证据 | 结论 |
|---|---|---|
| 2.0 | C5 裁剪 after：normal 仅约 5/28，low_contrast 约 7/28（多数模糊图仍低对比度）；C3 全图 after normal 约 13/28 | 对低对比度/模糊图提升不足 |
| **3.0** | C5 裁剪 after：**normal 14/28**、blurry 9、low_contrast 5；C3 裁剪 after：normal 7、low_contrast 5、dark 2；C3 全图 after normal 17/28；C5 裁剪 after 噪声中位仅 2.0（<12，无过噪） | **选定**：显著改善低对比度，且未引入噪声/过增强告警 |
| 4.0 | C3 全图 normal 约 19/28，但 dark 残留仍 2、噪声放大风险上升；C5 无实质增量 | 收益递减，不取 |

#### 2.3.3 非锐化 `amount=0.6, sigma=1.2`（模糊可恢复边界）

- 合成轻模糊（σ=1.2，s=87.7）：→ **134.8**（normal）；σ=1.3：71.5→105.2（刚过 100）；σ=1.35：66.1→94.9
  （仍 blurry）；σ=3.0：9.3→12.0（重度模糊不可恢复）。
- C5 裁剪 28 张：before 全部 `blurry`（s 中位 13.0）；after normal 14 / blurry 9 / low_contrast 5。
  残留 blurry 的是低 Laplacian 方差（<40）的强模糊/远距离小牌（如 v182 s=21.1、v206/v210/v211/v212/v214/v216/v219）；
  7 张 CCPD-FN 由 unsharp+CLAHE 后 normal（s 中位 102.2）。
- 结论：0.6/1.2 对"轻度模糊与低对比度造成的低清晰度读数"有效；对强运动/失焦模糊只能有限提升，
  且不会把 s<40 的图硬拉到 normal（质量分提升但仍判 blurry，交人工复核）。

#### 2.3.4 去噪 `mild`（双边 d=7/45/45）

- 合成噪声图（n=20.2，s=8727）：→ n=**11.27**（<12，level normal）、s 8727→4546（仍锐利）；
  质量分 0.822→0.876。
- 选择双边 `mild` 而非 `fastNlMeans`：单张耗时 ~1 ms 级（legacy fastNlMeans 约 100–200 ms）；
  不损伤字符边缘。**局限**：暗+噪声合成图（b=50.3, n=19.2）经 denoise 后又被 Gamma/CLAHE 放大，
  n 19.2→**39.1**、level 变 noisy、sharpness 7112→31542（过增强）：当前链路对"极暗且高噪"输入未做
  去噪强度自适应，属已知局限（真实 C3 极暗图噪声很低 n≤0.7，不受影响）。

#### 2.3.5 质量阈值（70/40/100/12）与真实数据的关系

- P1/P2：全部对比度 ≥41.4、锐度 ≥220.8、噪声 ≤6.3 → 仅 3 张因亮度 65.1–66.0 判暗（p003/p012/p044）；
  其余 32 张 normal。说明阈值不误伤正常车牌。
- C3 极暗裁剪：13/14 偏暗、14/14 低对比度、14/14 模糊（before s 4.8–63.8）；C3 全帧 Night 12 张
  11 张偏暗、10 张低对比度、7 张模糊。
- C5 模糊裁剪：28/28 模糊；CCPD-Blur 14 张中 13 张低对比度；CCPD-FN 7 张低对比度、2 张偏暗。
- C1 全帧：5/35 模糊（整帧中车牌占比小导致 Laplacian 方差低），但裁剪到 440×140 后 **35/35 normal**
  → 增强决策应使用"矫正后车牌裁剪图"质量（pipeline 传入 `plate_quality`）；全帧质量仅用于 GUI 诊断。

### 2.4 真实数据观测（质量分布，min / median / max）

> 口径：`brightness`、`contrast`、`sharpness`（Laplacian 方差）、`noise`（sigma 估计）；
> 整帧图长边 ≤1280 缩放；裁剪图按 `plate_bbox` 裁剪后 resize 440×140（pipeline 实际输入）。
> 原始数据见 `tools/tmp/innovation_audit_calib.txt` §2–§5。

**A. 原始车牌裁剪图（P1/P2，颜色与画质基线）**

| 场景 | n | 亮度 | 对比度 | 锐度 | 噪声 | 质量分 | level 分布 | 自适应触发 |
|---|---|---|---|---|---|---|---|---|
| P1 蓝牌 | 21 | 65.5 / 98.0 / 158.9 | 45.1 / 60.9 / 75.1 | 233.1 / 709.6 / 2845.4 | 1.3 / 3.0 / 5.0 | 0.842 / 0.912 / 0.943 | normal 19, dark 2 | **2/21**（p003、p012，仅 gamma→110.0） |
| P2 绿牌 | 14 | 65.1 / 109.9 / 140.9 | 41.4 / 59.4 / 68.0 | 220.8 / 697.5 / 1984.4 | 1.7 / 3.1 / 6.3 | 0.778 / 0.918 / 0.966 | normal 13, dark 1 | **1/14**（p044，仅 gamma→110.0） |

P1/P2 增强后（3 张）：亮度 110.0、对比度 48.9–64.6、锐度 549.8–2801.0、噪声 3.3–7.0（均 <12），
level 全部 normal；质量分 0.893–0.941。

**B. 整帧图质量（长边 ≤1280；用于 GUI 诊断/阈值合理性佐证）**

| 场景 | n | 亮度 | 对比度 | 锐度 | 噪声 | 质量分中位 | level 分布 |
|---|---|---|---|---|---|---|---|
| C1 CCPD-Base 正常光照正面 | 35 | 56.6 / 121.4 / 177.2 | 40.2 / 65.7 / 95.0 | 65.4 / 172.5 / 606.4 | 0.0 / 0.0 / 1.0 | 0.912 | dark 1, normal 29, blurry 5 |
| C3 CCPD-DB 极暗光 | 14 | 12.3 / 27.5 / 138.7 | 10.7 / 31.3 / 85.3 | 9.7 / 26.6 / 464.6 | 0.0 / 0.0 / 1.0 | 0.586 | dark 4, normal 1, mixed 6, blurry 3 |
| C3 adverse_lpr Night 夜间 | 12 | 35.0 / 46.7 / 84.0 | 14.1 / 27.7 / 45.7 | 20.5 / 74.4 / 154.6 | 0.3 / 0.8 / 2.0 | 0.585 | blurry 4, mixed 2, dark 5, normal 1 |
| C3 澳门夜间雨街 | 2 | 76.2 / 87.8 / 99.5 | 54.6 / 55.7 / 56.8 | 194.9 / 261.5 / 328.1 | 0.3 / 0.5 / 0.7 | 0.860 | normal 2 |
| C5 CCPD-Blur 模糊 | 14 | 12.2 / 114.5 / 137.8 | 12.9 / 62.2 / 82.0 | 8.7 / 43.9 / 191.0 | 0.0 / 0.0 / 0.7 | 0.843 | blurry 10, normal 3, mixed 1 |
| C5 CCPD-FN 远距离小牌 | 14 | 99.7 / 124.2 / 135.7 | 53.6 / 62.4 / 82.5 | 117.1 / 338.6 / 1813.1 | 0.0 / 0.3 / 3.0 | 0.954 | normal 14 |

**C. 车牌裁剪图（440×140）自适应前后（pipeline 实际输入口径）**

| 场景 | n | 阶段 | 亮度 | 对比度 | 锐度 | 噪声 | 质量分 | level 分布 | 触发 |
|---|---|---|---|---|---|---|---|---|---|
| C1 正常 | 35 | before | 74.0 / 114.6 / 146.4 | 42.0 / 58.7 / 72.0 | 167.1 / 271.8 / 831.9 | 1.3 / 2.0 / 3.0 | 0.767 / 0.898 / 0.960 | normal 35 | **0/35** |
| C1 正常 | 35 | after | 同 before（逐像素不变） | | | | | normal 35 | |
| C3 极暗 | 14 | before | 9.0 / 21.8 / 222.6 | 6.4 / 13.9 / 31.9 | 4.8 / 16.3 / 63.8 | 0.0 / 0.0 / 0.7 | 0.349 / 0.435 / 0.578 | blurry 3, mixed 11 | 14/14 |
| C3 极暗 | 14 | after | 64.6 / 115.2 / 196.2 | 24.8 / 41.7 / 71.5 | 191.4 / 563.7 / 2576.5 | 1.0 / 2.5 / 3.6 | 0.759 / 0.863 / 0.947 | **normal 7**, low_contrast 5, dark 2 | |
| C5 模糊（Blur 14） | 14 | before | 8.4 / 84.7 / 121.1 | 7.0 / 25.0 / 42.6 | 4.2 / 11.3 / 19.4 | 0.0 / 0.3 / 0.7 | 0.382 / 0.572 / 0.668 | blurry 12, mixed 2 | 14/14 |
| C5 模糊（Blur 14） | 14 | after | 90.1 / 102.9 / 122.1 | 29.7 / 42.8 / 53.1 | 21.1 / 187.2 / 2722.6 | 1.0 / 2.0 / 2.3 | 0.693 / 0.816 / 0.894 | normal 7, low_contrast 5, blurry 2 | |
| C5 远距小牌（FN 14） | 14 | before | 63.7 / 108.3 / 147.4 | 24.3 / 39.8 / 49.3 | 7.6 / 28.0 / 54.4 | 0.7 / 0.7 / 1.0 | 0.539 / 0.703 / 0.803 | blurry 14 | 14/14 |
| C5 远距小牌（FN 14） | 14 | after | 72.3 / 114.3 / 147.4 | 42.8 / 51.9 / 64.3 | 39.1 / 102.2 / 302.1 | 1.0 / 1.8 / 3.0 | 0.708 / 0.826 / 0.936 | normal 7, blurry 7 | |
| C5 合计 | 28 | before | 8.4 / 88.6 / 147.4 | 7.0 / 31.9 / 49.3 | 4.2 / 13.0 / 54.4 | 0.0 / 0.7 / 1.0 | 0.382 / 0.616 / 0.803 | blurry 26, mixed 2 | **28/28** |
| C5 合计 | 28 | after | 72.3 / 111.6 / 147.4 | 29.7 / 46.1 / 64.3 | 21.1 / 121.2 / 2722.6 | 1.0 / 2.0 / 3.0 | 0.693 / 0.820 / 0.936 | **normal 14**, blurry 9, low_contrast 5 | |

C3 极暗 14 张逐图 after level：normal 7（v101、v102、v108、v110、v111、v119、v120）、
low_contrast 5（v104、v105、v113、v116、v117）、dark 2（v107、v112）；14/14 触发，其中 13 张
`["gamma","clahe","unsharp"]`、v110（原图偏亮 b=222.6）`["clahe","unsharp"]`。
C5 模糊 28 张逐图 after：normal 14、blurry 9（v182、v185、v206、v210、v211、v212、v214、v216、v219）、
low_contrast 5（v183、v186、v188、v193、v195）；方法组合：`["clahe","unsharp"]` 17、`["gamma","clahe","unsharp"]` 6、
`["unsharp"]` 5。

**D. legacy 固定增强对照（440×140；过增强/无效证据）**

| 场景 | 阶段 | 亮度 | 对比度 | 锐度 | 噪声 | 质量分 | level 分布 |
|---|---|---|---|---|---|---|---|
| C1 正常 35 | legacy after | 90.0 / 112.0 / 133.1 | 59.1 / 69.0 / 76.2 | **528.1 / 1003.5 / 2468.5**（锐度中位 ×3.7） | 2.7 / 3.3 / 5.6（×1.65） | 0.902 / 0.947 / 0.980 | normal 35 |
| C3 极暗 14 | legacy after | 21.8 / 38.4 / 208.7 | 16.0 / 29.4 / 50.0 | 38.1 / 107.7 / 529.7 | 0.3 / 1.0 / 2.0 | 0.512 / 0.606 / 0.846 | mixed 5, **dark 7**, normal 2 |
| C5 模糊 28 | legacy after | 21.2 / 101.9 / 133.4 | 14.1 / 52.4 / 67.6 | 50.4 / 101.3 / 313.4 | 0.3 / 1.8 / 2.7 | 0.525 / 0.829 / 0.931 | blurry 11, mixed 2, dark 2, normal 13 |

legacy 对正常图也固定做 fastNlMeans+CLAHE+强锐化（锐度 ×3.7、噪声 ×1.65，无差别过增强）；
对极暗图提升不足（b 中位 21.8→38.4，12/14 仍偏暗）；因此作为"固定增强"基线而非推荐方案。

### 2.5 耗时（440×140，5 轮 × 每轮 100 次；legacy 每轮 30 次；`.venv` Python 3.12 + OpenCV 5.1.0）

| 路径 | 每轮均值范围 | 总体 mean | median | p95 | max |
|---|---|---|---|---|---|
| `adaptive_enhance` 正常图，传入 quality（pipeline 路径） | 0.448–0.472 ms | **0.461 ms** | 0.014 ms | 5.55 ms | 6.54 ms |
| `adaptive_enhance` 正常图，quality=None（含增强前分析） | 1.225–1.428 ms | **1.300 ms** | 0.814 ms | 6.43 ms | 9.68 ms |
| `adaptive_enhance` C3 极暗裁剪，传入 quality | 6.052–6.343 ms | **6.157 ms** | 7.24 ms | 8.50 ms | 11.21 ms |
| `adaptive_enhance` C3 极暗裁剪，quality=None | 7.383–9.293 ms | 8.556 ms | 9.35 ms | 12.13 ms | 16.65 ms |
| `adaptive_enhance` C5 模糊裁剪，传入 quality | 2.983–3.087 ms | **3.047 ms** | 2.04 ms | 10.76 ms | 11.88 ms |
| `adaptive_enhance` C5 模糊裁剪，quality=None | 4.004–4.222 ms | 4.093 ms | 3.05 ms | 11.84 ms | 13.07 ms |
| `analyze_quality` 正常图 / C3 暗裁剪 | 0.990–1.023 / 0.860–0.909 ms | 1.003 / 0.890 ms | 1.00 / 0.89 ms | 1.17 / 1.03 ms | 2.12 / 1.72 ms |
| `legacy_fixed_enhance` 正常图 | 134.6–220.5 ms | **195.8 ms** | 205.6 ms | 255.9 ms | 264.6 ms |

> 说明：正常图路径 `median=0.014 ms` 是因为质量正常时直接返回输入副本（计时粒度下多数调用极短），
> 均值受偶发调度抖动影响；`legacy` 的 fastNlMeans 耗时在不同系统负载下波动较大（此前单次测得
> 均值约 112 ms，本轮 195.8 ms；端到端实验 16:39 中为 133.5 ms），量级为"百毫秒级"。
> 端到端（`experiment_results.json` 16:39，dev 280）：`enhancement_ms` mean / median / p95：
> none 0 / 0 / 0；adaptive **2.064 / 0.024 / 10.277 ms**；legacy_fixed **133.531 / 150.783 / 199.240 ms**。
> 总耗时（含检测/矫正/识别）：none 121.13、adaptive 100.81、legacy 249.04 ms（均值）。none 臂先跑，
> 含预热/显存冷启，与 adaptive 的 20 ms 总耗时差不是增强带来的；可控对照看 `enhancement_ms` 分量
> （legacy 比 adaptive 多约 131 ms）。

**结论**：`adaptive_enhance` 对正常图 <1 ms（几乎零成本）、触发时 3–6 ms（440×140），较 legacy 快
1–2 个数量级；适合实时 pipeline。

### 2.6 `legacy_fixed_enhance` 精确复现

原 demo（`yolov11-lprnet-ccpd/inference/plate_recognition_pipeline_demo.py:147-156`）：

```python
denoised = cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)
lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
l2 = clahe.apply(l)
enhanced = cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)
blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.5)
out = cv2.addWeighted(enhanced, 1.6, blurred, -0.6, 0)
```

`legacy_fixed_enhance` 逐步照搬（含 `tileGridSize=(4,4)`、`GaussianBlur(σ=1.5)`、`addWeighted(1.6,-0.6,0)`），
测试 `TestLegacyFixedEnhance::test_matches_demo_formula_pixel_exact` 用独立参考实现逐像素对比：
**`np.array_equal` 为 True、最大绝对差 0**（>0 即失败），并对正常/暗/模糊/噪声/合成图逐一验证。
说明：`cv2.addWeighted` 对 uint8 的饱和截断是确定性的；本实现与 demo 使用同一 OpenCV 调用序列，
不同 OpenCV 版本间若有舍入差异由"逐像素参考实现"兜底（测试在同版本内比较）。

### 2.7 对照实验口径与结果（exp10 / ablation）

**口径**（`docs/experiment_protocol.md`，`results/experiments/exp10/` 16:39 重跑；840 行 = 3 模式 × 280 dev）：
- 三臂：`none`（无增强）/`adaptive`（质量感知）/`legacy_fixed`（固定增强）；其余 pipeline 完全一致
  （adaptive/rgb 最终配置、同一检测/矫正/识别模型、同图同 seed）。
- 识别可比集：dev 中 `label_scope=mainland_truth` 的 **175 行**（车辆 133 + 裁剪 42）；整牌逐字符严格相等
  才算正确；字符级按 1,239 个字符统计；配对检验用 exact McNemar。
- 全 dev 280 行报告状态/置信度/可信度/耗时/质量/增强（含 35 外国参考、26 港澳、无真值 50 等，不做识别准确率比较）。
- 增强触发分布（adaptive，122/280 = 43.57%）：按类 C5 28/28、C3 18、C6 17、C2 14、C7 14、C4 7、P3 13、
  P5 6、P1 2、P2 1、P4 2；方法计数 clahe 72、unsharp 105、gamma 45；C1 0/35、P1/P2 正常图 0 改动。
- 增强前后（adaptive，n=122）：质量分 0.662→0.856；亮度 97.76→123.67；对比度 37.06→52.90；
  锐度 71.56→464.33；噪声 0.85→2.64。增强后 level：normal 79、low_contrast 17、blurry 26、unchanged 158
  （280 行口径）。

**结果（16:39 `experiment_results.json`，与对 840 行 `per_sample.csv` 的直接复核一致）**

| 臂 | 整牌正确 | 整牌准确率（95% CI） | 字符正确 | 字符准确率 / macro | 编辑距离和 | 状态（success/warning/failed） | enhancement_ms mean | 总耗时 mean |
|---|---|---|---|---|---|---|---|---|
| none | 126/175 | 0.7200（0.6493–0.7812） | 1090/1239 | 0.8797 / 0.8801 | 149 | 62 / 165 / 53 | 0 | 121.13 |
| adaptive | 125/175 | 0.7143（0.6433–0.7761） | 1087/1239 | 0.8773 / 0.8777 | 152 | 62 / 165 / 53 | **2.064** | 100.81 |
| legacy_fixed | 128/175 | 0.7314（0.6613–0.7916） | 1094/1239 | 0.8830 / 0.8831 | 145 | 62 / 165 / 53 | **133.531** | 249.04 |

**配对比较（mainland 175）**：

| 比较 | both | 前者对后者错（仅前者对） | 后者对前者错（仅后者对） | 均错 | 不一致对数 | McNemar exact p | 预测变化数 |
|---|---|---|---|---|---|---|---|
| none vs adaptive | 121 | 5（v105、v113、v188、v196、p003） | 4（v099、p091、p093、p097） | 45 | 9 | 1.000 | 19 |
| none vs legacy_fixed | 120 | 6（v191、v232、p003、p009、p025、p031） | 8（v099、v111、v195、v211、v240、p032、p091、p093） | 41 | 14 | 0.7905 | 44 |
| adaptive vs legacy_fixed | 119 | 6（v191、v232、p009、p025、p031、p097） | 9（v105、v111、v113、v188、v195、v196、v211、v240、p032） | 41 | 15 | 0.6072 | 45 |

**解释（报告必须如实表述）**：
1. 三臂整牌正确数 125–128（差 ≤3 张 / ±1.7pp）、字符 1087–1094（差 ≤7 / ±0.6pp），配对 McNemar
   p 均 ≥0.60，**无统计显著差异** → **不能宣称"自适应增强提升了整体识别准确率"**。真实数据中增强
   的收益被两股力量抵消：C3/C5 触发后部分图识别改善（如 none→adaptive 4 张由错变对），也有部分
   由对变错（5 张，多为原本低质量但恰好认对的图被增强后字符边缘/噪声变化影响）。
2. 创新一的真实价值：**条件触发 + 可解释 + 低耗时 + 不破坏正常图**（C1 0/35 改动、P1/P2 正常图 0 改动、
   legacy 对正常图也过增强；adaptive 触发时 3–6 ms vs legacy 百毫秒级）。
3. 增强后质量分显著提升（0.662→0.856，+0.193），说明"增强确实改善了图像质量指标"；但
   **质量指标改善 ≠ 识别率必然提升**（LPRNet 对轻度模糊/暗图已有一定鲁棒性，且增强可能引入伪影）。
4. 建议报告口径：创新一写成"质量感知增强框架与可解释决策"，用"触发率/质量提升/耗时/不破坏正常图"
   作为主要量化指标；识别准确率用"三臂差异不显著、无退化"表述；不做"提升 X%"的宣称。

**BGR/RGB 通道消融（16:39，ablation，adaptive 臂，mainland 175；同图同配置仅换通道顺序）**

| 通道口径 | 整牌正确 | 整牌准确率 | 字符正确 | 字符准确率 | 状态（success/warning/failed） |
|---|---|---|---|---|---|
| **RGB（最终配置）** | **125/175** | 0.7143 | 1087/1239 | 0.8773 | 62 / 109 / 4 |
| BGR | 30/175 | 0.1714 | 705/1239 | 0.5690 | 10 / 161 / 4 |

配对：RGB 对→BGR 错 **98 张**；RGB 错→BGR 对 **3 张**（v105、p032、p033）；预测变化 142 张。
结论：识别前把 BGR 转 RGB（`channel_order="rgb"`）是正确性的决定性因素（整牌 +54.3pp、字符 +30.8pp）；
BGR 直接喂给 LPRNet 导致输出截断/错位（`results/experiments/_diag/channel_probe_diag.json` 佐证）。
该消融与创新一正交，但报告中应说明"增强实验全部在 rgb 口径下进行，避免通道问题污染结论"。

---

## 3. 创新二：地区-格式-可信度校验

### 3.1 地区判定（`classify_region(text, hint=None, plate_bgr=None)`）

返回 `{"region", "region_name", "plate_type", "plate_type_cn", "supported", "reason", "normalized_text", "matched_rule"}`。
`region ∈ {mainland, hongkong, macau, foreign, unknown}`（可注册自定义）。

**判定优先级**（实现顺序）：
1. 空文本（规范化后为空）→ `unknown`（无论 hint；`matched_rule="unknown_empty"`）。
2. **强制 hint**：`hint ∈ {mainland, hongkong, macau, foreign}` → 直接按该地区处理
   （`matched_rule="hint:<key>"`；mainland 内部再走自动规则 `hint:mainland/<rule>`）。
3. **自动判定**（`hint` 为 None/"auto"/"hk_macau" 或自定义 key 时）：
   - 首位 ∈ `MAINLAND_PROVINCES`（32 个）→ 走大陆规则：
     7 位普通合法 `mainland_normal_7`；8 位且第 3 位或末位为 D/F `mainland_nev_8`；
     8 位但无 D/F `mainland_8_invalid_nev_suffix`（仍归 mainland）；7/8 位其他 `mainland_invalid_chars`；
     其他长度 `mainland_length_invalid`；
   - 特殊车牌（`_is_special_text`）→ `mainland`，`plate_type="特殊车牌"`，`supported=False`，`mainland_special`；
   - 澳门：`^M[A-HJ-NP-Z]\d{4}$` → `macau`，`macau_m_prefix`（**先于香港**：MP2622 同时满足香港
     2 字母+4 数字，按澳门优先，因 M 前缀为澳门专属）；
   - 香港：`^[A-HJ-NP-Z]{1,2}\d{1,4}$` → `hongkong`，`hongkong`；
   - `hint=="hk_macau"`（P3 港澳提示）仍不匹配 → `foreign`（理由"提示为港澳车牌，但文本不符合香港/澳门/
     中国大陆号牌格式，按外国车牌处理；待扩展"）；
   - 自定义 hint（`register_region` 注册的 key）→ 该地区；
   - 其余非空 → `foreign`，`foreign_unsupported_format`。

**特殊车牌判定 `_is_special_text`**：首位 ∈ `SPECIAL_CHARS = 使领警学挂港澳试超`，或 `startswith("WJ")`，
或首位 ∈ `MAINLAND_PROVINCES` 且文本含任一 `SPECIAL_CHARS`。→ `region="mainland"`、
`plate_type="特殊车牌"`、`supported=False`（字符集不含这些字符，待扩展）。

**`MAINLAND_PROVINCES` = 32 个**：`PROVINCES`（31 个，与 `config.CHARS` 中汉字集合/顺序一致：
云京冀吉宁川新晋桂沪津浙渝湘琼甘皖粤苏蒙西豫贵赣辽鄂闽陕青鲁黑——**含「西」、不含「藏」**）+ `{"藏"}`。
`config.CHARS` 保持 31 个不变（不含藏）；新增「藏」仅用于校验层接受真实西藏车牌，模型不会输出。

**`hint_from_category(cat_code, sub_name=None)`**：P1/P2/C1/C3/C5 → `"mainland"`；P3 → 香港→`"hongkong"`、
澳门→`"macau"`、否则 `"hk_macau"`；P4 → `"foreign"`；P5 → `None`（无真值参考）；C7 → 外国→`"foreign"`、
澳门→`"macau"`、香港→`"hongkong"`、否则 `"auto"`；未知类 → `None`。

### 3.2 格式校验（`validate_region_format(text, region)` → `{"format_valid", "reason", "expected"}`）

- **大陆**（`_check_mainland`，规范化后）：
  1. 空 → `文本为空`；
  2. 特殊车牌 → `format_valid=False`，reason `字符集不含特殊字符（使/领/警/学/挂/港/澳/试/超 等），待扩展`；
  3. 首位非省简称 → `首位字符 'A' 不是中国大陆省级简称`；
  4. 长度 ∉ {7, 8} → `长度 6 位，不符合中国大陆号牌 7 位（普通）或 8 位（新能源）`；
  5. 逐位检查（最多列 4 处，`等 N 处`）：第 2 位须为字母（发牌机关代号，不含 I/O）；其余位须为字母或
     数字（不含 I/O）；非法位 → `格式不符：第 5 位 '#' 应为字母或数字（不含 I、O）`；
  6. 7 位 → `符合中国大陆 7 位普通号牌格式（省简称+字母+5 位字母数字）`；
  7. 8 位：`norm[2] in "DF" or norm[7] in "DF"` → 合法 `符合中国大陆 8 位新能源号牌格式（D/F 标识位于第 3 位或末位）`；
     否则 `8 位新能源号牌第 3 位或末位必须为 D/F（纯电/混动标识），当前均不是`。
- **香港**：`^[A-HJ-NP-Z]{1,2}\d{1,4}$`（1–2 字母+1–4 数字）；`expected="1–2 位大写字母 + 1–4 位数字，如 AB1234、A123"`。
- **澳门**：`^M[A-HJ-NP-Z]\d{4}$`（M+字母+4 数字）；`expected="M + 1 位大写字母 + 4 位数字，如 MP2622（原始写法 MP-26-22 规范化后）"`。
- **外国**：不校验格式：非空 → `format_valid=False`，reason `外国车牌无统一格式规则，未做格式校验（待扩展）`。
- **未知/空**：`False, "文本为空或无法判定地区", "—"`。
- 自定义地区：`RegionSpec.patterns` 任一 fullmatch → 合法；未注册 patterns 时仅校验非空。
- `normalize_text`：去空白/分隔符（`-`、`·`、`.`、空格、`_` 等）并转大写；`None`→`""`；非 str 抛 `TypeError`。
  例：`"MP-26-22"→"MP2622"`、`" 粤b·12345 "→"粤B12345"`、`"皖A-12 345"→"皖A12345"`。
- `find_illegal_chars(text, region)`：返回字符集外字符（去重保序）；`GIBEON`→`['I','O']`（foreign）；
  `皖A12#45`→`['#']`；`粤Z1234港`→`['港']`（大陆字符集不含港，但会先被特殊车牌规则接管）。
- **重要**：`format_valid=True` 只代表"符合大陆号牌格式"，**不保证识别正确**（见 §3.7 假通过分析）。

### 3.3 颜色分类（`classify_plate_color(plate_bgr)`）

- 返回 `{"color": blue|green|yellow|white|black|unknown, "plate_type": 蓝牌|新能源绿牌|黄牌|白牌|黑牌|未知, "ratios": {blue, green, yellow, white, black}, "method": "hsv_heuristic"}`；非法输入（None/非 ndarray/空/非 uint8/非 3 通道/<8px）→ `{"color":"unknown","plate_type":"未知","ratios":{},"method":"hsv_heuristic"}`，不抛异常。
- 去四周 `_COLOR_BORDER_CROP=0.04`（避免背景/边框干扰）→ BGR2HSV → 逐像素分类计数：
  - 蓝：`H∈[95,130], S≥70, V≥50`；绿：`H∈[35,95], S≥55, V≥50`；黄：`H∈[15,35], S≥70, V≥70`；
  - 白：`S≤45, V≥150`；黑：`V≤60`。
- 决策：取色度色（蓝/绿/黄）最大占比 `best_chroma`；白/黑取占比较大者 `best_achroma`。
  1. `best_chroma ≥ 0.10`：若 `best_achroma ≥ 0.30` 且 `best_chroma < 0.35` 且 `best_achroma > 2×best_chroma`
     → 判 `best_achroma`（抵抗过曝/反光发白），否则判 `best_chroma`；
  2. 否则若 `best_achroma ≥ 0.30` → 判 `best_achroma`；
  3. 否则 `unknown`。
- 颜色→`plate_type` 映射：蓝→蓝牌、绿→新能源绿牌、黄→黄牌、白→白牌、黑→黑牌、unknown→未知；
  随后 `plate_type` 按号码长度/地区修正（见 §3.5 的 `_plate_type_for`）：7 位绿→`绿牌`；8 位绿→`新能源绿牌`；
  8 位其他→`8 位新能源车牌`；7 位蓝/黄/白/黑→蓝牌/黄牌/白牌/黑牌；其他→`7 位普通车牌`/`未知`；
  港澳→香港车牌/澳门车牌；外国→外国车牌；特殊→特殊车牌。**颜色只影响 `plate_type` 展示标签，不影响格式校验与 trust**。
- **实测**（原始裁剪图，P1/P2）：P1 蓝牌 **21/21** 判 `blue/蓝牌`（蓝占比 0.4–0.7、绿≤0.3、白≤0.4、黑≤0.4）；
  P2 绿牌 **14/14** 判 `green/新能源绿牌`（绿 0.4–0.8、蓝≤0.2）；合计 **35/35 = 100%**，混淆矩阵为对角阵。
  在 440×140 直接 resize 口径补测仍为 **35/35（P1 蓝 21、P2 绿 14）**。master 端到端（pipeline 输出
  `plate_type` 合成标签，未单独输出颜色字段）复核：P1 21 张中 `蓝牌` 17、`8 位新能源车牌` 4
  （p003/p005/p022/p024 均为 7 位真值被多认 1 位成 8 位，按颜色+长度规则展示为 8 位新能源车牌）；
  P2 14 张中 `新能源绿牌` 7、`绿牌` 3（p034/p036/p045 被认成 7 位→展示为绿牌）、`未知` 4
  （p032/p033/p038/p043 预测长度 4/4/9/9 非法→未知）。→ **颜色分类本身在原始图与 440×140 下均 100%，
  但 pipeline 的 `plate_type` 还受识别文本长度/合法性影响**；颜色只作辅助展示，不参与格式校验与 trust。
- 局限：强反光/过曝（白/黑占比升高）、渐变/双色车牌、夜间偏色（蓝/绿 H 漂移）会影响判定；
  阈值基于 P1/P2 调定，黄牌（无真值样本）未实测，仅合成验证。

### 3.4 检测/角点校验（`validate_detection(bbox, keypoints, image_shape, detection_confidence)`）

返回 `{"ok": bool, "issues": [...], "warnings": [...]}`；`issues` 为硬问题（检测失败/无效），`warnings` 为几何/置信度提示。
- bbox：None → `未检测到车牌（检测结果中 bbox 为空）`；坐标非法/非有限/逆序 → `未检测到有效车牌框（bbox 坐标无效：...）`；
  越界 >1% 容差 → warning（"检测框超出图像范围…"）；面积比 <0.1% → warning `检测框面积过小（占图像 0.00% < 0.10%），可能距离过远或分辨率不足`；
  >85% → warning（疑似误检）；宽高比 ∉[1.0,9.0] → warning `检测框长宽比异常（…）`。
- keypoints：形状非 (4,2)/非有限 → issue `四角点格式无效（应为 4×2 坐标）`；多边形面积/图像 <0.05% → issue
  `四角点多边形面积过小（… px²，占图像 …%），角点可能退化`；多边形面积/框面积 <35% → issue
  `四角点退化（多边形面积仅为检测框面积的 …% < 35%），角点可能共线或排序异常`；角点越界 >5% 图像 → warning
  `四角点超出图像范围，透视矫正可能异常`。
- 检测置信度：非 None 且有效时走 `_confidence_warnings`：`<0.30` → `检测置信度低（0.20 < 预警阈值 0.30），检测结果可能不可靠`；
  `0.30–0.35` → `检测置信度偏低（0.31 < 0.35），建议复核`；无效值 → warning `检测置信度无效（…），已忽略`。
- 实测（master 370 行端到端，16:45 复核）：几何 warning 主要落在 **C2 旋转/倾斜图与 C7**——`四角点退化` **13 行**
  （mainland 11 行均为 C2：v052,v055,v072,v074,v083,v087,v090,v092,v094,v095,v096；另 C7 2 行 v256、v288）、
  `检测框长宽比异常` **6 行**（C2 的 v051/v077/v079/v080、C3 的 v125、C7 的 v299）；`检测框面积过小` 0 行、
  `四角点超出图像范围` 0 行。C3/C5 的暗光/模糊小牌未触发几何问题（小牌框仍满足面积/宽高比要求）。
  → 几何校验有效覆盖了旋转/倾斜造成的角点退化与检测框形变；bbox 越界/退化角点/104×104 小框/越界角点等
  边界由单元测试的合成极端几何覆盖。`检测置信度` 两档 warning 在 master 中触发 3 次（均 C4/C7，见 §3.7）。

### 3.5 可信度评分 `trust_score` 与 `validate_plate`

**公式（契约 §2）**：
```
detected:          trust = 0.60·recognition_score + 0.20·detection_confidence
                        + 0.10·format_score + 0.10·quality_score
crop_passthrough:  trust = 0.75·recognition_score + 0.125·format_score + 0.125·quality_score
```
- `recognition_score`：显式 `recognition_score` 优先；否则 `char_scores` 均值；都没有 → 0 并 warning
  `缺少识别置信度评分（recognition_score/char_scores），按 0 计入可信度评分`。所有分量截断到 [0,1]。
- `detection_confidence`：显式 `detection_confidence` 优先，其次 `detection["confidence"]`；都没有 → 0 并 warning
  `缺少检测置信度（detection_confidence），按 0 计入可信度评分`；直通模式不读检测、不报此 warning。
- `format_score`：先判地区：`region_supported=False`（港澳/外国/特殊/未知）→ **0.4**；否则格式合法 → **1.0**，
  非法 → **0.0**。
- `quality_score`：`quality["quality_score"]`（原车图质量分），无效/缺省 → 默认 **0.7** 并 warning
  `未提供原车图质量分（quality.quality_score），按默认 0.7 计入可信度评分`（非阻塞，不单独触发黄灯）。
  注意：`plate_quality`（矫正后车牌质量）**不计入 trust**，只把其 `issues` 并入 warnings（`矫正车牌画质：…`）。
- 直通权重来自 `config.CROP_PASSTHROUGH_TRUST_WEIGHTS`（0.75/0.125/0.125）；直通模式固定追加一条
  说明性 warning：`裁剪图直通模式：跳过 YOLO 检测，检测置信度不计入可信度评分（权重已重归一为 识别 0.75 + 格式 0.125 + 画质 0.125）`，
  **不触发黄灯**。
- 阈值比较统一 `x < 阈值 − _THRESHOLD_EPS`（`_THRESHOLD_EPS = 1e-9`）：避免浮点误差把恰好等于 0.80 的
  评分误判为"低于成功阈值"（如 0.54+0.16+0.10+0.09 = 0.7999999999999999）。`trust_score` 不四舍五入。

### 3.6 状态机与告警/建议

**success（绿）**：以下均不触发。**failed（红）**：无检测框 / 无有效文本 / bbox 无效（硬问题）。
**warning（黄）**：任一触发：
1. 地区不支持（港澳/外国/特殊）→ `issues` 含 `地区不支持：…（待扩展）`；
2. 格式非法（`format_valid=False`，受支持地区）→ warning `车牌格式校验未通过：{reason}`；
3. `trust_score < TRUST_SUCCESS_MIN(0.80)` → warning `可信度评分 0.73 低于成功阈值 0.80，建议人工复核`；
   若 `< TRUST_REVIEW_MIN(0.55)` → `可信度评分 0.45 低于复核阈值 0.55，强烈建议人工复核`；
4. `recognition_score < RECOG_WARN_MIN(0.65)` → `识别置信度评分 0.60 低于预警阈值 0.65，识别结果可能不可靠`；
5. `detection_confidence < DET_WARN_MIN(0.30)` 或 `< DET_LOW_CONF(0.35)` → 两档检测置信度 warning；
6. 检测/角点几何 warning（`detection` 传入时由 `validate_detection` 产生）；
7. 原车图质量 `quality.issues` → `原车图画质：…`；矫正车牌质量 `plate_quality.issues` → `矫正车牌画质：…`；
8. 低置信字符：`char_scores` 中 `< CHAR_LOW_CONF(0.50)` 的位 → `存在低置信度字符：第 5 位 '3'（0.40）（< 0.50），建议人工核对`
   （最多逐条列 3 个，其余 `等 N 个`）；
9. 缺少识别/检测置信度（按 0 计入）；
10. `detection` 传入且 `detection_confidence` 缺失（detected 模式）；
11. 非法字符（受支持且格式非法场景下不重复报；其他场景）：`识别文本含字符集外/非法字符：'#'`；
12. 直通说明性 warning（不触发）。

`needs_review = (status != "success")`；`level = green/yellow/red`。
`issues` 含硬问题（failed 原因、地区不支持的 `地区不支持：…`）；`warnings` 含全部黄灯原因与说明。
**failed 判定**：`plate_text` 为空/None → `is_empty=True`，issue `车牌识别结果为空（未识别到有效车牌文本）`；
规范化后仅剩符号（无字母/数字/汉字）→ `is_empty=True`，issue `车牌识别结果不含有效字符（规范化后为 '...'）`；
`detection["bbox"]` 为 None → issue `未检测到车牌（检测结果中 bbox 为空）`；bbox 无效 → issue 含 `bbox 坐标无效`。
空文本时不再报"地区不支持"/"格式校验"（仅保留空文本 issue）。

**`suggestion` 优先级**（取第一条命中；与 `src/plate_validator.py:712-738` 一致，GUI/报告展示）：
- **failed**：无检测/bbox 问题 → `未检测到车牌，请更换图片重试或人工录入车牌号码`；空文本/无有效字符 →
  `未识别到有效车牌，请更换图片重试或人工录入车牌号码`。
- **warning**：地区不支持（`该地区/类型车牌暂不支持自动识别，请人工核对并录入车牌号码`）→ 格式非法
  （`识别文本不符合车牌格式，请人工核对并修正车牌号码`）→ `trust < 0.55`（`可信度评分偏低，强烈建议人工复核后再使用`）
  → `trust < 0.80`（`可信度评分未达成功阈值，建议人工核对车牌号码`）→ `recog < 0.65`（`识别置信度偏低，建议人工核对车牌号码`）
  → `det < 0.35`（`检测置信度偏低，建议人工核对检测框与车牌号码`，覆盖 `<0.30` 与 `0.30–0.35` 两档）
  → 低置信字符（`部分字符置信度偏低，建议重点核对这些字符`）→ 兜底
  `存在画质或检测异常预警，建议人工核对或更换更清晰的图片`。
- **success**：`识别结果通过格式与可信度校验，可直接使用；可信度为启发式评分（非校准概率），重要场景建议抽检`。

`validate_plate` 的参数校验：`plate_text` 非 str/None → `TypeError`；`detection`/`quality`/`plate_quality`
非 dict → `TypeError`；`source_mode` 非法 → `ValueError`；`hint` 非法 → `ValueError`（可选值
`['foreign','hk_macau','hongkong','macau','mainland']`）；`region` 未注册 → `KeyError`。

### 3.7 阈值合理性与实测分布（master 370 行，最终配置 adaptive/rgb；16:45 复核）

**总体**：master 370 行（dev 280 + test 90）状态 `{success 79, warning 218, failed 73}`。
`label_scope=mainland_truth` **232 行**（dev 175 + test 57）：`{success 79, warning 149, failed 4}`；
`detected` 190 行（acc 142/190=74.7%，trust 均值 0.895）、`crop_passthrough` 42 行（acc 26/42=61.9%，trust 均值 0.910）。
整牌正确 168/232 = 72.4%（与 exp10 的 175 行 72% 一致；test 57 行 43/57=75.4%）。

**状态 × 正确性（mainland 232）**：

| 状态 | 行数 | 整牌正确 | 准确率 | 含义 |
|---|---|---|---|---|
| success | 79 | 75 | **94.94%** | 绿通仍可能错（4 张假通过，见下） |
| warning | 149 | 93 | **62.42%** | 黄灯含大量实际正确的图（偏保守，误报多来自画质/直通/格式提示） |
| failed | 4 | 0 | 0% | 空/无有效文本（无漏放） |

**trust 分箱 × 正确性（mainland 232）**：

| trust 区间 | 行数 | 整牌正确 | 准确率 | 解读 |
|---|---|---|---|---|
| [0, 0.55) | 4 | 0 | 0% | 全部 failed（空文本）→ 复核阈值 0.55 以下必错 |
| [0.55, 0.80) | 31 | 0 | **0%** | 全部被 warning 拦下；**0.80 以下没有一张正确** |
| [0.80, 0.90) | 27 | 8 | 29.63% | 灰区：多为直通/画质预警+中等识别置信度 |
| [0.90, 1.0] | 170 | 160 | 94.12% | 高可信区 |

→ `TRUST_SUCCESS_MIN=0.80` 的切分合理：0.80 以下 35 行 0 正确；但 0.80–0.90 仍是灰区（准确率不足 30%），
说明"成功阈值 0.80 + 格式/画质/直通 warning"组合下，单靠 trust 无法区分灰区对错；当前把 0.80–0.90
中触发画质/直通 warning 的图降为 warning，是对的设计（其中多数正确 → 保守误报）。

**识别置信度 `RECOG_WARN_MIN=0.65`**：`recog < 0.65` 的 13 行 **0/13 正确**；`≥0.65` 的 219 行 168/219=76.71%。
→ 阈值有明确判别力；success 行 `recog` 最低 0.861、均值 0.978，`trust` 最低 0.882、均值 0.953。

**检测置信度 `DET_WARN_MIN=0.30` / `DET_LOW_CONF=0.35`**：master 全 370 行中端到端触发 **3 次，均在非 mainland
行**：`检测置信度低` 1 行（v266，C7 foreign_reference，dc=0.2736，仍为 warning，trust 0.7495）；`检测置信度偏低`
2 行（v173，C4 none，dc=0.3429，trust 0.5353；v265，C7 foreign_reference，dc=0.3064，trust 0.7522）。
`mainland_truth` 232 行中 190 个 detected 行里 188 个有检测置信度（2 张无检测 failed：v075、v119），
范围 **0.607–0.928**，0 行触发；`缺少检测置信度` 告警 70 行全部为 failed（按 0 计入，其中 mainland 2 行 =
v075/v119，其余为 C4 32、C7 24、C3 13、C2 1 等无检测行）。→ 两档阈值在本数据集上对 C4/C7 的弱检测确实
触发拦截（同批 v173/v265/v266 均非大陆真值行，提示正确），而 mainland 正常检测（≥0.607）不被误伤；
0.20/0.25/0.30/0.31/0.35/0.45 边界与"缺失按 0 计入"由单元测试覆盖。

**假通过（success 但整牌错，4 张）**：

| id | 来源 | 预测 | 真值 | 识别置信度 | trust | plate_type | 原因 |
|---|---|---|---|---|---|---|---|
| p005 | crop_passthrough | 皖LJ9979F | 豫LJ9979 | 0.972 | 0.970 | 8 位新能源车牌 | 省简称误读+多认一位，仍构成合法 8 位 NEV |
| p034 | crop_passthrough | 皖AD1887 | 皖AD18887 | 0.999 | 0.993 | 绿牌 | 漏认一位（8 位 NEV→7 位合法） |
| p036 | crop_passthrough | 皖AA0706 | 皖AD03406 | 0.884 | 0.903 | 绿牌 | 字符替换（仍 7 位合法） |
| p045 | crop_passthrough | 皖AD4198 | 皖AD41988 | 0.883 | 0.891 | 绿牌 | 漏认一位（8 位 NEV→7 位合法） |

→ 再次说明**"格式合法 + 高置信 ≠ 识别正确"**：4 张均为裁剪图直通（无检测分量、高识别置信度）、
且误读结果恰好是合法的 7/8 位格式；`trust_score` 是启发式评分而非校准概率。short plate（新能源 8 位）
漏认一位变成合法 7 位、以及省简称误读，是当前格式校验无法拦住的典型错误。

**误报（warning 但正确，93 张）**：`warning` 149 行的告警构成（一行可命中多条，按 `warnings` 解析）——
矫正车牌画质：偏模糊 98、对比度偏低 70、偏暗 42；原车图画质：偏模糊 53、偏暗 28、对比度偏低 24；
`trust < 0.80` 31、低置信字符 30、直通说明 17、四角点退化 11；格式提示（长度 6 位 10、8 位无 D/F 8、
长度 5 位 5、长度 10/9 位各 2、长度 3 位 1、格式不符 1）；`recog < 0.65` 9；长宽比异常 2；
`trust` 0.80–0.90 的 27 张中 19 张被画质/直通/格式告警拦下。→ 黄灯主要由**画质保守预警**触发而非识别错误，
报告应表述为"黄灯定位为'需人工复核'而非'错误'，保守策略以误报换取零漏放（failed 0 正确）"。

**非大陆与空/无真值行（全 370 行）**：

| scope | n | 状态 | format_valid=1 | 说明 |
|---|---|---|---|---|
| hk_macau_truth | 26 | warning 19 / failed 7 | **0** | 港澳一律不支持，0 行误放行 |
| foreign_reference | 45 | warning 34 / failed 11 | **0** | 外国车牌一律 warning/failed，0 行 success |
| none | 67 | failed 51 / warning 16 | 5 | 无真值参考（P5/C7 部分等），不参与准确率 |
| mainland_truth | 232 | warning 149 / success 79 / failed 4 | 199 | 见上 |

→ "地区不支持 → 0 行 success" 的硬约束成立（无港澳/外国/特殊车牌被误判为成功）。

**质量阈值合理性**：见 §2.4；`QUALITY_*` 阈值在真实数据上：P1/P2 仅 3/35 触暗（亮度 65.1–66.0，贴边）、
C3/C5 大量触发、C1 裁剪 0 触发，与人工直觉一致；`is_noisy`（>12）在真实数据中 0 触发（C1/C3/C5 噪声
均 ≤3.6；仅合成噪声图 20.2 触发）→ 噪声阈值属保护性，针对高 ISO/低光噪声，本数据集少触发。

---

## 4. 创新三：人工复核闭环

### 4.1 闭环流程（与 pipeline / GUI 的对接）

1. `validate_plate` 给出 `status/level/needs_review/suggestion/trust_score/warnings/issues`；
2. GUI 状态徽章（绿/黄/红）与"复核建议"展示；warning/failed → 提示人工核对并允许修正文本；
3. 人工确认或改写后，调用 `compare_correction(auto_text, corrected_text)` 记录修正幅度（改了几位、
   是否只是规范化等价）；历史记录保存 `status/trust_score/pred_norm/corrected_norm` 等；
4. 统计层（实验/报告）：可基于复核结果计算"人工修正后正确率""黄灯中实际错误比例""平均修正字符数"等；
   本轮 report 的人工复核演示口径见 `docs/technical_report.md` 第 8.3/9 章（由 report-dev/lead 主笔，
   本模块只提供 `compare_correction` 与 `needs_review` 语义）。

### 4.2 `compare_correction(auto_text, corrected_text)` → `{"corrected", "before", "after", "changed_chars", "note"}`

- 两侧先 `normalize_text`；`before/after` 为规范化结果；`changed_chars` = 两串 **Levenshtein 编辑距离**
  （插入/删除/替换各 1；不是逐位比较：如 `皖A12345`→`京B12345X` 为 3，`''`→`皖A12345` 为 7）。
- 语义：
  - `corrected_text` 为 None → `corrected=False, changed=0, note="未提供人工修正文本，视为未修正"`；
  - `corrected_text` 为空串/纯分隔符 → `corrected=False, changed=0, note="人工修正文本为空，视为未修正"`；
  - 规范化后两侧相等（含仅空格/大小写/分隔符差异）→ `corrected=False, changed=0, note="人工确认：修正文本与自动识别一致（规范化后无差异）"`；
  - 不同 → `corrected=True, changed=编辑距离, note="人工修正：共修改 N 个字符（before → after）"`（任一侧为空时
    写作 `（空 → 皖A12345）` 等）；
  - 两侧皆 None → `before=""`、`after=""`、`corrected=False, changed=0`。
- 类型错误：`auto_text`/`corrected_text` 非 str/None → `TypeError`（`auto_text 必须为 str 或 None，实际为 int`）。
- 局限：编辑距离只度量"字符改动量"，不判断"改后是否正确"；正确性需与 GT 比对（实验/报告层）。

### 4.3 复核相关评测口径（供报告引用）

- 三态分布与准确率见 §3.7；`failed` 0 正确；`success` 75/79；`warning` 93/149。
- 人工复核成本代理指标：需复核行 = warning + failed = 149 + 4 = 153/232 = **65.9%**；若只看
  `trust<0.80` 或 trigger 的 warning 则更高；这是"保守策略"的代价，报告应明确说明取舍
  （零漏放 vs 误报率），不要只报 success 准确率。
- 修正闭环的量化：`compare_correction` 输出可直接汇总 `changed_chars` 分布（0=确认、1=单字符修正、
  ≥2=多位修正/整体误读）；`corrected=False` 且 `before!=gt` 表示"人工确认了错误结果"（需在演示中避免）。

---

## 5. 测试覆盖（`tests/test_innovation.py`）

**规模**：17 个测试类、150 个测试函数（参数化展开 **368 项**）；2625 行；运行 ~9 s（含数据集读取）。
加上 `tests/test_core.py`（27 项）合计 **395 项全绿**（16:29 复跑：`395 passed, 4 warnings in 33.98s`）。
运行：`TMP=TEMP=tools/tmp .venv/Scripts/python.exe -m pytest tests/test_innovation.py tests/test_core.py -q`
（`tests/conftest.py` 已把临时目录指向 `tools/tmp`，直接 `-m pytest` 亦可）。

| 测试类 | 覆盖内容 |
|---|---|
| `TestSyntheticQuality` | 合成图 7 种（正常/暗/低对比度/轻模糊/重模糊/噪声/暗+噪）：4 指标数值区间、标签/level/issues、质量分公式；`is_dark` 时 `is_low_contrast` 标志与 level 主导；阈值覆盖参数；异常输入（None/list/float/空/过小/阈值非法） |
| `TestAdaptiveEnhance` | 正常图**逐像素不变**（P1/P2 32 张 + 合成正常）；暗→gamma、低对比度→clahe、模糊→unsharp、噪声→denoise、暗+噪→denoise+gamma+clahe；方法顺序、params、info 结构；P1/P2 3 张暗图提亮到 110；C3/C5 真实图触发与前后质量；阈值/参数边界与异常 |
| `TestLegacyFixedEnhance` | 与 demo 公式**逐像素一致（最大差 0）**；`info` 字段；与 adaptive 的差异（正常图也被修改）；输入校验 |
| `TestEnhancementComponents` | `gamma_correct`（恒等/单调/边界）、`clahe_enhance`（参数/非法）、`unsharp_mask`（amount=0 恒等、过冲限制）、`denoise_image`（mild/medium/strong/非法）、`solve_gamma_for_brightness`（目标可达/截断） |
| `TestEnhancementTiming` | 440×140 微基准（adaptive < 阈值、legacy 远慢于 adaptive；宽松阈值避免机器抖动误报） |
| `TestPlateRegionRules` | 省份集合（32=31+藏；`CHARS` 仍 31 不含藏）、规范化（大小写/分隔符/None/类型错）、`classify_region` 自动/强制 hint/边界（`皖A12345`、`粤B123456`、`皖AD12345`、`MP2622`、`AB1234`、`GIBEON`、`MP-26-22`、空串、特殊、非法字符）、优先级（澳门先于香港、藏、`hk_macau` 回退 foreign）、`validate_region_format` 文案与逐位规则、`find_illegal_chars`、`register_region`/`get_region_spec`（自定义地区、重复注册/非法 key/类型错、KeyError） |
| `TestHintFromCategory` | P1/P2/C1/C3/C5→mainland；P3 香港/澳门/其他；P4→foreign；P5→None；C7 子类；未知/大小写/None |
| `TestPlateColor` | 合成纯色（蓝/绿/黄/白/黑/灰/渐变/50-50 平票）、各色占比与阈值边界、非法输入不抛异常、真实 P1/P2 100% 准确率与混淆 |
| `TestRealQualityP1P2` | P1/P2 真实裁剪质量分布（min/median/max 区间、3 张暗图 id、level 计数）、自适应 32 正常不变 + 3 暗提亮、耗时约束 |
| `TestRealQualityC1` | C1 35 张：整帧 vs 裁剪质量（整帧 5 模糊 / 裁剪 0 模糊）、裁剪全 normal、adaptive **0/35 改动**、与 legacy 对照（锐度/噪声放大） |
| `TestRealQualityC3` | C3 14 张极暗裁剪：before 指标区间/标签计数、14/14 触发、after 指标/level 分布（normal 7/lc 5/dark 2）、逐图 v107/v112 残留、v110 无 gamma、耗时 |
| `TestRealQualityC5` | C5 28 张模糊裁剪：before/after 分布、CCPD-Blur 与 FN 子集差异、normal 14/blurry 9/lc 5、逐图标签、耗时 |
| `TestValidateDetection` | bbox None/非法/逆序/越界/过小/过大/宽高比；keypoints 无效/退化/越界；置信度三档与缺失；issues/warnings 文案与 ok |
| `TestValidatePlate` | 状态机（空/纯符号/无 bbox/bbox 无效/正常/低分/低识别/低检测/低置信字符/画质/格式非法/非法字符/港澳/外国/特殊/6 位/大小写与符号/强制 hint/缺失分数/直通/`plate_bgr` 颜色标签）；`trust` 数值（默认/直通/缺省 0.7/边界 EPS）；`region`/`hint`/`detection`/`source_mode` 类型与非法值；`issues/warnings/suggestion` 文案 |
| `TestValidatePlateCropPassthrough` | 直通模式：权重 0.75/0.125/0.125、固定说明 warning 不触发黄灯、不报缺检测、高识别置信度下 success；与 detected 模式对照；非法 source_mode |
| `TestTrustScoreFormula` | 公式逐项（各分量变化对 trust 的线性影响）、缺省分量、截断 [0,1]、与 config 权重/阈值一致性、浮点边界（0.80 恰好不误判） |
| `TestCompareCorrection` | 一致/未修正/空/None/单字符/多位/长度变化/规范化等价/Levenshtein 值/note 文案/类型错 |

**测试设计约定**：
- 数据集相关测试通过 `_load_manifest()` 读取 `dataset/manifest.csv`（`utf-8-sig`）；缺数据集或行缺失时
  `pytest.skip`（不报错）；图片用 `np.fromfile + cv2.imdecode` 读取（路径含中文）。
- 阈值敏感断言用 `_QUALITY_DEFAULTS`/`_VALIDATOR_DEFAULTS` 守卫：若 `config` 阈值被改，相关用例 skip
  并提示，避免"阈值调整导致硬编码期望失效"。
- 真实数据用例同时做"区间断言"（min/median/max 范围）与"关键逐图断言"（p003/p012/p044、v107/v112、
  v101/v102、C5 子集等），既能发现实现漂移又不过度耦合。
- 时间断言用宽松上界（adaptive < 若干十 ms、legacy > adaptive），不做精确耗时比较。

---

## 6. 已知局限与后续工作

1. **格式合法 ≠ 识别正确**：4 张 success 假通过（p005/p034/p036/p045，均为裁剪直通、高置信、合法 7/8 位）；
   省简称误读与新能源 8 位漏认一位/多认一位是典型误读模式，纯格式规则无法拦住。后续可用"省简称+字符集
   位置约束+车型/颜色一致性"或置信度校准降低假通过。
2. **`trust_score` 是启发式评分，不是校准概率**：0.80–0.90 灰区准确率仅 29.6%；warning 中 93/149 实际正确
   （偏保守）。阈值当前以"零漏放、可复核"为目标，误报率较高；如需降低人工量，可考虑对画质 warning 分级
   （仅提示不降级）或引入第二档"自动通过"条件。
3. **阈值覆盖有限**：`DET_WARN_MIN=0.30`/`DET_LOW_CONF=0.35` 在 master 上仅触发 3 行（C4/C7 的弱检测，见 §3.7），
   `mainland_truth` 内 0 触发（det 0.607–0.928），故大陆场景主要靠单测边界覆盖；`is_noisy`（>12）在真实数据
   0 触发（C1/C3/C5 噪声估计最大 3.6，P1/P2 最大 6.3）；黄牌无真值样本（仅合成验证）；`藏` 仅校验层支持
   （`config.CHARS` 仍 31 个、无藏，模型不会输出；加藏仅为防"藏A…"被误判为外国牌）。
4. **颜色分类受反光/过曝/夜间偏色影响**：原始 P1/P2 35/35、440×140 直接 resize 仍 35/35；但 pipeline 的
   `plate_type` 合成标签还受识别文本长度/合法性影响（P2 有 3 张 7 位→绿牌、4 张长度非法→未知）；颜色在
   pipeline 矫正图上未单独统计，强反光/过曝/夜间偏色仍可能影响判定。颜色只作展示标签、不参与 trust/格式，
   错误不影响核心结论；黄牌阈值待真实样本标定。
5. **增强能力边界**：gamma 上限 4.0 使极近全黑（C3 v107/v112）残留 dark；强模糊（Laplacian 方差 <40，
   C5 的 9 张、σ≥1.35）不可恢复，仍判 blurry；"暗+高噪"合成图噪声被 gamma/CLAHE 放大（n 19→39），
   未做去噪强度自适应；增强不改变几何/分辨率，超低分辨率车牌无解。
6. **自适应增强不显著提升整牌准确率**（exp10：125 vs 126 vs 128，p≥0.60）：应表述为"条件触发、可解释、
   低耗时、不破坏正常图的质量增强框架"，不要宣称准确率提升；三臂差异在 3 张以内，受单次 run 随机性
   （检测/识别推理确定性下仍受增强像素微差影响）与样本量（175）限制。
7. **通道口径**：BGR 直接喂 LPRNet 会崩（30/175），最终配置必须 `channel_order="rgb"`；本模块不处理通道，
   但所有实验结论以 rgb 为准。
8. **港澳/外国/特殊车牌不支持**：字符集/训练域仅大陆；当前一律 `warning + region_supported=False +
   needs_review=True`，不声称识别成功（0 行 success）。未来需扩展字符集/独立识别器与格式规则。
9. **人工复核闭环仅提供工具与语义**：`compare_correction` 不判断"改后是否正确"（需与真值比对）；
   复核 UI/历史记录由 GUI 实现；本轮未做真实用户复核实验，报告中的复核收益应以 GT 模拟或明确标注。
10. **耗时口径**：微基准受系统负载影响（legacy 112–196 ms 波动）；端到端 `enhancement_ms` 为可控分量；
    total_ms 受运行顺序/预热影响（none 臂偏高），跨臂比较需谨慎。

---

## 7. 给 report-dev 的同步清单（`docs/reports/parts/p4_ch7_ch8.md` 第 8 章等）

> 以下按 15:32 版 `p4_ch7_ch8.md` 草稿逐条列出与当前实现的差异，请以本 spec 为准修订。

1. **8.1.2 算子参数**：双边滤波 `d=5, σ_color=30, σ_space=30` → **`d=7, σ_color=45, σ_space=45`**（mild）；目标亮度
   `T_b=115`/"110–120 区间中点" → **`T_b=110`，最终约 110–125**；CLAHE `clipLimit=2.0` → **3.0**（8×8 不变）；
   非锐化 0.6/1.2、算子顺序 去噪→Gamma→CLAHE→非锐化、正常图零改动、"mixed 时所有触发标签对应算子都执行" 均正确。
   补充：`is_dark` 触发时 `is_low_contrast` 仍为 True（合成暗图会同时 Gamma+CLAHE；`level=dark` 仅主导项）。
2. **8.2.2 省份**："31 个省级简称" → **32 个**（31 +「藏」；`config.CHARS` 仍 31 个、不含藏，模型不输出藏，校验层接受藏）。
   特殊车牌规则：首位∈使领警学挂港澳试超，或 `WJ` 前缀，或省简称+含特殊字符；`region_hint` 在 pipeline 返回、
   `validate_plate` 不含该键。
3. **8.2.3 字段**：`validate_plate` **无** `format_issues`、`format_score` 返回键；格式原因在
   `validate_region_format()["reason"]` 与 `validate_plate()["warnings"]`（如 `车牌格式校验未通过：格式不符：第 5 位 '#' 应为字母或数字（不含 I、O）`）；
   存在 `format_valid`；返回另含 `plate_type_cn`（= `plate_type`）。示例 `京N8K2M` 应为 7 位（如 `京N8K2M5`）。
   `plate_type` 受号码长度+颜色影响：7 位蓝→蓝牌；8 位绿→新能源绿牌，否则 8 位新能源车牌；非法长度→未知/7 位普通车牌。
4. **8.2.4** "划质"→"画质"；`s_qual` 是**原车图** `quality.quality_score`（非矫正车牌分，不计入 trust，
   其 issues 进 warnings）；缺省 0.7；`recognition_score=confidence` 正确。
5. **8.2.5 failed/warning 条件**：failed = 无 bbox / bbox 无效 / 空文本 / 规范化后无字母数字汉字（纯符号，
   issue `车牌识别结果不含有效字符（规范化后为 '...'）`）；warning 补充"缺少检测/识别置信度、画质 issues、
   低置信字符（<0.50，最多 3 个）、直通说明（不触发）"；检测置信度两档 `DET_WARN_MIN=0.30`（低）与
   `DET_LOW_CONF=0.35`（偏低）；`_THRESHOLD_EPS=1e-9` 避免浮点边界误判。建议文案优先级见 §3.6。
6. **8.3 人工复核**："250 行可靠大陆真值" → master `mainland_truth` **232 行**（dev 175 + test 57）；exp10 识别可比 175。
   `compare_correction` 无"修改位置"字段，返回 `corrected/before/after/changed_chars/note`；`changed_chars` 为
   Levenshtein 编辑距离；note 文案见 §4.2。复核成本：warning+failed = 153/232 = 65.9%。
7. **第 8 章关键数字替换**：三臂准确率/字符/耗时/状态用 §2.7 表；配对与 p 值用 §2.7；BGR/RGB 消融用 §2.7；
   trust/状态/分箱/假通过/误报用 §3.7；C1/C3/C5/P1/P2 分布用 §2.4。**不要写"自适应提升准确率"**，写"无显著差异/
   不退化 + 条件触发/可解释/低耗时/不破坏正常图"。
8. **交叉引用**：草稿"见 9.6/9.5/9.7 节"等按最终章节号统一；8.4/8.1.3 的实验口径以 `docs/experiment_protocol.md`
   与 §2.7 为准；`p6_ch10_ch11.md` 的 "8.2–8.5/8.6–8.8/8.9" 与第 8 章实际小节对齐；"succes/review/failed"
   → `success/warning/failed`；`test_innovation.py` 2612 行 → 2625 行；README "23 点单元测试" 过时
   （全量 417 项 = 368+27+22；`test_innovation` 368）。
9. **图/表建议**：创新一配"标签→算子决策图 + 触发率/耗时/质量提升表"；创新二配"地区-格式-可信度流程图 +
   trust 分箱表 + 假通过表"；创新三配"复核闭环流程图 + 修正示例"（示例：`皖A12345`→人工改 `皖A12346`，
   `changed_chars=1`）。

---

## 8. 复现命令与数据文件

```bash
# 环境：.venv/Scripts/python.exe（Windows MSYS bash）
cd "D:/项目/数据结构-车牌识别"

# 1) 创新模块单测 + 核心回归（406 项 = 379 + 27）
TMP=TEMP=tools/tmp .venv/Scripts/python.exe -m pytest tests/test_innovation.py tests/test_core.py -q
# 2) 仅创新模块
TMP=TEMP=tools/tmp .venv/Scripts/python.exe -m pytest tests/test_innovation.py -q      # 379 passed
# 3) 全量测试（含实验脚本测试 22 项，428 项）
TMP=TEMP=tools/tmp .venv/Scripts/python.exe -m pytest tests/ -q
# 4) 实验产物（由 experiment-dev 生成；16:39 重跑）
#    results/experiments/exp10/{per_sample.csv,metrics.json}  # 840 行 = 3 臂 × 280
#    results/experiments/ablation/{per_sample.csv,metrics.json}  # 350 行 = rgb/bgr × 175
#    results/experiments/master/per_sample.csv                 # 370 行 = dev 280 + test 90
#    results/reports/experiment_results.json
# 5) 独立复核脚本（本机临时，不随仓库交付）
#    tools/tmp/innovation_audit_calib.txt / innovation_audit_exp_final.txt / innovation_audit_master_final.txt
```

数据文件：`dataset/manifest.csv`（`utf-8-sig`；`id, cat_code, sub_name, split, side, rel_path, plate_text,
plate_bbox, width, height …`）；图片路径相对 `dataset/`；含中文路径用 `np.fromfile + cv2.imdecode` 读取。

---

## 附录 A：合成图配方（`tests/test_innovation.py` 内 `_make_plate` 等）

- 基础牌：420×140，背景 BGR `(190,120,70)`，前景 `(245,245,240)`，沿 x 方向 ±10 渐变；边框矩形 thickness=3；
  文本 `A12345`（`FONT_HERSHEY_SIMPLEX`, scale=3.0, thickness=5）。
- `normal`：基础牌。`dark`：`base*0.28`。`low_contrast`：背景/前景灰度 `(128,128,128)`/`(75,75,75)`，
  边框 thickness=6，文本 scale=3.6/thickness=8。`blur_mild`：`GaussianBlur(σ=1.2)`（thickness=7 边框）；
  `blur_heavy`：`GaussianBlur(σ=3.0)`。`noisy`：`base + N(0,30)`（`default_rng(0)`）；
  `dark_noisy`：`base*0.34 + N(0,30)`。注意 OpenCV 5.1 中 `putText/rectangle` 的标量颜色只写 B 通道，
  灰度色需传元组 `(75,75,75)`。
- 合成图实测（before → adaptive after）：
  - normal：b=146.6, c=57.1, s=1879.9, n=0.0, score 0.952 → **不变**；
  - dark：40.6/16.1/148.9/0.0, 0.581 → gamma=2.25 → 120.5/23.1/302.8/0.0, 0.800, level low_contrast；
  - low_contrast：108.5/25.3/331.9/0.0, 0.789 → clahe → 120.5/31.1/459.9/0.3, 0.850, low_contrast；
  - blur_mild：151.3/53.5/87.7/0.3, 0.836 → unsharp → 151.2/55.4/134.8, 0.864, normal；
  - blur_heavy：151.7/43.5/9.3/0.7, 0.690 → 151.6/44.1/12.0, 0.704, 仍 blurry；
  - noisy：144.2/57.2/8727.2/20.2, 0.822 → denoise → 144.7/56.0/4546.0/11.3, 0.876, normal；
  - dark_noisy：50.3/26.3/7111.9/19.2, 0.579 → denoise+gamma(2.042)+clahe → 123.3/60.7/31542.5/39.1, 0.791, noisy（已知局限，见 §6.5）。

## 附录 B：本次收尾的变更记录（供 lead 核对）

- `src/plate_region.py`：`MAINLAND_PROVINCES = frozenset(PROVINCES) | {"藏"}`（32）；文档/`_MAINLAND_EXPECTED` 文案同步；
  `format_valid`/文案规则如前；未改 `config.CHARS`、未动冻结接口与阈值。
- `src/plate_validator.py`：`_THRESHOLD_EPS = 1e-9`，所有"低于阈值"比较统一 `x < 阈值 - EPS`（识别/检测/trust
  两档与建议分支）；`suggestion` 检测档位：`det < DET_LOW_CONF(0.35)` 统一输出"检测置信度偏低，建议人工核对
  检测框与车牌号码"（覆盖 `<0.30` 与 `0.30–0.35` 两档）；
  `source_mode` 直通权重与说明 warning；`plate_quality`、`image_shape`、`plate_type_cn` 扩展。**阈值/权重未改**。
- `src/image_enhancement.py`：`ADAPTIVE_TARGET_BRIGHTNESS=110.0`、`ADAPTIVE_CLAHE_CLIP=3.0`、`ADAPTIVE_DENOISE_STRENGTH="mild"`
  （d=7/45/45）；`legacy_fixed_enhance` 保持不变（与 demo 逐像素一致）。
- `src/image_quality.py`：指标/阈值/评分公式与 §2.1 一致；未改阈值。
- `tests/test_innovation.py`：15:50 版修复后 **368/368 通过**（16:29 复跑）；主要修正：`藏` 32 省市集合、
  `is_low_contrast`（P1/P2 暗图对比度≥45→False）、2163 等文案/阈值、8 位新能源文案、gamma 分布、C1/C3 标定值、
  `source_mode=None`（未传/None 与 `"detected"` 等价 → trust 0.73；0.9125 仅属显式 `"crop_passthrough"`）、
  直通权重、`plate_bgr` 颜色标签等按当前实现同步。
- 对照实验产物由 experiment-dev 16:39 重跑；本 spec 的 A/B/ablation 数字以该次产物与本人独立复核为准。


---

## 9. v2 修订（19:44–20:20）：质量/增强提速、校验器修订与识别 TTA

> 背景：用户 19:27 再次投诉「识别上的问题 + 识别时间没能到 10ms」。本轮在**不改冻结接口、
> 不改 `src/config.py` 阈值/权重**的前提下完成四项：① `image_quality` 提速 3.3–3.5×；
> ② `image_enhancement` 提速（像素 0 变化）；③ `plate_validator` a/b/c/d 修订；
> ④ `recognizer` 可选 TTA（默认关闭，`raw_bgr` 启用）。**本节数字与口径以 v2 为准**；
> 与 §3/§6/§7 冲突处（如 0.80 边界、原车图画质、8 位新能源、C7 假通过）按本节更新。
> 测试：`pytest tests/test_innovation.py tests/test_core.py -q` = **406 passed, 5 warnings, 51.66s**
> （`test_innovation.py` 374→**379** 项，`test_core.py` 27 项；20:11 实测）。

### 9.1 质量分析提速：算法等价改造 + 数值对拍

改动（`src/image_quality.py`，返回键/阈值/评分公式/告警文案/`elapsed_ms` 全不变）：

| 指标 | 旧实现 | 新实现 | 等价性 |
|---|---|---|---|
| brightness / contrast | `gray.astype(np.float32).mean()/std()` | `cv2.meanStdDev(gray)`（double 累加） | 浮点累计精度差异，最大 1.5e-5 |
| sharpness | `cv2.Laplacian(gray, CV_64F).var()` | 单次 `cv2.Laplacian(gray, CV_16S, ksize=1)` → `meanStdDev` → `std²` | 整数 Laplacian 模板逐像素相同（输出 ∈[-2040,2040] 不溢出），最大相对差 4.6e-13 |
| noise | 同一 `Laplacian(CV_32F,ksize=1)` 的 `median(|lap|)` | **复用**上面的 CV_16S Laplacian：`abs → np.bincount(minlength=2041) → cumsum → searchsorted` 求中位数（计数排序 O(n)，避免 `np.median` 大常数） | 逐位相同（maxdiff 0） |

对拍（旧算法内联同进程重算，dev 314 张裁剪 + 210 张整图 + 合成 4 图；脚本 `tools/tmp/innovation_bench_v2.py`、`tools/tmp/bench_quality2.py`）：

- 最大绝对差：brightness **1.51e-5**、contrast **8.02e-6**、sharpness **4.55e-13**、noise **0**；
  314/314 裁剪 + 210/210 整图 + 4/4 合成图的 **level / issues / 打分标签 0 差异**。
- `TestSyntheticQuality` 与真实数据容差**未放宽**（合成断言仍用原 abs/rel；dev 的 `_assert_stats` 仍 rel=0.12、
  abs=1.5；评分公式断言由返回指标重算，自动一致）。

耗时（单张 ms；同机 `.venv` cv2 5.1.0；3 轮取中位数；轮内其他任务并存，偏保守）：

| 场景 | 旧 | 新 | 提速 |
|---|---|---|---|
| C1 整图 720×1160（n=35） | 13.86 | 4.14 | 3.3× |
| C3 整图 720×1160（n=14） | 13.57 | 4.10 | 3.3× |
| C5 整图 720×1160（n=28） | 13.62 | 3.97 | 3.4× |
| 440×140 裁剪（C1/C3/C5 共 77 张） | 0.86–1.04 | 0.20–0.21 | 4.1–5.1× |
| 合成图 | 0.62 | 0.16 | 3.9× |

- 高负载下 720×1160 约 **4.2–4.6ms**（旧 19–20ms），**满足 ≤5ms**；极暗/低对比对耗时无影响（同一路径）。
- 批次（17:45 GUI 批次 210 行）`quality_time_ms`（= 原图 + 矫正图两次分析）旧 meta → 新实测均值：
  C1 25.4→**4.2**、C2 27.1→4.1、C5 20.7→4.0、C6 21.4→4.5、C7 18.6→3.6、C4 47.9→8.9、
  C3 100.8→**21.9**（C3 含 1920×1080 / 4032×3024 夜间大图；旧超大图最慢 565ms → 新 129ms）、
  全 210 行均值 36.6→**7.1ms**。（旧 meta 为 17:45 并发负载下实测，偏保守；新实测为单进程 3 次中位数。）

### 9.2 增强提速：像素 0 变化

改动（`src/image_enhancement.py`；常量/参数/元信息字段/文案不变，`legacy_fixed_enhance` 未改）：

1. `solve_gamma_for_brightness`：旧实现 18 轮二分 × 每轮 3 通道各做一次 `_estimate_brightness_after_lut`
   （3 次 bincount + LUT 构造 + 加权和），实测 **7.0–7.8ms** → 新实现三通道直方图**只算一次**并按
   `_GRAY_WEIGHTS_BGR=(0.114,0.587,0.299)` 合成 256 维加权直方图 H，每轮仅 `_gamma_lut` + `dot(H, lut)/n`，
   二分 18 轮与终止条件不变，实测 **~0.5ms**；同一输入 gamma 输出逐位相同（157 张 + 合成 0 像素差）。
2. `clahe_enhance`：`cv2.split` + `merge` → `cv2.extractChannel` + `insertChannel`（像素等价；整函数
   0.73–0.76ms，BGR→LAB→BGR 色域转换仍是大头；仍严格"仅对 LAB 的 L 通道做 CLAHE"，口径不变）。
3. `adaptive_enhance`：去掉进入链路前对整图的防御性 `copy()`（仅"正常图原样返回"分支返回
   `image_bgr.copy()`）；链路内复用内部 `_apply_gamma`；`after_quality` 只算一次。元信息键/文案/`params` 不变。

不变量与实测（脚本 `tools/tmp/bench_enhance.py`、`tools/tmp/innovation_bench_v2.py`）：

- **157 张批次裁剪（rectified_plate.jpg）新旧 `adaptive_enhance` 输出逐像素比较：0/157 变化，maxdiff=0**；
  合成 7 组输出 maxdiff=0；`legacy_fixed_enhance` 逐像素仍与原 demo 一致。
- 单张 ms（fresh=未传 `quality`，含前后两次质量分析；withq=传入已算好的 `plate_quality`，仅后一次分析；3 轮中位数）：

| 场景（批次 157 张有 rectified 的裁剪图） | fresh 新 | withq 新 | 旧参考 |
|---|---|---|---|
| C1 35 张（全部 normal → 原样返回） | 0.16 | 0.18 | ~0.5–1.2（旧质量分析） |
| C5 28 张（模糊/低对比为主） | 1.37 | 1.37 | ~3.9（v182 旧 fresh） |
| C3 14 张（极暗，gamma+clahe+unsharp） | 2.21 | 2.11 | ~11.3（v101 旧 fresh，5.2×） |
| 合成 dark / noisy / normal | 1.86 / 1.48 / 0.24 | 2.04 / 1.49 / 0.23 | — |

- 结论：**多数场景 ≤1.5ms**（C1 0.16、C5 1.37、C2/C6/C7 多在 0.3–1.2ms；`bench_enhance` 157 张均值
  withq 0.77ms）；**C3 极暗最坏 ~2.1–2.2ms**（构成：gamma 求解 0.5 + gamma 0.09 + CLAHE 0.75 +
  unsharp 0.15 + 质量分析 0.4 + 开销；再压需改算法/像素，未做）。旧实现 C3 暗图 11.3ms → 新 2.1ms。
- 批次 `enhancement_time_ms` 旧 meta → 新实测均值：C1 0.0→0.01、C2 2.6→0.50、C3 3.6→1.78、
  C4 0.7→1.38、C5 2.6→1.43、C6 1.1→0.63、C7 1.3→1.01、全 210 行 1.7→**0.81ms**。
- 阶段拆解（批次 210 行均值，脚本 `tools/tmp/pipeline_delta_v2.py`；新 total 估算 =
  旧 total − 旧 q − 旧 enh − 旧 rec + 新 q + 新 enh + 2.3ms 识别估算）：C1 125.5→104.2、C2 121.8→96.9、
  C3 314.0→233.4、C4 106.0→68.0、C5 139.1→121.3、C6 139.5→122.1、C7 77.5→62.5、全 142.6→**112.5ms**。
  **剩余总耗时大头是检测**（大图 resize 与 cuDNN 首形状 autotune，dataset-analyst 已定位：
  设 `torch.backends.cudnn.benchmark=False` 或方形 pad 后稳态 13–30ms/张；超大图预缩到长边 ≤1280/1600），
  不在质量/增强模块；本轮未改 `detector.py`/`pipeline.py`。

### 9.3 校验器修订（a/b/c/d）与 210 行重放

> 未改 `src/config.py`；`TRUST_WEIGHTS`、直通权重、`TRUST_*`/`RECOG_WARN_MIN`/`DET_*`/`QUALITY_*`、
> `FORMAT_SCORE_*`、`DEFAULT_QUALITY_SCORE` 全部不变。仅改 `src/plate_validator.py` 逻辑与文案。

**a) 原车图 quality 仅作非触发提示**：`quality` 的 issues 仍写入 `warnings`（`原车图画质：…`）并仍按
`DEFAULT_QUALITY_SCORE`/`quality_score` 计入 trust 的 quality 分量（权重 0.10 不变），但**不再单独触发
`triggered=True`**；`plate_quality`（矫正车牌画质）保持触发。效果：C1 35 张"原车图暗/低对比、矫正车牌正常"
由 34/35 → **35/35 success**；批次重放 6 张 C1（v001、v021、v035、v042、v044、v049）warning→success，
`原车图画质` 提示保留、`suggestion` 为"可直接使用（启发式可信度评分…）"；无其他类别状态变化。
新测试 `test_original_quality_issues_do_not_trigger` 固化"仅原车图 issue → success + warning 保留"。

**b) 0.80 边界**：`_THRESHOLD_EPS` **1e-9 → 1e-6**（`_confidence_warnings`、识别、trust 两档、`suggestion`
统一 `x < 阈值 - EPS`；`trust_score` 本身不再 round，展示仍 `:.2f`）。`trust = 0.6×0.85 + 0.2×0.5 + 0.1×1.0
+ 0.1×0.9 = 0.7999999999999999` → 不再报"低于成功阈值"、判 **success**；`0.7999997`（差 3e-7）仍 warning
（"严格小于才拦"）。检测 0.30/0.35、识别 0.65 边界同步对齐。新测试 `test_trust_boundary_080_is_success`；
`test_warning_detection_confidence_*` 保持通过（0.80 + 检测置信度低仍 warning）。批次重放中
"可信度评分 0.80 低于成功阈值 0.80"类文案 **6 → 0 条**（消除边界噪声；真实 <0.80 的 b 档提示保留）。

**c) 8 位新能源仅接受绿色新能源牌**：`validate_plate` 在地区/格式判定后增加证据检查：
`region == "mainland"` 且规范化后 8 位、`validate_region_format` 通过、而 `classify_plate_color(plate_bgr)["color"]
!= "green"`（含未传 `plate_bgr` → `unknown`）→ `format_valid=False`、`format_score=0.0`，附 warning
`车牌格式校验未通过：8 位新能源号牌仅接受绿色新能源车牌（当前颜色判定：<蓝牌/黄牌/白牌/黑牌/未知；未提供
车牌图时无法确认底色>），非绿色 8 位字符不视为有效新能源号牌`；`plate_type` 仍由 `classify_region` 给出
（蓝/黄/白/黑/未知 → "8 位新能源车牌"）。绿牌不受影响（P2 14/14 均绿；7 位误识别绿牌 → "绿牌"）。
实测（master 70 行车牌 + 校验器单测）：**P1 假通过 p005（皖LJ9979F，蓝牌 8 位，GT 豫LJ9979）success→warning**；
p003（皖A78S92F，蓝牌 8 位，原仅"原车图画质"warning）→ 格式 warning；P1 其余 8 位预测 p022/p024 原已
`format_valid=False`；P2 状态无变化。**注意**：无 `plate_bgr` 的纯文本调用 8 位一律 warning（需绿牌证据），
既有单测已改为传绿牌图或按新期望断言。新测试：`test_non_green_8_char_rejected`（蓝/黄/白/黑/未知/未传图）、
`test_green_8_char_still_valid`、`test_passthrough_8_char_needs_green`；`test_success_new_energy`、
`test_plate_bgr_sets_plate_type_only`、`TestTrustScoreFormula` 参数同步。

**d) 香港/澳门/外国必须 warning/failed**：`hint ∈ {hongkong, macau, hk_macau, foreign}`（GUI 选地区或按类别
提示）→ `region ∈ {hongkong, macau, foreign}` → `region_supported=False` + `issues["地区不支持：…"]` +
warning 必触发（即使 8 位绿牌先按地区拦：`test_unsupported_region_hint_blocks_even_green_8_char`）。
**master 全 370 行 C7（35 行）success=0**（`hint` 来自类别提示：foreign 21 / hk_macau 14 → 全部 warning/failed）。
**GUI 默认"自动判断"（region_hint=None）时无类别 hint**，批次 C7 仍有 1 个 success：**v260**（见下）。

**9.3.1 C7 v260 假通过与"非绿牌"证据（口径需统一）**：批次 `183_v260_c7_hkmacao_foreign`
（`results/predictions/batch_20261222_174530_02/183_v260_c7_hkmacao_foreign/original.jpg`）原图是一张
**中国品牌白色电动车挂绿色新能源牌「闽A·D00008」**的新闻照片（已目检）；GT `BAD0000` / `foreign_reference`
属**数据标注噪声**。`classify_plate_color(rectified_plate.jpg)` = **green**（green 0.481 / black 0.300 /
white 0.151；P2 真绿牌 green 0.389–0.791，v260 在 P2 分布内）；预测 `皖AD00008`（8 位、绿牌、trust 0.934）
→ success。**因此"非绿牌 8 位"规则（c）拦不住 v260：它在颜色与格式上都满足新能源绿牌**；只有传
`hint="foreign"`/`"hk_macau"`（GUI 选地区或按类别 hint）才被地区规则拦下。结论：C7 假通过 1/35 是
**GT 标注问题**（"外国车辆照片"里混入中国绿牌车），不是校验器漏洞；对外口径建议："提供地区/类别提示时
港澳外国 0 假通过；GUI 自动模式 C7 仅 1 例且为 GT 噪声（识别结果与图像内容一致）"。
**数据侧已由 dataset-analyst 核验并落盘**（本人未改 `dataset/`）：`scripts/prepare_dataset.py` 的 `CAVEATS` 增加
`v260 = foreign_class_mislabeled_cn_green;true_text=闽AD00008;manual_recheck`（GT 重生成 400 行、40/40 PASS；
v260 仍 `weak`/`foreign_reference`、**不计准确率分母**；严格子集 277 不变、`gt_caveat` 5→6）；`docs/dataset_analysis.md`
（§4.2 E、§5.1 #4/#10、§5.2 #11、§7.3/7.4）与 `dataset/annotations/README.md` 已写明"C7 无可靠真值；自动模式 v260
success 是 GT 噪声、不算识别正确；不要为 v260 改校验器"。**对外口径统一为"GT 噪声归因"，校验器不加"非绿牌"拦截。**

**210 行批次重放**（GUI 默认参数、region_hint=None；脚本 `tools/tmp/replay_validator.py`；由 meta + original +
rectified/cropped 重建 `validate_plate` 输入）：

| 指标 | 旧 | 新（a+b+c） |
|---|---|---|
| 状态分布 | success 38 / warning 119 / failed 53 | **success 44 / warning 113 / failed 53** |
| 状态变化 | — | 仅 6 行：C1 的 v001、v021、v035、v042、v044、v049 warning→success |
| C1 | 29 / 6 / 0 | **35 / 0 / 0** |
| C2 / C3 / C4 / C5 / C6 / C7 | 6/26/3、0/18/10、0/7/21、0/28/0、2/19/0、1/15/19 | 逐项不变 |
| "低于成功阈值"文案 | 6 条 | **0 条** |
| mainland_truth 133 行 | success 37（全对，假通过 0） | success **43（全对，假通过 0）** |
| 整牌正确（mainland 133） | 99/133 = 74.4% | 99/133（校验器只改状态，不改预测；TTA 后见 §9.4） |

> 分母口径修正：`eval_batch.py` 的 whole 分母 147 把 C3 的 14 张无 mainland GT 行也计入（147 = 133 + 14），
> 而 char 分母 931 只含 mainland 行 → 旧报告"99/147=67.3%"偏低。**统一用 133 为分母**：
> 整牌 99/133=74.4%、字符 810/931=87.0%（TTA 前）；`eval_batch.py` 分母 bug 请 lead/dataset-analyst 修。
> 分母全口径（`dataset/annotations/ground_truth.csv` 实测）：dev 车辆 `mainland_truth`=**133**、`reliable`（含港澳）=**139**
> （=133 + C3 澳门 v138 + C7 澳门 5）；test 车辆 mainland 57 / reliable 63；blind 车牌 mainland 18 / reliable 24。
> `147 = C1+C2+C3+C5+C6`（含 C3 的 13 张 `none` + v138）不可作准确率分母；报告口径建议同时给 133 与 139。

### 9.4 识别 TTA（可选，默认关闭；数据/成本/风险）

**实现**（`src/recognizer.py`）：`LPRRecognizer.recognize(plate_bgr, raw_bgr=None)`；当 `raw_bgr`
（增强前的透视矫正图）与 `plate_bgr`（增强后送入识别器的图）**内容不同**时启用 TTA：候选 =
`[plate_bgr, gamma_correct(raw_bgr, TTA_GAMMA=1.5)]`，一次 batch 前向；纯函数
`select_tta_candidate(base, alt, margin=TTA_MARGIN=0.02)`：仅当 `alt.confidence > base.confidence + 0.02`
才采用备用候选。**直通/未增强（raw 与 plate 逐像素相同）→ 跳过 TTA，零额外开销**。返回键不变
（plate_text / confidence / char_confidences / frame_indices / recognition_time_ms / logits）；
`recognition_time_ms` 含全部候选；`raw_bgr=None` 时行为与旧实现完全一致（`test_core.py` 27 项照常通过）。
常量：`TTA_GAMMA=1.5`、`TTA_MARGIN=0.02`。

**离线评估口径**：批次 210 个目录中 157 个有 rectified/cropped（mainland 133 行中 4 行检测失败无裁剪 →
**129 行**）；GT 取 `dataset/annotations/ground_truth.csv`；对保存的 JPEG 重跑 recognizer（saved-jpeg
重编码噪声使约 19 行与在线结果不同，如 v184/v230；离线 base 99/129 与在线 99/133 整牌数吻合）。
候选定义：Rule A = crop + `gamma15(rect)`（margin 0.02）；Rule B = crop + `denoise(rect)`（取高置信）；
Rule C = crop + `denoise(rect)` + `gamma15(rect)`（denoise 高于 crop 即采用；gamma 需 > crop+0.02 且 > 当前最佳）。
脚本 `tools/tmp/tta_eval.py`、`tta_rect_eval.py`、`tta_rules.py`、`tta_final_eval.py`（输出存 `tools/tmp/tta_*.txt`）。

**结果（mainland 129 有裁剪行；base 99/129，char 810/903）**：

| 规则 | 整牌 | Δ | 字符 | 收益样本 | 耗时 mean/p95（含变体生成+前向+解码） |
|---|---|---|---|---|---|
| base（现行） | 99/129 | — | 810/903 | — | 2.47 / 3.04 ms |
| **A（推荐默认）** | **103/129** | **+4 / -0** | **815/903** | v105、v113（C3）；v196、v211（C5） | **2.71 / 3.28 ms** |
| B | 103/129 | +4 / -0 | 818/903 | v188、v196（C5）；v105、v113（C3） | 4.09 / 4.96 ms |
| C | 104/129 | +5 / -0 | 819/903 | +v188（C5） | 3.81 / 4.73 ms |

- 按类别：C5 21/28 → **23/28（A）** / 24/28（C）；C3 10/14 → **12/14（A/C）**；C2、C6 无变化；**无一行由对变错**。
- 全 157 行 Rule C 侧写：30 行文本变化，**全部 warning→warning**；无 success 丢失、无 C4/C7 新增 success；
  v260 保持 success 且文本不变；trust 有升有降（如 v200 .796→.696、v230 .714→.614），行状态不变。
- 直通风险：对 P1/P2/P5 的 42 张若在 raw==crop 时也做 gamma 候选，p046（P2 绿牌 GT 皖AF12388）会由对变错
  （误 皖AF2388）→ 故以"raw 与 plate 内容不同"为启用条件；直通/未增强场景跳过（已由 `_tta_usable` 保证）。
- **建议**：默认 **Rule A**（+0.2ms，+4 整牌 / +5 字符，零回归）；Rule C +1.4ms 仅多 +1 行（v188），
  样本小、可能过拟合，不默认启用（如需可在 `recognize` 增加 denoise 候选开关）。
- **接入（lead/pipeline 一行）**：`src/pipeline.py:602` `rec = self.recognizer.recognize(cropped)` →
  `rec = self.recognizer.recognize(cropped, raw_bgr=rectified)`。未改前 TTA 不生效、现有结果不变。
- **风险/局限**：① 离线基于保存 JPEG，与在线有 ~19 行差异，收益量级 ±1 行，需 lead 重跑全量确认；
  ② 样本小（133 行），单样本收益（v188）可能过拟合；③ 置信度为启发式（非校准概率），margin 0.02 为经验值；
  ④ TTA 只改文本、不改状态（warning 行仍 warning）；⑤ 4 行失败（v051/v075/v079 C2、v119 C3）无裁剪，TTA 不覆盖
  （依赖检测/角点修复，见 dataset-analyst task-8）。
- 对外口径（若接入）：dev 210 的 mainland 133 行整牌 **99→103（74.4%→77.4%）**，字符 810→815/931（87.0%→87.5%）；
  C5 21→23/28、C3 10→12/14；识别均值 2.4→2.7ms（157 项，含变体生成）。离线 129 有裁剪口径见上表。

### 9.5 测试覆盖与复现（v2）

- `tests/test_innovation.py`：**379** 项（+5 `TestTTA`；修订 8 项 validator 测试）。新增/修改：
  `test_original_quality_issues_do_not_trigger`（仅原车图 issue → success、warning 保留、suggestion 可直接使用）、
  `test_trust_boundary_080_is_success`（0.7999999999999999 → success；0.7999997 → warning）、
  `test_non_green_8_char_rejected`（蓝/黄/白/黑/未知/未传图）、`test_green_8_char_still_valid`、
  `test_passthrough_8_char_needs_green`、`test_unsupported_region_hint_blocks_even_green_8_char`；
  `test_success_new_energy`、`test_plate_bgr_sets_plate_type_only`、`TestTrustScoreFormula` 同步绿牌证据；
  `TestTTA`（常量、margin 边界/1e-9 浮点、None/缺 confidence、`_tta_usable` 同图跳过、`recognize` 签名兼容）。
- 回归：`pytest tests/test_innovation.py tests/test_core.py -q` → **406 passed, 5 warnings, 51.66s**；
  `test_core.py` 27 项含 pipeline 契约、TTA 默认路径（`raw_bgr=None`）不受影响。
- 临时复核脚本（`tools/tmp/`，不随仓库交付；依赖 17:45 批次目录 `results/predictions/batch_20261222_174530_02`
  与 `dataset/annotations/ground_truth.csv`，批次被清理需重跑 pipeline 生成）：
  `innovation_bench_v2.py`（旧/新质量对拍+耗时、adaptive fresh/withq）、`pipeline_delta_v2.py`（批次阶段拆解）、
  `replay_validator.py`（210 行重放）、`tta_eval.py` / `tta_rect_eval.py` / `tta_rules.py` / `tta_final_eval.py`
  （TTA A/B/C、侧写、耗时）、`bench_quality2.py` / `bench_enhance.py`（第一轮对拍）。
- 本轮修改文件：`src/image_quality.py`、`src/image_enhancement.py`、`src/plate_validator.py`、
  `src/recognizer.py`、`tests/test_innovation.py`、`docs/innovation_spec.md`。
  **未改**：`src/config.py`、`src/pipeline.py`、`src/detector.py`、`src/perspective.py`、`src/plate_region.py`、
  `gui/`、`dataset/`、`docs/` 下其他文件。

### 9.6 对外口径最终参数表（截至 v2；数值未变项沿用 §1–§3）

| 类别 | 参数/规则 | 值 |
|---|---|---|
| 质量阈值（`config.py`） | 暗 / 低对比 / 模糊 / 噪声 | 亮度<70；对比度(std)<40；Laplacian 方差<100；噪声 sigma>12 |
| 质量评分 | 权重 / 混合判定 / 理想亮度 | 0.25 / 0.25 / 0.30 / 0.20；top < 1.5×second → mixed；128 |
| 增强 | target / CLAHE / tile / gamma 搜索 / unsharp / denoise | 110；clip 3.0；8×8；[1,4] 二分 18 轮；0.6 / sigma 1.2；mild（bilateral d=7, σc=45, σs=45） |
| 增强（legacy） | 复现 demo | `fastNlMeans(6,6,7,21)` → LAB CLAHE(2.0,4×4) → `addWeighted(1.6, GaussianBlur σ=1.5, -0.6, 0)` |
| 校验权重 | trust / 直通 | 0.60 识别 + 0.20 检测 + 0.10 格式 + 0.10 画质；直通 0.75 识别 + 0.125 画质 + 0.125 格式 |
| 校验阈值 | 成功 / 复核 / 识别预警 / 检测预警 / 检测低 / 边界容差 | 0.80 / 0.55 / 0.65 / 0.30 / 0.35 / **EPS=1e-6** |
| 格式分 | valid / unsupported / invalid / 默认画质 | 1.0 / 0.4 / 0.0 / 0.7；低置信字符 0.50、最多列 3 个 |
| 地区字符 | 省份集合 | 31（config.CHARS：含"西"不含"藏"）+「藏」= **32**（`MAINLAND_PROVINCES`）；CHARS 未动 |
| 格式 | 7 位 / 8 位新能源 / 特殊 | `^[省][A-HJ-NP-Z][A-HJ-NP-Z0-9]{5}$`；`^[省][A-HJ-NP-Z](?:[DF][A-HJ-NP-Z0-9]{5}|[A-HJ-NP-Z0-9]{5}[DF])$` **且须绿色证据（v2）**；使/领/警/学/挂/港/澳/试/超/WJ→特殊（warning） |
| 地区 | 香港 / 澳门 / 外国 | 香港：1–2 字母 + 1–4 位数字；澳门：M+字母+4 位数字；其余 foreign；hint 提示按提示归类，均 unsupported → warning/failed |
| 颜色 | HSV 阈值（边界裁剪 4%） | 蓝 H∈[95,130],S≥70,V≥50；绿 H∈[35,95],S≥55,V≥50；黄 H∈[15,35],S≥70,V≥70；白 S≤45,V≥150；黑 V≤60 |
| TTA（v2，可选） | gamma / margin / 规则 / 启用条件 | 1.5 / 0.02 / crop + gamma15(raw) / raw 与 plate 内容不同 |

### 9.7 已知局限更新（v2）

1. **"格式合法 ≠ 识别正确"** 仍成立：8 位绿牌规则只保证"8 位必须绿牌"，不保证字符对；C5/C6 的错字仍是识别问题
   （TTA 可回收 4–5 行，其余靠检测/增强/模型，不在本轮范围）。
2. **原车图画质不再触发 warning**：C1 原车图暗/低对比但矫正车牌正常 → success；若原车图质量确实影响可读性，
   由矫正车牌画质（`plate_quality`）兜底；两者都差时仍 warning。
3. **8 位新能源缺 `plate_bgr` 证据一律 warning**：纯文本上游若想直接放行 8 位绿牌，必须提供 `plate_bgr`；
   GUI/pipeline 已传 rectified 图，不受影响。
4. **C7 假通过 1/35 = v260 标注噪声**（中国绿牌车被标为外国），见 §9.3.1；dataset-analyst 已确认并落盘
   `CAVEATS`（`foreign_class_mislabeled_cn_green;true_text=闽AD00008`，不计准确率分母）；自动模式下无法靠
   颜色/格式拦截，需地区/类别 hint；**不要为 v260 改校验器**。
5. **TTA 收益小且依赖 `raw_bgr` 传入**：pipeline 未改一行则不生效；离线评估基于保存 JPEG，存在 ±1 行噪声；
   仅文本变化、不改变 warning 状态。
6. **C3 极暗增强 ~2.1–2.2ms**：满足"多数场景 ≤1.5ms"，但 C3 暗图未到 1.5ms 以内（旧 11.3ms → 新 2.1ms，5.2×）；
   进一步压缩需改 gamma/CLAHE 算法或像素结果，本轮未做。
7. **总耗时仍受检测主导**：质量+增强+识别三段合计已从批次均值约 40→12.6ms（旧 q 36.6 + enh 1.7 + rec 1.9
   → 新 q 7.1 + enh 0.81 + rec 2.3–2.7），全流程 total 仍 >10ms 的主因是检测（cuDNN autotune/大图），
   由 lead/dataset-analyst 处理（见 task-8 汇报）。
