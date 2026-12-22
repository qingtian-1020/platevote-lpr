# 系统架构与接口契约（团队共享，v1）

> 本文件是团队并行开发的**唯一接口依据**。任何模块实现必须严格满足这里的签名与返回字段；如确需变更，先告知 lead 并同步修改本文件。

## 0. 项目根与目录

```
D:\项目\数据结构-车牌识别\
├── yolov11-lprnet-ccpd\     # 原始开源仓库（只读，禁止修改）
├── models\                  # 权重副本：yolov11-pose.pt、LPRnet.pt
├── dataset\                 # 数据集副本 + annotations/ground_truth.csv
├── src\                     # 核心代码（本契约约束的模块）
├── gui\                     # PySide6 桌面界面
├── run.py                   # 统一启动入口：python run.py
├── scripts\                 # 可复现脚本（数据集准备、实验、基准、报告生成等）
├── tests\                   # 单元测试（pytest）
├── results\                 # 所有实验结果（禁止手填，全部由程序生成）
│   ├── predictions\         # 单张/批量识别输出图（原图、标注、矫正、增强对比）
│   ├── experiments\         # 实验 CSV/JSON
│   └── reports\             # 性能报告、图表
├── docs\                    # 报告与文档、figures/
└── logs\                    # 运行日志
```

Python 环境：`.venv\Scripts\python.exe`（Python 3.13，torch cu128）。所有命令在工作区根目录执行。Windows 中文路径读写图片统一用 `cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)` / `cv2.imencode`，禁止直接用 `cv2.imread/imwrite` 读写含中文的路径（`ensure_ascii=False` 时中文路径会失败）。所有文本文件统一 UTF-8。

## 1. 关键常量（`src/config.py`，lead 维护）

- `CHARS`：65 个字符，顺序必须与原仓库 demo 完全一致：
  `0-9` + `A B C D E F G H J K L M N P Q R S T U V W X Y Z`（24 个字母，无 I、O、小写）+ 31 个省简称 `云 京 冀 吉 宁 川 新 晋 桂 沪 津 浙 渝 湘 琼 甘 皖 粤 苏 蒙 西 豫 贵 赣 辽 鄂 闽 陕 青 鲁 黑`。
- `NUM_CLASSES = 66`，`BLANK_IDX = 65`。
- `LPR_INPUT_SIZE = (94, 24)`（宽, 高）；`RECTIFY_SIZE = (440, 140)`；`UPSCALE = 3`。
- **RGB 通道约定（实测消融后定稿）**：`RECOGNIZER_CHANNEL_ORDER = "rgb"`。LPRNet 训练时用 PIL 读图（RGB），旧版 BGR 默认值与训练口径不一致；实测（`results/reports/channel_probe_diag.json`、`docs/experiments.md` 通道消融）RGB 在 C1/P1 上明显优于 BGR（BGR 在 P1 输出 "皖A"、C1 输出 "皖AF39"）。`src/recognizer.py` 的 `preprocess_for_lprnet` / `LPRRecognizer.__init__` / `PlateRecognitionPipeline.__init__` 默认均为 `RECOGNIZER_CHANNEL_ORDER`，并保留 `channel_order="bgr"` 作消融对照；非法值抛 `ValueError`。**BGR 输入→RGB 转换一次，禁止重复转**。
- **裁剪图直通模式（plate_crop）**：`CROP_PASSTHROUGH_MAX_HEIGHT = 240`、`CROP_PASSTHROUGH_MIN_ASPECT = 1.8`（`pipeline.is_plate_crop_image`：高≤240 且 宽/高≥1.8 → 判定为车牌裁剪图，跳过 YOLO 检测，直接 resize 到 440×140 后进入矫正后流程）。`CROP_PASSTHROUGH_TRUST_WEIGHTS = {"recognition": 0.75, "format": 0.125, "quality": 0.125}`（直通无检测置信度，权重重归一并加一条非触发 warning 说明）。可用 `plate_crop=True/False` 显式覆盖（CLI `--plate-crop {auto,on,off}`）。
- **推理加速与兜底（20:40 定稿；冻结 B 21:16 最终）**：`DET_CONF = 0.25`、`DET_FALLBACK_CONF = 0.10`（首次无检出时复用同一预测张量以 0.10 重跑 NMS，字段 `detection_fallback`，不做 960/1280 重试）、`DET_IOU = 0.45`、`DET_IMGSZ = 640`、`DET_FAST = True`（CUDA 下 trace+CUDA Graph；加载时自动选择 graph/trace/predict 并回退）、`DET_FAST_HW = (480, 288)`（快速路径固定输入，**必须是 32 的倍数**，`640×640` 仅作 predict 回退）、`DET_CUDNN_BENCHMARK = False`（关闭 cuDNN autotune 以消除跨进程检测抖动；旧值 True 曾使同一图两次运行文本不同）、`CV2_NUM_THREADS = 8`（ultralytics 会把 OpenCV 线程数设为 0，导入后恢复，否则失真 3–4×）。快速路径解码：`torch.topk(scores, 128)` 候选 → CPU 过滤 → `index_select` → `ultralytics.utils.nms.nms_boxes`（≤128 走 TorchNMS，>128 走 torchvision）→ letterbox 逆变换；候选不足时回退全量 `nonzero`。
- **识别侧加速（冻结 B）**：`LPR_USE_CUDA_GRAPH = True`：LPRNet 对 batch=1/2 用 CUDA Graph 捕捉（fp32；`static_in` 在 `inference_mode(False)` 下创建），首调捕获约 13–20 s（计入加载/warmup），稳态 b1≈0.4–0.6 ms、b2≈0.7–0.8 ms；fp16 会改变识别文本，不采用。
- **质量/增强/线程（冻结 B）**：`QUALITY_IMAGE_MAX_PIXELS = 900_000`：原图质量分析前先降采样到 ≤90 万像素（4K/24MP 图从 ~100 ms 降到 ~4 ms）；原图质量在后台线程与检测/识别重叠执行（`_run_quality`/`_join_quality`，`quality_time_ms` 含原图质量+车牌质量）。`image_quality` 等价提速：`meanStdDev` + 单次 CV_16S Laplacian 复用（sharpness 方差、noise 中位数），与旧实现指标 diff≈0；`image_enhancement` 的 `solve_gamma` 用三通道加权直方图（逐位一致）。`total_inference_time_ms` 恒为四阶段之和（失败行=已执行阶段之和，不再含质量耗时）；`wall_time_ms = recognize_vehicle` 全程。
- **C2 倾斜触发式双几何（20:40 定稿）**：`TILT_DUAL_GEOMETRY = True`、`TILT_RECT_RATIO_MIN = 0.28`、`TILT_V_ANGLE_RANGE = (72.0, 108.0)`、`TILT_RECT_PRIOR_RATIO = 2.5`、`TILT_RECT_PRIOR_SX = 1.04`（`perspective.tilt_rect_trigger` / `rectprior_quad`；触发时额外按先验长宽比重建四边形再跑 质量→增强→识别，两候选取识别置信度高者；见 `docs/experiments.md` 与 `results/reports/before_after_optimization.md`）。透视 warp 用 `INTER_LINEAR`（A/B 实测比立方优：dev 整牌 115 vs 112）；`_is_blank` 仅对最终 440×140 做一次。
- 路径：`ROOT`、`MODELS_DIR`、`YOLO_WEIGHTS`、`LPR_WEIGHTS`、`DATASET_DIR`、`RESULTS_DIR` 等（另见 `models/export/`：ONNX 备选模型，见 `results/reports/ort_alternative_eval.md`）。
- 阈值：`TRUST_SUCCESS_MIN = 0.80`、`TRUST_REVIEW_MIN = 0.55`、`RECOG_WARN_MIN = 0.65`、`DET_WARN_MIN = 0.30`（这些是可解释的启发式阈值，**不是校准概率**；实验阶段可在最终版微调并在报告披露）。`plate_validator` 关键规则：原车图质量仅提示（不计入触发条件）、`_THRESHOLD_EPS = 1e-6`、8 位新能源号牌需绿色牌证据（`plate_bgr`）否则 warning、`hint=foreign/hongkong/macau` 一律 warning。

> 重要：原仓库 `LPRnet/src/model.py` 中 `container` 是 `nn.Conv2d`，而预训练权重 `LPRnet.pt` 的键名是 `container.0.weight`（原 demo 用 `nn.Sequential(nn.Conv2d(...))` 包裹）。**`recognizer.py` 必须使用与原 demo 一致的 `Sequential` 结构**，并校验 state_dict 全量匹配（打印 matched/missing 数量），不得静默丢权重。

## 2. 统一返回结构（Pipeline 返回 dict）

所有字段必须存在（不可用时为 `None`/空值），`recognize_vehicle(image)` 与 `PlateRecognitionPipeline.recognize_vehicle(image, ...)` 均返回该结构：

| 字段 | 类型 | 说明 |
|---|---|---|
| `image_path` | str \| None | 输入为路径时记录 |
| `original_image` | np.ndarray BGR | 原始图像 |
| `bbox` | `[x1,y1,x2,y2]` float \| None | 最佳检测框（像素坐标） |
| `keypoints` | `[[x,y]×4]` float \| None | 排序后四角点：左上、右上、右下、左下 |
| `rectified_image` | np.ndarray BGR (440×140) \| None | 透视矫正后、**增强前**的车牌图 |
| `cropped_plate` | np.ndarray BGR (440×140) \| None | **实际送入 LPRNet 的车牌图**（若启用增强则为增强后图，否则等于 `rectified_image`） |
| `enhanced_image` | np.ndarray \| None | 自适应/固定增强后的车牌图；未增强时为 None |
| `input_mode` | `"vehicle"` \| `"crop_passthrough"` | 输入模式：车辆图（走 YOLO）或车牌裁剪图（直通，跳过 YOLO） |
| `plate_crop` | bool | 本次是否按裁剪图直通模式处理（自动判定或显式 `plate_crop` 覆盖的结果） |
| `source_mode` | `"detected"` \| `"crop_passthrough"` | 传给 `plate_validator.validate_plate` 的来源模式；`crop_passthrough` 时可信度权重为 0.75/0.125/0.125 且无检测分量 |
| `plate_text` | str | 识别文本（失败时 `""`） |
| `confidence` | float | **识别置信度评分** = 解码字符在对应 CTC 帧上 softmax 最大概率的均值（0–1，**非校准整牌概率**） |
| `char_confidences` | list[float] | 每个解码字符的帧级 softmax 概率 |
| `detection_confidence` | float \| None | YOLO 检测框置信度 |
| `trust_score` | float | 可信度评分 0–1（由 `plate_validator` 计算，见 §5） |
| `status` | `"success"` \| `"warning"` \| `"failed"` | 对应 GUI 绿/黄/红 |
| `region` | `"mainland"` \| `"hongkong"` \| `"macau"` \| `"foreign"` \| `"unknown"` | 地区判定 |
| `region_supported` | bool | 当前 LPRNet 是否支持该地区 |
| `plate_type` | str | 如 `蓝牌`、`新能源绿牌`、`黄牌`、`香港车牌`、`澳门车牌`、`外国车牌`、`未知` |
| `format_valid` | bool | 按地区规则校验是否合法（**格式合法 ≠ 识别正确**） |
| `issues` | list[str] | 硬问题（失败/不支持等） |
| `warnings` | list[str] | 软预警（低置信度、格式异常、检测框异常、画质差等） |
| `needs_review` | bool | 是否需要人工复核（黄/红均为 True） |
| `quality` | dict | 原车图质量分析（`image_quality.analyze_quality`） |
| `plate_quality` | dict | 矫正后车牌（增强前）质量分析 |
| `enhancement` | dict | `{mode, applied, methods, elapsed_ms, before_quality, after_quality, ...}` |
| `enhancement_mode` | str | `"none"` / `"adaptive"` / `"legacy_fixed"` |
| `detection_time_ms` | float | YOLO 前向 + 后处理耗时 |
| `perspective_time_ms` | float | 角点排序 + 透视矫正耗时（不含增强） |
| `enhancement_time_ms` | float | 增强耗时（未启用为 0.0） |
| `recognition_time_ms` | float | LPRNet 预处理 + 前向 + 解码耗时（含 TTA 第二候选与双几何备用候选的实际前向；仅启用时发生） |
| `quality_time_ms` | float | 质量分析耗时（原图 + 矫正车牌；含双几何备用候选的额外质量分析） |
| `total_inference_time_ms` | float | 核心推理链路之和 = `detection_time_ms + perspective_time_ms + enhancement_time_ms + recognition_time_ms`（不含质量分析、读图、画图、写盘；质量分析单独记入 `quality_time_ms`；双几何备用候选的额外耗时如实计入对应分项） |
| `wall_time_ms` | float | 端到端耗时：`recognize_vehicle()` 入口→返回（含读图、原图质量分析、检测/矫正/增强/识别、校验与保存；不含 GUI 侧开销）。GUI 另测 worker `wall_ms`，见 `docs/gui_design.md` §9.4 |
| `detection_fallback` | bool | 是否走了 0.10 兜底 NMS（仅快速/预测路径首次无检出时触发） |
| `detection_fallback_conf` | float \| None | 兜底使用的置信度阈值（未触发为 None） |
| `rectification` | dict | `{method, warnings, error}`；`method` ∈ `keypoints` / `bbox_fallback` / `keypoints_rectprior`（C2 双几何选中）/ `crop_passthrough` / `failed` |
| `dual_geometry` | dict \| None | C2 双几何信息：`{triggered, trigger, chosen("base"/"rectprior"), base_confidence, alt_confidence}`；未触发为 `{triggered: False, ...}`，直通为 None |
| `detections` | list[dict] | 所有候选检测（`bbox/keypoints/confidence`） |
| `region_hint` | str \| None | 实际使用的地区提示 |
| `error` | str \| None | 异常信息（失败时） |
| `saved_paths` | dict | 若 `save_dir` 非空：`original/annotated/cropped/rectified/enhanced/enhanced_compare` 路径 |

**状态判定（`plate_validator.validate_plate` 统一实现）**：
- `failed`（红）：无检测 / 无车牌图 / 增强后车牌为空 / `plate_text == ""`。
- `warning`（黄）：`region_supported == False`（待扩展，提示人工复核）；或 `format_valid == False`；或 `trust_score < TRUST_SUCCESS_MIN`；或 `confidence < RECOG_WARN_MIN`；或 `detection_confidence < DET_WARN_MIN`；或检测框/角点异常；或质量/增强预警。
- `success`（绿）：以上均不触发。
- 注意：港澳/外国车牌即使 `plate_text` 非空，也一律 `warning` + `region_supported=False` + `needs_review=True`，GUI 显示「待扩展/需人工复核」，不得声称识别成功。

**`trust_score` 公式（`plate_validator.py` 实现，必须写进报告）**：
`trust_score = 0.60*recognition_score + 0.20*detection_confidence + 0.10*format_score + 0.10*quality_score`
其中 `recognition_score = confidence`；`format_score`：格式合法=1.0、地区不支持/未知=0.4、格式非法=0.0；`quality_score = quality.get("quality_score", 0.7)`（原车图质量分，0–1）。缺省项按 0 处理并在 `warnings` 说明。它是**启发式可信度评分，不是校准概率**。

**直通模式（`source_mode="crop_passthrough"`）**：无检测置信度分量，`trust_score = 0.75*recognition_score + 0.125*format_score + 0.125*quality_score`，并固定加一条非触发 warning：「裁剪图直通模式：跳过 YOLO 检测，检测置信度不计入可信度评分（权重已重归一为 识别 0.75 + 格式 0.125 + 画质 0.125）」。自动判定规则见 §1（`is_plate_crop_image`）。

## 3. 模块接口

### 3.1 `src/detector.py`（lead）
```python
class PlateDetector:
    def __init__(self, model_path=YOLO_WEIGHTS, device="auto", conf=DET_CONF, iou=DET_IOU, imgsz=DET_IMGSZ)
    def load(self) -> None                      # 加载一次，幂等
    def detect(self, image: np.ndarray) -> dict # {"detections":[{"bbox":[...],"keypoints":[[x,y]*4], "confidence":float, "raw_keypoints":...}], "elapsed_ms": float}
    def warmup(self, image=None) -> None
def detect(image, detector=None, **kwargs) -> dict   # 便捷函数
def order_keypoints(pts) -> np.ndarray              # 排序为 [TL,TR,BR,BL]
```
检测按置信度降序；`detections` 可含多块车牌；Pipeline 取置信度最高者为主结果，并把全部写入 `detections`。
- `PlateDetector(..., fallback_conf=DET_FALLBACK_CONF)`：常规阈值无检出时复用同一预测张量以 `fallback_conf` 重跑 NMS；返回 `{"detections": [...], "elapsed_ms": float, "fallback": bool, "fallback_conf": float|None}`。
- CUDA 快速路径：`load()` 时先置 `head.export=True` 并做一次预热前向再 `torch.jit.trace + freeze + optimize_for_inference`，随后用 CUDA Graph 捕获（`graph`）；失败依次回退 `trace` → `predict`（ultralytics）。`fast=True` 输入固定 `DET_FAST_HW = (480, 288)`（32 的倍数；`predict` 回退用 `DET_IMGSZ` 640 平方）。`warmup` 会跑 20 次真实 `detect`（合成 720×1280 灰图）再以假 pred 预热 `_fast_decode` 两次，以避开首次 graph/计划构建长尾与 lazy kernel 加载；稳态 `detector.detect` 约 3.5–4.5 ms（pre≈0.5 + graph replay≈2.2 + decode≈1.0）。

### 3.2 `src/perspective.py`（lead）
```python
def sort_corners(pts) -> np.ndarray              # 质心极角排序 + 最小 x+y 作左上（修复 >18° 倾斜错序）
def validate_corners(keypoints, image_shape) -> dict   # {"ok": bool, "warnings":[...], "reasons":[...], "sorted", "area", "aspect"}
def rectify_plate(image, keypoints, target_w=440, target_h=140, upscale=3) -> np.ndarray
    # 纯透视矫正（不增强），返回 BGR 440×140；角点无效/退化时抛出 ValueError
    # ROI 裁剪 + 高分辨率 warp（INTER_LINEAR）+ INTER_AREA 缩回；440×140 结果上做一次空白检测；
    # 失败时由 rectify_with_fallback 回退到 bbox 四角
def rectify_with_fallback(image, keypoints, bbox=None, ...) -> tuple[np.ndarray, dict]
def rectprior_quad(keypoints, ratio=TILT_RECT_PRIOR_RATIO, sx=TILT_RECT_PRIOR_SX, max_v_tilt=20.0) -> np.ndarray | None
    # C2 先验几何：保留质心 c 与水平边 u，按先验长宽比重建高度方向 v（仅保留小角度剪切）
def tilt_rect_trigger(keypoints, ratio_min=TILT_RECT_RATIO_MIN, v_angle_range=TILT_V_ANGLE_RANGE) -> str | None
    # 触发条件：|v|/|u| < ratio_min 或高度方向角不在 v_angle_range → 返回原因字符串
```

### 3.3 `src/recognizer.py`（lead）
```python
class LPRRecognizer:
    def __init__(self, model_path=LPR_WEIGHTS, device="auto", channel_order=RECOGNIZER_CHANNEL_ORDER)
    def load(self) -> dict        # 返回加载信息 {"matched_keys":int,"missing_keys":[...],"unexpected_keys":[...]}
    def preprocess(self, plate_bgr) -> torch.Tensor   # 94×24, /255, BGR→CHW，与原 demo 一致
    def infer(self, plate_bgr) -> np.ndarray          # logits (23,66)
    def decode(self, logits) -> dict                  # {"plate_text":str,"char_confidences":list[float],"confidence":float}
    def recognize(self, plate_bgr, raw_bgr=None) -> dict  # {"plate_text","confidence","char_confidences","recognition_time_ms","logits"}
        # raw_bgr=增强前矫正图：与 plate_bgr 内容不同时启用 gamma 1.5 TTA 第二候选（batch=2 前向），
        # 仅当备用候选 confidence > 主候选 + TTA_MARGIN(0.02) 时替换；默认 None 与旧行为一致
def greedy_decode(logits) -> dict                     # 纯函数，便于测试；沿用原 demo 去重+去 blank 规则
```
字符映射顺序、blank=65、去重去 blank 规则必须与原 demo 完全一致；`confidence` 计算：softmax 后，对每个解码字符取其**首次出现的帧**的最大概率，`confidence = mean(char_confidences)`；空串时 `confidence=0.0`。

### 3.4 `src/image_quality.py`（innovation-dev）
```python
def analyze_quality(image_bgr: np.ndarray) -> dict
```
返回键：`brightness`（灰度均值 0–255）、`contrast`（灰度标准差）、`sharpness`（Laplacian 方差）、`noise`（噪声估计，如高通残差 MAD/sigma）、`is_dark`、`is_low_contrast`、`is_blurry`、`is_noisy`（bool）、`level`（`normal`/`dark`/`low_contrast`/`blurry`/`noisy`/`mixed` 中主导项）、`issues`（中文短句列表）、`quality_score`（0–1，1 最好，由各指标归一化加权，公式写在模块 docstring 与报告中）、`elapsed_ms`。阈值集中在模块顶部常量（或 `config.py`），须在 `docs/innovation.md` 披露依据，并在数据集上做分布校验后定稿。必须处理空图/非法输入（抛 `ValueError`）。

### 3.5 `src/image_enhancement.py`（innovation-dev）
```python
def adaptive_enhance(image_bgr, quality: dict | None = None) -> tuple[np.ndarray, dict]
# 质量感知自适应增强：按 quality 选择（可组合）：
#   暗光 → Gamma 校正（目标亮度约 110–120，参数可解释）
#   低对比度 → CLAHE（LAB 的 L 通道，clipLimit=2.0, tile=8x8 或经实验确定）
#   轻度噪声 → 轻度滤波（如 bilateral / fastNlMeans 小参数，控制耗时）
#   轻微模糊 → 非锐化掩模（unsharp，限制强度避免过冲）
#   正常 → 不处理（原样返回）
# 处理顺序：去噪 → Gamma → CLAHE → 锐化；若原图正常则不做任何改变。
# 返回 info: {"mode":"adaptive","applied":bool,"methods":list[str],"params":dict,
#             "before_quality":dict,"after_quality":dict,"elapsed_ms":float,"note":str}
def legacy_fixed_enhance(image_bgr) -> tuple[np.ndarray, dict]
# 精确复现原 demo enhance_plate：fastNlMeansDenoisingColored(h=6,hColor=6,7,21)
#   → LAB CLAHE(clip=2.0,tile 4x4) → addWeighted(1.6, -0.6, GaussianBlur sigma=1.5)
# 返回 info 同结构，mode="legacy_fixed", applied=True
def gamma_correct(image, gamma) -> np.ndarray
def clahe_enhance(image, clip_limit=2.0, tile_grid=(8, 8)) -> np.ndarray
def unsharp_mask(image, amount=0.6, sigma=1.2) -> np.ndarray
def denoise_image(image, strength="mild") -> np.ndarray
```
约束：对 440×140 车牌图，单次 adaptive 增强耗时目标 ≤ 几个 ms（避免 fastNlMeans 这类重操作；如用需实测并说明）；输入输出均为 BGR uint8 同尺寸；不得改变长宽比；异常输入抛 `ValueError`。

### 3.6 `src/plate_region.py`（innovation-dev）
```python
MAINLAND_PROVINCES: frozenset[str]           # 31 个省简称
REGION_SPECS: dict[str, RegionSpec]          # "mainland"/"hongkong"/"macau"/"foreign"/"unknown"
@dataclass RegionSpec: key, name_cn, supported(bool), charset_description, patterns(list[regex]), note
def normalize_text(text: str) -> str         # 去空格/连字符/点，转大写
def classify_region(text: str, hint: str | None = None, plate_bgr: np.ndarray | None = None) -> dict
# 返回 {"region","region_name","plate_type","plate_type_cn","supported","reason","normalized_text","matched_rule"}
def validate_region_format(text: str, region: str) -> dict   # {"format_valid":bool,"reason":str,"expected":str}
def classify_plate_color(plate_bgr: np.ndarray) -> dict      # {"color","plate_type","ratios":{...},"method":"hsv_heuristic"}；失败返回 unknown
def hint_from_category(cat_code: str, sub_name: str | None = None) -> str | None
# C1–C6/P1–P2→"mainland"；P3→按 sub_name 判香港/澳门（否则 "hk_macau"）；P4→"foreign"；C7→按 sub_name/None→"auto"
```
规则（须与实验数据对齐，最终以 `docs/innovation.md` 为准）：
- `hint` 取值：`None`/`"auto"`（按文本自动判定）、`"mainland"`、`"hongkong"`、`"macau"`、`"foreign"`、`"hk_macau"`。
- 中国大陆：7 位 = 省简称 + 字母 + 5 位字母数字（普通 7 位牌）；8 位 = 省简称 + 字母 + 6 位字母数字（新能源；第 3 位为 D/F 或字母数字，按实际规则实现并注明）；特殊字符（使/领/警/学/挂/港/澳/试/超 等）不在字符集 → `supported=False`，理由「字符集不含特殊字符，待扩展」。`plate_type`：先按文本长度/格式判 新能源(8 位)、普通(7 位)，再结合 `classify_plate_color` 得 蓝牌/黄牌/绿牌/白牌/黑牌；颜色不可靠时用「7 位普通车牌/8 位新能源车牌」兜底，不硬编。
- 香港：`^[A-Z]{1,2}\d{1,4}$`（含 1–2 字母 + 1–4 数字；可注明未覆盖特别格式）；`supported=False`，理由「当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，香港车牌格式未在训练域内，待扩展」。
- 澳门：`^M[A-Z]\d{4}$`（如 `MP2622`，原始写法 `MP-26-22`）等；`supported=False`，理由同上。
- 外国：非以上格式/无法判定；`supported=False`。
- `region_supported` 仅 `mainland` 且非特殊车牌为 True。
- 扩展接口：`register_region(key, spec)`、`get_region_spec(key)`；在报告/`innovation.md` 说明未来如何接入独立字符集/识别模型（如按 region 分派 recognizer）。

### 3.7 `src/plate_validator.py`（innovation-dev）
```python
def validate_detection(bbox, keypoints, image_shape, detection_confidence) -> dict
# {"ok": bool, "issues": [...], "warnings": [...]}：bbox 宽高/面积占比异常、超界、四角点共线/面积过小、置信度低
def validate_plate(plate_text: str, *, region: str = "mainland", hint: str | None = None,
                   detection_confidence: float | None = None,
                   recognition_score: float | None = None,
                   char_scores: list[float] | None = None,
                   quality: dict | None = None,
                   detection: dict | None = None,
                   plate_bgr: np.ndarray | None = None) -> dict
# 返回键（固定）：
# {"status":"success"|"warning"|"failed", "level":"green"|"yellow"|"red",
#  "is_empty":bool, "length_ok":bool, "illegal_chars":[str], "format_valid":bool,
#  "region":str, "region_supported":bool, "plate_type":str, "plate_type_cn":str,
#  "trust_score":float, "recognition_score":float, "detection_confidence":float|None,
#  "issues":[str], "warnings":[str], "needs_review":bool, "suggestion":str}
def compare_correction(auto_text: str, corrected_text: str | None) -> dict
# {"corrected": bool, "before": str, "after": str, "changed_chars": int, "note": str}
```
- `validate_plate` 内部调用 `plate_region.classify_region`（含 hint）与 `validate_region_format`；空文本/无有效字符 → failed；地区不支持或格式非法 → 至少 warning；分数低于阈值 → warning。
- `issues` 与 `warnings` 用**中文短句**（可直接显示在 GUI）。
- 不得把「格式合法」当作「识别正确」，文档与文案中明确。

### 3.8 `src/pipeline.py`（lead）
```python
class PlateRecognitionPipeline:
    def __init__(self, yolo_path=None, lpr_path=None, device="auto",
                 enable_enhancement=True, enhancement_mode="adaptive",
                 det_conf=0.25, det_iou=0.45, imgsz=640, auto_warmup=True,
                 channel_order=RECOGNIZER_CHANNEL_ORDER)
    def load(self) -> None
    def warmup(self) -> None                      # 3 次，内部对瞬时 CUDA 错误重试
    def recognize_vehicle(self, image, *, enable_enhancement=None,
                          enhancement_mode=None, region_hint=None,
                          save_dir=None, save_prediction=False,
                          return_images=True, plate_crop=None) -> dict   # §2 返回结构
    def recognize_plate_crop(self, image, *, enable_enhancement=None,
                             enhancement_mode=None, region_hint=None,
                             save_dir=None, save_prediction=False,
                             return_images=True) -> dict   # 强制直通
    def close(self) -> None
def is_plate_crop_image(image) -> bool                     # §1 自动判定
def get_pipeline(**kwargs) -> PlateRecognitionPipeline     # 进程级缓存单例（GUI 单线程/串行调用；模型加载后不再改状态）
def recognize_vehicle(image, *, pipeline=None, **kwargs) -> dict   # 统一入口（支持 plate_crop=...）
```
- `image`：`str`/`Path`/`np.ndarray`(BGR)。路径读图失败 → 返回 failed 结果（`error` 说明），不抛异常；`recognition` 由 `recognize_vehicle` 保证不因单张坏图中断批量。
- **TTA 接入**：`recognize(cropped, raw_bgr=rectified)`（增强与未增强内容不同时自动启用 gamma 候选；直通/未增强自动跳过）。
- **C2 双几何**：车辆路径中，若 `tilt_rect_trigger(keypoints)` 触发，则额外用 `rectprior_quad` 重建四边形→`rectify_plate`→质量→增强→识别（同样传 `raw_bgr`），两候选取 `confidence` 高者（相同时保留 base）；被选中时 `rectified_image`/`cropped_plate`/`enhanced_image`/`rectification`/`plate_quality` 均更新为候选结果，并写 `dual_geometry`。
- **检测兜底**：`detector.detect` 返回 `fallback/fallback_conf`，写入结果 `detection_fallback`/`detection_fallback_conf`。
- `enhancement_mode`：`none`（不增强，直接识别校正后车牌）、`adaptive`（创新一）、`legacy_fixed`（复现原仓库固定增强，对照用）。`enable_enhancement=True` 且未显式给 mode 时默认 `adaptive`；`False` 时 `none`。
- 所有耗时用 `time.perf_counter()`；GPU 计时前后 `torch.cuda.synchronize()`；`total_inference_time_ms` = 各阶段之和（含 TTA 与双几何候选的实际开销）；`wall_time_ms` 由 `recognize_vehicle` 包装测得。
- 单例只加载模型一次；`pipeline.warmup` 一次完成：检测 20 次（合成 720×1280 灰图）+ 假 pred 解码 ×2 + 识别 3 次（含 TTA batch=2）+ LPRNet CUDA Graph 捕获 + 暗图 adaptive 增强 ×2；耗时约 20–23 s（主要在 CUDA Graph 捕获与 cuDNN 初始化），GUI 启动/基准各执行一次；之后 C1 车辆图稳态：det≈4.0–4.6、total≈6.5–7.5、wall≈8.2–10.2 ms。
- `save_dir` 非空时保存：`original.jpg`、`yolo_annotated.jpg`、`rectified_plate.jpg`、`enhanced_plate.jpg`（若有）、`enhancement_compare.jpg`（增强前后并排）、`cropped_plate.jpg`；返回 `saved_paths`。

## 4. GUI 契约（gui-dev）

- 入口：`run.py` → `gui.main.main()`；`gui/main.py` 定义 `MainWindow(QMainWindow)`；`gui/widgets.py` 放可复用控件（如 `ImageCanvas` 支持滚轮缩放/适应窗口/拖拽、`StatusBadge`、`ResultCard`、`CompareView`）；`gui/worker.py` 定义 `RecognitionWorker(QThread)` 与 `BatchWorker(QThread)`（或一个 Worker 支持单张/批量队列），**只通过 Qt Signal 传结果，禁止后台线程直接操作控件**。
- 仅调用 `src.pipeline`（`get_pipeline` / `recognize_vehicle` / `PlateRecognitionPipeline`）与 `src.plate_validator.compare_correction`；不直接调用模型。
- 界面功能（对应工作流 §八）：
  - 顶部：「智能车牌识别系统」标题 + 图片导入（JPG/JPEG/PNG，可多选）、开始识别、批量识别、保存结果、清空记录、**增强开关（QCheckBox/开关，默认开）**、**地区提示下拉（自动/中国大陆/香港/澳门/外国）**。
  - 左侧：原始车辆图片（可缩放），叠加检测框+四角点（识别后）；支持滚轮缩放与「适应窗口」。
  - 右侧：检测结果可视化（框+四角点+TL/TR/BR/BL 标签）、透视矫正车牌图、增强前后对比图（`rectified_image` vs `cropped_plate`/`enhanced_image`）、车牌号码（QLineEdit 可人工修正）、状态徽章（绿/黄/红）、车牌类别/地区、可信度评分（展示 `trust_score` 与 `confidence`，标注"启发式评分，非校准概率"）、各阶段耗时（检测/透视/增强/LPRNet/总）。
  - 底部：当前状态、批量进度条、历史记录表（可点选回看）、成功/待复核/失败计数。历史表列：序号、文件名、车牌号码（修正后）、原始识别、状态、类别、评分、总耗时、时间。
  - 人工修正：修改号码后点「确认修正」或回车 → 记录 `auto_text` 与 `corrected_text`、复核状态、时间；历史与 CSV 同时保存修改前后；状态可随人工确认变为「已复核」。CSV 导出到用户选择路径（或 `results/gui_records.csv`）。
  - 保存结果：保存当前结果的标注图/矫正图到 `results/predictions/`；批量结果保存到 `results/predictions/batch_<timestamp>/`。
  - 识别失败/无车牌：红色提示 + 状态栏说明，不崩溃；批量中单张失败继续。
  - 线程：导入后禁用重复推理按钮或排队；批量时逐张上报进度（`progress(current,total,path)`）；关闭窗口时安全退出线程。
  - 风格：深色科技风（深蓝灰背景、青色/蓝色高亮、圆角卡片、清晰分组、中文字体 Microsoft YaHei UI / 回退）；窗口最小 1360×860，默认 1480×920；避免花哨动画。可加简单图标/ASCII logo（不引入外部图片依赖）。
  - 支持无显示器环境自检（`QT_QPA_PLATFORM=offscreen` + `QTimer.singleShot` 自动加载/识别/截图后退出，供 QA 做离屏冒烟与截图）。
- 所有用户文案简体中文；英文缩写首次出现附中文（如 CTC（连接时序分类））。
- GUI 的自动化冒烟脚本放 `scripts/gui_smoke.py`（offscreen 下实例化窗口、注入一张车辆图、等 worker 完成、断言结果字段与截图保存到 `docs/figures/gui_*.png`）——由 gui-dev 或 lead 完成。

## 5. 数据集与评测契约（experiment-dev / dataset-analyst）

- 真值表：`dataset/annotations/ground_truth.csv`（字段见 task-2）。
- 评价协议（写进 `docs/experiment_protocol.md`）：
  - 检测：以 `plate_bbox` 为真值（仅 CCPD/andrewmvd 有），IoU≥0.5 且类别为车牌即 TP；置信度阈值 `DET_CONF`；输出 召回率=TP/(TP+FN)、精确率=TP/(TP+FP)、F1；无 bbox 的样本**不计入**检测指标（单列数量并说明）。
  - 整牌准确率：仅对 `label_level=reliable` 的样本；预测文本与真值标准化后**完全一致**才算正确（标准化：去空格/连字符转大写；港澳文本比较时分别报告"含连字符规范化"规则并在报告中写明）；分母 = 该组有可靠标签且流程跑完的样本数；无可靠标签样本**不得计入**。
  - 字符准确率：对可靠标签样本按字符位置/编辑距离统计（推荐：1 - 总编辑距离/总真值字符数，同时可报逐位准确率）；分母为可靠标签样本的真值字符总数。
  - 失败：`status == "failed"`（无检测/空文本）计入失败数量；对准确率分母的处理：有可靠标签但识别失败计为错误（整牌不匹配、字符错误数=真值长度）。
  - 耗时：报告均值/中位数/P95/最大值；区分检测、矫正、增强、识别、端到端；CPU 与 GPU 分开；GPU 同步。
  - 场景分组：C1–C7（车辆）、P1–P5（车牌裁剪）；C7/P3/P4 的准确率须区分「地区支持性」，对港澳/外国**不将 LPRNet 输出强行与真值比对作为"识别准确率"**，而是报告检测/裁剪/输出/耗时 + 待扩展标记率；如需可报告"字符集外错误率/不支持提示正确率"。具体由 dataset-analyst 的标签结论定稿。
- 12 项实验映射（`scripts/run_experiments.py`，输出 `results/experiments/*.csv` + `results/experiments/summary.json`）：
  1. 正常光照 C1 + P1 蓝牌；2. 夜间 C3；3. 雨雾 C4；4. 倾斜 C2；5. 模糊远距 C5；6. 反光/遮挡 C6；7. 新能源 P2 绿牌；8. 港澳 P3 + C7 港澳子集；9. 外国 P4 + C7 外国子集；10. 增强前后 A/B（及 legacy_fixed 参考组）；11. CPU vs GPU；12. 批量稳定性（≥100 次连续/全量 400 张，成功、失败、耗时漂移、内存）。
  每个实验都必须真实运行，结果落盘，禁止手填。
- 实验输出约定：`results/predictions/` 保存每张图的标注图、矫正图、增强对比图（单张测试样例 + 批量按 split 输出）；`results/experiments/` 保存逐样本明细 CSV（含 sample_id, path, gt, pred, status, scores, times, region, bbox_iou, plate_match, char_edit_distance 等）与聚合 CSV；性能基准 `results/benchmark.csv`、`results/reports/performance_report.md`、`results/reports/performance_chart.png`。
- 图表：`docs/figures/` 放系统架构图、流程图、实验柱状图、GUI 截图、性能图等（matplotlib 生成 PNG；架构/流程可用 Mermaid 源文件 + 渲染图由 report-dev 负责）。

## 6. 写作与交付契约

- 报告《基于YOLOv11-Pose与LPRNet的多场景智能车牌识别系统设计与实现》：`docs/technical_report.md` + `.docx`（十章，工作流 §十三）；所有数字来自 `results/` 真实输出；明确区分「开源模型/原仓库」与「团队自主开发」；引用 `docs/environment_check.md`、`docs/repository_analysis.md`、`docs/dataset_analysis.md`、`docs/pipeline_test.md`、`docs/innovation.md`、`docs/experiment_protocol.md`、`docs/experiments.md`、`docs/performance.md` 等。
- `docs/innovation.md`：创新一/二/三的设计、公式、阈值依据、对照实验（A/B + legacy_fixed）、失败/局限。
- 最终交付：`README.md`（运行说明、目录、环境、命令、交付清单、演示/录屏说明、Git 记录、第三方许可）、`requirements.txt`、`THIRD_PARTY_LICENSES.md`、`docs/environment_check.md`、`docs/pipeline_test.md`。
- 所有文档中文；首次出现的英文缩写附中文。

## 7. 写作用域（避免冲突）

| 角色 | 写作用域 |
|---|---|
| lead | `src/config.py`、`src/detector.py`、`src/perspective.py`、`src/recognizer.py`、`src/pipeline.py`、`src/benchmark.py`、`run.py`、`tests/test_core*.py`、`docs/architecture_contract.md`、`docs/environment_check.md`、`docs/pipeline_test.md`、`docs/reports/` 等 |
| repo-analyst | `docs/repository_analysis.md`、`docs/repo_notes/` |
| dataset-analyst | `dataset/**`、`scripts/prepare_dataset.py`、`docs/dataset_analysis.md` |
| innovation-dev | `src/image_quality.py`、`src/image_enhancement.py`、`src/plate_region.py`、`src/plate_validator.py`、`tests/test_innovation.py`、`docs/innovation_spec.md`（草稿） |
| gui-dev | `gui/**`、`scripts/gui_smoke.py`、`docs/gui_design.md`（草稿） |
| experiment-dev | `scripts/run_experiments.py`、`scripts/benchmark_runner.py`、`scripts/evaluate.py`、`results/experiments/**`、`results/predictions/**`、`results/benchmark.csv`、`results/reports/**`、`docs/experiment_protocol.md`、`docs/experiments.md`、`docs/performance.md`、`docs/figures/exp_*.png`、`docs/figures/perf_*.png` |
| report-dev | `docs/technical_report.md`、`docs/technical_report.docx`、`docs/innovation.md`、`docs/figures/`（架构/流程/截图）、`scripts/build_report.py`、`README.md`、`THIRD_PARTY_LICENSES.md` |
| qa | `tests/test_acceptance*.py`、`docs/qa_report.md`、`scripts/acceptance_check.py`（不改业务代码，只报告问题给 lead） |

> 共享文件（`src/config.py`、`src/pipeline.py`、`docs/architecture_contract.md`）只由 lead 修改；其他人需要变更先发消息。
