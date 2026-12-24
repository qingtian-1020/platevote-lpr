"""全局配置：路径、字符集、模型常量与可解释阈值。

所有路径基于项目根目录解析，不依赖当前工作目录。
本文件由 lead 维护；其他模块只读取、不修改。
"""

from __future__ import annotations

from pathlib import Path

# ── 目录与路径 ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
REPO_DIR = ROOT / "yolov11-lprnet-ccpd"          # 原始开源仓库（只读）
MODELS_DIR = ROOT / "models"                      # 权重副本
YOLO_WEIGHTS = MODELS_DIR / "yolov11-pose.pt"
LPR_WEIGHTS = MODELS_DIR / "LPRnet.pt"
DATASET_DIR = ROOT / "dataset"
RESULTS_DIR = ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
REPORTS_DIR = RESULTS_DIR / "reports"
DOCS_DIR = ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figures"
LOGS_DIR = ROOT / "logs"
GROUND_TRUTH_CSV = DATASET_DIR / "annotations" / "ground_truth.csv"

# ── 字符集（必须与原仓库 demo 完全一致）─────────────────────
# 来源：yolov11-lprnet-ccpd/inference/plate_recognition_pipeline_demo.py
# 65 个字符 + 1 个 CTC blank = 66 类；blank 索引为 65。
CHARS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z",
    "云", "京", "冀", "吉", "宁", "川", "新", "晋", "桂",
    "沪", "津", "浙", "渝", "湘", "琼", "甘", "皖", "粤",
    "苏", "蒙", "西", "豫", "贵", "赣", "辽", "鄂", "闽",
    "陕", "青", "鲁", "黑",
]
NUM_CLASSES = len(CHARS) + 1      # 66
BLANK_IDX = NUM_CLASSES - 1       # 65
CHARSET = frozenset(CHARS)

# ── 非中国大陆（港澳/外国）字符识别模型 ────────────────────
# 独立 LPRNet 权重：字符集为 10 数字 + 26 大写字母（含大陆模型没有的 I/O），
# 共 36 类 + blank=36；仅用于港澳/外国分支，大陆模型路径保持不变。
INTL_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
INTL_NUM_CLASSES = len(INTL_CHARS) + 1
INTL_BLANK_IDX = INTL_NUM_CLASSES - 1
INTL_LPR_WEIGHTS = MODELS_DIR / "LPRnet_intl.pt"

# 31 个省级行政区简称（字符集中 Chinese 字符部分）
PROVINCES = [c for c in CHARS if "\u4e00" <= c <= "\u9fff"]
PROVINCE_SET = frozenset(PROVINCES)

# ── 模型输入/输出尺寸 ──────────────────────────────────────
LPR_INPUT_SIZE = (94, 24)          # 宽, 高（LPRNet 输入）
# LPRNet 输入通道顺序："rgb" = 与训练 data_loader（BGR→RGB）一致（默认）；
# "bgr" = 原 demo 推理脚本的写法（原 demo 自身通道不一致，实测会大幅掉点，仅作消融对照）。
# 实测对照见 docs/experiment_report.md（BGR/RGB 消融）；切换只改此处或构造参数。
RECOGNIZER_CHANNEL_ORDER = "rgb"
# LPRNet CUDA Graph 加速：仅 CUDA 生效，为 batch=1（单候选）与 batch=2（TTA 双候选）各捕获
# 一张图；与 eager 前向逐位一致（maxdiff=0），单次前向 ~0.5–0.8ms。失败时自动回退 eager。
LPR_USE_CUDA_GRAPH = True
RECTIFY_W, RECTIFY_H = 440, 140    # 透视矫正输出（宽, 高）
# 透视前放大倍数：C/B 保留 3x 以保住倾斜/小牌几何细节；A 版在 phase6_profiles.py
# 中覆写 upscale=1 以降低插值成本（阶段六 E6D 的 bbox 直裁准确率跌到 54.96%，未采用）。
UPSCALE = 3                        # 矫正时先放大倍数

# ── 裁剪图直通模式（plate_crop）─────────────────────────────
# 车牌裁剪图（P1–P5）整图就是车牌，YOLO 几乎不响应；直通模式跳过检测，原图直接
# resize 到 440×140 后进入 质量分析 → 自适应增强 → LPRNet。
# 自动判定规则（plate_crop=None 时）：高 <= 240 像素 且 宽/高 >= 1.8（数据集实测
# 车牌裁剪图 h=85–184、宽高比 2.3–3.5；车辆图 h>=300 或竖图/宽高比<1.8，无重叠）。
CROP_PASSTHROUGH_MAX_HEIGHT = 240
CROP_PASSTHROUGH_MIN_ASPECT = 1.8
# 尺寸命中后仍需一次快速 YOLO 复核：若检出框面积占整图比例低于该阈值，说明车牌只是
# 画面中一小块（典型如 C7 低分辨率整车图 v280：500×232，车牌框仅占约 2%），不能当作
# 裁剪图直通；真实车牌裁剪图上检出的框面积占比实测均 >= 33%。
CROP_PASSTHROUGH_PROBE_MAX_BBOX_RATIO = 0.15
# 直通模式没有检测置信度，可信度权重按比例重归一（原 0.60/0.20/0.10/0.10 去掉 0.20 后
# 等比放大）：recognition 0.75 + format 0.125 + quality 0.125。
CROP_PASSTHROUGH_TRUST_WEIGHTS = {"recognition": 0.75, "format": 0.125, "quality": 0.125}

# ── C2 倾斜车牌触发式双几何候选 ─────────────────────────────
# YOLOv11-Pose 对 20°–35° 大幅倾斜车牌的短边方向存在系统性塌缩：|v|/|u| 中位数约 0.23
#（正常约 0.34），直接矫正会把车牌纵向压扁。触发条件（见 tools/tmp/task8_findings.md）：
# |v|/|u| < 0.28 或高度方向角 <72° / >108° 时，额外用「质心 + 水平边方向 + 先验长宽比」
# 重建角点四边形（rectprior_quad）跑一遍 质量→增强→识别，两个候选取识别置信度高者。
TILT_DUAL_GEOMETRY = True
# 阶段六说明：C/B 保留倾斜双几何（B 相对 A 多保住 v074/v083/v090 三张倾斜车牌）；
# A 版 ProfileAPipeline 构造时显式传 tilt_dual_geometry=False，不修改本默认值。
TILT_RECT_RATIO_MIN = 0.28
TILT_V_ANGLE_RANGE = (72.0, 108.0)
TILT_RECT_PRIOR_RATIO = 2.5        # 先验长宽比（dev C2 的 |u|/|v| 中位数）
TILT_RECT_PRIOR_SX = 1.04          # 长边放宽系数（覆盖长边中位误差）

# ── 检测参数 ────────────────────────────────────────────────
DET_CONF = 0.25                    # YOLO 置信度阈值
DET_FALLBACK_CONF = 0.10
# ── 无检出重试（快速路径固定 480×288 输入，对高分辨率/大倾角/雾天低对比车牌偏小）──
# 常规阈值与低阈值都无检出时，再用 ultralytics predict 做一次失败重试：
# 1) 原图放大到 960 检测（找回小目标/低对比车牌）；
# 2) 原图旋转 ±15° / ±30° 后按 640 检测（找回大幅倾斜车牌，如倾斜的美国车牌）；
#    命中后把框与四角点逆变换回原图坐标，后续透视/识别链路不变。
# 仅在“无检出”失败路径付出耗时，正常图片不触发。
# 阶段六：C 版保留这些重试；A/B 的 FastPlateDetector 覆写 _retry_for_missing_detection
# 直接返回空，避免困难样本触发百毫秒级长尾（该取舍的逐图准确率损失见阶段六报告）。
DET_RETRY_IMGSZ = 960
DET_RETRY_CONF = 0.10
DET_RETRY_ROTATE_IMGSZ = 640
DET_RETRY_ROTATE_CONF = 0.30
DET_RETRY_ROTATE_ANGLES = (15.0, -15.0, 30.0, -30.0)
# 是否开启 cuDNN autotune（benchmark）。开启后首次调用会按形状搜索最快卷积算法，但不同进程
# / 不同次运行可能选到不同算法，造成输出末位差异（实测同图 detconf 差 ~5e-5，个别样本
# 识别文本随角点微差翻转，跨进程不确定）。默认关闭以保证结果可复现；关闭后由启发式选算法。
DET_CUDNN_BENCHMARK = False           # 首次无检出时的兜底检测置信度（快速路径复用同一预测张量仅重跑 NMS）
DET_IOU = 0.45                     # YOLO NMS IoU 阈值
DET_IMGSZ = 640                    # YOLO 推理输入尺寸
DET_MAX_DET = 10                   # 单图最多保留候选数

# ── 推理加速（检测快速路径；均在 CUDA 上自动启用，失败自动回退）──────
CV2_NUM_THREADS = 8                # 恢复 OpenCV 线程数：ultralytics 导入时会把 cv2 线程设为 0（实测单线程）
DET_FAST = True                    # True=CUDA 下尝试 trace+CUDA Graph；False=只用 ultralytics predict
DET_FAST_IMGSZ = 640               # 快速路径方形输入边长（DET_FAST_HW=None 时使用；也用于文档/基准对照）
# 快速路径矩形输入 (高, 宽)：车辆图多为竖构图，方形 640×640 边缘填充过多且前向耗时更长；
# 改为 (480, 288) 后前向/预处理更快、实测 C2 角点精度不降（A/B 见 docs/performance.md）。
# 两个维度都必须是 32 的倍数（YOLO11 下采样 32 倍，否则 Concat 维度不匹配）。
DET_FAST_HW = (480, 288)          # None → 退回方形 (DET_FAST_IMGSZ, DET_FAST_IMGSZ)

# ── recognition_scan 滑窗候选生成（YOLO 无候选时的兜底）──────────
# 粗扫窗口是“搜索区域”，不是最终车牌框；细化阶段会围绕粗扫 top 种子做缩小/位移。
# 生成阶段遵守 E1 的 scan 硬规则（面积 [0.0015,0.06]、长宽比 [1.8,6.2]），
# 并额外使用更严格的 0.045 面积上限，避免把必然被 E1 拒绝的大框送入 LPRNet。
# ── E2-D 扫描策略开关（可回退 baseline）────────────────────
# 通过环境变量 PLATE_SCAN_STRATEGY=baseline 可恢复旧扫描网格与旧 batch 大小。
import os as _os
SCAN_STRATEGY = (_os.environ.get("PLATE_SCAN_STRATEGY", "adaptive_v1") or "adaptive_v1").strip().lower()
# 自适应粗扫：保留小尺度 0.075/0.10 与大尺度 0.16/0.27；去掉 0.21/0.34/0.42 宽度。
# 大尺度保留 2.6 长宽比：去掉后 v262 的原有有效候选 02CB4545 会从 selected 中消失
# （虽然最终 E1/输出不变，但不满足“v262 保留原有有效候选”的保护要求）。
SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS = (0.075, 0.10, 0.16, 0.27)
SCAN_ADAPTIVE_COARSE_ASPECTS = (2.6, 3.4, 4.3, 5.2)
# scanned OCR batch：阶段五 Shadow 实测 16 比 32 更快（纯前向 0.184 vs 0.247 ms/patch，
# 完整扫描 6 个代表样本 -10.7% 且签名逐项一致）；baseline 回退仍用 384/192。
SCAN_BATCH_SIZE = 16
SCAN_LEGACY_BATCH_SIZE = 16
SCAN_BASELINE_BATCH_SIZE = 384
SCAN_BASELINE_LEGACY_BATCH_SIZE = 192

SCAN_WORK_MAX_SIDE = 960           # 工作图长边；仅影响滑窗工作尺度，不改变原图坐标
SCAN_COARSE_WIDTH_FRACTIONS = (0.075, 0.10, 0.16, 0.21, 0.27, 0.34, 0.42)
SCAN_COARSE_ASPECTS = (2.6, 3.4, 4.3, 5.2)
# 小尺度窗口只保留窄/宽两类搜索比例，避免小框网格数量爆炸；0.10×4.4 覆盖
# 960 工作图下约 80–100 px 的小车牌（如 v295/v138），0.10×2.4 覆盖更接近
# 美国牌比例的小目标。这里只是搜索区域，最终框由细化与 E1 决定。
SCAN_COARSE_ASPECTS_SMALL = (2.4, 4.4)
SCAN_COARSE_SMALL_MAX_FRACTION = 0.105
SCAN_GEN_MAX_AREA_RATIO = 0.045
SCAN_COARSE_STEP_X = 0.72          # 粗扫步长相对窗口宽/高（保留重叠）
SCAN_COARSE_STEP_Y = 0.72
SCAN_COARSE_SMALL_STEP_X = 0.90    # 小框网格更稀疏，控制总窗口数
SCAN_COARSE_SMALL_STEP_Y = 0.90
SCAN_Y_START_RATIO = 0.22
SCAN_COARSE_SMALL_Y_START_RATIO = 0.15
SCAN_MIN_PATCH_W = 24
SCAN_MIN_PATCH_H = 7
SCAN_REFINE_TOP_COARSE = 3         # 对排名前 N 且空间分散的粗扫框做细化
SCAN_FINE_WIDTH_FACTORS = (0.70, 0.85, 1.0, 1.22, 1.50)
SCAN_FINE_ASPECT_FACTORS = (0.85, 1.0, 1.20)
SCAN_FINE_DX = (-0.28, -0.14, 0.0, 0.14, 0.28)
SCAN_FINE_DY = (-0.20, 0.0, 0.20)
SCAN_TOP_K = 5                     # 返回给 E1 的候选数量上限
SCAN_DEDUP_IOU = 0.55              # 全局候选去重 IoU
SCAN_DEDUP_CONTAINMENT = 0.75      # 小框被大框包含/高度重叠时并入同一簇（防片段占位）
SCAN_DEDUP_ALIGNED_WIDTH = 0.85    # 同一条车牌线上的水平重叠比例
SCAN_DEDUP_ALIGNED_HEIGHT = 0.70   # 同一车牌线上的垂直重叠比例
SCAN_MIN_CONF = 0.35               # 滑窗候选最低识别置信度（过滤明显无文本窗口）
SCAN_MIN_TEXT_LEN = 4
SCAN_MAX_TEXT_LEN = 11
SCAN_MIN_TEXT_LETTERS = 2          # 抑制非车牌纹理产生的纯数字/单字母幻觉
SCAN_MIN_TEXT_DIGITS = 1
SCAN_MIN_TEXT_SUPPORT = 4          # 至少 4 个不同窗口产出兼容文本才作为稳定候选
SCAN_ACCEPT_MIN_CONF = 0.93        # 最终候选识别置信度下限（与形态/支持/去重联合过滤）
SCAN_COMPLETE_CONF_SLACK = 0.02    # 同簇重叠候选：文本更完整且置信度落差在此范围内优先
SCAN_COARSE_SEED_DIVERSITY_IOU = 0.40  # 粗扫细化种子之间避免挤在同一区域

# ── 可信度评分与预警阈值（启发式，非校准概率）──────────────
# 说明：LPRNet 输出未经概率校准，以下阈值用于工单分流（绿/黄/红），
# 不是"识别正确的概率"；实验阶段会统计分数分布并披露依据。
TRUST_SUCCESS_MIN = 0.80           # >= 绿
TRUST_REVIEW_MIN = 0.55            # [0.55, 0.80) 黄；<0.55 黄（低可信）
RECOG_WARN_MIN = 0.65              # 识别置信度评分低于此值 → 预警
DET_WARN_MIN = 0.30                # 检测置信度低于此值 → 预警
DET_LOW_CONF = 0.35                # 检测框置信度低于此值 → 检测异常提示

# ── 图像质量阈值（image_quality.py 使用；可被实验校准）─────
QUALITY_DARK_BRIGHTNESS = 70.0     # 平均亮度 < 70 → 暗光
QUALITY_LOW_CONTRAST = 40.0        # 灰度标准差 < 40 → 低对比度
QUALITY_BLUR_SHARPNESS = 100.0     # Laplacian 方差 < 100 → 模糊
QUALITY_NOISE_SIGMA = 12.0         # 估计噪声 sigma > 12 → 噪声明显
# 原图质量分析的像素上限：超过时先用 INTER_AREA 缩到约该像素数再分析（保持与 720×1160
# 标定分辨率同量级，避免 12–24MP 的 C3/C4 原图把质量分析拖到 50–120ms）。
# 只作用于"原图质量分析"，车牌质量分析始终在 440×140 矫正图上进行，不受影响。
QUALITY_IMAGE_MAX_PIXELS = 900_000

# ── 地区提示可选值 ─────────────────────────────────────────
REGION_HINTS = ["auto", "mainland", "hongkong", "macau", "foreign"]

# ── 展示名称 ───────────────────────────────────────────────
APP_NAME = "智能车牌识别系统"
APP_VERSION = "1.0.0"
APP_SUBTITLE = "YOLOv11-Pose 检测 · 透视矫正 · LPRNet 识别 · 质量感知增强"


def ensure_dirs() -> None:
    """确保运行期输出目录存在。"""
    for d in (PREDICTIONS_DIR, EXPERIMENTS_DIR, REPORTS_DIR, FIGURES_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # 自检：字符集数量与内容
    assert len(CHARS) == 65, len(CHARS)
    assert NUM_CLASSES == 66 and BLANK_IDX == 65
    assert len(set(CHARS)) == 65, "字符集存在重复"
    assert len(PROVINCES) == 31, len(PROVINCES)
    print(f"CHARS={len(CHARS)} NUM_CLASSES={NUM_CLASSES} PROVINCES={len(PROVINCES)}")
    print("ROOT =", ROOT)
