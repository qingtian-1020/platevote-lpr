"""阶段六 A/B/C 三套独立推理配置与入口（默认 B 平衡版；C 版为完整功能对照/回滚基准）。

版本与默认选择（2026-12-24 项目答辩采用 B 平衡版）
--------------------------------------------------
- B 版（``DEFAULT_PROFILE = "B"``，profile="B"）：平衡版 = 实验 E4Q。
  关闭 recognition_scan/legacy 扫描兜底、高分辨率重试、旋转重试、自适应增强与
  原图/车牌质量分析；保留完整透视几何（3x upscale）、倾斜双几何与 low_conf=0.10
  低置信度回退。它是“准确率—延迟”折中：同一 400 张 / 282 张 reliable GT 的
  core E2E 均值 6.02ms、P50 6.09ms、P95 10.05ms、P99 12.70ms；整牌 225/282
  （79.79%）、字符 90.10%，相对 C 版（226/282、80.14%）仅净少 1 张整牌。
- C 版（profile="C"）：原 ``PlateRecognitionPipeline``，阶段五全功能（扫描/legacy/
  高分辨率重试/旋转重试/质量分析/自适应增强/完整几何），行为逐图一致，作为
  准确率/性能对照与一键回滚基准。
- A 版（profile="A"）：极限速度 = E6。在 B 基础上去掉倾斜双几何、透视放大改为
  upscale=1；core E2E 均值 4.94ms、P50 4.92ms、P95 7.76ms、P99 10.01ms，
  整牌 221/282（78.37%）。适合硬性低延迟目标，但相对 C 净少 5 张整牌。

指标口径（回答“10ms 是哪条路径”时务必说清）
----------------------------------------------
- 主指标 **core E2E** = 已解码图像进入 ``recognize_vehicle(...)`` 到返回结果的
  单张真实耗时；不含磁盘读图、模型首次加载/预热与结果落盘。
- 所有图片逐张实际执行 YOLO/LPRNet 前向；不缓存预测、不跳过模型、不省略
  CUDA 同步，也不把批量吞吐折算成单张延迟。含磁盘读图的 wall 口径另报
  （A 版均值 9.13ms、P95 16.07ms；B 版见阶段六报告），不能与 core E2E 混用。
- 历史 10ms 来自阶段二 E2-E 的 FAST_VEH 常规车辆路径 **中位数**（wall 10.15ms /
  total_inference 6.41ms），不是全量、也不是 P95；阶段六才把长尾扫描移除后
  使 A 版 P95 达到 7.76ms、B 版接近 10ms。

设计说明（便于代码审阅/答辩解释）
----------------------------------
1. 不维护一条堆满运行时 if 的巨流水线：A/B 共用 ``_FastProfilePipeline``，C 直接
   继承原类；只覆写少量钩子（增强模式、扫描入口、几何函数、检测器失败重试），
   原 ``PlateRecognitionPipeline`` 的默认行为保持不变，C 可逐图对照与回退。
2. 关闭的功能都显式列在 ``PROFILES[...]["disabled"]`` 并在结果中记录实际 profile
   与路径字段；关闭后无候选就返回 failed，不把失败伪装成成功，也不返回固定文本。
3. 速度收益主要来自移除“失败路径长尾”，不是少算：400 张中 49 张扫描样本均值约
   1317ms；其中仅 10 张有可靠 GT 且仅 1 张整牌正确。扫描/重试关闭后这些样本走
   failed_fast，耗时从百毫秒级回落到常规路径（同时准确率损失见阶段六报告）。
4. 权重、GT、原始数据只读；A/B 使用同一套 ``models/`` 权重与同一 CTC/校验逻辑。

版本切换方式
------------
- Python：``create_pipeline("B")`` / ``get_profile_pipeline("B")`` /
  ``recognize_vehicle_profile(image, profile="B")``（默认即 B）。
- 应用默认：``get_default_pipeline()`` / ``recognize_vehicle_default(...)`` 读取
  环境变量 ``PLATE_PROFILE``（A/B/C），未设置时为 B；GUI/答辩演示可临时切换。
- CLI：``python -m src.phase6_profiles --profile B --image <path>``。
- 回滚完整版：``PLATE_PROFILE=C`` 或 ``create_pipeline("C")``；原始类未改。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from src.config import DET_CONF, DET_IMGSZ, DET_IOU, INTL_LPR_WEIGHTS, LPR_WEIGHTS, YOLO_WEIGHTS
from src.detector import PlateDetector
from src.perspective import rectify_plate, rectify_with_fallback
from src.pipeline import PlateRecognitionPipeline, _summary

# 项目当前默认版本：M 多地区自适应检测版（2026-12-24 起切换；YOLO11n 多地区 Detect + 分级自适应检测）。
# A/B/C 三套原有配置完整保留：PLATE_PROFILE=B/C/A 可一键回滚/对照。
DEFAULT_PROFILE = "M"


class FastPlateDetector(PlateDetector):
    """阶段六 A/B 版检测器：保留 CUDA Graph/低置信度回退，禁用高分辨率/旋转失败重试。

    仅覆写 ``_retry_for_missing_detection`` 失败重试钩子，不改变检测前向、权重、
    conf/iou、letterbox 与角点排序；因此常规车辆快速路径可与 C 版逐图对照。
    原检测器的高分辨率 960 重试与 ±15°/±30° 旋转重试只在常规+低阈值均无检出时
    触发，但单张代价可达百毫秒级，是 A/B 要移除的主要失败路径长尾。
    """

    def _retry_for_missing_detection(self, image):
        # 直接返回空候选：不跑高分辨率 960、不跑旋转重试，也不伪造检测置信度；
        # 上游会据此走失败路径（路径记录 failed_fast），而不是继续扫描兜底。
        return [], None, None


class _FastProfilePipeline(PlateRecognitionPipeline):
    """A/B 共用基类：关闭扫描、原图/车牌质量分析、自适应增强；不改识别/校验规则。

    与 C 版（``PlateRecognitionPipeline``）的差异都集中在可覆写钩子中：
    - ``_resolve_mode`` 固定返回 "none"：关闭自适应/固定增强；
    - ``_scan_plate_with_intl`` 返回 None：关闭 recognition_scan 与 legacy 扫描；
    - ``FastPlateDetector``：关闭失败后的高分辨率/旋转重试；
    - ``skip_quality=True``：跳过原图与车牌质量分析（``quality=None``，
      ``quality_time_ms=0``）。
    保留：YOLO 快速检测 + low_conf 回退、E1 几何质量校验、车牌样式/地区/格式校验、
    LPRNet（大陆+国际权重）、CTC 解码、后处理与统一结果契约。
    """

    PROFILE = "?"

    def __init__(self, yolo_path=None, lpr_path=None, device: str = "auto",
                 det_conf: float = DET_CONF, det_iou: float = DET_IOU,
                 imgsz: int = DET_IMGSZ, auto_warmup: bool = True,
                 channel_order=None, intl_lpr_path=None,
                 tilt_dual_geometry=None):
        # 延迟导入 config 默认通道顺序；默认 RGB 与 LPRNet 训练 data_loader 一致，
        # 不能改成 BGR（阶段二消融实测整牌准确率会大幅下降）。
        from src.config import RECOGNIZER_CHANNEL_ORDER
        channel_order = RECOGNIZER_CHANNEL_ORDER if channel_order is None else channel_order
        super().__init__(
            yolo_path=yolo_path, lpr_path=lpr_path, device=device,
            # 明确关闭增强：阶段六 E4 消融表明关闭增强比保留更准且更快；
            # 同时会影响 TTA（增强前后图一致时 LPRNet 不触发双候选前向）。
            enable_enhancement=False, enhancement_mode="none",
            det_conf=det_conf, det_iou=det_iou, imgsz=imgsz,
            auto_warmup=False, channel_order=channel_order,
            intl_lpr_path=intl_lpr_path,
            # skip_quality=True 同时跳过 _quality_input_image 的大图缩放与 analyze_quality，
            # 这是阶段六最关键的耗时削减之一；结果中 quality/plate_quality 为 None 属预期。
            skip_quality=True, tilt_dual_geometry=tilt_dual_geometry,
        )
        # 替换为禁用高分辨率/旋转重试的检测器，复用同一权重路径与参数。
        # 注意：快速路径/CUDA Graph 与 low_conf=0.10 回退仍然完整保留。
        self.detector = FastPlateDetector(
            model_path=self.yolo_path, device=device,
            conf=det_conf, iou=det_iou, imgsz=imgsz,
        )
        if auto_warmup:
            self.load()
            self.warmup()

    def _resolve_mode(self, enable_enhancement, enhancement_mode) -> str:
        """A/B 版固定不增强；增强在阶段六消融中已被证明无收益且拖慢延迟。"""
        return "none"

    def _scan_plate_with_intl(self, image):
        """A/B 版关闭 recognition_scan 与 legacy 扫描兜底。

        触发条件原本是 YOLO 无候选时用国际模型做滑窗定位；400 张中 49 张触发，
        均值约 1317ms，但可靠 GT 中仅 1 张整牌正确。关闭后这些样本直接走
        failed_fast，不生成扫描候选，也不产生高耗时长尾。
        """
        return None


class ProfileAPipeline(_FastProfilePipeline):
    """A 版：极限速度（实验 E6）。

    core E2E：均值 4.94ms / P50 4.92ms / P95 7.76ms / P99 10.01ms（400 张，3 轮）；
    整牌 221/282（78.37%）、字符 88.57%。相对 B 额外关闭倾斜双几何，并把透视
    矫正放大倍数从默认 3x 降为 1x（保留透视变换本身，不做 bbox 直裁）。
    """

    PROFILE = "A"

    def __init__(self, yolo_path=None, lpr_path=None, device: str = "auto",
                 det_conf: float = DET_CONF, det_iou: float = DET_IOU,
                 imgsz: int = DET_IMGSZ, auto_warmup: bool = True,
                 channel_order=None, intl_lpr_path=None):
        super().__init__(
            yolo_path=yolo_path, lpr_path=lpr_path, device=device,
            det_conf=det_conf, det_iou=det_iou, imgsz=imgsz,
            auto_warmup=False, channel_order=channel_order,
            intl_lpr_path=intl_lpr_path, tilt_dual_geometry=False,
        )
        if auto_warmup:
            self.load()
            self.warmup()

    def _rectify_with_fallback(self, image, keypoints, bbox, corner_check=None):
        # 透视矫正保留（阶段六 E6D 证明 bbox 直裁虽快但整牌跌到 54.96%），
        # 仅将高倍放大改为 upscale=1 以降低双线性/三次插值成本。
        return rectify_with_fallback(image, keypoints, bbox, corner_check=corner_check, upscale=1)

    def _rectify_plate(self, image, keypoints):
        return rectify_plate(image, keypoints, upscale=1)


class ProfileBPipeline(_FastProfilePipeline):
    """B 版：平衡版（实验 E4Q，项目默认配置）。

    core E2E：均值 6.02ms / P50 6.09ms / P95 10.05ms / P99 12.70ms（400 张，3 轮；
    P95 处于 10ms 边界，未稳定≤10ms）；整牌 225/282（79.79%）、字符 90.10%，
    相对 C 版仅净少 1 张整牌，相对 A 版多保住 v074/v083/v090 三张倾斜车牌。
    保留完整透视几何（3x upscale）、倾斜双几何和 low_conf 回退，关闭项与 A 共同的
    只有扫描/legacy、高分辨率/旋转重试、增强与质量分析。
    """

    PROFILE = "B"

    def __init__(self, yolo_path=None, lpr_path=None, device: str = "auto",
                 det_conf: float = DET_CONF, det_iou: float = DET_IOU,
                 imgsz: int = DET_IMGSZ, auto_warmup: bool = True,
                 channel_order=None, intl_lpr_path=None):
        super().__init__(
            yolo_path=yolo_path, lpr_path=lpr_path, device=device,
            det_conf=det_conf, det_iou=det_iou, imgsz=imgsz,
            auto_warmup=False, channel_order=channel_order,
            intl_lpr_path=intl_lpr_path, tilt_dual_geometry=True,
        )
        if auto_warmup:
            self.load()
            self.warmup()


class ProfileCPipeline(PlateRecognitionPipeline):
    """C 版：原始完整功能对照版（与阶段五正式代码逐项一致）。

    保留扫描/legacy、高分辨率/旋转重试、质量分析、自适应增强、完整几何与倾斜
    双几何，是准确率/性能对照与回滚基准；不直接被 A/B 实验覆盖。core E2E 均值
    139.29ms、P95 1063.98ms 的长尾来自 49 张扫描兜底；整牌 226/282（80.14%）。
    """

    PROFILE = "C"


PROFILES: dict[str, dict[str, Any]] = {
    "A": {
        "name": "极限速度版",
        "class": ProfileAPipeline,
        "experiment_equivalent": "E6",
        "description": "关闭 recognition_scan/legacy/高分辨率重试/旋转重试/增强/质量分析；精简透视几何为 upscale=1 并关闭倾斜双几何。保留 YOLO 快速检测+低置信度回退、透视矫正、LPRNet、CTC、格式校验。",
        "disabled": ["recognition_scan", "legacy_scan", "high_res_retry", "rotate_retry",
                     "enhancement", "image_quality_analysis", "tilt_dual_geometry",
                     "perspective_upscale_3"],
    },
    "B": {
        "name": "平衡版",
        "class": ProfileBPipeline,
        "experiment_equivalent": "E4Q",
        "is_default": False,
        "description": "原默认平衡版（可回滚）。关闭 recognition_scan/legacy/高分辨率重试/旋转重试/增强/质量分析；保留完整透视几何、倾斜双几何与低置信度回退。",
        "disabled": ["recognition_scan", "legacy_scan", "high_res_retry", "rotate_retry",
                     "enhancement", "image_quality_analysis"],
    },
    "C": {
        "name": "完整功能对照版",
        "class": ProfileCPipeline,
        "experiment_equivalent": "E0",
        "description": "保留阶段五全部识别功能，作为准确率/性能对照与回滚基准。",
        "disabled": [],
    },
    "M": {
        "name": "多地区自适应检测版",
        "class": None,  # 延迟导入 AdaptiveProfilePipeline（见 create_pipeline）
        "experiment_equivalent": "E2+Adaptive",
        "is_default": True,
        "weights": "models/multiregion/yolo11n_multiregion_best.pt",
        "description": "当前默认。YOLO11n 多地区 Detect 权重 + AdaptivePlateDetector 分级检测（640 快速→960→±15° 旋转→3 个有限放大裁剪，仅无检出时升级）；保留完整透视几何、倾斜双几何、LPRNet（大陆+国际）与全部校验/地区判定。",
        "disabled": ["recognition_scan", "legacy_scan", "enhancement", "image_quality_analysis"],
    },
}

# 进程级 profile 缓存：键仅为 profile（A/B/C），同一 profile 只加载一次模型。
# 若需要不同构造参数（如 device/custom weights），请用 create_pipeline 创建独立实例，
# 或先 close_profile_pipelines() 清理缓存，避免误复用旧实例。
_PIPELINES: dict[str, PlateRecognitionPipeline] = {}


def normalize_profile(profile: str | None = None) -> str:
    """规范化 profile 名称；None/空值返回默认 B（不读环境变量，保证单元测试确定性）。"""
    key = str(profile or DEFAULT_PROFILE).strip().upper()
    if key not in PROFILES:
        raise ValueError(f"未知 profile: {profile!r}；可选 {sorted(PROFILES)}")
    return key


def resolve_default_profile() -> str:
    """解析应用默认 profile：环境变量 ``PLATE_PROFILE`` 优先，否则使用 B。

    例如答辩时临时演示完整版可设置 ``PLATE_PROFILE=C``；不设置时始终为 B，
    避免不同机器/终端环境影响评测与演示结果。
    """
    return normalize_profile(os.environ.get("PLATE_PROFILE") or DEFAULT_PROFILE)


def create_pipeline(profile: str | None = None, *, auto_warmup: bool = False, **kwargs) -> PlateRecognitionPipeline:
    """创建独立配置的推理流水线（不缓存；auto_warmup=False 时只构造不加载权重）。

    ``profile=None`` 时使用 ``resolve_default_profile()``（默认 B，可由环境变量覆盖）。
    权重路径默认指向 ``models/`` 原始权重，不覆盖也不修改原始文件。
    """
    key = resolve_default_profile() if profile is None else normalize_profile(profile)
    if key == "M":
        from src.phase7_multiregion import AdaptiveProfilePipeline
        return AdaptiveProfilePipeline(auto_warmup=auto_warmup, **kwargs)
    cls = PROFILES[key]["class"]
    return cls(auto_warmup=auto_warmup, **kwargs)


def get_profile_pipeline(profile: str | None = None, *, auto_warmup: bool = True, **kwargs) -> PlateRecognitionPipeline:
    """按 profile 获取进程级缓存流水线；A/B/C 各自独立实例，互不覆盖。

    首次访问时创建并缓存；若已缓存但尚未预热且 ``auto_warmup=True``，补做
    load+warmup（模型加载时间不计入 core E2E，但计入应用冷启动耗时）。
    """
    key = resolve_default_profile() if profile is None else normalize_profile(profile)
    if key not in _PIPELINES:
        _PIPELINES[key] = create_pipeline(key, auto_warmup=auto_warmup, **kwargs)
    else:
        if auto_warmup and not _PIPELINES[key]._warmed:
            _PIPELINES[key].load()
            _PIPELINES[key].warmup()
    return _PIPELINES[key]


def get_default_pipeline(*, auto_warmup: bool = True, **kwargs) -> PlateRecognitionPipeline:
    """获取当前应用默认流水线（默认 B；``PLATE_PROFILE`` 可切换 A/C）。

    GUI 预热与识别线程必须都通过本函数取同一个缓存实例，避免同一进程重复加载
    模型或预热与识别用了不同 profile。
    """
    return get_profile_pipeline(resolve_default_profile(), auto_warmup=auto_warmup, **kwargs)


def close_profile_pipelines() -> None:
    """关闭并清空全部 profile 缓存流水线（释放显存；测试/实验结束后调用）。"""
    for p in list(_PIPELINES.values()):
        try:
            p.close()
        except Exception:
            pass
    _PIPELINES.clear()


def recognize_vehicle_profile(image, *, profile: str | None = None, **kwargs) -> dict:
    """独立推理入口：按 profile 选择 A/B/C 流水线并识别单张图片。

    ``profile=None`` 使用应用默认（B/``PLATE_PROFILE``）；返回结果附加 ``profile``
    字段，便于实验表/GUI 记录实际使用的版本。其余 kwargs 原样透传，不做预测缓存。
    """
    key = resolve_default_profile() if profile is None else normalize_profile(profile)
    pipeline = get_profile_pipeline(key)
    result = pipeline.recognize_vehicle(image, **kwargs)
    result["profile"] = key
    return result


def recognize_vehicle_default(image, **kwargs) -> dict:
    """应用默认推理入口：等价于 ``recognize_vehicle_profile(..., profile=None)``。"""
    profile = resolve_default_profile()
    return recognize_vehicle_profile(image, profile=profile, **kwargs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段六 A/B/C 推理入口（默认 B 平衡版）")
    ap.add_argument("--profile", default=None, choices=sorted(PROFILES),
                    help="A=极限速度 / B=平衡版（默认） / C=完整功能对照")
    ap.add_argument("--image", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    profile = resolve_default_profile() if args.profile is None else normalize_profile(args.profile)
    pipeline = get_profile_pipeline(profile)
    result = pipeline.recognize_vehicle(args.image, return_images=False)
    result["profile"] = profile
    if args.json:
        print(json.dumps(result, ensure_ascii=False, default=str))
    else:
        print(json.dumps(_summary(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())