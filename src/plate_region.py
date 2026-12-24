"""车牌地区判定、格式校验、颜色分类与类别提示（创新三：地区感知与可信校验）。

核心思想
--------
LPRNet 的 65 字符集只覆盖中国大陆车牌（31 省简称 + 24 字母 + 10 数字）。当输入是
香港/澳门/外国车牌或特殊车牌（使/领/警/学/挂/港/澳/试/超 等）时，模型仍会"硬识别"出
一串中国大陆格式的文本。本模块先按文本规则判定地区与格式，再由
``plate_validator.validate_plate`` 把「地区不支持 / 格式非法」转为预警与人工复核，
避免把模型输出误当作识别成功。

自多地区识别模型接入后，``pipeline`` 对非大陆分支会传入 ``intl_supported=True``：
港澳/外国车牌由独立 36 字符（数字 + A–Z，含 I/O）+ blank 的 LPRNet 识别，
``classify_region(..., intl_supported=True)`` 将这些地区的 ``supported`` 置为 True；
直接调用本模块且不传该参数时仍保持原规则语义（``supported=False``），便于兼容旧调用。

阶段六说明：A/B/C 三版共用本模块的地区判定、格式校验与颜色分类，阶段六未改规则或
字符集；关闭功能不影响地区判定（例如 C7 港澳/外国样本在 B 版仍按同一规则判
region_supported / needs_review）。本模块本身开销很低，不是 10ms 目标的优化对象。

地区判定规则
------------
- **中国大陆**（``mainland``）
  - 普通 7 位：``^[省简称][A-HJ-NP-Z][A-HJ-NP-Z0-9]{5}$``（省简称 + 发牌机关字母 + 5 位字母数字）。
  - 新能源 8 位：``^[省简称][A-HJ-NP-Z](?:[DF][A-HJ-NP-Z0-9]{5}|[A-HJ-NP-Z0-9]{5}[DF])$``
    （小型车第 3 位为 D/F，大型车末位为 D/F；D=纯电、F=混动）。8 位但无 D/F 标识 → 格式非法。
  - 字母不含 I、O（与 LPRNet 字符集及 GA36 规则一致）。
  - 特殊字符（使/领/警/学/挂/港/澳/试/超 等）或 ``使``/``领``/``WJ`` 前缀 → 地区仍为
    ``mainland``，但 ``supported=False``，理由「字符集不含特殊字符，待扩展」。
  - 以省简称开头但长度/字符不符 → ``mainland``、``supported=True``、格式非法。
  - **省简称字符集（32 个）**：``src/config.CHARS`` 沿用原仓库写法，把「藏」写成「西」
    （31 个字符，含「西」不含「藏」）；模型 65 类索引依赖该字符集，绝不修改。为接受真实的
    西藏车牌，``MAINLAND_PROVINCES = frozenset(PROVINCES) | {"藏"}"`` —— 32 个 = 31 个真实
    省级简称 + 原仓库「西」别名：地区/格式规则同时接受「藏」「西」开头，但 LPRNet 实际
    只能输出「西」、无法输出「藏」（真实西藏车牌若被模型识别成「西」开头仍可正常通过）。
- **香港**（``hongkong``）：``^[A-Z]{1,2}\\d{1,4}$``（如 ``AB1234``、``A123``）；``supported=False``。
- **澳门**（``macau``）：``^M[A-Z]\\d{4}$``（如 ``MP2622``，原始写法 ``MP-26-22`` 规范化后为 ``MP2622``）；
  ``supported=False``。
- **外国**（``foreign``）：非空且不符合以上任何格式；``supported=False``。
- **未知**（``unknown``）：规范化后为空（或 hint 缺省且无法判定）；``supported=False``。

``hint`` 参数
-------------
``None``/``"auto"``：按文本自动判定；``"mainland"``/``"hongkong"``/``"macau"``/``"foreign"``：
强制按该地区处理（再由格式规则校验文本）；``"hk_macau"``：先按澳门、香港规则判定，
若以省简称开头则按中国大陆处理，否则外国。也接受通过 ``register_region`` 注册的自定义地区 key。

已知歧义：澳门 ``M+字母+4 数字`` 同时满足香港 ``2 字母+4 数字`` 的语法（如 ``MP2622``），
自动判定时优先判为澳门；如确为香港车牌，请用 ``hint="hongkong"`` 覆盖。

颜色分类（创新三，Heuristic）
-----------------------------
``classify_plate_color`` 在 HSV 空间统计蓝/绿/黄/白/黑 5 类像素占比并取主导色：
- 蓝：H∈[95,130], S≥70, V≥50；绿：H∈[35,95], S≥55, V≥50；
- 黄：H∈[15,35], S≥70, V≥70；白：S≤45, V≥150；黑：V≤60。
（阈值依据 P1 蓝牌 / P2 绿牌真实样本的 HSV 分布标定，详见 ``docs/innovation_spec.md``。）
颜色受反光、过曝、夜间色偏影响，仅作为 ``plate_type`` 展示与辅助信息，不参与格式合法性判定；
颜色不可靠时 ``plate_type`` 回退为「7 位普通车牌 / 8 位新能源车牌」。

扩展接口
--------
``register_region(key, spec)`` / ``get_region_spec(key)``：注册自定义 ``RegionSpec`` 后，
``classify_region(text, hint=key)`` 与 ``validate_region_format(text, key)`` 按该地区的
``patterns``（正则列表）校验。未来接入独立字符集/识别模型时，可按 ``region`` 分派 recognizer
（例如 ``recognizers = {"mainland": LPRRecognizer(...), "hongkong": HKRecognizer(...)}``），
本模块的 ``region``/``supported`` 字段即为分派依据。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.config import PROVINCES

__all__ = [
    "MAINLAND_PROVINCES",
    "REGION_SPECS",
    "RegionSpec",
    "normalize_text",
    "classify_region",
    "validate_region_format",
    "classify_plate_color",
    "hint_from_category",
    "register_region",
    "get_region_spec",
    "find_illegal_chars",
    "PLATE_TYPE_UNKNOWN",
]

# ── 字符集（与 src/config.CHARS 一致：不含 I、O）────────────────
# 32 个 = 31 个真实省级简称 + 原仓库「西」别名：config.CHARS 沿用原仓库写法把「藏」写成
# 「西」（模型 65 类索引依赖 CHARS，不可改）；此处补入「藏」，使真实西藏车牌（藏A…）也被
# 规则接受，同时保留「西」以兼容模型输出与数据集标注。
MAINLAND_PROVINCES: frozenset[str] = frozenset(PROVINCES) | {"藏"}
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"      # 24 个字母（无 I、O）
DIGITS = "0123456789"
ALNUM = LETTERS + DIGITS
SPECIAL_CHARS: frozenset[str] = frozenset("使领警学挂港澳试超")
_SPECIAL_PREFIXES = ("WJ",)              # 武警号牌前缀

# 规范化时剔除的分隔符：空白、连字符族、点族、中点
_SEPARATORS = frozenset(" \t\r\n\u3000-－—–‐‑‒.。·•・")
PLATE_TYPE_UNKNOWN = "未知"

# ── 正则规则 ──────────────────────────────────────────────────
_PROVINCE_CLASS = "[" + "".join(sorted(MAINLAND_PROVINCES)) + "]"
_LETTER_CLASS = "[A-HJ-NP-Z]"
_ALNUM_CLASS = "[A-HJ-NP-Z0-9]"

_NORMAL_RE = re.compile(rf"^{_PROVINCE_CLASS}{_LETTER_CLASS}{_ALNUM_CLASS}{{5}}$")
_NEV_RE = re.compile(
    rf"^{_PROVINCE_CLASS}{_LETTER_CLASS}(?:[DF]{_ALNUM_CLASS}{{5}}|{_ALNUM_CLASS}{{5}}[DF])$"
)
_NEV_LOOSE_RE = re.compile(rf"^{_PROVINCE_CLASS}{_LETTER_CLASS}{_ALNUM_CLASS}{{6}}$")
_HK_RE = re.compile(r"^[A-Z]{1,2}\d{1,4}$")
_MACAU_RE = re.compile(r"^M[A-Z]\d{4}$")

# 允许的 hint 值
_BASE_HINTS = frozenset({"mainland", "hongkong", "macau", "foreign", "hk_macau"})


@dataclass
class RegionSpec:
    """地区/号牌体系描述（用于判定、展示与未来扩展）。"""

    key: str                                   # 地区 key，如 "mainland"
    name_cn: str                               # 中文名，如 "中国大陆"
    supported: bool                            # 当前 LPRNet 是否支持自动识别
    charset_description: str                   # 字符集说明
    patterns: list[str] = field(default_factory=list)   # 正则字符串列表（完整匹配）
    note: str = ""                             # 备注/扩展说明


# ── 内置地区规格 ──────────────────────────────────────────────
REGION_SPECS: dict[str, RegionSpec] = {
    "mainland": RegionSpec(
        key="mainland",
        name_cn="中国大陆",
        supported=True,
        charset_description="31 个省级简称 + 24 个字母（无 I、O）+ 10 个数字；不含特殊字符",
        patterns=[_NORMAL_RE.pattern, _NEV_RE.pattern],
        note="普通 7 位（省+字母+5 位字母数字）或新能源 8 位（D/F 标识）；使/领/警/学/挂/港/澳/试/超 等特殊车牌待扩展",
    ),
    "hongkong": RegionSpec(
        key="hongkong",
        name_cn="香港",
        supported=False,
        charset_description="1–2 位大写字母 + 1–4 位数字（未覆盖特别格式）",
        patterns=[_HK_RE.pattern],
        note="当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，香港车牌格式未在训练域内，待扩展；未来可注册独立 HK 字符集识别器",
    ),
    "macau": RegionSpec(
        key="macau",
        name_cn="澳门",
        supported=False,
        charset_description="M + 1 位大写字母 + 4 位数字（如 MP2622，原始写法 MP-26-22）",
        patterns=[_MACAU_RE.pattern],
        note="当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，澳门车牌格式未在训练域内，待扩展；与香港 2 字母+4 数字格式存在语法重叠，自动判定优先澳门",
    ),
    "foreign": RegionSpec(
        key="foreign",
        name_cn="外国",
        supported=False,
        charset_description="无统一格式（非中国大陆/香港/澳门规则）",
        patterns=[],
        note="当前仅支持中国大陆车牌；外国车牌无统一格式规则，不做格式校验，待扩展",
    ),
    "unknown": RegionSpec(
        key="unknown",
        name_cn="未知",
        supported=False,
        charset_description="—",
        patterns=[],
        note="文本为空或无法判定地区",
    ),
}


# ──────────────────────────────────────────────────────────────
# 基础工具
# ──────────────────────────────────────────────────────────────
def normalize_text(text: str | None) -> str:
    """规范化车牌文本：NFKC 全角转半角 → 去空格/连字符/点等分隔符 → 转大写。

    例：``"MP-26-22" -> "MP2622"``；``" 皖A 12345 " -> "皖A12345"``；
    ``"粤B·123456" -> "粤B123456"``；``None -> ""``。非法类型抛 ``TypeError``。
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        raise TypeError(f"text 必须为 str 或 None，实际为 {type(text).__name__}")
    s = unicodedata.normalize("NFKC", text)
    s = "".join(ch for ch in s if ch not in _SEPARATORS)
    return s.upper()


def _pattern_list(spec: RegionSpec) -> list[re.Pattern]:
    """把 RegionSpec.patterns 编译为正则列表（支持 str 或已编译 Pattern）。"""
    compiled: list[re.Pattern] = []
    for raw in spec.patterns:
        if isinstance(raw, re.Pattern):
            compiled.append(raw)
        else:
            compiled.append(re.compile(str(raw)))
    return compiled


def get_region_spec(key: str) -> RegionSpec:
    """按 key 取地区规格；未注册抛 ``KeyError``。"""
    if not isinstance(key, str) or key not in REGION_SPECS:
        raise KeyError(f"未注册的地区: {key!r}；已注册: {sorted(REGION_SPECS)}")
    return REGION_SPECS[key]


def register_region(key: str, spec: RegionSpec) -> RegionSpec:
    """注册（或覆盖）自定义地区规格，供未来扩展字符集/识别模型使用。

    校验：key 为非空字符串、spec 为 ``RegionSpec``、``spec.key == key``、patterns 可编译。
    返回注册后的 spec；覆盖内置 key 需谨慎（不禁止，便于实验替换规则）。
    """
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"key 必须为非空字符串，实际为 {key!r}")
    if not isinstance(spec, RegionSpec):
        raise TypeError(f"spec 必须为 RegionSpec，实际为 {type(spec).__name__}")
    if spec.key != key:
        raise ValueError(f"spec.key（{spec.key!r}）必须与注册 key（{key!r}）一致")
    if not spec.name_cn:
        raise ValueError("spec.name_cn 不能为空")
    try:
        _pattern_list(spec)
    except re.error as exc:
        raise ValueError(f"spec.patterns 含非法正则：{exc}") from exc
    REGION_SPECS[key] = spec
    return spec


# ──────────────────────────────────────────────────────────────
# 格式校验（内部实现，供 classify_region / validate_region_format 复用）
# ──────────────────────────────────────────────────────────────
_MAINLAND_EXPECTED = (
    "7 位普通号牌：省简称 + 字母 + 5 位字母数字（如 皖A12345）；"
    "或 8 位新能源号牌：省简称 + 字母 + 6 位字母数字且第 3 位或末位为 D/F（如 皖AD12345、皖A12345D）；"
    "字母不含 I、O"
)
_SPECIAL_REASON = "字符集不含特殊字符（使/领/警/学/挂/港/澳/试/超 等），待扩展"
_HK_EXPECTED = "1–2 位大写字母 + 1–4 位数字，如 AB1234、A123"
_MACAU_EXPECTED = "M + 1 位大写字母 + 4 位数字，如 MP2622（原始写法 MP-26-22 规范化后）"


def _is_special_text(norm: str) -> bool:
    """是否为特殊车牌文本（使/领/警/学/挂/港/澳/试/超 等）。"""
    if not norm:
        return False
    if norm[0] in SPECIAL_CHARS or norm[0] in "使领":
        return True
    if any(norm.startswith(p) for p in _SPECIAL_PREFIXES):
        return True
    if norm[0] in MAINLAND_PROVINCES and any(c in SPECIAL_CHARS for c in norm):
        return True
    return False


def _mainland_allowed_at(index: int) -> str:
    """中国大陆号牌第 index 位（0 起）允许的字符集合。"""
    if index == 0:
        return "".join(sorted(MAINLAND_PROVINCES))
    if index == 1:
        return LETTERS
    return ALNUM


def _mainland_position_violations(norm: str) -> list[tuple[int, str, str]]:
    """逐位检查中国大陆号牌字符；返回 [(位置, 字符, 期望说明)]。"""
    out: list[tuple[int, str, str]] = []
    for i, ch in enumerate(norm):
        allowed = _mainland_allowed_at(i)
        if ch not in allowed:
            if i == 0:
                exp = "省级简称"
            elif i == 1:
                exp = "字母（发牌机关代号，不含 I、O）"
            else:
                exp = "字母或数字（不含 I、O）"
            out.append((i, ch, exp))
    return out


def _check_mainland(norm: str) -> tuple[bool, str, str]:
    """中国大陆格式校验 → (format_valid, reason, expected)。"""
    if not norm:
        return False, "文本为空", _MAINLAND_EXPECTED
    if _is_special_text(norm):
        return False, _SPECIAL_REASON, _MAINLAND_EXPECTED
    if norm[0] not in MAINLAND_PROVINCES:
        return False, f"首位字符 '{norm[0]}' 不是中国大陆省级简称", _MAINLAND_EXPECTED
    n = len(norm)
    if n not in (7, 8):
        return (
            False,
            f"长度 {n} 位，不符合中国大陆号牌 7 位（普通）或 8 位（新能源）",
            _MAINLAND_EXPECTED,
        )
    violations = _mainland_position_violations(norm)
    if violations:
        detail = "；".join(
            f"第 {i + 1} 位 '{ch}' 应为{exp}" for i, ch, exp in violations[:4]
        )
        if len(violations) > 4:
            detail += f" 等 {len(violations)} 处"
        return False, f"格式不符：{detail}", _MAINLAND_EXPECTED
    if n == 7:
        return True, "符合中国大陆 7 位普通号牌格式（省简称+字母+5 位字母数字）", _MAINLAND_EXPECTED
    # 8 位新能源：第 3 位或末位必须为 D/F
    if norm[2] in "DF" or norm[7] in "DF":
        return (
            True,
            "符合中国大陆 8 位新能源号牌格式（D/F 标识位于第 3 位或末位）",
            _MAINLAND_EXPECTED,
        )
    return (
        False,
        "8 位新能源号牌第 3 位或末位必须为 D/F（纯电/混动标识），当前均不是",
        _MAINLAND_EXPECTED,
    )


def _check_patterns(norm: str, spec: RegionSpec) -> tuple[bool, str, str]:
    """通用正则规则校验（香港/澳门/自定义地区）。"""
    compiled = _pattern_list(spec)
    expected = " 或 ".join(spec.patterns) if spec.patterns else "（未注册格式规则）"
    if not norm:
        return False, "文本为空", expected
    if not compiled:
        return bool(norm), "该地区未注册格式规则，仅校验非空", expected
    for pat in compiled:
        if pat.fullmatch(norm):
            return True, f"符合{spec.name_cn}车牌格式（{spec.charset_description}）", expected
    return False, f"不符合{spec.name_cn}车牌格式（{spec.charset_description}）", expected


def validate_region_format(text: str | None, region: str) -> dict:
    """按地区规则校验（规范化后的）车牌文本。

    返回 ``{"format_valid": bool, "reason": str, "expected": str}``；``region`` 未注册抛 ``KeyError``。
    注意：**格式合法 ≠ 识别正确**（模型仍可能把别的车牌识别成合法格式）。
    """
    spec = get_region_spec(region)
    norm = normalize_text(text)
    if region == "mainland":
        valid, reason, expected = _check_mainland(norm)
    elif region == "hongkong":
        valid, reason, expected = _check_patterns(norm, spec)
        expected = _HK_EXPECTED
    elif region == "macau":
        valid, reason, expected = _check_patterns(norm, spec)
        expected = _MACAU_EXPECTED
    elif region == "foreign":
        if not norm:
            valid, reason = False, "文本为空"
        else:
            valid, reason = False, "外国车牌无统一格式规则，未做格式校验（待扩展）"
        expected = "无统一格式（外国车牌，待扩展）"
    elif region == "unknown":
        valid, reason = False, "文本为空或无法判定地区"
        expected = "—"
    else:
        valid, reason, expected = _check_patterns(norm, spec)
    return {"format_valid": bool(valid), "reason": reason, "expected": expected}


def find_illegal_chars(text: str | None, region: str) -> list[str]:
    """返回不符合该地区字符集/位置规则的字符（按首次出现顺序去重）。

    用于 ``plate_validator.validate_plate`` 的 ``illegal_chars`` 字段：
    - 中国大陆：按位置校验（首位须省简称、第 2 位须字母、其余须字母/数字，均不含 I/O）；
    - 香港/澳门：非 ``A-Z0-9`` 的字符；外国：非 ``A-Z0-9`` 的字符；未知：空列表。
    """
    norm = normalize_text(text)
    if not norm:
        return []
    spec = get_region_spec(region)
    if region == "mainland":
        bad = [ch for _, ch, _ in _mainland_position_violations(norm)]
        # 特殊字符即使落在合法位置也属于字符集外（如 使/领/警 开头或 港 结尾）
        if _is_special_text(norm):
            bad += [ch for ch in norm if ch in SPECIAL_CHARS]
    elif region in ("hongkong", "macau"):
        bad = [ch for ch in norm if ch not in ALNUM]
    elif region == "foreign":
        bad = [ch for ch in norm if ch not in ALNUM]
    elif region == "unknown":
        bad = []
    else:
        # 自定义地区：无位置约束，非 A-Z0-9 且非汉字视为非法
        bad = [ch for ch in norm if ch not in ALNUM and not ("\u4e00" <= ch <= "\u9fff")]
    seen: set[str] = set()
    out: list[str] = []
    for ch in bad:
        if ch not in seen:
            seen.add(ch)
            out.append(ch)
    return out


# ──────────────────────────────────────────────────────────────
# 颜色分类（HSV 启发式）
# ──────────────────────────────────────────────────────────────
# HSV 阈值（OpenCV：H 0–179, S 0–255, V 0–255）；依据 P1/P2 真实样本标定，见 docs/innovation_spec.md
_COLOR_HSV_RANGES = {
    "blue": {"h": (95, 130), "s_min": 70, "v_min": 50},
    "green": {"h": (35, 95), "s_min": 55, "v_min": 50},
    "yellow": {"h": (15, 35), "s_min": 70, "v_min": 70},
    "white": {"s_max": 45, "v_min": 150},
    "black": {"v_max": 60},
}
_COLOR_TO_PLATE_TYPE = {
    "blue": "蓝牌",
    "green": "新能源绿牌",
    "yellow": "黄牌",
    "white": "白牌",
    "black": "黑牌",
    "unknown": PLATE_TYPE_UNKNOWN,
}
# 色度色（蓝/绿/黄）最小占比；低于该值说明画面基本无彩色 → 转白/黑判断
_COLOR_MIN_CHROMATIC_RATIO = 0.10
# 白/黑最小占比；低于该值判 unknown
_COLOR_MIN_ACHROMATIC_RATIO = 0.30
# 白/黑主导时，色度色占比不得超过其该比例（否则仍判色度色，抵抗过曝/反光）
_COLOR_ACHROMATIC_CHROMA_MAX = 0.35
# 采样时忽略四周边缘比例（避免背景/边框干扰）
_COLOR_BORDER_CROP = 0.04


def classify_plate_color(plate_bgr: np.ndarray | None) -> dict:
    """按 HSV 像素占比估计车牌底色。

    返回 ``{"color": "blue"|"green"|"yellow"|"white"|"black"|"unknown",
    "plate_type": "蓝牌"|"新能源绿牌"|"黄牌"|"白牌"|"黑牌"|"未知",
    "ratios": {"blue":..,"green":..,"yellow":..,"white":..,"black":..},
    "method": "hsv_heuristic"}``。

    输入非法/为空/尺寸过小 → 返回 ``color="unknown"``、``ratios={}``（不抛异常）。
    颜色仅用于展示与类别推断，受反光、过曝、夜间色偏影响，不作为格式合法性依据。
    """
    unknown = {
        "color": "unknown",
        "plate_type": PLATE_TYPE_UNKNOWN,
        "ratios": {},
        "method": "hsv_heuristic",
    }
    if not isinstance(plate_bgr, np.ndarray) or plate_bgr.size == 0:
        return unknown
    if plate_bgr.dtype != np.uint8 or plate_bgr.ndim != 3 or plate_bgr.shape[2] != 3:
        return unknown
    h, w = plate_bgr.shape[:2]
    if h < 8 or w < 8:
        return unknown

    # 取中心区域（去掉四周 4% 边缘）
    my, mx = int(round(h * _COLOR_BORDER_CROP)), int(round(w * _COLOR_BORDER_CROP))
    roi = plate_bgr[my : h - my, mx : w - mx] if (my or mx) else plate_bgr
    if roi.size == 0:
        roi = plate_bgr
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total = float(hsv.shape[0] * hsv.shape[1])

    # 用 OpenCV inRange（SIMD 单遍阈値判断）替代多份 NumPy 布尔掩码，阈值语义保持一致：
    # 色度色 h∈[lo,hi] & s>=s_min & v>=v_min；白 s<=s_max & v>=v_min；黑 v<=v_max。
    ratios: dict[str, float] = {}
    for color, rng in _COLOR_HSV_RANGES.items():
        if color == "black":
            mask = cv2.inRange(hsv, (0, 0, 0), (255, 255, int(rng["v_max"])))
        elif color == "white":
            mask = cv2.inRange(hsv, (0, 0, int(rng["v_min"])), (255, int(rng["s_max"]), 255))
        else:
            lo, hi = rng["h"]
            mask = cv2.inRange(
                hsv,
                (int(lo), int(rng["s_min"]), int(rng["v_min"])),
                (int(hi), 255, 255),
            )
        ratios[color] = float(cv2.countNonZero(mask)) / total

    chromatic = {c: ratios[c] for c in ("blue", "green", "yellow")}
    best_chroma = max(chromatic, key=lambda c: chromatic[c])
    best_chroma_ratio = chromatic[best_chroma]
    best_achroma = "white" if ratios["white"] >= ratios["black"] else "black"
    best_achroma_ratio = ratios[best_achroma]

    if best_chroma_ratio >= _COLOR_MIN_CHROMATIC_RATIO:
        # 色度色足够多：若白/黑占绝对主导且色度色较弱，则判白/黑（如白底黑字、反光过曝）
        achroma_dominant = (
            best_achroma_ratio >= _COLOR_MIN_ACHROMATIC_RATIO
            and best_chroma_ratio < _COLOR_ACHROMATIC_CHROMA_MAX
            and best_achroma_ratio > 2.0 * best_chroma_ratio
        )
        color = best_achroma if achroma_dominant else best_chroma
    elif best_achroma_ratio >= _COLOR_MIN_ACHROMATIC_RATIO:
        color = best_achroma
    else:
        color = "unknown"

    return {
        "color": color,
        "plate_type": _COLOR_TO_PLATE_TYPE[color],
        "ratios": {k: round(v, 4) for k, v in ratios.items()},
        "method": "hsv_heuristic",
    }


# ──────────────────────────────────────────────────────────────
# 自动地区判定的底版样式证据（识别「疑似非中国大陆车牌」）
# ──────────────────────────────────────────────────────────────
# 背景：LPRNet 字符集只含中国大陆字符，遇到港澳/外国车牌也会「硬识别」出省简称开头的
# 文本；仅靠 classify_region 的文本规则会把它们判成 mainland（2026-12-23 dev210 复盘）。
# 第二轮修订（H2/H3/M1/M2/M3）：
#   - assess_plate_style 返回 style/confidence/reliable/brightness/saturation/ratios/
#     conflict/reason/method（+ mainland_style 兼容字段），显式区分「不可靠」；
#   - 蓝/绿仅作为弱正向证据（reliable=True 但 mainland_style 只表示「像大陆民用样式」，
#     不足以单独证明大陆地区，须结合文本格式，见 evaluate_auto_region）；
#   - 白/黑底不再单独作为「外国」的充分条件（与合法大陆文本冲突时输出 unknown）；
#   - 过曝优先利用高光溢出占比（V>=250 且 S<=20）判断，饱和色度占比突出时仍判蓝/绿；
#   - 低照度（中位 V<40）仅当高饱和色度占比 >=0.60 才采信底色，且 reliable=False；
#     40<=V<60 仍按正常分支判定但属低亮度区间（本轮 dev210 校准）。
# 阈值由 dev210（batch_20261223_081301_01）标定；test90 不参与任何阈值调整。
_STYLE_ROI_MARGIN_Y = 0.10
_STYLE_ROI_MARGIN_X = 0.04
_STYLE_GREEN_MIN = 0.30
_STYLE_BLUE_MIN = 0.30
_STYLE_YELLOW_MIN = 0.35
_STYLE_WHITE_MIN = 0.35
_STYLE_BLACK_MIN = 0.35
_STYLE_MIN_CONFIDENCE = 0.45      # 主色占比低于此值不作为可靠证据
_STYLE_CONFLICT_GAP = 0.15        # 前两大色占比差 < 0.15 且次大 >=0.30 → 颜色冲突
_STYLE_HIGHLIGHT_RATIO = 0.55     # 高光溢出像素占比 >= 此值 → 过曝
_STYLE_OVEREXPOSED_V = 245.0      # 中位亮度 >= 245：过曝，底色不可靠
_STYLE_LOW_LIGHT_V = 40.0         # 中位亮度 < 40：低照度保护（极暗；40–60 间按正常色度占比判定）
_STYLE_LOW_LIGHT_CHROMA_MIN = 0.60
_STYLE_UNKNOWN_MIN_V = 40.0       # 「样式未知」需非极暗时才可用于配合文本证据
_STYLE_METHOD = "hsv_ratio_v2"


def _uint8_median(values: np.ndarray) -> float:
    """uint8 数组的精确中位数（与 ``float(np.median(values))`` 数值一致）。

    用 256 桶直方图 + 前缀和定位中位下标，避免对 ~5 万像素做分区排序。
    """
    flat = np.ascontiguousarray(values).ravel()
    n = int(flat.size)
    if n == 0:
        return float("nan")
    cs = np.cumsum(np.bincount(flat, minlength=256))
    lo = int(np.searchsorted(cs, (n - 1) // 2, side="right"))
    hi = int(np.searchsorted(cs, n // 2, side="right"))
    return (lo + hi) * 0.5


def assess_plate_style(plate_bgr: np.ndarray | None) -> dict:
    """基于矫正车牌的底版样式（底色占比 + 亮度 + 高光溢出）给出分级证据。

    与 ``classify_plate_color`` 的区别：本函数面向「自动地区判定」提供证据，允许
    返回「不可靠」；并针对夜间低照度、过曝反光与多色冲突给出保护。

    返回 ``{"style", "confidence", "reliable", "mainland_style", "brightness",
    "saturation", "highlight_ratio", "ratios", "conflict", "reason", "method"}``：

    - ``style``：blue / green / yellow / white / black / conflict / overexposed /
      low_light / unknown；
    - ``confidence``：主色占比（0~1），无有效图或过曝/低照度时为 0.0 或色度占比；
    - ``reliable``：颜色证据是否可用于推断地区。过曝、低照度、颜色冲突、主色占比
      低于 ``_STYLE_MIN_CONFIDENCE``、样式未知均为 False；
    - ``mainland_style``：True=像大陆民用蓝/绿样式；False=像非大陆黄/白/黑样式；
      None=无可靠证据（注意：蓝/绿只是弱正向证据，不能单独证明大陆）；
    - ``ratios``：各色占比字典；``conflict``：是否存在多色冲突；
    - ``reason``：中文说明；``method``：算法标识（hsv_ratio_v2）。
    """
    meta = {"confidence": 0.0, "reliable": False, "conflict": False, "method": _STYLE_METHOD}
    base_invalid = {
        "style": "unknown",
        "mainland_style": None,
        "brightness": None,
        "saturation": None,
        "highlight_ratio": 0.0,
        "ratios": {},
        **meta,
    }
    if not isinstance(plate_bgr, np.ndarray) or plate_bgr.size == 0:
        return {**base_invalid, "reason": "未提供车牌图，无底版样式证据"}
    if plate_bgr.dtype != np.uint8 or plate_bgr.ndim != 3 or plate_bgr.shape[2] != 3:
        return {**base_invalid, "reason": "车牌图格式无效，无底版样式证据"}
    h, w = plate_bgr.shape[:2]
    if h < 8 or w < 8:
        return {**base_invalid, "reason": "车牌图尺寸过小，无底版样式证据"}

    my, mx = int(h * _STYLE_ROI_MARGIN_Y), int(w * _STYLE_ROI_MARGIN_X)
    roi = plate_bgr[my : h - my, mx : w - mx] if (my or mx) else plate_bgr
    if roi.size == 0:
        roi = plate_bgr
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total = float(hsv.shape[0] * hsv.shape[1])

    # inRange 单遍 SIMD 阈值统计（与原布尔掩码逐像素等价；阈值边界保持闭区间语义）。
    green = float(cv2.countNonZero(cv2.inRange(hsv, (35, 50, 25), (89, 255, 255)))) / total
    blue = float(cv2.countNonZero(cv2.inRange(hsv, (90, 50, 25), (135, 255, 255)))) / total
    yellow = float(cv2.countNonZero(cv2.inRange(hsv, (12, 55, 40), (37, 255, 255)))) / total
    white = float(cv2.countNonZero(cv2.inRange(hsv, (0, 0, 150), (255, 50, 255)))) / total
    black = float(cv2.countNonZero(cv2.inRange(hsv, (0, 0, 0), (255, 70, 70)))) / total
    highlight = float(cv2.countNonZero(cv2.inRange(hsv, (0, 0, 250), (255, 20, 255)))) / total
    brightness = _uint8_median(hsv[:, :, 2])
    saturation = _uint8_median(hsv[:, :, 1])
    ratios = {"blue": blue, "green": green, "yellow": yellow, "white": white, "black": black}
    common = {
        "brightness": round(brightness, 1),
        "saturation": round(saturation, 1),
        "highlight_ratio": round(highlight, 4),
        "ratios": {k: round(v, 4) for k, v in ratios.items()},
        "method": _STYLE_METHOD,
    }
    ranked = sorted((("green", green), ("blue", blue), ("yellow", yellow), ("white", white), ("black", black)),
                    key=lambda kv: kv[1], reverse=True)
    top_name, top_val = ranked[0]
    second_val = ranked[1][1]
    chroma_top = max(green, blue, yellow)
    conflict = second_val >= 0.30 and (top_val - second_val) < _STYLE_CONFLICT_GAP

    def _ret(style: str, confidence: float, reliable: bool, mainland_style: bool | None,
             reason: str, conflict_flag: bool = conflict) -> dict:
        return {
            **common,
            "style": style,
            "confidence": round(float(confidence), 4),
            "reliable": bool(reliable),
            "mainland_style": mainland_style,
            "conflict": bool(conflict_flag),
            "reason": reason,
        }

    # 1) 低照度保护（M3）：中位 V<40，仅高饱和色度占比突出（>=0.60）才采信底色，且不可靠
    if brightness < _STYLE_LOW_LIGHT_V:
        if chroma_top >= _STYLE_LOW_LIGHT_CHROMA_MIN and (top_val - second_val) >= _STYLE_CONFLICT_GAP:
            cname = max((("green", green), ("blue", blue), ("yellow", yellow)), key=lambda kv: kv[1])[0]
            return _ret(cname, chroma_top, False, None,
                        f"低照度（中位亮度 {brightness:.0f}）下车牌呈{_STYLE_CN.get(cname, cname)}调（占比 {chroma_top:.0%}），"
                        "颜色证据可信度低，不作地区判定依据", conflict_flag=False)
        return _ret("low_light", 0.0, False, None,
                    f"低照度（中位亮度 {brightness:.0f}），底色不可靠，不作地区判定依据", conflict_flag=False)

    # 2) 过曝/反光保护（M2）：优先看饱和色度占比，色度占比突出时仍保留蓝/绿判定
    overexposed = highlight >= _STYLE_HIGHLIGHT_RATIO or brightness >= _STYLE_OVEREXPOSED_V
    if overexposed and not (chroma_top >= 0.60 and (top_val - second_val) >= _STYLE_CONFLICT_GAP):
        return _ret("overexposed", 0.0, False, None,
                    f"底版过曝/高光溢出（中位亮度 {brightness:.0f}，高光占比 {highlight:.0%}），底色不可靠，不作证据",
                    conflict_flag=False)

    # 3) 多色冲突（如半黄半蓝）：颜色证据不可靠（H3）
    if conflict:
        return _ret("conflict", top_val, False, None,
                    f"底版颜色冲突（{_STYLE_CN[top_name]} {top_val:.0%} / {_STYLE_CN[ranked[1][0]]} {second_val:.0%}），"
                    "底色不可靠，不作地区判定依据")

    # 4) 单色判定（主色占比低于阈值或置信度偏低 → 不可靠）
    if green >= _STYLE_GREEN_MIN and green >= _STYLE_MIN_CONFIDENCE:
        return _ret("green", green, True, True,
                    f"绿底占比 {green:.0%}，符合中国大陆新能源号牌样式（弱正向证据）")
    if blue >= _STYLE_BLUE_MIN and blue >= _STYLE_MIN_CONFIDENCE:
        return _ret("blue", blue, True, True,
                    f"蓝底占比 {blue:.0%}，符合中国大陆民用号牌样式（弱正向证据）")
    if yellow >= _STYLE_YELLOW_MIN and yellow >= _STYLE_MIN_CONFIDENCE:
        return _ret("yellow", yellow, True, False,
                    f"黄底占比 {yellow:.0%}，非中国大陆蓝/绿民用号牌样式（多见于大型车后牌/港澳后牌/境外牌）")
    if white >= _STYLE_WHITE_MIN and white >= _STYLE_MIN_CONFIDENCE:
        return _ret("white", white, True, False,
                    f"白底占比 {white:.0%}，非中国大陆蓝/绿民用号牌样式（多见于军警/港澳/境外牌）")
    if black >= _STYLE_BLACK_MIN and black >= _STYLE_MIN_CONFIDENCE:
        return _ret("black", black, True, False,
                    f"黑底占比 {black:.0%} 且亮度正常，非中国大陆蓝/绿民用号牌样式（多见于港澳/境外牌）")
    return _ret("unknown", top_val, False, None,
                f"底色占比不突出（最高为{_STYLE_CN[top_name]} {top_val:.0%}，低于可靠阈值），底版样式不作可靠证据",
                conflict_flag=False)


_STYLE_CN = {"green": "绿", "blue": "蓝", "yellow": "黄", "white": "白", "black": "黑", "unknown": "未知"}


def repair_overlong_mainland_text(
    norm: str,
    char_scores: list[float] | None = None,
    *,
    max_drop_conf: float = 0.85,
    min_margin: float = 0.10,
) -> dict | None:
    """修复「8 位但不符合新能源规则」的大陆号牌多识 1 位问题（H1 严格约束版）。

    仅当同时满足以下条件才执行删除（否则返回 ``None``，保留原始文本）：
      1. 规范化文本为 8 位、以省级简称开头、非特殊车牌（粤Z…港/警/使/领/WJ 等一律排除）；
      2. 当前文本不符合任何合法大陆 8 位新能源规则；
      3. ``char_scores`` 必须提供且为 8 个 [0,1] 数值（缺失/长度不匹配/非法直接返回 None，
         不再回退为「删最右字符」）；
      4. 删去第 3–8 位中的某一位后能得到合法 7 位普通号牌；
      5. 候选删除位中逐字符置信度（字符级启发式置信度，非校准概率）最低者必须
         <= ``max_drop_conf``（默认 0.85：dev210 的 v240/浙J1NC535 删除位置信度 0.839，
         若按建议取 0.75 会使大陆整牌正确数从 118 退回 117；≥0.86 仍拒绝），且与次低
         候选至少相差 ``min_margin``（默认 0.10）；
      6. 修复结果再次通过大陆格式校验。

    返回 ``{"original_text", "text", "removed_index", "removed_char",
    "removed_confidence", "reason"}``；不满足条件返回 ``None``。
    """
    if not isinstance(norm, str) or len(norm) != 8:
        return None
    if norm[0] not in MAINLAND_PROVINCES or _is_special_text(norm):
        return None  # 特殊车牌（含 粤Z…港/澳、警/使/领/WJ 等）与境外文本一律不修
    if validate_region_format(norm, "mainland")["format_valid"]:
        return None  # 已是合法的 8 位新能源号牌，不修
    if not isinstance(char_scores, (list, tuple)) or len(char_scores) != 8:
        return None  # 置信度缺失/长度不匹配 → 不修（不回退）
    try:
        scores = [float(v) for v in char_scores]
    except (TypeError, ValueError):
        return None
    if not all(0.0 <= v <= 1.0 for v in scores):
        return None

    candidates: list[tuple[int, str, float]] = []
    for i in range(2, 8):
        cand = norm[:i] + norm[i + 1 :]
        if validate_region_format(cand, "mainland")["format_valid"]:
            candidates.append((i, norm[i], scores[i]))
    if not candidates:
        return None
    candidates.sort(key=lambda c: (c[2], -c[0]))
    idx, ch, conf = candidates[0]
    if conf > max_drop_conf:
        return None
    if len(candidates) > 1 and (candidates[1][2] - conf) < min_margin - 1e-9:
        return None  # 最低与次低候选差距不足，无法确认删除位
    repaired = norm[:idx] + norm[idx + 1 :]
    if not validate_region_format(repaired, "mainland")["format_valid"]:
        return None
    return {
        "original_text": norm,
        "text": repaired,
        "removed_index": idx,
        "removed_char": ch,
        "removed_confidence": round(conf, 4),
        "reason": "overlong_mainland_8_to_7",
    }


def evaluate_auto_region(norm: str, style: dict | None) -> dict:
    """自动模式（无显式地区 hint）下，结合底版样式证据与文本证据给出地区修正建议。

    优先级：文本格式/特殊车牌（已在 classify_region 中确定）> 可靠视觉证据辅助 >
    冲突或证据不足时 unknown。本函数只在 ``classify_region`` 已判 mainland 且非特殊
    车牌时被调用，用于回答「是否应改判 foreign / unknown 或保留 mainland」。

    返回 ``{"action": "keep"|"foreign"|"unknown", "matched_rule": str,
    "reason": str, "user_reason": str}``：
      - ``matched_rule`` 为内部规则 ID（仅日志/调试/结构化字段）；``user_reason`` 为
        面向用户的中文说明（不含规则 ID）；
      - 蓝/绿仅弱正向：格式合法 → keep；格式非法 → unknown（不凭底色强行判大陆）；
      - 黄底 + 格式合法 → keep（保护大陆大型车黄牌）；黄底 + 格式非法 → foreign；
      - 白/黑底 + 格式合法 → unknown（证据冲突）；+ 格式非法 → foreign；
      - 多色冲突：格式合法 → keep；格式非法 → unknown；
      - 样式未知：仅正常亮度（40<=V<245）且格式非法 → foreign；
      - 低照度/过曝/不可靠：keep（不作证据，避免误伤夜间蓝牌等）。
    """
    keep = {"action": "keep", "matched_rule": "auto_keep", "reason": "无需修正", "user_reason": ""}
    if not isinstance(style, dict) or not isinstance(norm, str) or not norm:
        return keep
    st = style.get("style")
    reliable = bool(style.get("reliable"))
    fmt_valid = bool(validate_region_format(norm, "mainland")["format_valid"])
    brightness = style.get("brightness")
    cn = _STYLE_CN.get(st if isinstance(st, str) else "unknown", "未知")

    def _mk(action: str, rule: str, reason: str, user_reason: str) -> dict:
        return {"action": action, "matched_rule": rule, "reason": reason, "user_reason": user_reason}

    if reliable and st in ("white", "yellow", "black"):
        if st == "yellow":
            if fmt_valid:
                return keep  # 大陆大型车黄牌合法，文本亦合法，保留
            return _mk("foreign", "auto_style_non_mainland:yellow",
                       f"{style.get('reason', '')}；且文本不符合大陆号牌格式",
                       f"底版为黄底（非大陆蓝/绿民用样式）且文本不符合大陆号牌格式，按非中国大陆车牌处理")
        if fmt_valid:
            return _mk("unknown", f"auto_style_conflict:{st}+valid_text",
                       f"{style.get('reason', '')}；但文本为合法大陆号牌格式，视觉与文本证据冲突",
                       f"底版为{cn}底（非大陆蓝/绿民用样式）但文本符合大陆号牌格式，视觉与文本证据冲突，地区无法确定")
        return _mk("foreign", f"auto_style_non_mainland:{st}",
                   f"{style.get('reason', '')}；且文本不符合大陆号牌格式",
                   f"底版为{cn}底（非大陆蓝/绿民用样式）且文本不符合大陆号牌格式，按非中国大陆车牌处理")

    if reliable and st in ("blue", "green"):
        if fmt_valid:
            return keep
        return _mk("unknown", f"auto_style_weak_positive:{st}+invalid_text",
                   f"{style.get('reason', '')}；但文本不符合大陆号牌格式，弱颜色证据不足以判定大陆",
                   f"底版为{cn}底仅为弱证据，且文本不符合大陆号牌格式，地区无法确定")

    if st == "conflict":
        if fmt_valid:
            return keep
        return _mk("unknown", "auto_style_conflict+invalid_text",
                   f"{style.get('reason', '')}；且文本不符合大陆号牌格式",
                   "底版颜色冲突且文本不符合大陆号牌格式，地区无法确定")

    if st == "unknown" and brightness is not None and _STYLE_UNKNOWN_MIN_V <= brightness < _STYLE_OVEREXPOSED_V and not fmt_valid:
        return _mk("foreign", "auto_style_unknown+format_invalid",
                   "底版底色不突出（非蓝/绿且非明显黄/白/黑），亮度正常，且文本不符合大陆号牌格式",
                   "底版底色不突出且文本不符合大陆号牌格式，按非中国大陆车牌处理")

    return keep


def build_auto_region_result(norm: str, action: str, matched_rule: str, reason: str) -> dict:
    """为自动地区覆写构造与 ``classify_region`` 同契约的返回 dict（region=foreign/unknown）。"""
    region = "unknown" if action == "unknown" else "foreign"
    return _region_result(region=region, norm=norm, matched_rule=matched_rule,
                          special=False, reason=reason, color=None)



# ──────────────────────────────────────────────────────────────
# 地区判定与类别提示
# ──────────────────────────────────────────────────────────────
def _resolve_hint(hint: str | None) -> str | None:
    """规范化 hint；非法值抛 ValueError，None/"auto"/"" → None。"""
    if hint is None:
        return None
    if not isinstance(hint, str):
        raise ValueError(f"hint 必须为字符串或 None，实际为 {type(hint).__name__}")
    h = hint.strip().lower()
    if h in ("", "auto"):
        return None
    allowed = _BASE_HINTS | (set(REGION_SPECS) - {"mainland", "hongkong", "macau", "foreign", "unknown"})
    if h not in allowed:
        raise ValueError(f"不支持的 hint: {hint!r}；可选值: {sorted(allowed)}")
    return h


def _plate_type_for(
    region: str,
    supported: bool,
    special: bool,
    norm: str,
    color: str | None,
    spec: RegionSpec,
) -> str:
    """根据地区/长度/颜色推断展示用类别名（plate_type 与 plate_type_cn 同值）。"""
    if region == "mainland":
        if special:
            return "特殊车牌"
        n = len(norm)
        if n == 8:
            # 8 位按新能源处理；颜色可靠且为绿 → 新能源绿牌；否则按长度兜底
            return "新能源绿牌" if color == "green" else "8 位新能源车牌"
        if n == 7:
            mapping = {
                "blue": "蓝牌",
                "yellow": "黄牌",
                "green": "绿牌",
                "white": "白牌",
                "black": "黑牌",
            }
            return mapping.get(color or "", "7 位普通车牌")
        return PLATE_TYPE_UNKNOWN
    if region == "hongkong":
        return "香港车牌"
    if region == "macau":
        return "澳门车牌"
    if region == "foreign":
        return "外国车牌"
    if region == "unknown":
        return PLATE_TYPE_UNKNOWN
    name = spec.name_cn
    return name if name.endswith("车牌") else f"{name}车牌"


def _region_result(
    *,
    region: str,
    norm: str,
    matched_rule: str | None,
    special: bool,
    reason: str,
    color: str | None,
) -> dict:
    """组装 classify_region 的返回 dict（统一 supported/plate_type 计算）。"""
    spec = get_region_spec(region)
    supported = bool(spec.supported and region == "mainland" and not special)
    plate_type = _plate_type_for(region, supported, special, norm, color, spec)
    return {
        "region": region,
        "region_name": spec.name_cn,
        "plate_type": plate_type,
        "plate_type_cn": plate_type,
        "supported": supported,
        "reason": reason,
        "normalized_text": norm,
        "matched_rule": matched_rule,
    }


def _classify_mainland_auto(norm: str) -> tuple[str | None, bool, str]:
    """自动判定中国大陆文本：返回 (matched_rule, special, reason)。"""
    if _is_special_text(norm):
        return "mainland_special", True, _SPECIAL_REASON
    if _NEV_RE.fullmatch(norm):
        return "mainland_nev_8", False, "符合中国大陆 8 位新能源号牌格式（D/F 标识位于第 3 位或末位）"
    if _NORMAL_RE.fullmatch(norm):
        return "mainland_normal_7", False, "符合中国大陆 7 位普通号牌格式（省简称+字母+5 位字母数字）"
    if _NEV_LOOSE_RE.fullmatch(norm):
        return (
            "mainland_8_invalid_nev_suffix",
            False,
            "以省级简称开头、长度 8 位，但第 3 位与末位均非 D/F，不符合新能源号牌规则",
        )
    n = len(norm)
    if n in (7, 8):
        bad = "、".join(f"'{ch}'" for ch in sorted({ch for _, ch, _ in _mainland_position_violations(norm)}))
        detail = f"：{bad}" if bad else ""
        return "mainland_invalid_chars", False, f"以省级简称开头，但含非法字符（字符集/位置不符）{detail}"
    return (
        "mainland_length_invalid",
        False,
        f"以省级简称开头，但长度 {n} 位不符合中国大陆号牌 7 位/8 位规则",
    )


def classify_region(
    text: str | None,
    hint: str | None = None,
    plate_bgr: np.ndarray | None = None,
    intl_supported: bool = False,
    *,
    plate_color_info: dict | None = None,
) -> dict:
    """判定车牌地区、是否受支持与展示类别。

    参数
    ----
    text : str | None
        识别文本（可含空格/连字符；内部先 ``normalize_text``）。
    hint : str | None
        None/"auto" 自动判定；"mainland"/"hongkong"/"macau"/"foreign" 强制地区；
        "hk_macau" 港澳混合提示；或已注册的自定义地区 key。非法 hint 抛 ``ValueError``。
    plate_bgr : np.ndarray | None
        矫正后车牌图；仅中国大陆文本时用于 ``classify_plate_color`` 推断蓝/黄/绿/白/黑牌。

    返回
    ----
    {"region","region_name","plate_type","plate_type_cn","supported","reason",
     "normalized_text","matched_rule"}
    - ``supported``：仅中国大陆且非特殊车牌为 True；
    - ``plate_type`` 与 ``plate_type_cn`` 同值（中文展示名，见契约 §2）；
    - 空文本一律返回 ``region="unknown"``、``supported=False``（不猜地区，避免误导）。
    """
    if text is not None and not isinstance(text, str):
        raise TypeError(f"text 必须为 str 或 None，实际为 {type(text).__name__}")
    hint_key = _resolve_hint(hint)
    norm = normalize_text(text)

    def _finalize(result: dict) -> dict:
        if intl_supported and result.get("region") in ("hongkong", "macau", "foreign"):
            result = dict(result)
            result["supported"] = True
            if result.get("reason"):
                result["reason"] = str(result["reason"]).replace("待扩展", "已由非大陆识别模型支持")
        return result

    # 1) 空文本：统一 unknown（无论 hint）
    if not norm:
        return _region_result(
            region="unknown",
            norm=norm,
            matched_rule="unknown_empty",
            special=False,
            reason="识别文本为空，无法判定地区",
            color=None,
        )

    def _finish_mainland(matched_rule: str, special: bool, reason: str) -> dict:
        color = None
        if not special:
            if isinstance(plate_color_info, dict):
                color = plate_color_info.get("color")
            elif plate_bgr is not None:
                color = classify_plate_color(plate_bgr).get("color")
        return _region_result(
            region="mainland",
            norm=norm,
            matched_rule=matched_rule,
            special=special,
            reason=reason,
            color=color,
        )

    # 2) 显式强制地区 hint
    if hint_key in ("mainland", "hongkong", "macau", "foreign"):
        if hint_key == "mainland":
            rule, special, reason = _classify_mainland_auto(norm)
            return _finish_mainland(f"hint:mainland/{rule}", special, reason)
        spec = get_region_spec(hint_key)
        color = None
        if hint_key == "hongkong":
            reason = (
                "提示为香港车牌；当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，香港车牌格式未在训练域内，待扩展"
            )
        elif hint_key == "macau":
            reason = (
                "提示为澳门车牌；当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，澳门车牌格式未在训练域内，待扩展"
            )
        else:
            reason = "提示为外国车牌；当前仅支持中国大陆车牌，外国车牌待扩展"
        return _finalize(_region_result(
            region=hint_key,
            norm=norm,
            matched_rule=f"hint:{hint_key}",
            special=False,
            reason=reason,
            color=color,
        ))

    # 3) 自动判定 / hk_macau / 自定义地区
    if norm[0] in MAINLAND_PROVINCES:
        rule, special, reason = _classify_mainland_auto(norm)
        return _finish_mainland(rule, special, reason)

    if _is_special_text(norm):
        # 使/领/WJ/警/学/挂/港/澳/试/超 开头：中国大陆特殊车牌（字符集外，待扩展）
        return _finish_mainland("mainland_special", True, _SPECIAL_REASON)

    if _MACAU_RE.fullmatch(norm):
        return _finalize(_region_result(
            region="macau",
            norm=norm,
            matched_rule="macau_m_prefix",
            special=False,
            reason=(
                "符合澳门车牌格式（M+字母+4 位数字，如 MP2622）；当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，"
                "澳门车牌格式未在训练域内，待扩展"
            ),
            color=None,
        ))

    if _HK_RE.fullmatch(norm):
        return _finalize(_region_result(
            region="hongkong",
            norm=norm,
            matched_rule="hongkong",
            special=False,
            reason=(
                "符合香港车牌格式（1–2 位字母+1–4 位数字，如 AB1234）；当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，"
                "香港车牌格式未在训练域内，待扩展"
            ),
            color=None,
        ))

    if hint_key is not None:
        # hk_macau 或自定义地区 hint：未命中已内置规则 → 自定义地区 / 外国
        if hint_key == "hk_macau":
            return _finalize(_region_result(
                region="foreign",
                norm=norm,
                matched_rule="foreign_unsupported_format",
                special=False,
                reason="提示为港澳车牌，但文本不符合香港/澳门/中国大陆号牌格式，按外国车牌处理；待扩展",
                color=None,
            ))
        return _finalize(_region_result(
            region=hint_key,
            norm=norm,
            matched_rule=f"hint:{hint_key}",
            special=False,
            reason=f"按提示归为{get_region_spec(hint_key).name_cn}；该地区规则由注册的 RegionSpec 定义",
            color=None,
        ))

    return _finalize(_region_result(
        region="foreign",
        norm=norm,
        matched_rule="foreign_unsupported_format",
        special=False,
        reason="不符合中国大陆/香港/澳门号牌格式，按外国车牌处理；当前仅支持中国大陆车牌，待扩展",
        color=None,
    ))


def hint_from_category(cat_code: str | None, sub_name: str | None = None) -> str | None:
    """由数据集类别编码（C1–C7 / P1–P4）与子类名给出地区提示 hint。

    映射（契约 §3.6）：
    - C1–C6、P1–P2 → "mainland"
    - P3 → 按 sub_name：含「澳门」→ "macau"；含「香港」→ "hongkong"；两者/无法判断 → "hk_macau"
    - P4 → "foreign"
    - C7 → 按 sub_name：含「香港」→ "hongkong"；含「澳门」→ "macau"；含「外国」→ "foreign"；
      否则 "auto"
    - 未知类别 → None
    """
    if cat_code is None:
        return None
    code = str(cat_code).strip().upper()
    sub = str(sub_name or "")
    has_hk = "香港" in sub or "HK" in sub.upper()
    has_mo = "澳门" in sub or "澳門" in sub or "MACAU" in sub.upper()
    if code in {"C1", "C2", "C3", "C4", "C5", "C6", "P1", "P2"}:
        return "mainland"
    if code == "P3":
        if has_hk and has_mo:
            return "hk_macau"
        if has_mo:
            return "macau"
        if has_hk:
            return "hongkong"
        return "hk_macau"
    if code == "P4":
        return "foreign"
    if code == "C7":
        if has_hk and has_mo:
            return "auto"
        if has_hk:
            return "hongkong"
        if has_mo:
            return "macau"
        if "外国" in sub or "FOREIGN" in sub.upper():
            return "foreign"
        return "auto"
    return None
