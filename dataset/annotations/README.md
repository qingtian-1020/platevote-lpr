# dataset/annotations/ — 标注产物说明（task-2）

本目录由 `scripts/prepare_dataset.py` 生成，**不是源数据集自带**（源目录 `D:\workbuddyhuancun\车牌识别\dataset` 只读，未做任何修改）。

| 文件 | 内容 |
|---|---|
| `ground_truth.csv` | 400 行统一真值/元数据表（UTF-8 无 BOM，33 列），一行对应一张图片（v001–v300 在前，p001–p100 在后）。**所有下游实验/评测请以本表为准**，不要各自重新解析 manifest。 |
| `dataset_stats.json` | 全量统计与校验记录（配额、交叉表、尺寸、标签、bbox、CCPD 解码、splits、分组、xlsx 核对、40 项检查、子集摘要 `subsets`）。 |
| `README.md` | 本说明：字段字典、标签判定规则、bbox 坐标系、使用方式。 |

配套文档：`docs/dataset_analysis.md`（分析报告与实验数据使用建议）。

复现（`--copy skip` 只重新生成标注，不重新复制；默认 `--copy auto` 幂等补齐/修复副本）：

```bash
python scripts/prepare_dataset.py --src "D:/workbuddyhuancun/车牌识别/dataset" --dst dataset
python scripts/prepare_dataset.py --src "D:/workbuddyhuancun/车牌识别/dataset" --dst dataset --copy skip
```

本次生成记录：`ground_truth.csv` SHA-256 = `9a51e631987d281c06f355f6ab35a985fbb54acc0a4c70b0db3bd67dfaa57b34`，400 行 × 33 列，40/40 校验项 PASS。

> **修订说明（2026-12-24 人工复核）**：① 逐张放大核对原图后更正 6 条车牌文本误读：`v251` `MH01AY8866→MH01AV8866`、`v256` `DL1N4266→DL1N4268`、`v260` `BAD0000→闽AD00008`、`v265` `KA02A6578→KA02A6579`、`p063` `GJ8335→GT8335`、`p087` `MNN4306→MMN306`（更正值在 `scripts/prepare_dataset.py` 的 `TEXT_CORRECTIONS`，`note` 列追加了更正记录）。② 67 条 `label_level=none`（看不清 / 无号牌 / 非目标车牌）的 `plate_text_raw`/`plate_text_norm`/`plate_text` 统一记为 **`无效`**（`INVALID_TEXT`）；其 `label_level`/`label_scope` 仍为 `none`，**不参与任何准确率分母**，下游按 `label_scope`/`label_level` 过滤即可。标签分层计数不变（reliable 282 / weak 51 / none 67）。

---

## 1. 先看结论（数字速查）

| 维度 | 全部 | 车辆照片 vehicles | 车牌照片 plates |
|---|---|---|---|
| 样本数 | 400 | 300（dev 210 / test 90） | 100（dev 70 / blind 30） |
| `label_level=reliable` | 282 | 202（dev 139 / test 63） | 80（dev 56 / blind 24） |
| ├ 其中 `label_scope=mainland_truth`（CCPD） | 250 | 190（dev 133 / test 57） | 60（dev 42 / blind 18） |
| ├ 其中 `label_scope=hk_macau_truth`（人工辨读） | 32 | 12（dev 6 / test 6） | 20（dev 14 / blind 6） |
| └ 其中 `label_level=weak`（AMVD 参考文本，不可作准确率真值） | 51 | 31（dev 21 / test 10） | 20（dev 14 / blind 6） |
| `label_level=none`（无文本） | 67 | 67（dev 50 / test 17） | 0 |
| `has_bbox=1` | 321 | 221（`bbox_space=image`，检测可用） | 100（裁剪/原图框，见 §4） |
| 可靠整牌真值（`label_level=reliable`） | 282（250 大陆 + 32 港澳） | 202 | 80 |
| 可靠字符总数（`plate_text_norm` 字符数） | 大陆 1770 + 港澳 190 | 1330 + 72 | 440 + 118 |
| 严格子集（`reliable` 且无 `gt_caveat`） | 277（250 大陆 + 27 港澳） | 200 | 77 |

**三句话规则**：

1. **大陆整牌/字符准确率**：只统计 `label_scope == 'mainland_truth'`（CCPD 250 行：车辆 190 + 车牌 60），用 `plate_text_norm` 比对。分母 = 该子集内实际跑完的样本数；失败计错（整牌=错，字符错误数=`len(gt_norm)`）。
2. **港澳不报 LPRNet 准确率**：`label_scope == 'hk_macau_truth'`（32 行）只用于"待扩展标记率 / 地区判定 / 格式校验 / 输出样例 / 人工修正演示"；如坚持报字符比对，只能标"探索性，不计入准确率"。
3. **外国/弱标签不报准确率**：`label_scope == 'foreign_reference'`（AMVD 51 行，`label_level=weak`）文本仅为"人工辨读约…"参考；其中 31 张车辆图 bbox 可用于检测召回/精确率（与文本无关），P4 20 张裁剪图不可做检测。

> **标注噪声备注（2026-12-22 复核；2026-12-24 已更正文本）**：`v260`（AMVD 外国车辆，C7）图中实为中国绿牌车「闽A·D00008」，原参考文本 `BA-D0000` 为误读，现已更正为 `闽A·D00008` / `闽AD00008`；仍按 `weak`/`foreign_reference` 保留、不计准确率分母，`gt_caveat` 记 `foreign_class_mislabeled_cn_green`。C7 自动模式若出现 success（如 `皖AD00008`），应按 GT 噪声解释，不能当作识别正确。

---

## 2. 字段字典（33 列）

| 列 | 含义 | 取值 / 说明 |
|---|---|---|
| `id` | 样本编号 | `v001`–`v300`（车辆）、`p001`–`p100`（车牌），与文件名前缀一致 |
| `type` | 样本类型 | `车辆照片` / `车牌照片` |
| `filename` | 文件名 | 与磁盘一致 |
| `rel_path` | 相对 `dataset/` 的路径 | `vehicles/dev/...`、`vehicles/test/...`、`plates/dev/...`、`plates/blind/...`（**盲测车牌目录是 `plates/blind`，但 `side=test`**，见 §5） |
| `split` | 划分（中文，manifest 原值） | `开发测试` / `独立测试` / `最终盲测` |
| `side` | manifest 的侧别（原值） | `dev` / `test`；**车牌最终盲测的 30 行也是 `side=test`** |
| `eval_split` | **推荐使用的规范划分** | `dev` / `test` / `blind`：车辆 dev/test；车牌 dev/blind（由 `split` 推导，与 `splits.json` 的键一致） |
| `cat_code` | 场景/车牌类别 | 车辆 `C1`–`C7`；车牌 `P1`–`P5` |
| `cat_name` | 类别中文名 | 见 `docs/dataset_analysis.md` §1 |
| `sub_name` | 细分场景 | 如 `CCPD-Base 蓝牌`、`CCPD-DB 极暗光`、`澳门夜间雨街（行车记录仪）` |
| `source` | 来源数据集 | `CCPD` / `adverse` / `DAWN` / `HK` / `Macau` / `AMVD` |
| `source_name` | 来源全称（含许可） | 与 manifest 一致 |
| `group_id` | 来源组 ID（防泄漏） | 373 组；12 个澳门"车+牌"配对组（`rf:xx`，2 行）；1 个香港组（`hk`，16 行）；其余 360 组单条 |
| `plate_text_raw` | 原始文本（保留连字符/空格） | CCPD 解码文本（如 `皖AM195A`）；港澳 `MP-26-22`、`GT 8335`；`p062` 为 `MP-86-57 (ZM 6134)`；AMVD 为参考文本（如 `MH01AV8866`、`闽A·D00008`）；无有效车牌文本时记为 `无效` |
| `plate_text_norm` | **规范化文本（评测用）** | 转大写、去空格与连字符；`p062` 只取主牌 `MP8657`；港澳如 `MP2622`、`GT8335`；`GIBEON` 保持 6 字母；无有效车牌文本（`label_level=none`，67 行）统一记为 `无效`（占位，不参与评测） |
| `plate_text_alt` | 副牌（仅 `p062`） | `ZM6134`（双牌下方副牌；**不纳入主牌整牌比对**），其余为空 |
| `label_level` | 标签可靠等级 | `reliable` / `weak` / `none`（判定规则见 §3） |
| `label_basis` | 判定依据 | `ccpd_filename_decode`(250) / `manual_reading_macau`(20) / `manual_reading_macau_night`(4) / `manual_reading_hk`(7) / `manual_reading_hk_lowres`(1) / `reference_text_amvd`(51) / `no_text`(67) |
| `label_scope` | 评测用途域 | `mainland_truth`(250) / `hk_macau_truth`(32) / `foreign_reference`(51) / `none`(67) |
| `gt_caveat` | 真值注意事项（分号分隔） | 仅 6 行非空：5 条 `reliable`（`v138`、`v140`、`p061`、`p062`、`p068`）+ 1 条 `weak` 标注噪声（`v260`，2026-12-22 复核），见 §3；`gt_caveat == ''` 为严格子集（277；`v260` 是 weak，本就不在严格子集内） |
| `has_bbox` | 是否有标注框 | `1` / `0`（321 行有框；79 行无框） |
| `bbox_x1`,`bbox_y1`,`bbox_x2`,`bbox_y2` | 框坐标（左上/右下，单位像素） | 坐标系由 `bbox_space` 决定；无框时为空字符串 |
| `bbox_space` | 框坐标系 | `image`=车辆原图坐标（221 行，检测 GT 用）；`source_frame_crop_1.20x`=P1/P2/P5 原图坐标（60 行，裁剪前原图 720×1160）；`crop_rect`=P3 裁剪框（20 行，等于裁剪图尺寸）；`source_frame_crop_1.24x`=P4 原图坐标（20 行）；无框为 `''` |
| `bbox_check` | 框校验结果 | `ok`(318) / `ok_edge_clipped`(3：`p071`、`p077`、`p079`，P4 外扩框贴到原图边界被截断) / `no_bbox`(79) |
| `bbox_corners` | CCPD 四角点（原帧坐标） | 仅 CCPD 250 行非空；格式 `x,y;x,y;x,y;x,y`（通常依次为右下、左下、左上、右上；旋转样本视觉上下翻转，原样保留）；**车牌裁剪图的角点也是原帧坐标，不在裁剪图内**；非 CCPD 为空 |
| `width`,`height` | 实测宽高（Pillow 全量解码） | 400/400 与 manifest 一致；GT 中为实测值 |
| `note` | 备注（manifest 原值 + 修订追加） | 含 AMVD 参考文本、人工辨读说明、原图尺寸/裁剪说明等；经人工复核更正的行（6 条）和 `none` 行（67 条）在末尾追加了修订记录 |
| `plate_text` | **兼容别名** | 与 manifest `plate_text` 一致（AMVD 行为空；港澳/CCPD 同 `plate_text_raw`）；例外：6 条人工更正行写更正后的 `plate_text_raw`，67 条 `none` 行写 `无效` |
| `bbox` | **兼容别名** | 与 manifest `plate_bbox` 相同，格式 `x1,y1,x2,y2`（字符串）；无框为空 |

> 说明：`plate_text_raw`/`plate_text_norm` 与 `plate_text` 的区别主要在 AMVD 行（前者有参考文本、后者为空；`v260` 经更正后 `plate_text` 也写更正文本）。下游若按 `label_level` 过滤，用 `plate_text_raw` 或 `plate_text_norm` 都能拿到参考文本；若按 `manifest.plate_text` 旧逻辑，AMVD 为空是预期行为。`label_level=none` 行的文本为占位符「无效」，**不是**可用于比对的真值。

---

## 3. `label_level` / `label_scope` 判定规则

判定在 `scripts/prepare_dataset.py` 的 `label_of()` 中实现，逐条可审计：

| 条件 | `label_level` | `label_basis` | `label_scope` | `plate_text_raw` |
|---|---|---|---|---|
| `source == CCPD`（车辆 190 + 车牌 60） | `reliable` | `ccpd_filename_decode` | `mainland_truth` | 文件名解码文本（已与 manifest 250/250 核对一致） |
| `source == Macau` 且 `plate_text` 非空（车辆 12 + 车牌 12） | `reliable` | 夜间 4 行为 `manual_reading_macau_night`，其余 `manual_reading_macau` | `hk_macau_truth` | manifest `plate_text` 原值（含连字符） |
| `source == HK` 且为**车牌照片**且 `plate_text` 非空（8 行） | `reliable` | `manual_reading_hk`（`p068` 为 `manual_reading_hk_lowres`） | `hk_macau_truth` | manifest `plate_text` 原值（如 `GT 8335`；`p063` 已更正） |
| `source == AMVD` 且备注可解析出"人工辨读车牌约 X"（51 行） | `weak` | `reference_text_amvd` | `foreign_reference` | 提取出的参考文本（6 条人工更正行以 `TEXT_CORRECTIONS` 为准）；manifest `plate_text` 仍为空 |
| 其余（adverse 39、DAWN 18、HK 车辆 8、Macau 无文本 2） | `none` | `no_text` | `none` | `无效`（占位，不参与评测） |

**为什么这样分**：

- **CCPD = 最可靠**：文本来自文件名字符索引解码，且与 `manifest.plate_text` 逐条一致（250/250）；8 位新能源 20 条同样可解码。
- **港澳人工辨读 = 可靠但有 5 条 caveat**：`v138`/`v140`/`p061`/`p062` 来自夜间行车记录仪帧（模糊/叠字/水印，人工辨读置信度较低，且 `v138↔p061`、`v140↔p062` 是同一块牌的车/牌配对）；`p068`（`GIBEON`）仅 75×23 像素且为香港自订牌。主分析可排除这 5 行（用 `gt_caveat == ''` 得严格子集），但无论是否排除都**不进入大陆整牌/字符准确率**。
- **AMVD = 弱标签**：备注是"人工辨读车牌约…"，文本非标注、含非标准格式（如 `MH01AV8866`、`闽AD00008`、`ACETOIL`、`CHIOOSE`、`ORINNIE`、`BSMART2`、`WIW123`、`S32H`），**不能作为准确率真值**；但 bbox 是 VOC 标注框，可作检测真值（与文本无关）。**2026-12-24 人工放大复核已更正 5 条 AMVD 参考文本**（`v251`、`v256`、`v260`、`v265`、`p087`，见文首修订说明）；其中 `v260` 原为中国绿牌车误标为外国类，仍按 `weak`/`foreign_reference` 保留、不计准确率，`gt_caveat` 记 `foreign_class_mislabeled_cn_green`。
- **无文本（文本记「无效」）= 仅流程/异常/耗时**：adverse 39、DAWN 18、HK 车辆 8、Macau `v139`/`v285`。其中 `v138`/`v140`（C3）、`v139` 三张澳门夜间有文本/无文本混合，见 `docs/dataset_analysis.md` §4/§6。这些行的 `plate_text_*` 统一为 `无效`，仅表示"看不清 / 无号牌 / 非目标车牌"，不进入任何准确率或参考一致率统计。

**6 条 caveat 行（5 条 `reliable` + 1 条 `weak` 标注噪声）**：

| id | 类型 | 类别 | 来源 | 文本（raw → norm） | `gt_caveat` |
|---|---|---|---|---|---|
| `v138` | 车辆 | C3 | Macau | `MP-26-22` → `MP2622` | `night_dashcam;low_confidence_manual;paired_plate=p061` |
| `v140` | 车辆 | C3 | Macau | `MP-86-57` → `MP8657` | `night_dashcam;low_confidence_manual;paired_plate=p062` |
| `p061` | 车牌 | P3 | Macau | `MP-26-22` → `MP2622` | `night_blur_overlay;low_confidence_manual;paired_vehicle=v138` |
| `p062` | 车牌 | P3 | Macau | `MP-86-57 (ZM 6134)` → `MP8657`（副牌 `ZM6134`） | `night_dashcam;low_confidence_manual;dual_plate_secondary=ZM6134;paired_vehicle=v140` |
| `p068` | 车牌 | P3 | HK | `GIBEON` → `GIBEON` | `low_res_75x23;self_defined_plate` |
| `v260` | 车辆 | C7 | AMVD | `闽A·D00008` → `闽AD00008`（实为中国绿牌车，原参考文本 `BA-D0000` 已更正） | `foreign_class_mislabeled_cn_green;true_text=闽AD00008;manual_recheck` |

---

## 4. bbox 语义（重要，别把裁剪框当检测 GT）

| `bbox_space` | 行数 | 样本 | 框含义 | 可否作检测召回/精确率 GT |
|---|---|---|---|---|
| `image` | 221 | 车辆：CCPD 190（C1 50、C2 50、C3 20、C5 40、C6 30）+ AMVD 31（C7） | 车辆**原图坐标**中的车牌框（CCPD 段 2 / AMVD VOC 框） | **可以**（用 `has_bbox==1 and bbox_space=='image'`） |
| `source_frame_crop_1.20x` | 60 | P1 30、P2 20、P5 10 | 裁剪前 CCDP 原图（720×1160）坐标下的框；裁剪图 = 框外扩 10%（名义 1.20×） | 不可（裁剪图已无车辆上下文；框不在裁剪图坐标内） |
| `crop_rect` | 20 | P3 20 | 裁剪框本身；**等于裁剪图尺寸**（1.0×），且在原图/配对车辆图范围内 | 不可（不是检测框） |
| `source_frame_crop_1.24x` | 20 | P4 20 | 裁剪前 AMVD 原图坐标下的 VOC 框；裁剪图 = 框外扩 12%（名义 1.24×） | 不可 |
| 无框 | 79 | 车辆：adverse 39、DAWN 18、HK 8、Macau 14（C3 3 + C7 11） | — | 不可（检测指标需排除并单列数量） |

**校验结果**（40 项检查全部 PASS，详见 `dataset_stats.json` 的 `checks`）：

- 车辆 bbox 221/221 在图像范围内、`x2>x1,y2>y1`，无越界/退化；`C1 50 / C2 50 / C3 20 / C5 40 / C6 30 / C7 31`。
- 车牌 bbox 100/100 有效：P1/P2/P5 裁剪倍率实测 w 1.195–1.209、h 1.190–1.211（名义 1.20×，4 张因取整差 1px）；P4 为 1.114–1.267，其中 `p071`（h 1.154）、`p077`（w 1.114）、`p079`（w 1.176）因外扩框贴到原图边界被截断，标 `ok_edge_clipped`，其余 ≥1.20；P3 严格 1.0。
- CCPD 四角点：全部落在原帧内（车辆图 720×1160；裁剪图角点也在原帧坐标系，落在外属正常）。**四角点仅作参考/可选四边形 IoU**；检测 GT 请用 `bbox_x1..y2`。
- CCPD 的 `bbox` 与四角点 minmax 关系：170/250 完全一致；80 行不一致（全部是 `CCPD-Base` 50 + `CCPD-Base 蓝牌` 30），其中 78 行至少一个角点在框外（x 方向最大偏差 41px、y 方向 20px），2 行框略大于角点范围；`Tilt/Rotate/DB/Blur/FN/Challenge/Green` 均完全一致。**不要用四角点反推 bbox 做检测 GT**。

---

## 5. 划分与目录：最容易踩的坑

- `splits.json` 的键是 `vehicles.dev / vehicles.test / plates.dev / plates.blind`；`plates.blind` 30 张在 `manifest.csv` 中 **`side='test'`、`split='最终盲测'`、目录 `plates/blind/`**。`eval_split` 列已统一为 `dev/test/blind`。
- 因此下游**不要**用 `side == 'blind'` 过滤（0 行）；用 `eval_split == 'blind'` 或 `splits.json['plates']['blind']`。
- 分组无泄漏：373 组（360 单条 + 12 个澳门车/牌配对 2 行组 + 1 个香港组 16 行），**无跨 dev/test 的组**；同一规范化车牌号不跨侧（12 个澳门车牌只在同侧的车/牌配对中出现 2 次）。
- 源集 407 文件（400 图 + 7 文件）= 106,736,339 字节，副本逐文件 SHA-256 407/407 一致，无重复内容文件，无未预期额外文件（`dataset/annotations/` 为本脚本生成物，不计入副本比对）。

---

## 6. 常用筛选片段（Python / pandas）

```python
import pandas as pd
gt = pd.read_csv("dataset/annotations/ground_truth.csv", dtype=str, keep_default_na=False)

# 1) 大陆整牌/字符准确率全集（denominator 明示）
main = gt[gt.label_scope == "mainland_truth"]            # 250 = 车辆190 + 车牌60
main_dev, main_test = main[main.eval_split == "dev"], main[main.eval_split == "test"]
main_blind = main[main.eval_split == "blind"]            # 18（P1 9 + P2 6 + P5 3）

# 2) 检测指标：车辆 + 原图坐标 bbox
det = gt[(gt.type == "车辆照片") & (gt.has_bbox == "1") & (gt.bbox_space == "image")]  # 221 = CCPD190 + AMVD31
det_ccpd, det_amvd = det[det.source == "CCPD"], det[det.source == "AMVD"]              # 190 / 31

# 3) 严格真值（reliable 且无 caveat；实际排除 5 条 reliable caveat，v260 为 weak 不在其中）
strict = gt[(gt.label_level == "reliable") & (gt.gt_caveat == "")]                     # 277

# 4) 港澳框架演示（不进 LPRNet 准确率）
hkm = gt[gt.label_scope == "hk_macau_truth"]                                         # 32 = 车辆12 + 车牌20
hkm_strict = hkm[hkm.gt_caveat == ""]                                                # 27

# 5) 无文本/弱参考（只报流程、质量、耗时、输出样例）
none_ = gt[gt.label_level == "none"]                                                 # 67
weak = gt[gt.label_level == "weak"]                                                  # 51（AMVD，检测可用 31）

# 6) 12 项实验对应子集：dataset_stats.json -> subsets（如 exp01_C1_P1、exp08_P3_C7_hk_macau）
```

---

## 7. 重新生成与校验

```bash
# 全量：复制（幂等）+ 407 文件哈希 + 400 图完整解码 + manifest/splits/xlsx 核对 + 生成两个文件
python scripts/prepare_dataset.py --src "D:/workbuddyhuancun/车牌识别/dataset" --dst dataset
# 仅重新生成标注（不复制、不读源）
python scripts/prepare_dataset.py --src "D:/workbuddyhuancun/车牌识别/dataset" --dst dataset --copy skip
```

- 退出码：0 = 40 项检查全部 PASS；1 = 有 FAIL；2 = 参数/路径错误。
- 依赖：Python 3.8+ 标准库；Pillow（本机系统 Python 3.8.10 的 Pillow 9.2.0，用于完整解码）；openpyxl（3.1.5，用于逐格核对 xlsx）。缺失时脚本自动降级（仅解析文件头 / 仅 zip 校验）并给出 WARN，不会静默通过。
- 实测耗时约 3 秒；对 `dataset/` 幂等（重复运行 `copied=0`、哈希全一致）。
- 本脚本只写 `dataset/`（复制 + `annotations/`）；`--src` 只读。
