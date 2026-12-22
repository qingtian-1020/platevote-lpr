# 车牌识别项目数据集

按“300 张车辆照片 + 100 张车牌照片”的配额收集、筛选并统一划分，已按车辆来源去重、整组划分，避免同一辆车的近似照片跨开发集与盲测集。

- 车辆照片：300 张 → 开发测试 210 张 + 独立测试 90 张（70% / 30%）
- 车牌照片：100 张 → 开发测试 70 张 + 最终盲测 30 张（70% / 30%）
- 总计 400 张，约 101 MB，全部为 JPG

## 1. 目录结构

```
dataset/
├── vehicles/
│   ├── dev/        车辆照片 · 开发测试（210）
│   └── test/       车辆照片 · 独立测试（90）
├── plates/
│   ├── dev/        车牌照片 · 开发测试（70）
│   └── blind/      车牌照片 · 最终盲测（30）
├── manifest.csv    400 条清单（UTF-8 with BOM，可直接用 Excel 打开）
├── manifest.json   同上，JSON 版（含完整字段）
├── splits.json     按车辆/车牌与划分侧列出的编号集合
├── 数据集清单.xlsx  总览、车辆清单、车牌清单、配额校验、来源与分组、说明与局限
├── preview_vehicles.jpg  车辆照片抽样预览
├── preview_plates.jpg    车牌照片抽样预览
└── README.md       本文件
```

文件命名：车辆 `v001_c1_normal.jpg` … `v300_c7_hkmacao_foreign.jpg`；车牌 `p001_p1_blue.jpg` … `p100_p5_blur_reflect_angle.jpg`。编号与类别一一对应，完整元数据见 `manifest.csv`。

## 2. 配额与划分对照

### 2.1 车辆照片（300）

| 代码 | 场景类别 | 目标 | 开发测试 | 独立测试 | 实际来源构成 |
|---|---|---|---:|---:|---|
| C1 | 正常光照、正面 | 50 | 35 | 15 | CCPD-Base 50 |
| C2 | 不同角度、倾斜 | 50 | 35 | 15 | CCPD-Tilt 25 + CCPD-Rotate 25 |
| C3 | 夜间、暗光 | 40 | 28 | 12 | CCPD-DB 20 + adverse_lpr Night 17 + 澳门夜间雨街 3 |
| C4 | 雨天、雾天 | 40 | 28 | 12 | adverse_lpr Foggy 22 + DAWN 雨天 12 + DAWN 雾天 6 |
| C5 | 模糊、远距离 | 40 | 28 | 12 | CCPD-Blur 20 + CCPD-FN 远距离小牌 20 |
| C6 | 遮挡、反光 | 30 | 21 | 9 | CCPD-Challenge 30 |
| C7 | 粤港澳及外国车辆 | 50 | 35 | 15 | 香港视频帧 8 + 澳门车辆 11 + 外国车辆 31 |
| | **合计** | **300** | **210** | **90** | |

### 2.2 车牌照片（100）

| 代码 | 车牌类别 | 目标 | 开发测试 | 最终盲测 | 实际来源构成 |
|---|---|---|---:|---:|---|
| P1 | 大陆蓝牌 | 30 | 21 | 9 | CCPD-Base 蓝牌裁剪 30 |
| P2 | 大陆绿牌 | 20 | 14 | 6 | CCPD-Green 绿牌裁剪 20 |
| P3 | 香港、澳门车牌 | 20 | 14 | 6 | 香港车牌裁剪 8 + 澳门车牌裁剪 12 |
| P4 | 外国车牌 | 20 | 14 | 6 | andrewmvd VOC 框裁剪 20 |
| P5 | 模糊、反光、特殊角度 | 10 | 7 | 3 | CCPD-Blur 4 + CCPD-Challenge 3 + CCPD-Rotate 3 |
| | **合计** | **100** | **70** | **30** | |

## 3. 数据来源与许可

| 来源（清单中的 `source`） | 数据集 | 许可 | 用途 |
|---|---|---|---|
| CCPD | Kaggle 镜像 `zenitsu09/ccpd-subset-30k`（CCPD 官方 MIT） | MIT | 车辆 190、车牌 60 |
| adverse | Kaggle `yusufmorsi/adverse-condition-image-restoration-for-lpr` | MIT | 雾天 22、夜间 17（车辆） |
| DAWN | Kaggle `shuvoalok/dawn-dataset` | CC BY-NC-SA 4.0（仅非商用） | 雨天 12、雾天 6（车辆） |
| HK | Kaggle `muhammadomairphd/hong-kong-cars-license-plates` | CC0 | 香港视频帧 8、车牌裁剪 8 |
| Macau | Roboflow `macaocarplaterecognitiontraining/macau_license_plate_allimages` 与 `trial-gdyuh/0731macaucarplates` | CC BY 4.0 | 澳门车辆 14、车牌裁剪 12 |
| AMVD | Kaggle `andrewmvd/car-plate-detection` | CC0 | 外国车辆 31、外国车牌裁剪 20 |

> 仅 DAWN 为非商用许可（CC BY-NC-SA 4.0），如项目涉及商业发布请替换该类 18 张；其余来源为 MIT / CC0 / CC BY 4.0，使用时请保留来源与许可说明。

## 4. 划分与去重规则

1. **来源组（`group_id`）**：同一辆车 / 同一段视频 / 同一底图 / 同一 CCPD 车牌号视为同一来源组，整组只能进入同一侧。
   - CCPD：`ccpd:<车牌号>`（如 `ccpd:皖AM195A`），250 条 CCPD 样本的车牌号互不重复，均为独立组；
   - adverse：`adverse:<去扩展名底图名>`，同一底图的 Foggy/Night/Motion 版本只取一种；
   - DAWN：`dawn:<图像名>`；
   - 香港视频：`hk:video_hk_cars`，8 帧车辆照片 + 8 张车牌裁剪全部归入同一组；
   - 澳门：`rf:<原图编号>`，同一张原图的车辆照片与车牌裁剪同组；
   - andrewmvd：`amvd:<文件名>`，已用 OCR + 人工核对按车牌去重，每辆车只保留 1 张。
2. **跨集合关联**：同一辆车同时出现在车辆集与车牌集时（共 13 组：香港视频组 + 澳门 12 组），整组同侧：
   - 香港组（8 车 + 8 牌）：全部在**开发测试**侧；
   - 澳门测试侧 6 组：`rf:04`（v283/p052）、`rf:06`（v284/p053）、`rf:13`（v287/p055）、`rf:16`（v289/p057）、`rf:18`（v290/p058）、`rf:23`（v140/p062）；
   - 其余澳门组（`rf:03/12/14/19/20/21`）：开发测试侧。
3. **配额内的测试侧抽样**：在满足组约束的前提下，各类别按 30% 比例随机（固定随机种子）抽取测试侧样本，逐类数量见 `数据集清单.xlsx` 的“配额与划分”表（校验列全部为 OK）。

## 5. 清单字段说明

`manifest.csv` / `manifest.json` 每条记录字段：

| 字段 | 说明 |
|---|---|
| `id` | 数据集内编号（v001–v300 / p001–p100） |
| `type` | 车辆照片 / 车牌照片 |
| `filename` / `rel_path` | 文件名与相对路径（相对 `dataset/`） |
| `split` / `side` | 划分：开发测试 / 独立测试 / 最终盲测；侧：dev / test |
| `cat_code` / `cat_name` | 类别代码（C1–C7 / P1–P5）与类别名称 |
| `sub_name` | 细分场景（如 CCPD-Tilt、DAWN 雨天、香港车牌裁剪等） |
| `source` / `source_name` | 来源代码与完整来源名称 |
| `source_detail` | 原始文件名 / zip 内路径 / 视频时间点 / 裁剪框 |
| `group_id` | 来源组 ID（划分一致性依据） |
| `plate_text` | 已知车牌号（CCPD 解码、港澳人工辨读；外国车牌仅供参考） |
| `plate_bbox` | 车辆照片：车牌框 `x1,y1,x2,y2`（CCPD、andrewmvd 有）；车牌照片：原图中的裁剪框 |
| `width` / `height` | 输出图片分辨率 |
| `note` | 备注（子集、裁剪方式、局限等） |

`splits.json` 结构：`{"vehicles": {"dev": [...], "test": [...]}, "plates": {"dev": [...], "blind": [...]}}`。

## 6. 已知局限（如实说明）

- **CCPD 以安徽“皖”牌为主（224/250）**，另有浙 6、鲁 3、闽 3、苏 3、沪 2 及陕/渝/晋/川/粤/津/冀/豫/黑各 1（粤牌仅 `v096 粤S1190U` 一张）；粤港澳样本主要由香港视频与澳门 Roboflow 项目单独补充，CCPD 不能替代粤牌多样性。
- **CCPD-Weather 以雪天为主**，真实雨天样本改用 DAWN `rain_storm` 12 张；adverse_lpr 的雾/夜为合成失真版本，且同一底图仅取一种版本。
- **香港样本**仅来自一段 56.9 秒街景视频：8 帧车辆照片与 8 张车牌裁剪共享同一来源组；其中 `GIBEON` 车牌裁剪仅 75×23 px，分辨率偏低。
- **澳门样本**中 `MP-26-22`（p061，与车辆 v138 同帧）与 `MP-86-57`（p062，与车辆 v140 同帧）来自夜间行车记录仪帧，较模糊且带画面叠字；澳门夜间街景 3 张（v138–v140）左下角带来源水印。
- **andrewmvd** 原图多为 400 px 宽、压缩明显；已按车牌去重，每车仅 1 张；其 `plate_text` 仅为人工辨读记录，未作为可靠标注。
- **分辨率不一致**：adverse_lpr 最高（最大宽 5712 px），andrewmvd 多为 400 px，港澳裁剪最小 75×23 px；建议在训练/评测前统一缩放策略，并保留原始尺寸记录。
- **标注可用性**：CCPD 车辆照片有可靠车牌号 + 车牌框；andrewmvd 车辆照片有 VOC 车牌框；其余车辆照片（adverse、DAWN、港澳）无车牌框标注（DAWN 仅有车辆框）；车牌照片均为裁剪图，车牌号以 CCPD 解码与人工辨读为准。

## 7. 复现与扩展

- 原始下载包与中间文件在 `_work/`（`ccpd_subset_30k.zip`、`adverse_lpr.zip`、`dawn.zip`、`hk_plates.zip`、`andrewmvd/`、`roboflow/orig/`、`crops/` 等）。
- 构建脚本：`_work/build_dataset.py`（选取、去重、划分、复制与清单生成）、`_work/make_xlsx.py`（生成 `数据集清单.xlsx`）。
- 如需扩充：优先补真实雨天/雾天、粤牌、更多港澳车辆与车牌，并沿用 `group_id` 整组划分规则。
