# 实验结果关键数字（人类可读摘要）

- 生成时间：2026-12-22 21:25:20
- 数据源：`results/reports/experiment_results.json`（generated_at = **2026-12-22 21:25:18**）
- 优化前基线：`results/reports/baseline_v1/experiment_results.json`（generated_at = 2026-12-22 16:43:55）；优化前后逐项对比见 `results/reports/before_after_optimization.md`（如已生成）。
- 完整报告：`docs/experiment_report.md`；逐实验指标与逐图记录：`results/experiments/expNN/{metrics.json,per_sample.csv}`。
- 口径速记：整牌/字符仅在 `label_scope=mainland_truth` 行计算；`failed` 计错不得剔除；pred 与 GT 同规则 normalize（大写、去空格/连字符）；字符 micro = 1 − Σedit/Σlen(gt)；检测 GT=`bbox`（`has_bbox=1 & bbox_space=image`，221 行），IoU≥0.5 贪心匹配、单 GT/图最高分 TP 其余 FP，主口径 DET_CONF=0.25；C4/C7 无整牌真值、P3/P4 无检测真值，不报识别准确率。

## 1. 总览表（全部实验与子集；整牌/字符仅 `label_scope=mainland_truth`，failed 计错）

> 列说明：**n**=该子集行数；**可评**=其中 `label_scope=mainland_truth` 行数（整牌/字符分母）；**检测**为 GT=`bbox`（`has_bbox=1 & bbox_space=image`）行上的主口径 `top1@conf0.25/IoU0.5`；**状态**=success/warning/failed/error；耗时单位 ms，依次 mean/median/P95；`wall_ms` 含读图 IO，`total_ms` 不含。

| 实验 | 数据子集 | n | 可评 | 整牌正确 | 字符 micro (正确/总) | 检测（主口径 top1@0.25/0.5） | 状态 s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|---|---|---|---|---|
| exp01 | exp01 C1 正常光照 | 50 | 50 | 50/50 (100.0%) | 350/350 (100.0%) | P 1.00 / R 1.00（TP 50 / FP 0 / FN 0） | 46/4/0/0 | 9.9 / 7.8 / 17.1 | 12.2 / 10.4 / 19.2 |
| exp01 | exp01 P1 蓝牌裁剪 | 30 | 30 | 26/30 (86.7%) | 205/210 (97.6%) | — | 23/7/0/0 | 1.7 / 1.0 / 4.3 | 3.2 / 2.8 / 6.0 |
| exp01 | exp01 合计 | 80 | 80 | 76/80 (95.0%) | 555/560 (99.1%) | — | 69/11/0/0 | 6.8 / 6.6 / 15.3 | 8.8 / 8.8 / 18.0 |
| exp02 | exp02 C3 夜间 CCPD-DB | 20 | 20 | 17/20 (85.0%) | 137/140 (97.9%) | P 0.95 / R 0.95（TP 19 / FP 1 / FN 1） | 0/20/0/0 | 9.2 / 8.8 / 12.9 | 11.4 / 10.7 / 15.4 |
| exp02 | exp02 C3 夜间 adverse Night | 17 | 0 | — | — | — | 0/7/10/0 | 7.4 / 4.0 / 15.2 | 13.3 / 13.6 / 19.5 |
| exp02 | exp02 C3 澳门夜间雨街 | 3 | 0 | — | — | — | 0/0/3/0 | 3.3 / 3.3 / 3.3 | 6.9 / 6.4 / 8.1 |
| exp02 | exp02 C3 合计 | 40 | 20 | 17/20 (85.0%) | 137/140 (97.9%) | — | 0/27/13/0 | 8.0 / 8.1 / 14.9 | 11.9 / 11.4 / 17.9 |
| exp03 | exp03 C4 雨天 DAWN | 12 | 0 | — | — | — | 0/0/12/0 | 4.2 / 3.2 / 6.8 | 5.8 / 5.4 / 7.4 |
| exp03 | exp03 C4 雾天 DAWN | 6 | 0 | — | — | — | 0/0/6/0 | 3.2 / 3.2 / 3.3 | 5.1 / 5.2 / 6.7 |
| exp03 | exp03 C4 雾天 adverse | 22 | 0 | — | — | — | 0/7/15/0 | 5.5 / 4.5 / 9.8 | 10.8 / 9.8 / 23.4 |
| exp03 | exp03 C4 合计 | 40 | 0 | — | — | — | 0/7/33/0 | 4.8 / 3.4 / 9.8 | 8.5 / 5.8 / 21.5 |
| exp04 | exp04 C2 Rotate 旋转 | 25 | 25 | 18/25 (72.0%) | 159/175 (90.9%) | P 1.00 / R 1.00（TP 25 / FP 0 / FN 0） | 5/20/0/0 | 8.8 / 8.4 / 11.2 | 11.2 / 11.1 / 14.0 |
| exp04 | exp04 C2 Tilt 倾斜 | 25 | 25 | 18/25 (72.0%) | 155/175 (88.6%) | P 1.00 / R 1.00（TP 25 / FP 0 / FN 0） | 1/24/0/0 | 9.1 / 9.0 / 11.3 | 11.4 / 11.4 / 14.1 |
| exp04 | exp04 C2 合计 | 50 | 50 | 36/50 (72.0%) | 314/350 (89.7%) | — | 6/44/0/0 | 9.0 / 8.6 / 11.3 | 11.3 / 11.1 / 14.1 |
| exp05 | exp05 C5 Blur 模糊 | 20 | 20 | 14/20 (70.0%) | 133/140 (95.0%) | P 1.00 / R 0.95（TP 19 / FP 0 / FN 1） | 0/20/0/0 | 9.3 / 9.1 / 12.6 | 11.4 / 11.5 / 14.7 |
| exp05 | exp05 C5 FN 远距小牌 | 20 | 20 | 20/20 (100.0%) | 140/140 (100.0%) | P 1.00 / R 1.00（TP 20 / FP 0 / FN 0） | 0/20/0/0 | 8.6 / 8.5 / 10.0 | 10.7 / 10.5 / 12.3 |
| exp05 | exp05 C5 合计 | 40 | 40 | 34/40 (85.0%) | 273/280 (97.5%) | — | 0/40/0/0 | 8.9 / 8.7 / 11.0 | 11.1 / 10.6 / 13.1 |
| exp06 | exp06 C6 反光/遮挡 | 30 | 30 | 26/30 (86.7%) | 206/210 (98.1%) | P 0.97 / R 0.97（TP 29 / FP 1 / FN 1） | 2/28/0/0 | 8.7 / 7.9 / 12.5 | 10.8 / 10.0 / 15.0 |
| exp07 | exp07 P2 绿牌 8 位（仅裁剪识别） | 20 | 20 | 10/20 (50.0%) | 136/160 (85.0%) | — | 12/8/0/0 | 1.2 / 0.9 / 2.2 | 2.6 / 2.3 / 3.7 |
| exp08 | exp08 P3 港澳裁剪 | 20 | 0 | — | — | — | 0/20/0/0 | 2.4 / 2.0 / 5.1 | 3.7 / 3.2 / 6.5 |
| exp08 | exp08 P3 澳门 | 12 | 0 | — | — | — | 0/12/0/0 | 2.5 / 2.2 / 5.1 | 3.6 / 3.3 / 6.2 |
| exp08 | exp08 P3 香港 | 8 | 0 | — | — | — | 0/8/0/0 | 2.4 / 1.9 / 4.2 | 3.8 / 3.2 / 5.7 |
| exp08 | exp08 C7 港澳车辆 | 19 | 0 | — | — | — | 0/6/13/0 | 5.0 / 3.5 / 10.2 | 8.7 / 7.3 / 16.6 |
| exp08 | exp08 P3+C7 港澳 合计 | 39 | 0 | — | — | — | 0/26/13/0 | 3.7 / 3.2 / 9.4 | 6.1 / 4.3 / 16.2 |
| exp09 | exp09 P4 外国裁剪 | 20 | 0 | — | — | — | 0/20/0/0 | 1.3 / 1.1 / 2.0 | 2.5 / 2.3 / 3.2 |
| exp09 | exp09 C7 AMVD 外国车辆 | 31 | 0 | — | — | P 1.00 / R 0.58（TP 18 / FP 0 / FN 13） | 0/21/10/0 | 7.9 / 7.5 / 13.9 | 9.1 / 9.0 / 15.6 |
| exp09 | exp09 P4+C7 外国 合计 | 51 | 0 | — | — | — | 0/41/10/0 | 5.3 / 3.3 / 12.8 | 6.5 / 3.7 / 14.4 |
| exp10 | none | 175 | 175 | 143/175 (81.7%) | 1180/1239 (95.2%) | — | 60/171/49/0 | 5.7 / 6.4 / 11.8 | 7.9 / 8.4 / 15.1 |
| exp10 | adaptive | 175 | 175 | 142/175 (81.1%) | 1182/1239 (95.4%) | — | 60/171/49/0 | 6.4 / 7.0 / 13.0 | 8.7 / 9.2 / 16.3 |
| exp10 | legacy_fixed | 175 | 175 | 143/175 (81.7%) | 1184/1239 (95.6%) | — | 61/170/49/0 | 166.6 / 173.5 / 357.0 | 168.7 / 175.7 / 359.3 |
| exp10 | none_all280 | 280 | 175 | — | — | — | 60/171/49/0 | 5.7 / 6.4 / 11.8 | 7.9 / 8.4 / 15.1 |
| exp10 | adaptive_all280 | 280 | 175 | — | — | — | 60/171/49/0 | 6.4 / 7.0 / 13.0 | 8.7 / 9.2 / 16.3 |
| exp10 | legacy_fixed_all280 | 280 | 175 | — | — | — | 61/170/49/0 | 166.6 / 173.5 / 357.0 | 168.7 / 175.7 / 359.3 |
| exp11 | gpu | 280 | 175 | — | — | — | — | 5.6 / 6.8 / 10.8（840 记录/重复 3） | 7.4 / 8.5 / 13.3 |
| exp11 | cpu | 280 | 175 | — | — | — | — | 53.1 / 56.1 / 103.0（840 记录/重复 3） | 55.0 / 58.5 / 104.0 |
| exp12 | pass1 | 400 | 250 | 204/250 (81.6%) | 1681/1770 (95.0%) | — | 89/242/69/0 | 5.4 / 5.9 / 10.8 | 7.2 / 7.8 / 13.3 |
| exp12 | pass2 | 400 | 250 | 204/250 (81.6%) | 1681/1770 (95.0%) | — | 89/242/69/0 | 5.8 / 6.4 / 11.0 | 7.6 / 8.2 / 13.8 |
| ablation | BGR | 175 | 175 | 34/175 (19.4%) | 764/1239 (61.7%) | — | 11/164/0/0 | 6.3 / 6.8 / 11.4 | — |
| ablation | RGB | 175 | 175 | 142/175 (81.1%) | 1182/1239 (95.4%) | — | 60/115/0/0 | 5.9 / 6.6 / 10.4 | — |
| blind_30 | rec18 | 18 | 18 | 14/18 (77.8%) | 123/132 (93.2%) | — | 11/19/0/0 | — | — |

## 2. 逐实验关键数字

### exp01 正常光照（C1 车辆 + P1 蓝牌裁剪）

评测集合：C1 正常光照车辆 50 行 + P1 蓝牌裁剪图 30 行 = 80 行；C1 参与检测评测（n=50），P1 为裁剪图直通、不可检测评测。

| 子集 | n | 可评 | 整牌 | 字符 micro | 7 位整牌 | 8 位整牌 | 状态 s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 50 | 50 | 50/50 (100.0%) | 350/350 (100.0%) | 50/50 | — | 46/4/0/0 | 9.9 / 7.8 / 17.1 | 12.2 / 10.4 / 19.2 |
| P1 | 30 | 30 | 26/30 (86.7%) | 205/210 (97.6%) | 26/30 | — | 23/7/0/0 | 1.7 / 1.0 / 4.3 | 3.2 / 2.8 / 6.0 |
| combined | 80 | 80 | 76/80 (95.0%) | 555/560 (99.1%) | 76/80 | — | 69/11/0/0 | 6.8 / 6.6 / 15.3 | 8.8 / 8.8 / 18.0 |

**检测评测（C1，GT=bbox，单 GT/图，IoU≥0.5 贪心匹配）**

| 方法 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| top1（最高分候选） | 0.10 | 0.3 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.5 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.7 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.3 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.5 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.7 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.3 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.5 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.7 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.3 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.5 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.7 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.3 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.5 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.7 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.3 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.5 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.7 | 50 | 0 | 0 | 1.000 | 1.000 | 1.000 |

- 主口径 top1（conf 0.25 / IoU 0.5）：P 1.00 / R 1.00（TP 50 / FP 0 / FN 0）；all 候选同口径：P 1.00 / R 1.00（TP 50 / FP 0 / FN 0）。

### exp02 夜间（C3）

C3 共 40 行：CCPD-DB 20 行（`mainland_truth`，可评整牌/字符/检测）；adverse Night 17 行（`none`，仅流程/状态/质量，**不报识别准确率**）；澳门夜间雨街 3 行（`hk_macau_truth` 2 + `none` 1，属 exp08 港澳口径）。

| 子集 | n | 可评 | 整牌 | 字符 micro | 状态 s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|---|---|---|
| CCPD_DB | 20 | 20 | 17/20 (85.0%) | 137/140 (97.9%) | 0/20/0/0 | 9.2 / 8.8 / 12.9 | 11.4 / 10.7 / 15.4 |
| adverse_Night | 17 | 0 | — | — | 0/7/10/0 | 7.4 / 4.0 / 15.2 | 13.3 / 13.6 / 19.5 |
| Macau_night | 3 | 0 | — | — | 0/0/3/0 | 3.3 / 3.3 / 3.3 | 6.9 / 6.4 / 8.1 |
| combined | 40 | 20 | 17/20 (85.0%) | 137/140 (97.9%) | 0/27/13/0 | 8.0 / 8.1 / 14.9 | 11.9 / 11.4 / 17.9 |

**检测评测 — C3 CCPD-DB 20 行**

*CCPD_DB*（n=20）

| 方法 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| top1（最高分候选） | 0.10 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.5 | 19 | 1 | 1 | 0.950 | 0.950 | 0.950 |
| top1（最高分候选） | 0.10 | 0.7 | 18 | 2 | 2 | 0.900 | 0.900 | 0.900 |
| top1（最高分候选） | 0.25 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.5 | 19 | 1 | 1 | 0.950 | 0.950 | 0.950 |
| top1（最高分候选） | 0.25 | 0.7 | 18 | 2 | 2 | 0.900 | 0.900 | 0.900 |
| top1（最高分候选） | 0.50 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.5 | 19 | 1 | 1 | 0.950 | 0.950 | 0.950 |
| top1（最高分候选） | 0.50 | 0.7 | 18 | 2 | 2 | 0.900 | 0.900 | 0.900 |
| all（全部候选） | 0.10 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.5 | 19 | 1 | 1 | 0.950 | 0.950 | 0.950 |
| all（全部候选） | 0.10 | 0.7 | 18 | 2 | 2 | 0.900 | 0.900 | 0.900 |
| all（全部候选） | 0.25 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.5 | 19 | 1 | 1 | 0.950 | 0.950 | 0.950 |
| all（全部候选） | 0.25 | 0.7 | 18 | 2 | 2 | 0.900 | 0.900 | 0.900 |
| all（全部候选） | 0.50 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.5 | 19 | 1 | 1 | 0.950 | 0.950 | 0.950 |
| all（全部候选） | 0.50 | 0.7 | 18 | 2 | 2 | 0.900 | 0.900 | 0.900 |

- 主口径 top1@0.25/0.5：P 0.95 / R 0.95（TP 19 / FP 1 / FN 1）；all@0.25/0.5：P 0.95 / R 0.95（TP 19 / FP 1 / FN 1）。

**adverse Night 17 行（无真值：质量 / 增强 / 状态）**

| 字段 | 值 |
|---|---|
| plate_quality_levels | {'unknown': 10, 'blurry': 2, 'dark': 2, 'normal': 1, 'low_contrast': 2} |
| quality_score_mean | 0.643 |
| plate_quality_score_mean | 0.736 |
| n | 17 |

| 增强字段 | 值 |
|---|---|
| n | 17 |
| applied | 6 |
| applied_rate | 0.3529 |
| methods | {'clahe': 6, 'unsharp': 2, 'gamma': 3} |
| fallback | 0 |
| after_quality_levels | {'unchanged/none': 10, 'normal': 7} |
| quality_score | {'n': 6, 'before_mean': 0.714, 'after_mean': 0.897, 'delta_mean': -0.182} |
| note | 增强前=透视矫正图质量(plate_quality)；增强后=enhanced_image 的 analyze_quality；未触发增强的行 after 视为未改变 |


### exp03 雨雾（C4；全部 `label_scope=none`，无真值）

C4 共 40 行（DAWN 雨天 12 / DAWN 雾天 6 / adverse Foggy 22），全部 **无真值**：只报完成率、状态、输出分布、质量/增强、耗时与定性结论，**不报准确率**。

| 子集 | n | 完成（非 failed） | 完成率 | 状态 s/w/f |
|---|---|---|---|---|
| DAWN_rain | 12 | 0 | 0.0% | 0/0/12 |
| DAWN_fog | 6 | 0 | 0.0% | 0/0/6 |
| adverse_Foggy | 22 | 7 | 31.8% | 0/7/15 |
| combined | 40 | 7 | 17.5% | 0/7/33 |

- 输出长度分布（非空 pred 字符数）：`{'0': 33, '6': 2, '7': 2, '8': 1, '9': 1, '11': 1}`
- 识别置信度：mean 0.12，median 0.0，max 0.86（n=40）；其中非空输出 7 行。

| 子集 | n | 状态 s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|
| DAWN_rain | 12 | 0/0/12/0 | 4.2 / 3.2 / 6.8 | 5.8 / 5.4 / 7.4 |
| DAWN_fog | 6 | 0/0/6/0 | 3.2 / 3.2 / 3.3 | 5.1 / 5.2 / 6.7 |
| adverse_Foggy | 22 | 0/7/15/0 | 5.5 / 4.5 / 9.8 | 10.8 / 9.8 / 23.4 |
| combined | 40 | 0/7/33/0 | 4.8 / 3.4 / 9.8 | 8.5 / 5.8 / 21.5 |

**输出样例（全部 40 行中非空输出的行；无真值仅作定性展示）**

| id | cat_code | sub_name | status | pred_norm | whole_match | ref_match | quality_level | error |
|---|---|---|---|---|---|---|---|---|
| v141 | C4 | DAWN 雨天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v142 | C4 | DAWN 雨天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v143 | C4 | DAWN 雨天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v144 | C4 | DAWN 雨天 | failed |  | — | — | normal | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v145 | C4 | DAWN 雨天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v146 | C4 | DAWN 雨天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v147 | C4 | DAWN 雨天 | failed |  | — | — | normal | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v148 | C4 | DAWN 雨天 | failed |  | — | — | normal | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v149 | C4 | DAWN 雨天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v150 | C4 | DAWN 雨天 | failed |  | — | — | normal | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v151 | C4 | DAWN 雨天 | failed |  | — | — | normal | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v152 | C4 | DAWN 雨天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v153 | C4 | DAWN 雾天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v154 | C4 | DAWN 雾天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v155 | C4 | DAWN 雾天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v156 | C4 | DAWN 雾天 | failed |  | — | — | normal | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v157 | C4 | DAWN 雾天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v158 | C4 | DAWN 雾天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v159 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v160 | C4 | adverse_lpr Foggy 雾天 | warning | 皖50964 | — | — | low_contrast | — |
| v161 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v162 | C4 | adverse_lpr Foggy 雾天 | warning | 皖A1316291 | — | — | low_contrast | — |
| v163 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | blurry | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v164 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v165 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v166 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v167 | C4 | adverse_lpr Foggy 雾天 | warning | 皖AF1001 | — | — | low_contrast | — |
| v168 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v169 | C4 | adverse_lpr Foggy 雾天 | warning | 皖CA750 | — | — | low_contrast | — |
| v170 | C4 | adverse_lpr Foggy 雾天 | warning | 皖14FR840 | — | — | low_contrast | — |
| v171 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v172 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v173 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v174 | C4 | adverse_lpr Foggy 雾天 | warning | 皖HENTLE | — | — | blurry | — |
| v175 | C4 | adverse_lpr Foggy 雾天 | warning | 皖A101F88B8E | — | — | low_contrast | — |
| v176 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v177 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v178 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v179 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v180 | C4 | adverse_lpr Foggy 雾天 | failed |  | — | — | low_contrast | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |


### exp04 倾斜（C2 Rotate 旋转 / Tilt 倾斜，分开报）

评测集合：n=50；整牌/字符只在 `label_scope=mainland_truth` 上计算，failed 计错、不剔除；7/8 位分开见各子集 `by_len`。

| 子集 | n | 可评 | 整牌 | 字符 micro | 7 位整牌 | 8 位整牌 | 状态 s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|---|---|---|---|---|
| Rotate | 25 | 25 | 18/25 (72.0%) | 159/175 (90.9%) | 18/25 (72.0%) | — | 5/20/0/0 | 8.8 / 8.4 / 11.2 | 11.2 / 11.1 / 14.0 |
| Tilt | 25 | 25 | 18/25 (72.0%) | 155/175 (88.6%) | 18/25 (72.0%) | — | 1/24/0/0 | 9.1 / 9.0 / 11.3 | 11.4 / 11.4 / 14.1 |
| combined | 50 | 50 | 36/50 (72.0%) | 314/350 (89.7%) | 36/50 (72.0%) | — | 6/44/0/0 | 9.0 / 8.6 / 11.3 | 11.3 / 11.1 / 14.1 |

**检测评测 — exp04（Rotate, Tilt）**

*Rotate*（n=25）

| 方法 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| top1（最高分候选） | 0.10 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |

- 主口径 top1@0.25/0.5：P 1.00 / R 1.00（TP 25 / FP 0 / FN 0）；all@0.25/0.5：P 1.00 / R 1.00（TP 25 / FP 0 / FN 0）。

*Tilt*（n=25）

| 方法 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| top1（最高分候选） | 0.10 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.25 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.3 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.5 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.50 | 0.7 | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 |

- 主口径 top1@0.25/0.5：P 1.00 / R 1.00（TP 25 / FP 0 / FN 0）；all@0.25/0.5：P 1.00 / R 1.00（TP 25 / FP 0 / FN 0）。


### exp05 模糊/远距（C5 Blur 模糊 / FN 远距小牌，分开报）

评测集合：n=40；整牌/字符只在 `label_scope=mainland_truth` 上计算，failed 计错、不剔除；7/8 位分开见各子集 `by_len`。

| 子集 | n | 可评 | 整牌 | 字符 micro | 7 位整牌 | 8 位整牌 | 状态 s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|---|---|---|---|---|
| Blur | 20 | 20 | 14/20 (70.0%) | 133/140 (95.0%) | 14/20 (70.0%) | — | 0/20/0/0 | 9.3 / 9.1 / 12.6 | 11.4 / 11.5 / 14.7 |
| FN | 20 | 20 | 20/20 (100.0%) | 140/140 (100.0%) | 20/20 (100.0%) | — | 0/20/0/0 | 8.6 / 8.5 / 10.0 | 10.7 / 10.5 / 12.3 |
| combined | 40 | 40 | 34/40 (85.0%) | 273/280 (97.5%) | 34/40 (85.0%) | — | 0/40/0/0 | 8.9 / 8.7 / 11.0 | 11.1 / 10.6 / 13.1 |

**检测评测 — exp05（Blur, FN）**

*Blur*（n=20）

| 方法 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| top1（最高分候选） | 0.10 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.5 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.7 | 18 | 2 | 2 | 0.900 | 0.900 | 0.900 |
| top1（最高分候选） | 0.25 | 0.3 | 19 | 0 | 1 | 1.000 | 0.950 | 0.974 |
| top1（最高分候选） | 0.25 | 0.5 | 19 | 0 | 1 | 1.000 | 0.950 | 0.974 |
| top1（最高分候选） | 0.25 | 0.7 | 17 | 2 | 3 | 0.895 | 0.850 | 0.872 |
| top1（最高分候选） | 0.50 | 0.3 | 19 | 0 | 1 | 1.000 | 0.950 | 0.974 |
| top1（最高分候选） | 0.50 | 0.5 | 19 | 0 | 1 | 1.000 | 0.950 | 0.974 |
| top1（最高分候选） | 0.50 | 0.7 | 17 | 2 | 3 | 0.895 | 0.850 | 0.872 |
| all（全部候选） | 0.10 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.5 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.7 | 18 | 2 | 2 | 0.900 | 0.900 | 0.900 |
| all（全部候选） | 0.25 | 0.3 | 19 | 0 | 1 | 1.000 | 0.950 | 0.974 |
| all（全部候选） | 0.25 | 0.5 | 19 | 0 | 1 | 1.000 | 0.950 | 0.974 |
| all（全部候选） | 0.25 | 0.7 | 17 | 2 | 3 | 0.895 | 0.850 | 0.872 |
| all（全部候选） | 0.50 | 0.3 | 19 | 0 | 1 | 1.000 | 0.950 | 0.974 |
| all（全部候选） | 0.50 | 0.5 | 19 | 0 | 1 | 1.000 | 0.950 | 0.974 |
| all（全部候选） | 0.50 | 0.7 | 17 | 2 | 3 | 0.895 | 0.850 | 0.872 |

- 主口径 top1@0.25/0.5：P 1.00 / R 0.95（TP 19 / FP 0 / FN 1）；all@0.25/0.5：P 1.00 / R 0.95（TP 19 / FP 0 / FN 1）。

*FN*（n=20）

| 方法 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| top1（最高分候选） | 0.10 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.5 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.10 | 0.7 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.5 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.25 | 0.7 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.3 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.5 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| top1（最高分候选） | 0.50 | 0.7 | 20 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| all（全部候选） | 0.10 | 0.3 | 20 | 1 | 0 | 0.952 | 1.000 | 0.976 |
| all（全部候选） | 0.10 | 0.5 | 20 | 1 | 0 | 0.952 | 1.000 | 0.976 |
| all（全部候选） | 0.10 | 0.7 | 20 | 1 | 0 | 0.952 | 1.000 | 0.976 |
| all（全部候选） | 0.25 | 0.3 | 20 | 1 | 0 | 0.952 | 1.000 | 0.976 |
| all（全部候选） | 0.25 | 0.5 | 20 | 1 | 0 | 0.952 | 1.000 | 0.976 |
| all（全部候选） | 0.25 | 0.7 | 20 | 1 | 0 | 0.952 | 1.000 | 0.976 |
| all（全部候选） | 0.50 | 0.3 | 20 | 1 | 0 | 0.952 | 1.000 | 0.976 |
| all（全部候选） | 0.50 | 0.5 | 20 | 1 | 0 | 0.952 | 1.000 | 0.976 |
| all（全部候选） | 0.50 | 0.7 | 20 | 1 | 0 | 0.952 | 1.000 | 0.976 |

- 主口径 top1@0.25/0.5：P 1.00 / R 1.00（TP 20 / FP 0 / FN 0）；all@0.25/0.5：P 0.95 / R 1.00（TP 20 / FP 1 / FN 0）。


### exp06 反光/遮挡（C6 Challenge）

评测集合：n=30；整牌/字符只在 `label_scope=mainland_truth` 上计算，failed 计错、不剔除；7/8 位分开见各子集 `by_len`。

| 子集 | n | 可评 | 整牌 | 字符 micro | 7 位整牌 | 8 位整牌 | 状态 s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|---|---|---|---|---|
| Challenge | 30 | 30 | 26/30 (86.7%) | 206/210 (98.1%) | 26/30 (86.7%) | — | 2/28/0/0 | 8.7 / 7.9 / 12.5 | 10.8 / 10.0 / 15.0 |

**检测评测 — exp06（Challenge）**

*Challenge*（n=30）

| 方法 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| top1（最高分候选） | 0.10 | 0.3 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| top1（最高分候选） | 0.10 | 0.5 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| top1（最高分候选） | 0.10 | 0.7 | 28 | 2 | 2 | 0.933 | 0.933 | 0.933 |
| top1（最高分候选） | 0.25 | 0.3 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| top1（最高分候选） | 0.25 | 0.5 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| top1（最高分候选） | 0.25 | 0.7 | 28 | 2 | 2 | 0.933 | 0.933 | 0.933 |
| top1（最高分候选） | 0.50 | 0.3 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| top1（最高分候选） | 0.50 | 0.5 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| top1（最高分候选） | 0.50 | 0.7 | 28 | 2 | 2 | 0.933 | 0.933 | 0.933 |
| all（全部候选） | 0.10 | 0.3 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| all（全部候选） | 0.10 | 0.5 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| all（全部候选） | 0.10 | 0.7 | 28 | 2 | 2 | 0.933 | 0.933 | 0.933 |
| all（全部候选） | 0.25 | 0.3 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| all（全部候选） | 0.25 | 0.5 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| all（全部候选） | 0.25 | 0.7 | 28 | 2 | 2 | 0.933 | 0.933 | 0.933 |
| all（全部候选） | 0.50 | 0.3 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| all（全部候选） | 0.50 | 0.5 | 29 | 1 | 1 | 0.967 | 0.967 | 0.967 |
| all（全部候选） | 0.50 | 0.7 | 28 | 2 | 2 | 0.933 | 0.933 | 0.933 |

- 主口径 top1@0.25/0.5：P 0.97 / R 0.97（TP 29 / FP 1 / FN 1）；all@0.25/0.5：P 0.97 / R 0.97（TP 29 / FP 1 / FN 1）。


### exp07 新能源绿牌 8 位（P2；仅裁剪识别，检测不可评）

P2 共 20 行（dev 14 + blind 6），全部 `mainland_truth`、8 位新能源牌；输入为车牌裁剪图（`crop_passthrough`），**检测不可评**（无 `bbox_space=image` GT）。

| 子集 | n | 整牌 | 字符 micro | 8 位整牌 | 状态 s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|---|---|---|
| P2_green | 20 | 10/20 (50.0%) | 136/160 (85.0%) | 10/20 (50.0%) | 12/8/0/0 | 1.2 / 0.9 / 2.2 | 2.6 / 2.3 / 3.7 |

**格式/类型/复核（spec）**

| 字段 | 值 |
|---|---|
| gt_len | {'8': 20} |
| plate_type_pred | {'新能源绿牌': 11, '未知': 6, '绿牌': 3} |
| region_pred | {'mainland': 20} |
| format_valid | 13 |
| needs_review | 8 |

- `pred_len_distribution`：`None`；格式校验通过/需复核见上表；复核原因分布见 `results/experiments/exp07/metrics.json`。

### exp08 港澳（P3 裁剪 20 + C7 港澳车辆 19 = 39）

评测集合：n=39；无整牌/字符准确率（`mainland_truth` 不适用于港澳/外国牌）；报告地区判定一致率、待扩展标记率、格式校验、状态与参考一致率（探索性，仅 `foreign_reference`/`hk_macau_truth` 行）。

| 地区/校验指标 | 值 |
|---|---|
| n | 39 |
| expected_region_counts | {'macau': 23, 'hongkong': 16} |
| region_pred_counts | {'macau': 18, 'unknown': 13, 'hongkong': 8} |
| region_supported | 0 |
| region_supported_rate | 0.0 |
| region_match | {'n': 39, 'match': 26, 'rate': 0.6667, 'definition': 'region_pred == expected_region（按 label_scope/子类来源期望：澳门→macau，香港→hongkong，外国→foreign）'} |
| pending_extension | 26 |
| pending_extension_rate | 0.6667 |
| format_valid | 0 |
| format_valid_rate | 0.0 |
| needs_review | 39 |
| needs_review_rate | 1.0 |

**按期望地区（`by_expected_region`）**

| 期望地区 | n | 地区判定一致 | 一致率 | 地区预测分布 | 待扩展标记 | 需复核 | 状态 |
|---|---|---|---|---|---|---|---|
| hongkong | 16 | 8 | 50.0% | {'unknown': 8, 'hongkong': 8} | 8 (50.0%) | 16 (—) | {'failed': 8, 'warning': 8} |
| macau | 23 | 18 | 78.3% | {'macau': 18, 'unknown': 5} | 18 (78.3%) | 23 (—) | {'warning': 18, 'failed': 5} |

**参考一致率（探索性，不作准确率；pred 与参考文本逐字符一致率）**

| 子集 | n | 整牌一致 | 整牌一致率 | 字符一致/参考字符数 | 字符一致率 |
|---|---|---|---|---|---|
| P3 | 20 | 0 | 0.0% | 28/118 | 23.7% |
| C7_macau_truth | 10 | 0 | 0.0% | 25/60 | 41.7% |
| combined_hk_macau_truth | 30 | 0 | 0.0% | 53/178 | 29.8% |

**各子集状态与参考一致率（探索性）**

| 子集 | n | 状态 s/w/f/e | 参考整牌一致 | 参考整牌一致率 | 参考字符一致/参考字符数 | 参考字符一致率 | total ms mean/med/P95 |
|---|---|---|---|---|---|---|---|
| P3 | 20 | 0/20/0/0 | 0 | 0.0% | 28/118 | 23.7% | 2.4 / 2.0 / 5.1 |
| P3_macau | 12 | 0/12/0/0 | 0 | 0.0% | 28/72 | 38.9% | 2.5 / 2.2 / 5.1 |
| P3_hongkong | 8 | 0/8/0/0 | 0 | 0.0% | 0/46 | 0.0% | 2.4 / 1.9 / 4.2 |
| C7_hk_macau | 19 | 0/6/13/0 | 0 | 0.0% | 25/60 | 41.7% | 5.0 / 3.5 / 10.2 |
| C7_macau | 11 | 0/6/5/0 | 0 | 0.0% | 25/60 | 41.7% | 6.2 / 6.1 / 10.5 |
| C7_hongkong | 8 | 0/0/8/0 | None | — | None/None | — | 3.4 / 3.3 / 3.6 |
| combined | 39 | 0/26/13/0 | 0 | 0.0% | 53/178 | 29.8% | 3.7 / 3.2 / 9.4 |

**样例（全部行；完整字段见 JSON `region_supported.samples`）**

| id | cat_code | sub_name | label_scope | gt_norm | pred_norm | expected_region | region_pred | pending_extension | needs_review | status |
|---|---|---|---|---|---|---|---|---|---|---|
| v282 | C7 | 澳门车辆照片 | hk_macau_truth | AA5548 | 皖A5548 | macau | macau | 是 | 是 | warning |
| v283 | C7 | 澳门车辆照片 | hk_macau_truth | MH5738 | 皖MH5738 | macau | macau | 是 | 是 | warning |
| v284 | C7 | 澳门车辆照片 | hk_macau_truth | ME2298 | 川E228 | macau | macau | 是 | 是 | warning |
| v285 | C7 | 澳门车辆照片 | none |  |  | macau | unknown | 否 | 是 | failed |
| v286 | C7 | 澳门车辆照片 | hk_macau_truth | MY3631 | 皖MY53631 | macau | macau | 是 | 是 | warning |
| v287 | C7 | 澳门车辆照片 | hk_macau_truth | MT2210 |  | macau | unknown | 否 | 是 | failed |
| v288 | C7 | 澳门车辆照片 | hk_macau_truth | MR1697 |  | macau | unknown | 否 | 是 | failed |
| v289 | C7 | 澳门车辆照片 | hk_macau_truth | MQ7917 |  | macau | unknown | 否 | 是 | failed |
| v290 | C7 | 澳门车辆照片 | hk_macau_truth | MR7711 | 皖RZ011 | macau | macau | 是 | 是 | warning |
| v291 | C7 | 澳门车辆照片 | hk_macau_truth | MP5784 | 皖MP57B4 | macau | macau | 是 | 是 | warning |
| v292 | C7 | 澳门车辆照片 | hk_macau_truth | MX3055 |  | macau | unknown | 否 | 是 | failed |
| v293 | C7 | 香港街景视频帧 | none |  |  | hongkong | unknown | 否 | 是 | failed |
| v294 | C7 | 香港街景视频帧 | none |  |  | hongkong | unknown | 否 | 是 | failed |
| v295 | C7 | 香港街景视频帧 | none |  |  | hongkong | unknown | 否 | 是 | failed |
| v296 | C7 | 香港街景视频帧 | none |  |  | hongkong | unknown | 否 | 是 | failed |
| v297 | C7 | 香港街景视频帧 | none |  |  | hongkong | unknown | 否 | 是 | failed |
| v298 | C7 | 香港街景视频帧 | none |  |  | hongkong | unknown | 否 | 是 | failed |
| v299 | C7 | 香港街景视频帧 | none |  |  | hongkong | unknown | 否 | 是 | failed |
| v300 | C7 | 香港街景视频帧 | none |  |  | hongkong | unknown | 否 | 是 | failed |
| p051 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | AA5548 | 皖A5548 | macau | macau | 是 | 是 | warning |
| p052 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MH5738 | 皖MH5738 | macau | macau | 是 | 是 | warning |
| p053 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | ME2298 | 皖E22B | macau | macau | 是 | 是 | warning |
| p054 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MY3631 | 皖MY3631 | macau | macau | 是 | 是 | warning |
| p055 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MT2210 | 皖NA1M78 | macau | macau | 是 | 是 | warning |
| p056 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MR1697 | 皖ADY99 | macau | macau | 是 | 是 | warning |
| p057 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MQ7917 | 皖A73H1 | macau | macau | 是 | 是 | warning |
| p058 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MR7711 | 皖A71U | macau | macau | 是 | 是 | warning |
| p059 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MP5784 | 皖MF5Z74 | macau | macau | 是 | 是 | warning |
| p060 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MX3055 | 皖MX8055 | macau | macau | 是 | 是 | warning |
| p061 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MP2622 | 皖AMF625 | macau | macau | 是 | 是 | warning |
| p062 | P3 | 澳门车牌（原图裁剪） | hk_macau_truth | MP8657 | 皖AY1 | macau | macau | 是 | 是 | warning |
| p063 | P3 | 香港车牌（视频帧裁剪） | hk_macau_truth | GJ8335 | 皖A627 | hongkong | hongkong | 是 | 是 | warning |
| p064 | P3 | 香港车牌（视频帧裁剪） | hk_macau_truth | TG498 | 皖A4FE4 | hongkong | hongkong | 是 | 是 | warning |
| p065 | P3 | 香港车牌（视频帧裁剪） | hk_macau_truth | SP316 | 皖A72 | hongkong | hongkong | 是 | 是 | warning |
| p066 | P3 | 香港车牌（视频帧裁剪） | hk_macau_truth | SB4650 | 皖66656 | hongkong | hongkong | 是 | 是 | warning |
| p067 | P3 | 香港车牌（视频帧裁剪） | hk_macau_truth | EW1119 | 皖AFM49F | hongkong | hongkong | 是 | 是 | warning |
| p068 | P3 | 香港车牌（视频帧裁剪） | hk_macau_truth | GIBEON | 皖AE49U1 | hongkong | hongkong | 是 | 是 | warning |
| p069 | P3 | 香港车牌（视频帧裁剪） | hk_macau_truth | RE8239 | 皖A53EZ4 | hongkong | hongkong | 是 | 是 | warning |
| p070 | P3 | 香港车牌（视频帧裁剪） | hk_macau_truth | UA8650 | 皖AY26Y99 | hongkong | hongkong | 是 | 是 | warning |


### exp09 外国（P4 裁剪 20 + C7 外国车辆 AMVD 31 = 51；AMVD 另报检测与参考一致率）

评测集合：n=51；无整牌/字符准确率（`mainland_truth` 不适用于港澳/外国牌）；报告地区判定一致率、待扩展标记率、格式校验、状态与参考一致率（探索性，仅 `foreign_reference`/`hk_macau_truth` 行）。

| 地区/校验指标 | 值 |
|---|---|
| n | 51 |
| expected_region_counts | {'foreign': 51} |
| region_pred_counts | {'foreign': 41, 'unknown': 10} |
| region_supported | 0 |
| region_supported_rate | 0.0 |
| region_match | {'n': 51, 'match': 41, 'rate': 0.8039, 'definition': 'region_pred == expected_region（按 label_scope/子类来源期望：澳门→macau，香港→hongkong，外国→foreign）'} |
| pending_extension | 41 |
| pending_extension_rate | 0.8039 |
| format_valid | 0 |
| format_valid_rate | 0.0 |
| needs_review | 51 |
| needs_review_rate | 1.0 |

**按期望地区（`by_expected_region`）**

| 期望地区 | n | 地区判定一致 | 一致率 | 地区预测分布 | 待扩展标记 | 需复核 | 状态 |
|---|---|---|---|---|---|---|---|
| foreign | 51 | 41 | 80.4% | {'foreign': 41, 'unknown': 10} | 41 (80.4%) | 51 (—) | {'warning': 41, 'failed': 10} |

**参考一致率（探索性，不作准确率；pred 与参考文本逐字符一致率）**

| 子集 | n | 整牌一致 | 整牌一致率 | 字符一致/参考字符数 | 字符一致率 |
|---|---|---|---|---|---|
| P4 | 20 | 0 | 0.0% | 7/152 | 4.6% |
| C7_foreign | None | None | — | None/None | — |
| C7_AMVD | 31 | 0 | 0.0% | 59/251 | 23.5% |
| combined | 51 | 0 | 0.0% | 66/403 | 16.4% |

**各子集状态与参考一致率（探索性）**

| 子集 | n | 状态 s/w/f/e | 参考整牌一致 | 参考整牌一致率 | 参考字符一致/参考字符数 | 参考字符一致率 | total ms mean/med/P95 |
|---|---|---|---|---|---|---|---|
| P4 | 20 | 0/20/0/0 | 0 | 0.0% | 7/152 | 4.6% | 1.3 / 1.1 / 2.0 |
| C7_AMVD | 31 | 0/21/10/0 | 0 | 0.0% | 59/251 | 23.5% | 7.9 / 7.5 / 13.9 |
| combined | 51 | 0/41/10/0 | 0 | 0.0% | 66/403 | 16.4% | 5.3 / 3.3 / 12.8 |

**检测评测 — exp09 AMVD**

*AMVD*（n=31）

| 方法 | conf | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| top1（最高分候选） | 0.10 | 0.3 | 21 | 0 | 10 | 1.000 | 0.677 | 0.808 |
| top1（最高分候选） | 0.10 | 0.5 | 21 | 0 | 10 | 1.000 | 0.677 | 0.808 |
| top1（最高分候选） | 0.10 | 0.7 | 18 | 3 | 13 | 0.857 | 0.581 | 0.692 |
| top1（最高分候选） | 0.25 | 0.3 | 18 | 0 | 13 | 1.000 | 0.581 | 0.735 |
| top1（最高分候选） | 0.25 | 0.5 | 18 | 0 | 13 | 1.000 | 0.581 | 0.735 |
| top1（最高分候选） | 0.25 | 0.7 | 15 | 3 | 16 | 0.833 | 0.484 | 0.612 |
| top1（最高分候选） | 0.50 | 0.3 | 16 | 0 | 15 | 1.000 | 0.516 | 0.681 |
| top1（最高分候选） | 0.50 | 0.5 | 16 | 0 | 15 | 1.000 | 0.516 | 0.681 |
| top1（最高分候选） | 0.50 | 0.7 | 14 | 2 | 17 | 0.875 | 0.452 | 0.596 |
| all（全部候选） | 0.10 | 0.3 | 21 | 0 | 10 | 1.000 | 0.677 | 0.808 |
| all（全部候选） | 0.10 | 0.5 | 21 | 0 | 10 | 1.000 | 0.677 | 0.808 |
| all（全部候选） | 0.10 | 0.7 | 18 | 3 | 13 | 0.857 | 0.581 | 0.692 |
| all（全部候选） | 0.25 | 0.3 | 18 | 0 | 13 | 1.000 | 0.581 | 0.735 |
| all（全部候选） | 0.25 | 0.5 | 18 | 0 | 13 | 1.000 | 0.581 | 0.735 |
| all（全部候选） | 0.25 | 0.7 | 15 | 3 | 16 | 0.833 | 0.484 | 0.612 |
| all（全部候选） | 0.50 | 0.3 | 16 | 0 | 15 | 1.000 | 0.516 | 0.681 |
| all（全部候选） | 0.50 | 0.5 | 16 | 0 | 15 | 1.000 | 0.516 | 0.681 |
| all（全部候选） | 0.50 | 0.7 | 14 | 2 | 17 | 0.875 | 0.452 | 0.596 |

- 主口径 top1@0.25/0.5：P 1.00 / R 0.58（TP 18 / FP 0 / FN 13）；all@0.25/0.5：P 1.00 / R 0.58（TP 18 / FP 0 / FN 13）。

**样例（全部行；完整字段见 JSON `region_supported.samples`）**

| id | cat_code | sub_name | label_scope | gt_norm | pred_norm | expected_region | region_pred | pending_extension | needs_review | status |
|---|---|---|---|---|---|---|---|---|---|---|
| v251 | C7 | 外国车辆照片 | foreign_reference | MH01AY8866 | 皖A001A886 | foreign | foreign | 是 | 是 | warning |
| v252 | C7 | 外国车辆照片 | foreign_reference | MH20EE7598 | 皖A100EE7G90 | foreign | foreign | 是 | 是 | warning |
| v253 | C7 | 外国车辆照片 | foreign_reference | TN02BL9 |  | foreign | unknown | 否 | 是 | failed |
| v254 | C7 | 外国车辆照片 | foreign_reference | DL49AK49 | 皖649A49 | foreign | foreign | 是 | 是 | warning |
| v255 | C7 | 外国车辆照片 | foreign_reference | LR33TEE | 皖8R86914E2 | foreign | foreign | 是 | 是 | warning |
| v256 | C7 | 外国车辆照片 | foreign_reference | DL1N4266 | 皖A7N4268 | foreign | foreign | 是 | 是 | warning |
| v257 | C7 | 外国车辆照片 | foreign_reference | BRIT0001 | 豫A11E000Y | foreign | foreign | 是 | 是 | warning |
| v258 | C7 | 外国车辆照片 | foreign_reference | KA03AB3380 | 皖AQAJ8 | foreign | foreign | 是 | 是 | warning |
| v259 | C7 | 外国车辆照片 | foreign_reference | GJ03JL0126 | 皖A60031012 | foreign | foreign | 是 | 是 | warning |
| v260 | C7 | 外国车辆照片 | foreign_reference | BAD0000 | 皖AD0006 | foreign | foreign | 是 | 是 | warning |
| v261 | C7 | 外国车辆照片 | foreign_reference | YD63LB |  | foreign | unknown | 否 | 是 | failed |
| v262 | C7 | 外国车辆照片 | foreign_reference | MH02CB4545 |  | foreign | unknown | 否 | 是 | failed |
| v263 | C7 | 外国车辆照片 | foreign_reference | DL7CN5617 | 辽D7G1567 | foreign | foreign | 是 | 是 | warning |
| v264 | C7 | 外国车辆照片 | foreign_reference | S32H | 皖AS3211 | foreign | foreign | 是 | 是 | warning |
| v265 | C7 | 外国车辆照片 | foreign_reference | KA02A6578 |  | foreign | unknown | 否 | 是 | failed |
| v266 | C7 | 外国车辆照片 | foreign_reference | EAB0001 | 皖AB0001 | foreign | foreign | 是 | 是 | warning |
| v267 | C7 | 外国车辆照片 | foreign_reference | ACETOIL | 皖AW807M | foreign | foreign | 是 | 是 | warning |
| v268 | C7 | 外国车辆照片 | foreign_reference | DL8CX4850 | 粤9400 | foreign | foreign | 是 | 是 | warning |
| v269 | C7 | 外国车辆照片 | foreign_reference | PY56BXU | 皖FAY6FXU | foreign | foreign | 是 | 是 | warning |
| v270 | C7 | 外国车辆照片 | foreign_reference | BSMART2 | 粤A1RT2 | foreign | foreign | 是 | 是 | warning |
| v271 | C7 | 外国车辆照片 | foreign_reference | WIW123 | 皖2125 | foreign | foreign | 是 | 是 | warning |
| v272 | C7 | 外国车辆照片 | foreign_reference | TN21BC6225 |  | foreign | unknown | 否 | 是 | failed |
| v273 | C7 | 外国车辆照片 | foreign_reference | B2228HM |  | foreign | unknown | 否 | 是 | failed |
| v274 | C7 | 外国车辆照片 | foreign_reference | AB44887 | 皖A644887 | foreign | foreign | 是 | 是 | warning |
| v275 | C7 | 外国车辆照片 | foreign_reference | MH12MR0613 |  | foreign | unknown | 否 | 是 | failed |
| v276 | C7 | 外国车辆照片 | foreign_reference | MH20EE7596 |  | foreign | unknown | 否 | 是 | failed |
| v277 | C7 | 外国车辆照片 | foreign_reference | 01CC1A0001 | 皖AMCC4A4MM | foreign | foreign | 是 | 是 | warning |
| v278 | C7 | 外国车辆照片 | foreign_reference | CHIOOSE |  | foreign | unknown | 否 | 是 | failed |
| v279 | C7 | 外国车辆照片 | foreign_reference | ORINNIE | 皖D11UR14 | foreign | foreign | 是 | 是 | warning |
| v280 | C7 | 外国车辆照片 | foreign_reference | G526JHD | 鲁526J80 | foreign | foreign | 是 | 是 | warning |
| v281 | C7 | 外国车辆照片 | foreign_reference | MH14DX9937 |  | foreign | unknown | 否 | 是 | failed |
| p071 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | TN37DS2765 | 皖AX393 | foreign | foreign | 是 | 是 | warning |
| p072 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | MH20BQ20 | 苏QW7F77 | foreign | foreign | 是 | 是 | warning |
| p073 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | 695299 | 皖A352780X | foreign | foreign | 是 | 是 | warning |
| p074 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | 15LK10988 | 皖A16A1 | foreign | foreign | 是 | 是 | warning |
| p075 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | UKC09 | 皖QX09 | foreign | foreign | 是 | 是 | warning |
| p076 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | MPEACHW | 皖AA41 | foreign | foreign | 是 | 是 | warning |
| p077 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | F65022 | 皖A1A2926 | foreign | foreign | 是 | 是 | warning |
| p078 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | JAG2UAR | 皖A9U2U37 | foreign | foreign | 是 | 是 | warning |
| p079 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | 2180127 | 皖A886YY9 | foreign | foreign | 是 | 是 | warning |
| p080 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | MH12DE1433 | 皖0770161 | foreign | foreign | 是 | 是 | warning |
| p081 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | RX61GDU | 皖AF680U0 | foreign | foreign | 是 | 是 | warning |
| p082 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | CZ17KOD | 皖D4700 | foreign | foreign | 是 | 是 | warning |
| p083 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | PU18BES | 皖A72762T7 | foreign | foreign | 是 | 是 | warning |
| p084 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | KA09MR2662 | 皖AXXX9641 | foreign | foreign | 是 | 是 | warning |
| p085 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | TN99F2378 | 皖6F86 | foreign | foreign | 是 | 是 | warning |
| p086 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | OX65AMD | 皖97YTF9 | foreign | foreign | 是 | 是 | warning |
| p087 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | MNN4306 | 皖AY7878 | foreign | foreign | 是 | 是 | warning |
| p088 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | EWWPOOP | 皖AA6002 | foreign | foreign | 是 | 是 | warning |
| p089 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | KA03MG2784 | 皖11107401 | foreign | foreign | 是 | 是 | warning |
| p090 | P4 | 外国车牌（VOC 框裁剪） | foreign_reference | KLBOSS | 皖A1297X | foreign | foreign | 是 | 是 | warning |


### exp10 图像增强 A/B（dev 280；none vs adaptive vs legacy_fixed）

评测集合：dev 280 行（`label_scope`：mainland_truth 175 = 车辆 133 + 裁剪 42；foreign_reference 35；hk_macau 20；none 50）。三种增强模式在同一 pipeline 上仅切换 `enhancement_mode`，其余配置一致；**配对分析**在 175 行大陆可靠标签上逐图配对（McNemar 精确检验）。

| 模式 | n(整牌口径) | 整牌 | 字符 micro | 字符 macro | Σedit | 状态(280) s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|---|---|---|---|
| none | 175 | 143/175 (81.7%) | 1180/1239 (95.2%) | 95.4% | 59 | 60/171/49/0 | 5.7 / 6.4 / 11.8 | 7.9 / 8.4 / 15.1 |
| adaptive | 175 | 142/175 (81.1%) | 1182/1239 (95.4%) | 95.5% | 57 | 60/171/49/0 | 6.4 / 7.0 / 13.0 | 8.7 / 9.2 / 16.3 |
| legacy_fixed | 175 | 143/175 (81.7%) | 1184/1239 (95.6%) | 95.6% | 55 | 61/170/49/0 | 166.6 / 173.5 / 357.0 | 168.7 / 175.7 / 359.3 |

**配对对比（dev 大陆可靠 175：133 车辆 + 42 裁剪）**

| 配对 | both | 仅前者对 | 仅后者对 | both 错 | 不一致行 | McNemar p | Σedit 前者/后者 | 预测文本变化行 |
|---|---|---|---|---|---|---|---|---|
| none_vs_adaptive | 138 | 5 | 4 | 28 | 9 | 1.0000 | 59/57 | 14 |
| none_vs_legacy_fixed | 138 | 5 | 5 | 27 | 10 | 1.0000 | 59/55 | 26 |
| adaptive_vs_legacy_fixed | 137 | 5 | 6 | 27 | 11 | 1.0000 | 57/55 | 24 |
| legacy_fixed_vs_adaptive | 137 | 6 | 5 | 27 | 11 | 1.0000 | 55/57 | 24 |

**配对按子类（by_cat；both/仅前者/仅后者/both错/Σedit 前者→后者/变化行）**

| 子类 | n | both | 仅前者 | 仅后者 | both错 | Σedit 前者/后者 | 变化行 |
|---|---|---|---|---|---|---|---|
| none_vs_adaptive / C1 | 35 | 35 | 0 | 0 | 0 | —/— | — |
| none_vs_adaptive / C2 | 35 | 25 | 2 | 1 | 7 | —/— | — |
| none_vs_adaptive / C3 | 14 | 12 | 0 | 0 | 2 | —/— | — |
| none_vs_adaptive / C5 | 28 | 24 | 1 | 0 | 3 | —/— | — |
| none_vs_adaptive / C6 | 21 | 18 | 2 | 0 | 1 | —/— | — |
| none_vs_adaptive / P1 | 21 | 18 | 0 | 0 | 3 | —/— | — |
| none_vs_adaptive / P2 | 14 | 6 | 0 | 0 | 8 | —/— | — |
| none_vs_adaptive / P5 | 7 | 0 | 0 | 3 | 4 | —/— | — |
| none_vs_legacy_fixed / C1 | 35 | 35 | 0 | 0 | 0 | —/— | — |
| none_vs_legacy_fixed / C2 | 35 | 26 | 1 | 1 | 7 | —/— | — |
| none_vs_legacy_fixed / C3 | 14 | 11 | 1 | 0 | 2 | —/— | — |
| none_vs_legacy_fixed / C5 | 28 | 25 | 0 | 1 | 2 | —/— | — |
| none_vs_legacy_fixed / C6 | 21 | 19 | 1 | 0 | 1 | —/— | — |
| none_vs_legacy_fixed / P1 | 21 | 17 | 1 | 0 | 3 | —/— | — |
| none_vs_legacy_fixed / P2 | 14 | 5 | 1 | 1 | 7 | —/— | — |
| none_vs_legacy_fixed / P5 | 7 | 0 | 0 | 2 | 5 | —/— | — |
| adaptive_vs_legacy_fixed / C1 | 35 | 35 | 0 | 0 | 0 | —/— | — |
| adaptive_vs_legacy_fixed / C2 | 35 | 25 | 1 | 2 | 7 | —/— | — |
| adaptive_vs_legacy_fixed / C3 | 14 | 11 | 1 | 0 | 2 | —/— | — |
| adaptive_vs_legacy_fixed / C5 | 28 | 24 | 0 | 2 | 2 | —/— | — |
| adaptive_vs_legacy_fixed / C6 | 21 | 18 | 0 | 1 | 2 | —/— | — |
| adaptive_vs_legacy_fixed / P1 | 21 | 17 | 1 | 0 | 3 | —/— | — |
| adaptive_vs_legacy_fixed / P2 | 14 | 5 | 1 | 1 | 7 | —/— | — |
| adaptive_vs_legacy_fixed / P5 | 7 | 2 | 1 | 0 | 4 | —/— | — |

**增强触发情况（280 行）**

| 模式 | applied | applied_rate | methods | fallback | enhance 耗时 mean/median (ms) |
|---|---|---|---|---|---|
| none | 0 | 0.0% | {} | 0 | 0.00 / 0.00 |
| adaptive | 146 | 52.1% | {'unsharp': 133, 'clahe': 75, 'gamma': 41} | 0 | 0.60 / 0.36 |
| legacy_fixed | 231 | 82.5% | {'denoise': 231, 'clahe': 231, 'unsharp': 231} | 0 | 151.75 / 157.72 |

**检测（dev 133 车辆行，GT=bbox，主口径 top1@0.25/0.5）**：P 0.99 / R 0.99（TP 132 / FP 1 / FN 1）；all 候选：P 0.99 / R 0.99（TP 132 / FP 2 / FN 1）。（三模式共用同一检测结果；候选来自 PlateDetector(conf=0.10) 一次推理，阈值/IoU 离线枚举。完整 3×3×2 矩阵见 JSON `exp10.detection_133.matrix`。）

### exp11 CPU vs GPU（dev 280；车辆 210 / 车牌裁剪 70 分开；warmup + 3 次重复）

计时口径：每个样本连续重复 3 次（同一进程，逐次 warmup 后），`wall_ms` 含读图 IO；`total_ms` = detection + perspective + enhancement + recognition（不含读图、画质分析、IO）；车辆 210 = dev 中非裁剪输入（C1–C6 车辆 + C7 车辆 = 210），裁剪 70 = P1–P5（dev 70）。

- 环境：CPU `AMD Ryzen 9 7845HX with Radeon Graphics`（逻辑核 None，torch 线程 GPU 运行 None / CPU 运行 None）；GPU `None`；torch None；CUDA None；cv2 None；Ultralytics None。

| 设备 | 记录数 | 重复 | warmup(ms, 8 次) | elapsed(s) | all_280 wall mean/med/P95 | all_280 total mean/med/P95 |
|---|---|---|---|---|---|---|
| gpu | 840 | 3 | 7.84 | 6.4 | 7.4 / 8.5 / 13.3 | 5.6 / 6.8 / 10.8 |
| cpu | 840 | 3 | 32.93 | 46.5 | 55.0 / 58.5 / 104.0 | 53.1 / 56.1 / 103.0 |

**分阶段耗时（mean ms）与加速比（GPU 相对 CPU）**

*全 dev 280*

| 阶段 | GPU mean | CPU mean | 加速比(mean) | GPU P95 | CPU P95 | 加速比(P95) |
|---|---|---|---|---|---|---|
| wall（含 IO） | 7.44 | 55.03 | 7.40× | 13.29 | 104.02 | 7.83× |
| total（不含 IO） | 5.6 | 53.09 | 9.48× | 10.81 | 103.0 | 9.53× |
| detection | 2.91 | 43.37 | 14.90× | 5.08 | 99.58 | 19.60× |
| perspective | 1.19 | 1.39 | 1.17× | 3.28 | 3.64 | 1.11× |
| enhancement | 0.56 | 0.69 | 1.23× | 1.84 | 2.22 | 1.21× |
| recognition | 0.94 | 7.65 | 8.14× | 2.22 | 17.52 | 7.89× |
| quality（画质分析） | 2.49 | 3.75 | 1.51× | 5.2 | 11.18 | 2.15× |

*车辆 210*

| 阶段 | GPU mean | CPU mean | 加速比(mean) | GPU P95 | CPU P95 | 加速比(P95) |
|---|---|---|---|---|---|---|
| wall（含 IO） | 9.01 | 70.56 | 7.83× | 13.94 | 110.91 | 7.96× |
| total（不含 IO） | 7.02 | 68.48 | 9.75× | 11.42 | 109.39 | 9.58× |
| detection | 3.88 | 57.82 | 14.90× | 5.35 | 103.03 | 19.26× |
| perspective | 1.54 | 1.81 | 1.18× | 3.35 | 3.68 | 1.10× |
| enhancement | 0.63 | 0.8 | 1.27× | 1.99 | 2.34 | 1.18× |
| recognition | 0.96 | 8.05 | 8.39× | 2.27 | 17.7 | 7.80× |
| quality（画质分析） | 3.16 | 4.82 | 1.53× | 5.81 | 12.66 | 2.18× |

*裁剪 70*

| 阶段 | GPU mean | CPU mean | 加速比(mean) | GPU P95 | CPU P95 | 加速比(P95) |
|---|---|---|---|---|---|---|
| wall（含 IO） | 2.72 | 8.44 | 3.10× | 4.22 | 11.97 | 2.84× |
| total（不含 IO） | 1.35 | 6.93 | 5.13× | 2.73 | 10.26 | 3.76× |
| detection | None | None | 0.00× | None | None | 0.00× |
| perspective | 0.14 | 0.15 | 1.07× | 0.41 | 0.4 | 0.98× |
| enhancement | 0.32 | 0.35 | 1.09× | 1.35 | 1.38 | 1.02× |
| recognition | 0.89 | 6.44 | 7.24× | 1.59 | 8.71 | 5.48× |
| quality（画质分析） | 0.51 | 0.54 | 1.06× | 0.63 | 0.64 | 1.02× |

**重复一致性 / 跨设备一致性**

| 一致性项 | 结果 | 说明 |
|---|---|---|
| GPU 3 次重复逐图预测一致 | 280/280 | [] |
| GPU GPU 峰值显存 (allocated/reserved MB) | 195.0 / 268.0 | — |
| CPU 3 次重复逐图预测一致 | 280/280 | [] |
| CPU vs GPU 逐图预测一致 | 226/280 | 差异 id: ['v051', 'v052', 'v055', 'v064', 'v066', 'v071', 'v074', 'v075', 'v083', 'v087', 'v099', 'v117', 'v119', 'v123', 'v124', 'v127', 'v128', 'v133', 'v134', 'v135', 'v137', 'v142', 'v160', 'v167', 'v169', 'v170', 'v173', 'v176', 'v178', 'v179', 'v180', 'v184', 'v193', 'v196', 'v232', 'v250', 'v251', 'v254', 'v255', 'v256', 'v257', 'v258', 'v260', 'v263', 'v264', 'v265', 'v267', 'v269', 'v271', 'v280', 'v286', 'v288', 'v291', 'v292'] |
| CPU vs GPU 整牌正确数（大陆 175） | GPU 142 / CPU 140 / n=175 | — |
| GPU 计时运行 vs master 逐图预测一致 | 280/280 | 差异 id: [] |


### exp12 批量稳定性（全量 400 行 × 2 遍，ground_truth.csv 顺序，blind 30 位于第 306–395 张）

口径：全量 400 行连续执行两遍（pass1 计指标、pass2 做重复一致性）；每图推理前用 `GetProcessMemoryInfo` 采样进程内存；耗时漂移按执行顺序每 100 张分段（`segments_100`）与 first50/last50 对照；warmup 调用不计入。

| 遍 | n | 可评 | 整牌 | 字符 micro | 字符 macro | 7 位整牌 | 8 位整牌 | 状态 s/w/f/e | total ms mean/med/P95 | wall ms mean/med/P95 |
|---|---|---|---|---|---|---|---|---|---|---|
| pass1 | 400 | 250 | 204/250 (81.6%) | 1681/1770 (95.0%) | 95.1% | 194/230 | 10/20 | 89/242/69/0 | 5.4 / 5.9 / 10.8 | 7.2 / 7.8 / 13.3 |
| pass2 | 400 | 250 | 204/250 (81.6%) | 1681/1770 (95.0%) | 95.1% | 194/230 | 10/20 | 89/242/69/0 | 5.8 / 6.4 / 11.0 | 7.6 / 8.2 / 13.8 |

**分 split（dev / test / blind）**

| 遍 | split | n(可评) | 整牌 | 字符 micro |
|---|---|---|---|---|
| pass1 | dev | 175 | 142/175 (81.1%) | 1182/1239 (95.4%) |
| pass1 | test | 57 | 48/57 (84.2%) | 376/399 (94.2%) |
| pass1 | blind | 18 | 14/18 (77.8%) | 123/132 (93.2%) |

**耗时漂移（每 100 张 wall 均值，ms）**

| 遍 | 指标 | n | 1–100 | 101–200 | 201–300 | 301–400 | first50 | last50 | 斜率(ms/100 张) |
|---|---|---|---|---|---|---|---|---|---|
| pass1 | wall_ms mean | 400 | 8.83 | 9.19 | 8.37 | 2.63 | 8.12 | 2.69 | -1.85 |
| pass2 | wall_ms mean | 400 | 9.41 | 9.45 | 8.53 | 2.88 | 8.31 | 2.92 | -1.94 |

- pass1 drift 说明：`按 ground_truth.csv 顺序（v001..v300, p001..p100）；blind 30 行位于 p 段（第 306–395 张），在最后 100 张内；warmup 调用不计入。`

**最慢 5 行（pass1 wall）**

| id | 类别 | 子类 | wall_ms | total_ms |
|---|---|---|---|---|
| v163 | C4 | adverse_lpr Foggy 雾天 | 20.27 | 4.29 |
| v166 | C4 | adverse_lpr Foggy 雾天 | 19.69 | 4.07 |
| v165 | C4 | adverse_lpr Foggy 雾天 | 19.67 | 4.04 |
| v164 | C4 | adverse_lpr Foggy 雾天 | 18.07 | 4.34 |
| v133 | C3 | adverse_lpr Night 夜间 | 17.39 | 12.82 |

**内存（psapi GetProcessMemoryInfo；每图推理前采样）与显存**

| 指标 | 值1 | 值2 |
|---|---|---|
| baseline 工作集/峰值工作集 (MB) | 1605.1 | 1612.1 |
| baseline commit/峰值 commit (MB) | 2779.1 | 2785.6 |
| pass1 工作集 min/max/end (MB) | 1605.1 | 1678.6 / 1611.5 |
| pass2 工作集 min/max/end (MB) | 1611.5 | 1681.6 / 1612.7 |
| 工作集 peak（两遍均）(MB) | 1826.9 | 1829.9 |
| commit max / 峰值 (MB) | 2851.6 | 3000.2 |
| GPU 峰值显存 allocated/reserved (MB) | None | None |

**一致性**

| 一致性项 | 结果 |
|---|---|
| pass1 vs pass2 逐图预测一致 | 400/400 |
| pass1 vs pass2 状态一致 | 400/400 |
| pass1 vs pass2 整牌判定一致 | 400/400 |
| bbox 最大绝对差 / 置信度平均绝对差 | 0.0 / 0.0 |
| 两遍 wall 均值 (ms) | 7.25 / 7.57 |
| 预测差异 id | [] |
| master(370 非盲) vs pass1 逐图预测一致 | 370/370（差异 id: []） |


## 3. BGR vs RGB 消融（同图同配置仅 `channel_order` 不同）

评测集合：dev 大陆可靠 175 行（车辆 133 + 车牌裁剪 42）；其余配置完全相同（`enhancement_mode=adaptive`、`plate_crop=auto`）。

| 通道 | 整牌 | 字符 micro | 字符 macro | Σedit | 状态 s/w/f/e | total ms mean/med/P95 |
|---|---|---|---|---|---|---|
| BGR | 34/175 (19.4%) | 764/1239 (61.7%) | 61.3% | 475 | 11/164/0/0 | 6.3 / 6.8 / 11.4 |
| RGB | 142/175 (81.1%) | 1182/1239 (95.4%) | 95.5% | 57 | 60/115/0/0 | 5.9 / 6.6 / 10.4 |

**逐图配对**

| 配对项 | 值 |
|---|---|
| n（配对行） | 175 |
| BGR 正确 / RGB 正确 | 34 / 142 |
| 两者都对 / 两者都错 | 32 / 31 |
| 仅 BGR 对 / 仅 RGB 对 | 2 / 110 |
| 不一致行 / McNemar 精确 p | 112 / 0.0 |
| Σedit BGR / RGB | 475 / 57 |

**按组（车辆 133 / 裁剪 42）与按子类**

| 分组 | n | BGR 对 | RGB 对 | 仅 BGR 对 | 仅 RGB 对 | 都对 | 都错 | Σedit BGR | Σedit RGB | 文本变化行 | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| group/cars_133 | 133 | 26 | 115 | 0 | 89 | 26 | 18 | 342 | 27 | 106 | 0.0000 |
| group/crops_42 | 42 | 8 | 27 | 2 | 21 | 6 | 13 | 133 | 30 | 35 | 0.0001 |
| cat/C1 | 35 | 0 | 35 | 0 | 35 | 0 | 0 | 130 | 0 | 35 | 0.0000 |
| cat/C2 | 35 | 7 | 26 | 0 | 19 | 7 | 9 | 98 | 17 | 28 | 0.0000 |
| cat/C3 | 14 | 5 | 12 | 0 | 7 | 5 | 2 | 19 | 2 | 9 | 0.0156 |
| cat/C5 | 28 | 13 | 24 | 0 | 11 | 13 | 4 | 39 | 5 | 15 | 0.0010 |
| cat/C6 | 21 | 1 | 18 | 0 | 17 | 1 | 3 | 56 | 3 | 19 | 0.0000 |
| cat/P1 | 21 | 0 | 18 | 0 | 18 | 0 | 3 | 101 | 4 | 21 | 0.0000 |
| cat/P2 | 14 | 7 | 6 | 2 | 1 | 5 | 6 | 11 | 17 | 8 | 1.0000 |
| cat/P5 | 7 | 1 | 3 | 0 | 2 | 1 | 4 | 21 | 9 | 6 | 0.5000 |

- 结论：BGR 整牌 34/175（19.4%，字符 micro 61.7%，764/1239）；RGB 整牌 142/175（81.1%，字符 micro 95.4%，1182/1239）。
- 仅 BGR 正确 id：`['p032', 'p033']`；仅 RGB 正确 id 数：110；预测文本变化 id 数：141。
- 说明：结论：LPRNet 训练时 BGR→RGB，推理端应使用 channel_order=rgb；bgr 在整牌上几乎全错（详见上表）。

- 逐图差异明细（`paired_bgr_vs_rgb.changed`，141 行）见 `results/reports/channel_order_ablation.json` 与 `results/experiments/ablation/per_sample.csv`。

## 4. blind 30（仅最终一次运行，不参与调参；单列分子/分母）

blind 30 行：P1 9 / P2 6 / P3 6 / P4 6 / P5 3；位于全量第 306–395 张（p 段）。其中 `mainland_truth` 18 行（P1 9 + P2 6 + P5 3），P3 6 + P4 6 无整牌真值。

| 子集 | n | 可评 | 整牌 | 字符 micro | 状态 s/w/f/e |
|---|---|---|---|---|---|
| P1 | 9 | 9 | 8/9 (88.9%) | 62/63 (98.4%) | 7/2/0/0 |
| P2 | 6 | 6 | 4/6 (66.7%) | 41/48 (85.4%) | 4/2/0/0 |
| P3 | 6 | 0 | — | — | 0/6/0/0 |
| P4 | 6 | 0 | — | — | 0/6/0/0 |
| P5 | 3 | 3 | 2/3 (66.7%) | 20/21 (95.2%) | 0/3/0/0 |
| 合计（可评 18） | 30 | 18 | 14/18 (77.8%) | 123/132 (93.2%) | 11/19/0/0 |

- 盲测 30 行状态：`{'success': 11, 'warning': 19, 'failed': 0, 'error': 0}`；blind 30 行仅在最终一次运行（exp12 pass1，最终配置）出现；未用于调参/选型/阈值选择；分子/分母单列。

## 5. 失败与异常清单（与基线相同口径：master 370 行 + blind 30 行 = FINAL 400 行）

- failed 总数：**69**；大陆可靠标签识别错误（含 failed）：**46**；参考文本不一致（foreign_reference + hk_macau_truth）：**83**。

**failed 按类别**

| 类别 | failed 行数 |
|---|---|
| C3 | 13 |
| C4 | 33 |
| C7 | 23 |

**大陆可靠标签识别错误按类别**

| 类别 | 识别错误行数 |
|---|---|
| C2 | 14 |
| C3 | 3 |
| C5 | 6 |
| C6 | 4 |
| P1 | 4 |
| P2 | 10 |
| P5 | 5 |

**failed id 列表**

`v121, v122, v123, v125, v126, v129, v131, v134, v136, v137, v138, v139, v140, v141, v142, v143, v144, v145, v146, v147, v148, v149, v150, v151, v152, v153, v154, v155, v156, v157, v158, v159, v161, v163, v164, v165, v166, v168, v171, v172, v173, v176, v177, v178, v179, v180, v253, v261, v262, v265, v272, v273, v275, v276, v278, v281, v285, v287, v288, v289, v292, v293, v294, v295, v296, v297, v298, v299, v300`

**大陆可靠标签识别错误 id 列表（按类别）**

- C2（14）：`v051, v052, v060, v064, v065, v071, v072, v087, v089, v092, v094, v096, v099, v100`
- C3（3）：`v111, v115, v119`
- C5（6）：`v184, v193, v194, v195, v196, v198`
- C6（4）：`v232, v240, v247, v250`
- P1（4）：`p005, p022, p024, p029`
- P2（10）：`p032, p033, p034, p035, p036, p038, p041, p043, p045, p047`
- P5（5）：`p095, p096, p098, p099, p100`

**参考文本不一致 id 列表（按类别）**

- C3（2）：`v138, v140`
- C7（41）：`v251, v252, v253, v254, v255, v256, v257, v258, v259, v260, v261, v262, v263, v264, v265, v266, v267, v268, v269, v270, v271, v272, v273, v274, v275, v276, v277, v278, v279, v280, v281, v282, v283, v284, v286, v287, v288, v289, v290, v291, v292`
- P3（20）：`p051, p052, p053, p054, p055, p056, p057, p058, p059, p060, p061, p062, p063, p064, p065, p066, p067, p068, p069, p070`
- P4（20）：`p071, p072, p073, p074, p075, p076, p077, p078, p079, p080, p081, p082, p083, p084, p085, p086, p087, p088, p089, p090`

**issue 原因计数（共 6 种；完整字符串见 failures.issue_counts）**

| issue（截断展示） | 计数 |
|---|---|
| 未检测到车牌（请确认图片包含清晰车牌或目标较小） | 69 |
| 未检测到车牌（检测结果中 bbox 为空） | 69 |
| 车牌识别结果为空（未识别到有效车牌文本） | 69 |
| 地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展） | 41 |
| 地区不支持：澳门车牌（当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，待扩展） | 18 |
| 地区不支持：香港车牌（当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，待扩展） | 8 |


## 6. 环境与产物

| 项 | 值 |
|---|---|
| 运行时间 | 2026-12-22 21:25:18 |
| 平台 | Windows-11-10.0.26300-SP0 |
| Python | 3.13.14 |
| CPU | AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD（逻辑核 24） |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU（1 张；CUDA 可用=True） |
| torch / CUDA | 2.9.1+cu128 / CUDA None |
| OpenCV / Ultralytics / NumPy | 5.1.0 / 8.4.253 / 2.5.5 |

**产物清单**

| 产物 | 说明 |
|---|---|
| `results/reports/experiment_results.json` | 全部关键数字（机器可读） |
| `results/reports/experiment_results.md` | 本文件（人类可读关键数字摘要，由 `scripts/experiments/build_results_md.py` 生成） |
| `results/reports/before_after_optimization.{json,md}` | 优化前后对比（baseline_v1 vs 本轮；若已生成） |
| `results/reports/channel_order_ablation.json` | BGR/RGB 消融全文 |
| `results/reports/detection_diag_c2_c3_c4.{json,md}` | C2/C3/C4 检测与角点诊断（dataset-analyst 探针转正） |
| `results/reports/baseline_v1/` | 优化前 v1 实验产物归档（16:43 版 JSON + 报告 + 旧图） |
| `docs/experiment_report.md` | 完整实验报告（中文详尽；含统计局限、与 95.37% 口径区别、可复现命令） |
| `docs/figures/exp01…exp08_*.png` | 实验图表 |
| `results/experiments/exp01…exp12/{metrics.json,per_sample.csv}` | 每实验指标与逐图记录 |
| `results/experiments/master/`、`exp10/`、`ablation/`、`exp11/`、`exp12/`、`detection/` | 原始逐图记录与元数据 |
| `scripts/run_experiments.py`、`scripts/experiments/*.py` | 一键编排与全部实验/分析/图表/报告脚本 |

---

*生成于 2026-12-22 21:25:20；数据源 `experiment_results.json` generated_at = 2026-12-22 21:25:18；对照基线 `baseline_v1/experiment_results.json` generated_at = 2026-12-22 16:43:55。所有数字均来自实际运行产物，未手填或估计。*
