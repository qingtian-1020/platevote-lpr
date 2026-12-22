# 优化前后对比（baseline_v1 → 优化后重跑）

- **基线**：`results\reports\baseline_v1\experiment_results.json`（generated_at 2026-12-22 16:43:55；C2 角点排序修复前、校验门控/性能优化前）。
- **优化后**：`results\reports\experiment_results.json`（generated_at 2026-12-22 21:25:18；C2 角点排序修复 + 校验门控 + 透视 ROI + cv2 线程 8 + half FP16 + 检测 fast path 等）。
- **本文件生成**：2026-12-22 21:32:47；脚本 `scripts/experiments/before_after_optimization.py`。
- **口径**：整牌/字符仅 `label_scope=mainland_truth`；failed 计错不剔除；字符 micro = 1 − Σedit/Σlen(gt)；逐子集为 FINAL 400 行（master 370 + exp12 pass1 blind 30）。Δ 为「优化后 − 基线」，单位百分点（pp）或 ms。

## 1. 核心指标前后对比（exp01–exp09 / exp10 / exp11 / exp12 / blind）

数据来源：exp01–exp09、exp12、blind 由 per_sample 逐行重算（与 `experiment_results.json` 同口径）；exp10/exp11 取 JSON（见 §5）。

| 实验/子集 | n | 旧整牌 | 新整牌 | Δ整牌 | 旧字符 | 新字符 | 旧状态 s/w/f/e | 新状态 s/w/f/e | 旧 total 均值 ms | 新 total 均值 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exp01 C1 正常光照车辆 | 50 | 50/50 (100.0%) | 50/50 (100.0%) | +0.0pp | 350/350 (100.0%) | 350/350 (100.0%) | 42/8/0/0 | 46/4/0/0 | 122 | 10 |
| exp01 P1 蓝牌裁剪 | 30 | 25/30 (83.3%) | 26/30 (86.7%) | +3.3pp | 204/210 (97.1%) | 205/210 (97.6%) | 24/6/0/0 | 23/7/0/0 | 3 | 2 |
| exp01 C1+P1 合并 | 80 | 75/80 (93.8%) | 76/80 (95.0%) | +1.2pp | 554/560 (98.9%) | 555/560 (99.1%) | 66/14/0/0 | 69/11/0/0 | 77 | 7 |
| exp02 C3 CCPD-DB 夜间（可评） | 20 | 15/20 (75.0%) | 17/20 (85.0%) | +10.0pp | 129/140 (92.1%) | 137/140 (97.9%) | 0/19/1/0 | 0/20/0/0 | 125 | 9 |
| exp02 C3 adverse Night（无真值） | 17 | — | — | — | — | — | 0/8/9/0 | 0/7/10/0 | 659 | 7 |
| exp02 C3 澳门夜间雨街 | 3 | — | — | — | — | — | 0/0/3/0 | 0/0/3/0 | 47 | 3 |
| exp04 C2 Rotate 旋转 | 25 | 8/25 (32.0%) | 18/25 (72.0%) | +40.0pp | 102/175 (58.3%) | 159/175 (90.9%) | 5/18/2/0 | 5/20/0/0 | 117 | 9 |
| exp04 C2 Tilt 倾斜 | 25 | 13/25 (52.0%) | 18/25 (72.0%) | +20.0pp | 120/175 (68.6%) | 155/175 (88.6%) | 3/21/1/0 | 1/24/0/0 | 118 | 9 |
| exp04 C2 合并 | 50 | 21/50 (42.0%) | 36/50 (72.0%) | +30.0pp | 222/350 (63.4%) | 314/350 (89.7%) | 8/39/3/0 | 6/44/0/0 | 117 | 9 |
| exp05 C5 Blur 模糊 | 20 | 12/20 (60.0%) | 14/20 (70.0%) | +10.0pp | 126/140 (90.0%) | 133/140 (95.0%) | 0/20/0/0 | 0/20/0/0 | 128 | 9 |
| exp05 C5 FN 远距小牌 | 20 | 19/20 (95.0%) | 20/20 (100.0%) | +5.0pp | 139/140 (99.3%) | 140/140 (100.0%) | 0/20/0/0 | 0/20/0/0 | 124 | 9 |
| exp05 C5 合并 | 40 | 31/40 (77.5%) | 34/40 (85.0%) | +7.5pp | 265/280 (94.6%) | 273/280 (97.5%) | 0/40/0/0 | 0/40/0/0 | 126 | 9 |
| exp06 C6 反光/遮挡 | 30 | 25/30 (83.3%) | 26/30 (86.7%) | +3.3pp | 191/210 (91.0%) | 206/210 (98.1%) | 4/26/0/0 | 2/28/0/0 | 128 | 9 |
| exp07 P2 绿牌 8 位 | 20 | 10/20 (50.0%) | 10/20 (50.0%) | +0.0pp | 136/160 (85.0%) | 136/160 (85.0%) | 12/8/0/0 | 12/8/0/0 | 3 | 1 |
| exp08 P3 港澳裁剪 | 20 | — | — | — | — | — | 0/20/0/0 | 0/20/0/0 | 5 | 2 |
| exp08 C7 港澳 | 19 | — | — | — | — | — | 0/5/14/0 | 0/6/13/0 | 61 | 5 |
| exp08 港澳合并 | 39 | — | — | — | — | — | 0/25/14/0 | 0/26/13/0 | 32 | 4 |
| exp09 P4 外国裁剪 | 20 | — | — | — | — | — | 0/20/0/0 | 0/20/0/0 | 2 | 1 |
| exp09 C7 外国 AMVD | 31 | — | — | — | — | — | 0/20/11/0 | 0/21/10/0 | 48 | 8 |
| exp09 外国合并 | 51 | — | — | — | — | — | 0/40/11/0 | 0/41/10/0 | 30 | 5 |
| exp10/11 dev 280 全量（整牌口径=大陆 175） | 280 | 125/175 (71.4%) | 142/175 (81.1%) | +9.7pp | 1087/1239 (87.7%) | 1182/1239 (95.4%) | 62/165/53/0 | 60/171/49/0 | 101 | 6 |
| exp12 全量 400（含盲测） | 400 | 181/250 (72.4%) | 204/250 (81.6%) | +9.2pp | 1555/1770 (87.9%) | 1681/1770 (95.0%) | 90/237/73/0 | 89/242/69/0 | 107 | 6 |
| exp12 大陆 250 | 250 | 181/250 (72.4%) | 204/250 (81.6%) | +9.2pp | 1555/1770 (87.9%) | 1681/1770 (95.0%) | 90/156/4/0 | 89/161/0/0 | 94 | 7 |
| blind 30（P1 9/P2 6/P3 6/P4 6/P5 3） | 30 | 13/18 (72.2%) | 14/18 (77.8%) | +5.6pp | 121/132 (91.7%) | 123/132 (93.2%) | 11/19/0/0 | 11/19/0/0 | 4 | 2 |
| blind 30 可评 18（mainland_truth） | 18 | 13/18 (72.2%) | 14/18 (77.8%) | +5.6pp | 121/132 (91.7%) | 123/132 (93.2%) | 11/7/0/0 | 11/7/0/0 | 4 | 2 |

注：exp02 的 CCPD-DB 与 exp05 的 C5 为可评大陆行；C3 adverse/Macau、C4、C7 无整牌真值；`—` 表示无真值或未运行。`total ms` 为 pipeline 内部 stage 之和（不含 IO/质控）；与旧版同口径，但新版透视 ROI/线程/FP16/fast path 后显著下降（详见 §5）。

## 2. 逐子集前后对比（按 cat_code + sub_name；含盲测）

| 子集 | n | 盲测 | 旧整牌 | 新整牌 | Δ整牌 | 旧字符 | 新字符 | 旧状态 | 新状态 | 旧 wall ms | 新 wall ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | 50 | 0 | 50/50 (100.0%) | 50/50 (100.0%) | +0.0pp | 350/350 (100.0%) | 350/350 (100.0%) | 42/8/0/0 | 46/4/0/0 | 136 | 12 |
| C2 Rotate | 25 | 0 | 8/25 (32.0%) | 18/25 (72.0%) | +40.0pp | 102/175 (58.3%) | 159/175 (90.9%) | 5/18/2/0 | 5/20/0/0 | 130 | 11 |
| C2 Tilt | 25 | 0 | 13/25 (52.0%) | 18/25 (72.0%) | +20.0pp | 120/175 (68.6%) | 155/175 (88.6%) | 3/21/1/0 | 1/24/0/0 | 131 | 11 |
| C3 CCPD-DB | 20 | 0 | 15/20 (75.0%) | 17/20 (85.0%) | +10.0pp | 129/140 (92.1%) | 137/140 (97.9%) | 0/19/1/0 | 0/20/0/0 | 138 | 11 |
| C3 adverse Night | 17 | 0 | — | — | — | — | — | 0/8/9/0 | 0/7/10/0 | 788 | 13 |
| C3 澳门夜间雨街 | 3 | 0 | — | — | — | — | — | 0/0/3/0 | 0/0/3/0 | 47 | 7 |
| C4 DAWN 雨天 | 12 | 0 | — | — | — | — | — | 0/2/10/0 | 0/0/12/0 | 53 | 6 |
| C4 DAWN 雾天 | 6 | 0 | — | — | — | — | — | 0/0/6/0 | 0/0/6/0 | 34 | 5 |
| C4 adverse Foggy | 22 | 0 | — | — | — | — | — | 0/6/16/0 | 0/7/15/0 | 202 | 11 |
| C5 Blur | 20 | 0 | 12/20 (60.0%) | 14/20 (70.0%) | +10.0pp | 126/140 (90.0%) | 133/140 (95.0%) | 0/20/0/0 | 0/20/0/0 | 142 | 11 |
| C5 FN | 20 | 0 | 19/20 (95.0%) | 20/20 (100.0%) | +5.0pp | 139/140 (99.3%) | 140/140 (100.0%) | 0/20/0/0 | 0/20/0/0 | 139 | 11 |
| C6 Challenge | 30 | 0 | 25/30 (83.3%) | 26/30 (86.7%) | +3.3pp | 191/210 (91.0%) | 206/210 (98.1%) | 4/26/0/0 | 2/28/0/0 | 144 | 11 |
| C7 外国 AMVD | 31 | 0 | — | — | — | — | — | 0/20/11/0 | 0/21/10/0 | 51 | 9 |
| C7 澳门车辆 | 11 | 0 | — | — | — | — | — | 0/5/6/0 | 0/6/5/0 | 75 | 8 |
| C7 香港街景 | 8 | 0 | — | — | — | — | — | 0/0/8/0 | 0/0/8/0 | 51 | 10 |
| P1 蓝牌裁剪 | 30 | 9 | 25/30 (83.3%) | 26/30 (86.7%) | +3.3pp | 204/210 (97.1%) | 205/210 (97.6%) | 24/6/0/0 | 23/7/0/0 | 5 | 3 |
| P2 绿牌 8 位 | 20 | 6 | 10/20 (50.0%) | 10/20 (50.0%) | +0.0pp | 136/160 (85.0%) | 136/160 (85.0%) | 12/8/0/0 | 12/8/0/0 | 5 | 3 |
| P3 港澳裁剪 | 20 | 6 | — | — | — | — | — | 0/20/0/0 | 0/20/0/0 | 6 | 4 |
| P4 外国裁剪 | 20 | 6 | — | — | — | — | — | 0/20/0/0 | 0/20/0/0 | 4 | 2 |
| P5 模糊/远距/旋转裁剪 | 10 | 3 | 4/10 (40.0%) | 5/10 (50.0%) | +10.0pp | 58/70 (82.9%) | 60/70 (85.7%) | 0/10/0/0 | 0/10/0/0 | 8 | 5 |


## 3. 失败、假通过与关键样本

| 指标 | 基线 | 优化后 |
| --- | --- | --- |
| failed 行数 | 73 | 69 |
| 大陆误识行数（mainland_misrecognized） | 69 | 46 |
| 参考不一致行数（hk_macau_truth + foreign_reference，参考一致率口径） | 83 | 83 |
| 大陆假通过（success 且整牌错） | 4 | 4 |
| 非大陆 success 行数（门控后应为 0） | 0 | 0 |
| C7 预测为大陆牌格式行数 | 16 | 14 |

**按子类：failed 行数（旧 → 新）**

| 子集 | 旧 failed | 新 failed |
| --- | --- | --- |
| C2 Rotate | 2 | 0 |
| C2 Tilt | 1 | 0 |
| C3 CCPD-DB | 1 | 0 |
| C3 adverse Night | 9 | 10 |
| C3 澳门夜间雨街 | 3 | 3 |
| C4 DAWN 雨天 | 10 | 12 |
| C4 DAWN 雾天 | 6 | 6 |
| C4 adverse Foggy | 16 | 15 |
| C7 外国 AMVD | 11 | 10 |
| C7 澳门车辆 | 6 | 5 |
| C7 香港街景 | 8 | 8 |

**按子类：大陆误识行数（旧 → 新）**

| 子集 | 旧误识 | 新误识 |
| --- | --- | --- |
| C2 Rotate | 17 | 7 |
| C2 Tilt | 12 | 7 |
| C3 CCPD-DB | 5 | 3 |
| C5 Blur | 8 | 6 |
| C5 FN | 1 | 0 |
| C6 Challenge | 5 | 4 |
| P1 蓝牌裁剪 | 5 | 4 |
| P2 绿牌 8 位 | 10 | 10 |
| P5 模糊/远距/旋转裁剪 | 6 | 5 |

**假通过（大陆，success 且整牌错）**

- 基线：`['p005', 'p034', 'p036', 'p045']`
- 优化后：`['v072', 'p034', 'p036', 'p045']`
- 非大陆 success 行：基线 `[]` → 优化后 `[]`
- C7 大陆牌格式预测：基线 `['v251', 'v257', 'v260', 'v261', 'v263', 'v265', 'v266', 'v267', 'v269', 'v270', 'v274', 'v277', 'v278', 'v280', 'v286', 'v292']` → 优化后 `['v254', 'v256', 'v260', 'v263', 'v264', 'v266', 'v267', 'v269', 'v274', 'v279', 'v280', 'v283', 'v286', 'v291']`
- 新失败（优化后 failed 而基线非 failed）：`['v123', 'v125', 'v142', 'v144', 'v173', 'v176', 'v178', 'v261', 'v265', 'v278', 'v288', 'v292']`
- 已修复失败（基线 failed 而优化后非 failed）：`['v051', 'v075', 'v079', 'v119', 'v124', 'v162', 'v167', 'v169', 'v175', 'v254', 'v255', 'v258', 'v264', 'v283', 'v290', 'v291']`
- 新增大陆误识：`['v099', 'v198', 'v232']`；修复误识（基线误识而优化后整牌对）：`['v053', 'v055', 'v062', 'v066', 'v067', 'v069', 'v070', 'v073', 'v074', 'v075', 'v079', 'v082', 'v083', 'v086', 'v090', 'v095', 'v105', 'v113', 'v181', 'v188', 'v200', 'v211', 'v230', 'v235', 'p003', 'p092']`

**关键样本（旧 → 新）**

| id | 类别 | label_scope | 真值/参考 | 旧 status/pred | 新 status/pred | 旧地区 | 新地区 | 旧 error/issue | 新 error/issue |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v060 | C2/C2 Rotate | mainland_truth | 鲁A1500W | warning / 皖A1500DW | warning / 皖A1500W | mainland | mainland | [] | [] |
| v099 | C2/C2 Tilt | mainland_truth | 鲁R689A5 | warning / 鲁R689A5 | warning / 粤R689A5 | mainland | mainland | [] | [] |
| v075 | C2/C2 Rotate | mainland_truth | 皖AR552Y | failed / ∅ | warning / 皖AR552Y | unknown | mainland | 未检测到车牌（请确认图片包含清晰车牌或目标较小） | [] |
| v299 | C7/C7 香港街景 | none |  | failed / ∅ | failed / ∅ | unknown | unknown | 透视矫正失败：角点无效：车牌长宽比异常（0.87，合理范围 1.0–9.0） | 未检测到车牌（请确认图片包含清晰车牌或目标较小） |
| v260 | C7/C7 外国 AMVD | foreign_reference | BAD0000 | warning / 皖AD00008 | warning / 皖AD0006 | foreign (待扩展) | foreign (待扩展) | ["地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）"] | ["地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）"] |
| v127 | C3/C3 adverse Night | none |  | warning / 皖A0NBK6 | warning / 皖AXNBR7 | mainland | mainland | [] | [] |
| v133 | C3/C3 adverse Night | none |  | warning / 皖D4033 | warning / 皖D4008 | mainland | mainland | [] | [] |
| p005 | P1/P1 蓝牌裁剪 | mainland_truth | 豫LJ9979 | success / 皖LJ9979F | warning / 皖LJ9979F | mainland | mainland | [] | [] |
| p034 | P2/P2 绿牌 8 位 | mainland_truth | 皖AD18887 | success / 皖AD1887 | success / 皖AD1887 | mainland | mainland | [] | [] |
| p036 | P2/P2 绿牌 8 位 | mainland_truth | 皖AD03406 | success / 皖AA0706 | success / 皖AA0706 | mainland | mainland | [] | [] |
| p045 | P2/P2 绿牌 8 位 | mainland_truth | 皖AD41988 | success / 皖AD4198 | success / 皖AD4198 | mainland | mainland | [] | [] |
| p092 | P5/P5 模糊/远距/旋转裁剪 | mainland_truth | 皖AF211L | warning / 皖AFZ11L1 | warning / 皖AF211L | mainland | mainland | [] | [] |


**优化后 failed 清单（按子类）**

- C3 adverse Night（10）：`['v121', 'v122', 'v123', 'v125', 'v126', 'v129', 'v131', 'v134', 'v136', 'v137']`
- C3 澳门夜间雨街（3）：`['v138', 'v139', 'v140']`
- C4 DAWN 雨天（12）：`['v141', 'v142', 'v143', 'v144', 'v145', 'v146', 'v147', 'v148', 'v149', 'v150', 'v151', 'v152']`
- C4 DAWN 雾天（6）：`['v153', 'v154', 'v155', 'v156', 'v157', 'v158']`
- C4 adverse Foggy（15）：`['v159', 'v161', 'v163', 'v164', 'v165', 'v166', 'v168', 'v171', 'v172', 'v173', 'v176', 'v177', 'v178', 'v179', 'v180']`
- C7 外国 AMVD（10）：`['v253', 'v261', 'v262', 'v265', 'v272', 'v273', 'v275', 'v276', 'v278', 'v281']`
- C7 澳门车辆（5）：`['v285', 'v287', 'v288', 'v289', 'v292']`
- C7 香港街景（8）：`['v293', 'v294', 'v295', 'v296', 'v297', 'v298', 'v299', 'v300']`

**优化后大陆误识清单（按子类）**

- C2 Rotate（7）：`['v051', 'v052', 'v060', 'v064', 'v065', 'v071', 'v072']`
- C2 Tilt（7）：`['v087', 'v089', 'v092', 'v094', 'v096', 'v099', 'v100']`
- C3 CCPD-DB（3）：`['v111', 'v115', 'v119']`
- C5 Blur（6）：`['v184', 'v193', 'v194', 'v195', 'v196', 'v198']`
- C6 Challenge（4）：`['v232', 'v240', 'v247', 'v250']`
- P1 蓝牌裁剪（4）：`['p005', 'p022', 'p024', 'p029']`
- P2 绿牌 8 位（10）：`['p032', 'p033', 'p034', 'p035', 'p036', 'p038', 'p041', 'p043', 'p045', 'p047']`
- P5 模糊/远距/旋转裁剪（5）：`['p095', 'p096', 'p098', 'p099', 'p100']`

## 4. C2/C3/C4 检测与角点诊断（最终口径）

- 基线诊断：`results/reports/baseline_v1/detection_diag_c2_c3_c4.json`（2026-12-22 19:54:00；优化前）。
- 优化后诊断：`results/reports/detection_diag_c2_c3_c4.json`（2026-12-22 21:32:44；已重跑）。

**检测配置矩阵（命中 = top1 IoU≥0.5；C4 无 GT bbox，仅'检出/28'；角点误差 = keypoints 与 GT bbox 角点均值 px）**

基线（优化前）：

| 配置 (imgsz/conf) | C2（Rotate+Tilt） | C3（Night+澳门） | C4（雨雾，无 GT） |
| --- | --- | --- | --- |
| 640/0.25 | 检出 34/35，命中 34/35，角点误差 16.62 | 检出 18/28，命中 13/14，角点误差 5.69 | 检出 7/28 |
| 640/0.15 | 检出 35/35，命中 34/35，角点误差 19.23 | 检出 19/28，命中 13/14，角点误差 5.69 | 检出 8/28 |
| 640/0.10 | 检出 35/35，命中 34/35，角点误差 19.23 | 检出 20/28，命中 13/14，角点误差 5.69 | 检出 9/28 |
| 960/0.25 | 检出 34/35，命中 30/35，角点误差 37.91 | 检出 21/28，命中 12/14，角点误差 14.79 | 检出 8/28 |
| 960/0.15 | 检出 34/35，命中 30/35，角点误差 37.91 | 检出 22/28，命中 12/14，角点误差 14.79 | 检出 10/28 |
| 1280/0.25 | 检出 29/35，命中 24/35，角点误差 40.37 | 检出 16/28，命中 9/14，角点误差 13.34 | 检出 11/28 |
| 1280/0.15 | 检出 31/35，命中 24/35，角点误差 44.34 | 检出 16/28，命中 9/14，角点误差 13.34 | 检出 11/28 |

优化后：

| 配置 (imgsz/conf) | C2（Rotate+Tilt） | C3（Night+澳门） | C4（雨雾，无 GT） |
| --- | --- | --- | --- |
| 640/0.25 | 检出 35/35，命中 35/35，角点误差 17.11 | 检出 19/28，命中 14/14，角点误差 7.03 | 检出 5/28 |
| 640/0.15 | 检出 35/35，命中 35/35，角点误差 17.11 | 检出 19/28，命中 14/14，角点误差 7.03 | 检出 5/28 |
| 640/0.10 | 检出 35/35，命中 35/35，角点误差 17.11 | 检出 19/28，命中 14/14，角点误差 7.03 | 检出 5/28 |
| 960/0.25 | 检出 34/35，命中 30/35，角点误差 37.92 | 检出 22/28，命中 12/14，角点误差 14.79 | 检出 10/28 |
| 960/0.15 | 检出 34/35，命中 30/35，角点误差 37.92 | 检出 22/28，命中 12/14，角点误差 14.79 | 检出 10/28 |
| 1280/0.25 | 检出 31/35，命中 24/35，角点误差 44.34 | 检出 16/28，命中 9/14，角点误差 13.34 | 检出 11/28 |
| 1280/0.15 | 检出 31/35，命中 24/35，角点误差 44.34 | 检出 16/28，命中 9/14，角点误差 13.34 | 检出 11/28 |

**兜底策略（基线）**

| 策略 | C2 | C3 | C4 | 二次触发 |
| --- | --- | --- | --- | --- |
| P0 仅 640/0.25 | 命中 34/35 | 命中 18/14 | 检出 7/28 | C2 触发 0 / C3 触发 0 / C4 触发 0 |
| P1 640/0.25 → 960/0.10 | 命中 34/35 | 命中 22/14 | 检出 12/28 | C2 触发 1 / C3 触发 10 / C4 触发 21 |
| P2 640/0.25 → conf<0.35 或 miss → 960/0.10 | 命中 34/35 | 命中 22/14 | 检出 11/28 | C2 触发 1 / C3 触发 10 / C4 触发 22 |
| P3 P2 → 仍 miss → enh960/0.10 | 命中 34/35 | 命中 22/14 | 检出 11/28 | C2 触发 1 / C3 触发 10 / C4 触发 22 |
| P4 640/0.25 → 960/0.10 → enh960/0.10（均 no_det） | 命中 34/35 | 命中 22/14 | 检出 12/28 | C2 触发 1 / C3 触发 10 / C4 触发 21 |
| P5 640/0.25 → 960/0.15 → enh960/0.10 | 命中 34/35 | 命中 22/14 | 检出 11/28 | C2 触发 1 / C3 触发 10 / C4 触发 22 |

**兜底策略（优化后）**

| 策略 | C2 | C3 | C4 | 二次触发 |
| --- | --- | --- | --- | --- |
| P0 仅 640/0.25 | 命中 35/35 | 命中 19/14 | 检出 5/28 | C2 触发 0 / C3 触发 0 / C4 触发 0 |
| P1 640/0.25 → 960/0.10 | 命中 35/35 | 命中 24/14 | 检出 11/28 | C2 触发 0 / C3 触发 9 / C4 触发 23 |
| P2 640/0.25 → conf<0.35 或 miss → 960/0.10 | 命中 35/35 | 命中 23/14 | 检出 11/28 | C2 触发 0 / C3 触发 10 / C4 触发 23 |
| P3 P2 → 仍 miss → enh960/0.10 | 命中 35/35 | 命中 23/14 | 检出 11/28 | C2 触发 0 / C3 触发 10 / C4 触发 23 |
| P4 640/0.25 → 960/0.10 → enh960/0.10（均 no_det） | 命中 35/35 | 命中 24/14 | 检出 11/28 | C2 触发 0 / C3 触发 9 / C4 触发 23 |
| P5 640/0.25 → 960/0.15 → enh960/0.10 | 命中 35/35 | 命中 23/14 | 检出 11/28 | C2 触发 0 / C3 触发 10 / C4 触发 23 |

**优化后诊断结论（`key_findings`，原文）**

- **单配置矩阵**：640/0.25（fast）：C2 hit 35/35、C3 hit 14/14（检出 19/28）、C4 检出 5/28。C2 未命中：无；C3 有 GT 的 14 张中未命中：无；C4 在 640/0.25 下检出 5/28（fast 480×288 下偏低，且 C4 无 GT bbox，仅'是否出框'；基线 640 方形 predict 为 7/28，见 §4）。
- **降 conf**：640/0.25→0.15→0.10 下 C2 hit 35→35→35、C3 hit 14→14→14、C4 检出 5→5→5/28。三档结果相同，因为检测器默认 `fallback_conf=0.10`（常规阈值无检出时复用同一预测张量按 0.10 二次解码），0.25/0.15 实际已含 0.10 兜底；故 640 档下再显式降 conf 无额外收益，若低分框参与识别需配合复核。C4 检出 5/28 已是 0.10 兜底后的结果。
- **提高 imgsz（960/1280，predict 路径）**：960/0.10（predict）：C2 hit 30/35、C3 hit 12/14（检出 22/28）、C4 检出 10/28；1280/0.10（predict）：C2 hit 24/35、C3 hit 9/14（检出 16/28）、C4 检出 11/28。C4 检出提升（960/0.10 10/28、1280/0.10 11/28），但 **C2 命中与角点误差显著变差**（C2 hit 35/35→30/35→24/35，未命中：v071、v073、v074、v075、v094 / v062、v066、v070、v071、v073、v074、v075、v093、v094、v095、v099；角点误差均值 17.11→37.92→44.34 px），且 960/1280 走 predict 路径、与 640 fast 路径不同源。→ 不能全局提高 imgsz，重方案只适合作失败兜底。
- **增强后再检测（enh*）**：enh640/0.25 的 C2/C3 命中 35/14（vs 640/0.25 的 35/14）、C4 检出 5/28（vs 5/28）；enh960/0.10 的 C2 31/35、C3 11/14、C4 7/28 —— 增强对检测没有净收益且增加耗时（enh 触发时另计 enh_ms），不作为常规路径。
- **ROI 二次检测路线否决**：roi640/0.15_m0.5 的 C2 hit 0/35、C3 hit 0/14（虽检出 C3 17/28）、C4 检出 5/28；roi960/0.10_m0.5 的 C2 hit 0/35、C3 hit 0/14、C4 检出 0/28。二次裁剪的输入不适合当前检测器/预处理，命中为 0/近 0 → 不采用；与 C2 精修（改角点/长宽比/ROI 投影）结论呼应。
- **兜底策略**：P0（仅 640/0.25）C2 35/35、C3 hit 19/28、C4 检出 5/28；P1（加 960/0.10 兜底）C2 35/35、C3 hit 24/28、C4 检出 11/28（触发 C2 0/35、C3 9/28、C4 23/28；均摊耗时 C2 7.2 ms、C3 6.9 ms（p95 15.1 ms）、C4 12.8 ms（p95 17.6 ms））；P3/P4/P5 的增强兜底在命中/检出上与 P1 持平或更少、C4 均摊耗时升到 23.9 ms。→ **推荐 P1**（P2 等价但有「二次无检出时丢首检低分框」的风险，本数据未触发）。
- **C2/C3 角点几何诊断（开发期，非最终评测；中间版本，口径与最终 exp04 不同）**：GT 角点直接矫正（`gt`）下 C2 33/35、C3 13/14 —— 即使角点完美，C2 仍有 2 张、C3 仍有 1 张识别不对（OCR/字符混淆上限）。当前检测角点 `base` 下 C2 23/35（错 12 张）、C3 11/14（错 3 张）；若以 gt 为上限，C2 至多约 10 张可由角点几何改善；长宽比先验 1.04 `exp1.04` 下 C2 25/35。→ C2 错误是「角点几何 + OCR」双来源，角点精修可回收部分而非全部。

注：诊断脚本 `scripts/experiments/build_det_diag.py` 单独调用 detector（不含透视/识别/校验），仅用于定位检测/角点瓶颈；最终指标以 §1–§2 的完整 pipeline 结果为准。

## 4.5 优化措施逐项归因（warp 插值 A/B、C2 双几何、0.10 兜底、校验器重分类、透视、TTA）

数据来源：`results/reports/lead_eval_linear.json` / `lead_eval_cubic_ab.json`（lead 的 dev 210 逐行评测，冻结代码 + `tools/tmp/eval_now.py`）、`tools/tmp/tta_final_eval.txt`（TTA 候选规则 A/B/C）与本脚本的 400 行逐行记录；全 400 行用 master+exp12 pass1，dev 210 与 master 的交叉核对见 §4.5.6 末。

### 4.5.1 warp 插值 A/B（linear 保留 vs cubic；均为冻结后代码，仅插值不同）

- **整牌（mainland_truth dev 133）**：linear **115/133** vs cubic **112/133**（差 +3 行）。

| 类别 | n(可评) | linear 整牌 | cubic 整牌 | Δ(linear−cubic) |
| --- | --- | --- | --- | --- |
| C1 | 35 | 35/35 | 35/35 | +0 |
| C2 | 35 | 26/35 | 25/35 | +1 |
| C3 | 14 | 12/14 | 10/14 | +2 |
| C4 | 0 | — | — | — |
| C5 | 28 | 23/28 | 23/28 | +0 |
| C6 | 21 | 19/21 | 19/21 | +0 |
| C7 | 0 | — | — | — |

整牌对错不同的行：

| id | 类 | GT | linear pred | cubic pred | 胜出 |
| --- | --- | --- | --- | --- | --- |
| v099 | C2 | 鲁R689A5 | 鲁R689A5 | 皖R689A5 | linear |
| v105 | C3 | 皖AG569X | 皖AG569X | 皖AG569A | linear |
| v120 | C3 | 皖A04580 | 皖A04580 | 皖AD4580 | linear |

状态不同的行（预测文本相同，仅 warning/success 边界不同）：

| id | 类 | GT | pred | linear 状态 | cubic 状态 |
| --- | --- | --- | --- | --- | --- |
| v022 | C1 | 皖AX696V | 皖AX696V | warning | success |
| v047 | C1 | 皖A61M16 | 皖A61M16 | warning | success |
| v048 | C1 | 皖AH2C30 | 皖AH2C30 | warning | success |
| v056 | C2 | 皖AR3305 | 皖AR3305 | warning | success |
| v081 | C2 | 皖SHT528 | 皖SHT528 | warning | success |
| v093 | C2 | 皖AW5N86 | 皖AW5N86 | warning | success |
| v236 | C6 | 皖A863D2 | 皖A863D2 | warning | success |

- **结论**：保留 **linear** 插值。整牌比 cubic 多 3 行（C2 +1、C3 +2），且 3 张 C1 borderline 图在 linear 下为 warning（cubic 变 success，属边界放松）；cubic 无整牌增益。

### 4.5.2 C2 倾斜双几何（触发式 rectprior 候选）

- **触发 36/210**（C2 15、C7 10、C6 4、C1 3、C3 2、C5 2）；触发原因：{'v/u=0.270<0.28': 1, 'v/u=0.266<0.28': 1, 'v/u=0.260<0.28': 1, 'v/u=0.268<0.28': 1, 'v_angle=114.2°': 1, 'v_angle=110.9°': 1, 'v_angle=58.4°': 1, 'v/u=0.255<0.28': 1, 'v/u=0.261<0.28': 1, 'v_angle=164.3°': 1, 'v_angle=65.6°': 1, 'v/u=0.031<0.28': 1, 'v_angle=109.7°': 1, 'v/u=0.217<0.28': 1, 'v_angle=114.3°': 1, 'v/u=0.269<0.28': 1, 'v_angle=111.3°': 1, 'v_angle=68.8°': 1, 'v_angle=117.8°': 1, 'v/u=0.274<0.28': 1, 'v_angle=68.9°': 1, 'v_angle=112.6°': 1, 'v_angle=114.4°': 1, 'v_angle=70.2°': 1, 'v_angle=68.6°': 1, 'v_angle=110.3°': 1, 'v/u=0.213<0.28': 1, 'v/u=0.257<0.28': 1, 'v/u=0.221<0.28': 1, 'v/u=0.230<0.28': 1, 'v/u=0.239<0.28': 1, 'v/u=0.248<0.28': 1, 'v/u=0.271<0.28': 1, 'v/u=0.278<0.28': 1, 'v/u=0.262<0.28': 1, 'v_angle=161.0°': 1}。**选中 rectprior 14** 行（C2 8、C7 4、C1 2）。
- 触发行中可评大陆 26 行、整牌正确 21；选中 rectprior 的可评大陆 10 行中整牌正确 7。

| id | 类 | GT | pred | base 置信度 | rectprior 置信度 | 整牌 |
| --- | --- | --- | --- | --- | --- | --- |
| v019 | C1 | 皖AL0U66 | 皖AL0U66 | 1.000 | 1.000 | ✓ |
| v033 | C1 | 皖AH0V03 | 皖AH0V03 | 0.996 | 1.000 | ✓ |
| v052 | C2 | 浙CP33E2 | 浙CP33E2 | 0.867 | 0.886 | ✓ |
| v055 | C2 | 皖AZ079M | 皖AZ079M | 0.908 | 0.999 | ✓ |
| v074 | C2 | 皖M3B488 | 皖A3B46 | 0.834 | 0.924 | ✗ |
| v083 | C2 | 渝F288K3 | 皖F288K3 | 0.791 | 1.000 | ✗ |
| v085 | C2 | 皖AFM360 | 皖AFM360 | 0.930 | 0.931 | ✓ |
| v087 | C2 | 浙AR6R01 | 皖AD6R01 | 0.737 | 0.763 | ✗ |
| v093 | C2 | 皖AW5N86 | 皖AW5N86 | 0.969 | 0.999 | ✓ |
| v094 | C2 | 皖HA525A | 皖HA525A | 0.836 | 0.932 | ✓ |
| v255 | C7 | LR33TEE | 皖KEX17 | 0.580 | 0.582 | ✗ |
| v256 | C7 | DL1N4266 | 皖AN4268 | 0.877 | 0.897 | ✗ |
| v286 | C7 | MY3631 | 皖MY3631 | 0.927 | 0.981 | ✗ |
| v288 | C7 | MR1697 | 皖A7 | 0.612 | 0.795 | ✗ |

- 前置实验（`tools/tmp/exp_c2_dual3.log`，49 行子集 = C2 35 + C3 14）：`base` C2 23/35 → `base|rp` **C2 27/35（+4）**；冻结实现取「触发时跑 rectprior 候选，置信度更高才采用」；触发会额外增加透视/增强/识别耗时，故只在倾斜触发条件下启用。
- 归因说明：C2 的最终提升来自 **角点排序修复 + 双几何候选 + TTA/raw_bgr + 校验器** 共同作用；上表为双几何在冻结代码下的实际触发/采用统计。

### 4.5.3 检测 0.10 兜底（640 常规阈值无检出时复用同一预测以 0.10 再解码）

- 全 400 行中 `detection_fallback=True` 共 **8** 行（lead dev 210 交叉核对 8 行）。

| id | 类 | 子类 | GT | pred | 基线状态 | 优化后状态 | det conf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v124 | C3 | adverse_lpr Night 夜间 |  | 皖ADQA0 | failed | warning | 0.172 |
| v175 | C4 | adverse_lpr Foggy 雾天 |  | 皖A101F88B8E | failed | warning | 0.240 |
| v181 | C5 | CCPD-Blur 模糊 | 皖AJ3421 | 皖AJ3421 | warning | warning | 0.231 |
| v254 | C7 | 外国车辆照片 | DL49AK49 | 皖649A49 | failed | warning | 0.122 |
| v256 | C7 | 外国车辆照片 | DL1N4266 | 皖A7N4268 | warning | warning | 0.189 |
| v268 | C7 | 外国车辆照片 | DL8CX4850 | 粤9400 | warning | warning | 0.230 |
| v283 | C7 | 澳门车辆照片 | MH5738 | 皖MH5738 | failed | warning | 0.117 |
| v291 | C7 | 澳门车辆照片 | MP5784 | 皖MP57B4 | failed | warning | 0.144 |

- 基线 failed → 优化后 warning 的类别分布（检测改进 + 兜底共同作用）：{'C2': 3, 'C3': 2, 'C4': 4, 'C7': 7}；failed → success：{}。
- 配合 §4 诊断：640/0.25 下 C4 检出约 4/28、C3 18/28、C7 19/35；0.10 兜底把无检出但低 conf 的 C3/C4/C7 行从 failed 拉回 warning（不改变'无真值'口径，仅改善可用性与复核提示）。

### 4.5.4 校验器重分类（success / warning / failed 迁移）

- 全 400 行：基线 s/w/f/e = 90/237/73/0 → 优化后 s/w/f/e = 89/242/69/0。
- 状态迁移（全 400 行）：failed->warning 16 行；success->warning 13 行；warning->failed 12 行；warning->success 12 行。
- **迁移明细（按类）**：
  - failed->warning（16 行）：C7 7、C4 4、C2 3、C3 2
  - success->warning（13 行）：C2 6、C1 4、C6 2、P1 1
  - warning->failed（12 行）：C4 5、C7 5、C3 2
  - warning->success（12 行）：C1 8、C2 4
- **C7 大陆样预测**（把港澳/外国牌输出成大陆牌形态）：基线 16 行 → 优化后 14 行，优化后状态分布 {'warning': 14}（门控后不再 success）。
- **P1 蓝牌裁剪 success**：24 → 23；**P2 绿牌 8 位 success**：12 → 12（8 位仅绿色新能源牌接受、且需绿牌颜色证据；其余 8 位降为 warning）。
- **非大陆 success**：基线 0 → 优化后 0。
- **C1 borderline warning**（整牌正确但未达 success 门槛）：
  - v018：pred=皖A1V425（GT 皖A1V425），trust=0.968，warn=「["矫正车牌画质：对比度偏低（灰度标准差 38.9 < 40）"]」
  - v022：pred=皖AX696V（GT 皖AX696V），trust=0.960，warn=「["矫正车牌画质：图像偏模糊（Laplacian 方差 96.4 < 100）"]」
  - v047：pred=皖A61M16（GT 皖A61M16），trust=0.963，warn=「["矫正车牌画质：对比度偏低（灰度标准差 39.3 < 40）"]」
  - v048：pred=皖AH2C30（GT 皖AH2C30），trust=0.955，warn=「["矫正车牌画质：图像偏模糊（Laplacian 方差 98.5 < 100）"]」

### 4.5.5 透视/角点（rect_method 分布 + 关键样本）

| 类别 | 基线 rect_method | 优化后 rect_method |
| --- | --- | --- |
| C1 | keypoints 50 | keypoints 50 |
| C2 | keypoints 25、bbox_fallback 22、failed 2、None 1 | keypoints 40、keypoints_rectprior 8、bbox_fallback 2 |
| C3 | keypoints 27、None 13 | keypoints 27、None 13 |
| C4 | None 32、keypoints 8 | None 33、keypoints 7 |
| C5 | keypoints 40 | keypoints 39、keypoints_rectprior 1 |
| C6 | keypoints 27、bbox_fallback 3 | keypoints 29、keypoints_rectprior 1 |
| C7 | keypoints 24、None 24、bbox_fallback 1、failed 1 | keypoints 27、None 23 |
| P1 | crop_passthrough 30 | crop_passthrough 30 |
| P2 | crop_passthrough 20 | crop_passthrough 20 |
| P3 | crop_passthrough 20 | crop_passthrough 20 |
| P4 | crop_passthrough 20 | crop_passthrough 20 |
| P5 | crop_passthrough 10 | crop_passthrough 10 |

- **C2 合计**：基线 keypoints 25、bbox_fallback 22、failed 2、None 1 → 优化后 keypoints 40、keypoints_rectprior 8、bbox_fallback 2。bbox_fallback 22 → 2；failed 2 → 0；keypoints 25 → 40。

| id | 类 | GT | 基线 pred / 状态 / rect | 优化后 pred / 状态 / rect |
| --- | --- | --- | --- | --- |
| v051 | C2 | 皖ABP090 |  / failed / failed | 皖ABP090W / warning / keypoints |
| v052 | C2 | 浙CP33E2 | 皖CY336 / warning / bbox_fallback | 皖A22C66 / warning / keypoints |
| v060 | C2 | 鲁A1500W | 皖A1500DW / warning / keypoints | 皖A1500W / warning / keypoints |
| v074 | C2 | 皖M3B488 | 皖AM3P488 / warning / bbox_fallback | 皖M3B488 / success / keypoints_rectprior |
| v079 | C2 | 皖A6W961 |  / failed / failed | 皖A6W961 / warning / keypoints |
| v083 | C2 | 渝F288K3 | 皖286R3 / warning / bbox_fallback | 渝F288K3 / warning / keypoints_rectprior |
| v087 | C2 | 浙AR6R01 | 皖AR6R01 / warning / bbox_fallback | 皖AR6R14 / warning / bbox_fallback |
| v093 | C2 | 皖AW5N86 | 皖AW5N86 / success / keypoints | 皖AW5N86 / warning / keypoints_rectprior |
| v099 | C2 | 鲁R689A5 | 鲁R689A5 / warning / keypoints | 粤R689A5 / warning / keypoints |
| v105 | C3 | 皖AG569X | 皖AG549X / warning / keypoints | 皖AG569X / warning / keypoints |
| v111 | C3 | 闽C8521U | 浙C8521U / warning / keypoints | 浙C8521U / warning / keypoints |
| v113 | C3 | 皖A751P8 | 皖A751F8 / warning / keypoints | 皖A751P8 / warning / keypoints |
| v299 | C7 |  |  / failed / failed |  / failed /  |
| v075 | C2 | 皖AR552Y |  / failed /  | 皖AR552Y / warning / keypoints |
| v260 | C7 | BAD0000 | 皖AD00008 / warning / keypoints | 皖AD0006 / warning / keypoints |
| v022 | C1 | 皖AX696V | 皖AX696V / success / keypoints | 皖AX696V / warning / keypoints |
| v047 | C1 | 皖A61M16 | 皖A61M16 / success / keypoints | 皖A61M16 / warning / keypoints |
| v048 | C1 | 皖AH2C30 | 皖AH2C30 / success / keypoints | 皖AH2C30 / warning / keypoints |
| p005 | P1 | 豫LJ9979 | 皖LJ9979F / success / crop_passthrough | 皖LJ9979F / warning / crop_passthrough |
| p034 | P2 | 皖AD18887 | 皖AD1887 / success / crop_passthrough | 皖AD1887 / success / crop_passthrough |
| p036 | P2 | 皖AD03406 | 皖AA0706 / success / crop_passthrough | 皖AA0706 / success / crop_passthrough |
| p045 | P2 | 皖AD41988 | 皖AD4198 / success / crop_passthrough | 皖AD4198 / success / crop_passthrough |

- 透视阶段均值（benchmark，v001，GPU，ms）：baseline = 4.22；final = 1.52（p001/p031 为裁剪直通，透视≈0）。
- 相关源码改动（见 `src/perspective.py` / `src/pipeline.py` 与 lead 说明）：`sort_corners` 角点排序修复（修正顺时针起点与上/下边判定，解决旋转/倾斜图角点错位）、ROI 线性 warp（先按 bbox 抠 ROI 再透视，减少整图 warp 开销）、单次空白检测（避免重复判断/重复 warp）；v299/v051/v079 等基础线 rect failed 或 bbox_fallback 的样本在优化后恢复 keypoints。

### 4.5.6 识别 TTA（raw_bgr 候选 + gamma 1.5，margin 0.02）

- 实测来源 `tools/tmp/tta_final_eval.txt`：dev 车辆大陆可评且成功切出车牌图的 129 张（saved-jpeg 重解码，与批次原值可能 ±1 行）。规则：A=crop+gamma(rect)；B=crop+d(rect) 取最大置信；C=crop+d+g。

| 规则 | 整牌 | 字符 | 增益行 | 损失行 | 增益样本 |
| --- | --- | --- | --- | --- | --- |
| A | 103/129 | 815/903 | +4 | -0 | v196_c5_blurfar、v211_c5_blurfar、v105_c3_night、v113_c3_night |
| B | 103/129 | 818/903 | +4 | -0 | v188_c5_blurfar、v196_c5_blurfar、v105_c3_night、v113_c3_night |
| C | 104/129 | 819/903 | +5 | -0 | v188_c5_blurfar、v196_c5_blurfar、v211_c5_blurfar、v105_c3_night、v113_c3_night |

- 规则 C 增益样本按类：C5 ['v188', 'v196', 'v211']；C3 ['v105', 'v113']。
- 裁剪图（P1/P2/P5 共 42 张；直通模式 raw_bgr==plate → 不启用 TTA）：base 25/42 vs TTA A 24/42，损失 ["'p046_p2_green', 'P2', '皖AF12388', '皖AF12388', '皖AF2388'"]（p046 为 8 位绿牌）；故直通路径不启用 TTA。
- 识别耗时代价（157 张 batch 项，均值）：base 2.47 ms → 规则 C 3.81 ms（+1.34 ms）；规则 C 中 alt 被采用 73 行（含预测不变、仅置信度略高者）。
- 冻结接入：`src/pipeline.py` 调 `recognizer.recognize(cropped, raw_bgr=rectified)`；仅当增强生效（raw 与增强图内容不同）时增加 `gamma_correct(raw, 1.5)` 候选，置信度需 > base + 0.02 才采用；C2 双几何的 alt 候选同样传 `raw_bgr=alt_rect`。
- 与 lead 独立评测（dev 210，`lead_eval_linear.json`）交叉核对：整牌差异 18 行；状态差异 18 行（v058 C2：lead=success / master=warning；v074 C2：lead=warning / master=success；v075 C2：lead=failed / master=warning；v119 C3：lead=failed / master=warning；v123 C3：lead=warning / master=failed；v124 C3：lead=failed / master=warning；v137 C3：lead=warning / master=failed；v167 C4：lead=failed / master=warning；v173 C4：lead=warning / master=failed；v176 C4：lead=warning / master=failed；v178 C4：lead=warning / master=failed；v179 C4：lead=warning / master=failed；v254 C7：lead=failed / master=warning；v260 C7：lead=success / master=warning；v264 C7：lead=failed / master=warning；v265 C7：lead=warning / master=failed；v288 C7：lead=warning / master=failed；v292 C7：lead=warning / master=failed）；兜底触发 lead 8 行 vs master 4 行（dev 210 口径；master 全 370 行另含 test 的 v175）。lead_eval_linear.json 由 tools/tmp/eval_now.py 产出，调用 recognize_vehicle 时未传 region_hint；master 按评测协议传 GT/来源 hint（foreign_reference→foreign）。因此 C7 非大陆行地区判定不同：v260（AMVD 误标中国绿牌 鄂AD00008）在 lead 评测中按大陆判定为 success，在 master 中按 foreign 地区报'字符集外/非法字符：鄂'为 warning；其余 209 行状态、整牌、字符完全一致。

## 5. 性能：exp11（dev 280）与 benchmark（v001/p001/p031 同图同协议）

**exp11 全量 dev 280（warmup + 3 次重复，GPU=cuda:0 / CPU）**

| 口径 | GPU wall 均值 ms | CPU wall 均值 ms | 加速比(wall) | GPU total 均值 ms | CPU total 均值 ms | 加速比(total) | 检测加速比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 基线 | 124.75 | 159.54 | 1.28× | 111.73 | 145.36 | 1.30× | 3.55× |
| 优化后 | 7.44 | 55.03 | 7.40× | 5.60 | 53.09 | 9.48× | 14.90× |


**benchmark（同一张图、各自 warmup 后 100 次迭代；GPU=cuda:0，CPU 线程 8；`wall` 含预处理/读图之外的全部单次调用开销，`total_inference` 为 pipeline 内部 stage 之和）**

| 样本 | 设备 | 旧 exp11 wall（16:43，3 次） | 旧 exp11 total | baseline wall | final wall | baseline total | final total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v001 | GPU | 160.31 | 140.94 | 41.49 | 7.62 | 24.32 | 5.99 |
| v001 | CPU | 230.84 | 209.90 | 79.72 | 53.55 | 62.18 | 51.10 |
| p001 | GPU | 5.06 | 2.89 | 5.04 | 2.13 | 2.99 | 0.73 |
| p001 | CPU | 8.37 | 6.06 | 8.20 | 7.19 | 6.16 | 5.54 |
| p031 | GPU | 3.75 | 2.21 | 3.74 | 2.19 | 2.14 | 0.77 |
| p031 | CPU | 9.04 | 6.76 | 7.18 | 7.18 | 5.42 | 5.53 |

**benchmark 分阶段（GPU，ms 均值）**

| tag | 样本 | wall | total_inference | detection | perspective | recognition | quality_total | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | v001 | 41.49 | 24.32 | 16.84 | 4.22 | 3.25 | 15.71 | 1.46 |
| baseline | p001 | 5.04 | 2.99 | 0.00 | 0.08 | 2.90 | 1.41 | 0.64 |
| baseline | p031 | 3.74 | 2.14 | 0.00 | 0.06 | 2.07 | 1.09 | 0.52 |
| final | v001 | 7.62 | 5.99 | 3.78 | 1.52 | 0.68 | 2.51 | -0.88 |
| final | p001 | 2.13 | 0.73 | 0.00 | 0.10 | 0.62 | 0.41 | 0.99 |
| final | p031 | 2.19 | 0.77 | 0.00 | 0.09 | 0.67 | 0.41 | 1.02 |

**benchmark 分阶段（CPU，ms 均值）**

| tag | 样本 | wall | total_inference | detection | perspective | recognition | quality_total | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | v001 | 79.72 | 62.18 | 51.23 | 4.07 | 6.86 | 16.47 | 1.08 |
| baseline | p001 | 8.20 | 6.16 | 0.00 | 0.09 | 6.06 | 1.39 | 0.65 |
| baseline | p031 | 7.18 | 5.42 | 0.00 | 0.07 | 5.34 | 1.18 | 0.58 |
| final | v001 | 53.55 | 51.10 | 43.41 | 1.84 | 5.84 | 3.26 | -0.82 |
| final | p001 | 7.19 | 5.54 | 0.00 | 0.11 | 5.42 | 0.50 | 1.14 |
| final | p031 | 7.18 | 5.53 | 0.00 | 0.10 | 5.41 | 0.47 | 1.18 |

注：benchmark 的 `tag` 含义见 `results/reports/performance_report.md`（`baseline` = 19:49 优化前配置；`final` = 冻结后最终代码）。旧 exp11 与 benchmark 的差异来自协议（3 次 vs 100 次、warmup、线程/缓存状态、代码版本），同图对比以 benchmark 的 `baseline`→`final` 为准。

**exp10 增强 A/B（dev 大陆可靠 175；整牌 / 字符 / 状态 / total 均值）**

| 模式 | 旧整牌 | 新整牌 | 旧字符 | 新字符 | 旧状态 | 新状态 | 旧 total 均值 ms | 新 total 均值 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 126/175 (72.0%) | 143/175 (81.7%) | 1090/1239 (88.0%) | 1180/1239 (95.2%) | 62/165/53/0 | 60/171/49/0 | 121.1 | 5.7 |
| adaptive | 125/175 (71.4%) | 142/175 (81.1%) | 1087/1239 (87.7%) | 1182/1239 (95.4%) | 62/165/53/0 | 60/171/49/0 | 100.8 | 6.4 |
| legacy_fixed | 128/175 (73.1%) | 143/175 (81.7%) | 1094/1239 (88.3%) | 1184/1239 (95.6%) | 62/165/53/0 | 61/170/49/0 | 249.0 | 166.6 |

配对 McNemar（新）：none_vs_adaptive: a_only=5, b_only=4, p=1.0；none_vs_legacy_fixed: a_only=5, b_only=5, p=1.0；adaptive_vs_legacy_fixed: a_only=5, b_only=6, p=1.0；legacy_fixed_vs_adaptive: a_only=6, b_only=5, p=1.0

**exp12 稳定性（全量 400 × 2 遍）**

| 口径 | pass1 wall 均值 ms | pass2 wall 均值 ms | pass1 状态 s/w/f/e | pass1=pass2 预测一致 | bbox 最大差 | 置信度最大差 |
| --- | --- | --- | --- | --- | --- | --- |
| 基线 | 153.71 | 130.10 | 90/237/73/0 | 400/400 | 0.0 | 0.0 |
| 优化后 | 7.25 | 7.57 | 89/242/69/0 | 400/400 | 0.0 | 0.0 |


## 6. 主要变化摘要（自动汇总）

- exp01 C1 正常光照车辆：整牌 50/50 (100.0%) → 50/50 (100.0%)（+0.0pp）；字符 350/350 (100.0%) → 350/350 (100.0%)（+0.0pp）；failed 0 → 0，warning 8 → 4，success 42 → 46。
- exp01 P1 蓝牌裁剪：整牌 25/30 (83.3%) → 26/30 (86.7%)（+3.3pp）；字符 204/210 (97.1%) → 205/210 (97.6%)（+0.5pp）；failed 0 → 0，warning 6 → 7，success 24 → 23。
- exp01 C1+P1 合并：整牌 75/80 (93.8%) → 76/80 (95.0%)（+1.2pp）；字符 554/560 (98.9%) → 555/560 (99.1%)（+0.2pp）；failed 0 → 0，warning 14 → 11，success 66 → 69。
- exp04 C2 Rotate 旋转：整牌 8/25 (32.0%) → 18/25 (72.0%)（+40.0pp）；字符 102/175 (58.3%) → 159/175 (90.9%)（+32.6pp）；failed 2 → 0，warning 18 → 20，success 5 → 5。
- exp04 C2 Tilt 倾斜：整牌 13/25 (52.0%) → 18/25 (72.0%)（+20.0pp）；字符 120/175 (68.6%) → 155/175 (88.6%)（+20.0pp）；failed 1 → 0，warning 21 → 24，success 3 → 1。
- exp04 C2 合并：整牌 21/50 (42.0%) → 36/50 (72.0%)（+30.0pp）；字符 222/350 (63.4%) → 314/350 (89.7%)（+26.3pp）；failed 3 → 0，warning 39 → 44，success 8 → 6。
- exp05 C5 Blur 模糊：整牌 12/20 (60.0%) → 14/20 (70.0%)（+10.0pp）；字符 126/140 (90.0%) → 133/140 (95.0%)（+5.0pp）；failed 0 → 0，warning 20 → 20，success 0 → 0。
- exp05 C5 FN 远距小牌：整牌 19/20 (95.0%) → 20/20 (100.0%)（+5.0pp）；字符 139/140 (99.3%) → 140/140 (100.0%)（+0.7pp）；failed 0 → 0，warning 20 → 20，success 0 → 0。
- exp05 C5 合并：整牌 31/40 (77.5%) → 34/40 (85.0%)（+7.5pp）；字符 265/280 (94.6%) → 273/280 (97.5%)（+2.9pp）；failed 0 → 0，warning 40 → 40，success 0 → 0。
- exp06 C6 反光/遮挡：整牌 25/30 (83.3%) → 26/30 (86.7%)（+3.3pp）；字符 191/210 (91.0%) → 206/210 (98.1%)（+7.1pp）；failed 0 → 0，warning 26 → 28，success 4 → 2。
- exp07 P2 绿牌 8 位：整牌 10/20 (50.0%) → 10/20 (50.0%)（+0.0pp）；字符 136/160 (85.0%) → 136/160 (85.0%)（+0.0pp）；failed 0 → 0，warning 8 → 8，success 12 → 12。
- exp02 C3 CCPD-DB 夜间（可评）：整牌 15/20 (75.0%) → 17/20 (85.0%)（+10.0pp）；字符 129/140 (92.1%) → 137/140 (97.9%)；failed 1 → 0。
- exp12 大陆 250：整牌 181/250 (72.4%) → 204/250 (81.6%)（+9.2pp）；字符 1555/1770 (87.9%) → 1681/1770 (95.0%)；failed 4 → 0。
- blind 30 可评 18（mainland_truth）：整牌 13/18 (72.2%) → 14/18 (77.8%)（+5.6pp）；字符 121/132 (91.7%) → 123/132 (93.2%)；failed 0 → 0。
- 大陆假通过：4 → 4；failed：73 → 69；大陆误识：69 → 46；非大陆 success：0 → 0。
- benchmark（GPU v001 wall 均值）：baseline=41.49 ms；final=7.62 ms。
- warp 插值 A/B（dev 210，仅插值不同）：linear 整牌 115/133 vs cubic 112/133；整牌差异 3 行、状态差异 7 行（均 linear 更保守）；保留 linear。
- C2 双几何：触发 36/210 行（{'C2': 15, 'C7': 10, 'C6': 4, 'C1': 3, 'C3': 2, 'C5': 2}），选中 rectprior 14 行（可评大陆 10 行中整牌 7）。
- 0.10 兜底：触发 8 行（{'C2': 3, 'C3': 2, 'C4': 4, 'C7': 7} 等由 failed 升 warning）。
- 校验器：状态迁移 failed->warning 16；success->warning 13；warning->failed 12；warning->success 12；非大陆 success 0 → 0（例外 v260 为 AMVD 误标中国绿牌）；C7 大陆样预测 16 → 14；P1 success 24 → 23，P2 success 12 → 12。
- TTA（dev 129 张车辆裁剪图）：规则 C 整牌 104/129（增益 5 行、损失 0 行）；裁剪纸不启用 TTA；接入后 alt 被采用 73 行。
- 与 lead 独立评测（dev 210，`lead_eval_linear.json`）交叉核对：整牌差异 18 行、状态差异 18 行（v058 C2 lead=success/master=warning；v074 C2 lead=warning/master=success；v075 C2 lead=failed/master=warning；v119 C3 lead=failed/master=warning；v123 C3 lead=warning/master=failed；v124 C3 lead=failed/master=warning；v137 C3 lead=warning/master=failed；v167 C4 lead=failed/master=warning；v173 C4 lead=warning/master=failed；v176 C4 lead=warning/master=failed；v178 C4 lead=warning/master=failed；v179 C4 lead=warning/master=failed；v254 C7 lead=failed/master=warning；v260 C7 lead=success/master=warning；v264 C7 lead=failed/master=warning；v265 C7 lead=warning/master=failed；v288 C7 lead=warning/master=failed；v292 C7 lead=warning/master=failed）；差异原因见 §4.5.6。

## 7. 口径限制与说明

- C4 雨雾、C7 港澳/外国无整牌真值，只报检测/完成率/状态/参考一致率（探索性）；C7 AMVD 为弱标签（`foreign_reference`），参考一致率不等于准确率。
- 整牌/字符仅 `label_scope=mainland_truth`（250 行；dev 175 / test 57 / blind 18）；blind 30 只在最终一次运行使用，不参与调参；盲测结果单列。
- 逐子集 `C3 澳门夜间雨街` 中 1 行 `label_scope=none`（v139），故该子集 n=3、可评大陆=0；`C7 澳门车辆` 中 v285 为 none。
- 优化后指标为冻结代码的一次完整重跑（`results/experiments/master` 16:38 版前身 → 重跑后 0 OOM；见 `analysis_summary.txt` 与 `experiment_results.json`）；baseline_v1 为 16:43 版（旧代码 + 旧 master）。

