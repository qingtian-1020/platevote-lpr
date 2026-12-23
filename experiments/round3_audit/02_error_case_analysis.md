# 错误案例分类报告（第三阶段只读审计）

- 基准版本：`9634d28`；数据与统计来源见 `01_data_distribution_report.md`
- 输出文件：`prediction_audit.json`、`correction_audit.json`、`error_cases_dev.csv`、`correction_cases.csv`、`rejected_len8_cases.csv`
- 口径：`plate_text_norm` 归一化后比较；字符准确率 `1 - 编辑距离 / 真值长度`；`region` 为去空白后的系统最终地区；test90 使用冻结保存结果，不使用其旧 `region_decision` 追踪字段。

## 1. 基线总体指标（9634d28）

| 指标 | dev210 | test90（冻结保存结果） |
|---|---:|---:|
| 车辆样本数 | 210 | 90 |
| 大陆真值 n | 133 | 57 |
| 大陆整牌完全匹配 EM | 118/133（88.72%） | 48/57（84.21%） |
| 大陆字符准确率 | 97.42% | 94.24% |
| 大陆预测地区分布 | mainland 131 / unknown 2 / 港澳境外 0 | mainland 53 / unknown 4 / 港澳境外 0 |
| 港澳真值 n=6 预测地区 | mainland 2 / foreign 1 / unknown 3 / hk·macau 0 | mainland 0 / foreign 2 / unknown 4 / hk·macau 0 |
| 境外参考 n | 21：foreign 10 / unknown 8 / mainland 3 | 10：foreign 4 / unknown 5 / mainland 1 |
| 无文本真值 n | 50：unknown 43 / foreign 5 / mainland 2 | 17：unknown 13 / foreign 3 / mainland 1 |
| 状态 success/warning/failed | 36 / 125 / 49 | 18 / 52 / 20 |

- dev210 大陆整牌 118 个命中中有 3 个来自 8 位删除修复（v051、v196、v240）；若不修复原始识别文本仅为 115/133（86.47%），修复对本 dev 集贡献 +3 整牌命中（+2.26 个百分点）。
- test90 的 1 次修复发生在非大陆弱参考样本 v279 上，不增加大陆 EM。

## 2. 按场景分层的错误集中区

大陆真值整牌准确率：

| 场景 | dev n / EM / 准确率 | test n / EM / 准确率 | 观察 |
|---|---|---|---|
| C1 正常正面 | 35 / 35 / 100% | 15 / 15 / 100% | 正常条件几乎无错误 |
| C2 角度倾斜 | 35 / 27 / 77.14% | 15 / 10 / 66.67% | **错误最集中，dev 8 个错误、test 5 个错误** |
| C3 夜间暗光 | 14 / 12 / 85.71% | 6 / 5 / 83.33% | 部分样本直接无文本真值（`none`） |
| C4 雨雾 | 0（无大陆真值） | 0（无大陆真值） | 不能计算正文准确率 |
| C5 模糊/远距离 | 28 / 25 / 89.29% | 12 / 10 / 83.33% | 次集中区 |
| C6 遮挡/反光 | 21 / 19 / 90.48% | 9 / 8 / 88.89% | 少量错误 |
| C7 港澳/外国 | 0（无大陆真值） | 0（无大陆真值） | 单独看地区/误判指标 |

结论：当前大陆错误不是均匀分布，而是集中在 **C2 倾斜/角度 + C5 模糊/远距 + C3/C6 少量**；C1 已经饱和。

## 3. 大陆真值错误分类（dev 15 例，test 9 例）

### 3.1 错误编辑类型

| 编辑类型 | dev (n=15) | test (n=9) |
|---|---:|---:|
| 单字符替换（substitution） | 10 | 3 |
| 混合错误（mixed） | 3 | 3 |
| 删除/截断（deletion） | 2 | 1 |
| 插入（insertion） | 0 | 2 |
| 含空文本 | 0 | 0 |

- dev 15 个错误中：全部来源 CCPD；全部 `status=warning`；0 个 `repair_applied=True`（**没有一个是本轮修复造成的，全部是修复前的识别/校验错误**）。
- dev 15 个错误中：`trust_score ≥ 0.80` 有 **14/15**，`≥ 0.90` 有 **8/15**；最终区域 mainland 13、unknown 2。
- test 9 个错误中：`trust_score ≥ 0.80` 有 **7/9**，`≥0.90` 3/9；status warning 8、success 1；0 个 repair_applied。

### 3.2 dev 15 个错误逐例（完整明细在 `error_cases_dev.csv`）

| id | 场景 | 真值 | 最终识别 | 类型 | repair | trust | 说明 |
|---|---|---|---|---|---:|---:|---|
| v052 | C2 | 浙CP33E2 | 皖A22C66 | mixed | 否 | 0.839 | 省/字符多替换 |
| v060 | C2 | 鲁A1500W | 皖A1500W | substitution | 否 | 0.943 | 鲁→皖，高可信错误 |
| v064 | C2 | 闽AB3635 | 皖AB3635 | substitution | 否 | 0.918 | 闽→皖 |
| v065 | C2 | 皖AB911T | 皖AB9111 | substitution | 否 | 0.954 | 尾字符 T→1，高可信错误 |
| v071 | C2 | 皖AWT683 | 皖AWT68 | deletion | 否 | 0.887 | 7→6 位末尾缺失 |
| v087 | C2 | 浙AR6R01 | 皖AR6R14 | mixed | 否 | 0.811 | 省及尾字符错误 |
| v094 | C2 | 皖HA525A | 皖HA5254 | substitution | 否 | 0.934 | A→4 |
| v099 | C2 | 鲁R689A5 | 粤R689A5 | substitution | 否 | 0.930 | 鲁→粤 |
| v111 | C3 | 闽C8521U | 浙C8521U | substitution | 否 | 0.842 | 闽→浙 |
| v119 | C3 | 皖A92L20 | 皖A92L2 | deletion | 否 | 0.738 | 末尾缺 0 |
| v184 | C5 | 皖AY8L29 | 皖AY8L | mixed | 否 | 0.861 | 尾部多字符缺失 |
| v193 | C5 | 皖A4N466 | 皖A4NA66 | substitution | 否 | 0.877 | N 位置字符混淆 |
| v195 | C5 | 皖ALY966 | 皖ALY968 | substitution | 否 | 0.919 | 尾字符 6→8 |
| v232 | C6 | 皖AHS091 | 皖AH8091 | substitution | 否 | 0.908 | S→8 |
| v250 | C6 | 冀A09370 | 皖A09370 | substitution | 否 | 0.933 | 冀→皖 |

归纳的失败原因（有数据支持）：
1. **省份先验/相似字符混淆**：15 例中 5 例把非 `皖` 真值省份识别成 `皖`（v052/v060/v064/v087/v250）；另有鲁→粤、闽→浙。与数据中 88%–89% 的 `皖` 偏斜一致。
2. **数字/字母形似替换**：T→1、A→4、S→8、6→8、D? 等；多为单字符替换。
3. **尾部字符漏检/截断**：v071（7→6）、v119（7→6）、v184（7→5），当前 8→7 修复规则不覆盖这些错误。
4. **高 trust 但错误**：14/15 的 trust≥0.80；这些样本格式合法、字符均值高，warning 仅提示低字符/画质，但没有阻止“warning + 高 trust”的结果被当作较可靠输出。典型：v060（0.943，鲁→皖）、v065（0.954，T→1）、v250（0.933，冀→皖）。

### 3.3 非大陆真值被预测为大陆（误判池，不仅 v279）

dev 共有 **7/77** 个非大陆真值样本被最终判为 mainland，test 有 **2/33**：

| split | id | 场景/来源 | label_scope | 参考文本 | 最终文本 | 样式 | trust | repair |
|---|---|---|---|---|---:|---|---:|---|
| dev | v127 | C3/adverse | none | 空 | 皖AXNBR7 | unknown | 0.792 | 否 |
| dev | v128 | C3/adverse | none | 空 | 皖AMTWRZ | yellow | 0.867 | 否 |
| dev | v260 | C7/AMVD | foreign_reference | BAD0000 | 皖AD0006 | green | 0.910 | 否 |
| dev | v264 | C7/AMVD | foreign_reference | S32H | 皖AS3211 | blue | 0.854 | 否 |
| dev | v267 | C7/AMVD | foreign_reference | ACETOIL | 皖AW807M | blue | 0.759 | 否 |
| dev | v286 | C7/Macau | hk_macau_truth | MY3631 | 皖MY53631 | low_light | 0.784 | 否 |
| dev | v291 | C7/Macau | hk_macau_truth | MP5784 | 皖MP57B4 | low_light | 0.697 | 否 |
| test | v132 | C3/adverse | none | 空 | 皖A61285 | conflict | 0.717 | 否 |
| test | v279 | C7/AMVD | foreign_reference | ORINNIE | 皖D11R14 | blue | 0.828 | **是** |

- 其中 8 个未经过删除修复也已被判 mainland（主要是模型把非大陆牌面/无文本场景识别为合法或非法的大陆样式字符串）；v279 是唯一通过删除修复从 `unknown` 升级到 `mainland` 的案例（详见 v279 专门报告）。
- 这些样本 trust 范围为 0.697–0.910，且全部带 warning；说明“地区误判 + 视觉样式弱证据”是独立于大陆 OCR 错误之外的第二类风险。

## 4. 删除修复（纠错）专项审计

### 4.1 已应用修复的完整案例（全数据仅 4 例：dev 3 + test 1）

| split | id | scope | raw → final | 删除 | 字符置信度 | 真值 | 结果 | raw 回放地区 → final 地区 | trust |
|---|---|---|---|---|---|---:|---|---|---:|
| dev | v051 | mainland_truth | 皖ABP090W → 皖ABP090 | W@7 | 0.6468 | 皖ABP090 | fixed_wrong_to_right | unknown → mainland | 0.9565 |
| dev | v196 | mainland_truth | 皖A3TY756 → 皖ATY756 | 3@2 | 0.6194 | 皖ATY756 | fixed_wrong_to_right | unknown → mainland | 0.9344 |
| dev | v240 | mainland_truth | 浙J1NC535 → 浙JNC535 | 1@2 | 0.8390 | 浙JNC535 | fixed_wrong_to_right | unknown → mainland | 0.9643 |
| test | v279 | foreign_reference | 皖D11UR14 → 皖D11R14 | U@4 | 0.4514 | ORINNIE（弱参考） | repaired_non_mainland_scope（未修复成功） | unknown → mainland | 0.8276 |

- dev：`repair_applied=3`，结果 `fixed_wrong_to_right=3`，`broke_correct=0`，`still_wrong=0`。3 个 repaired 样本同时都是“raw 文本回放地区 unknown → final mainland”的地区改变案例。
- test：`repair_applied=1`，即 v279；它不属于大陆真值，因此 `outcome_mainland_truth` 为空；这是已知边界风险，详见 `03_v279_risk_analysis.md`。
- 全数据目前没有“修复把原本正确样本改错”的已应用案例，但已应用总数仅 4，不能据此认为修复规则无误；下一阶段需要专门收集 hard negative 扩大分母。

### 4.2 触发结构条件但被现有门控拒绝的 8 位样本

满足“原始归一化文本 8 位、省份开头、格式不合法”但 `repair_applied=False` 的样本：

| split | id | scope | raw | 样式/门控原因 |
|---|---|---|---|---|
| dev | v170 | none | 皖14FR840 | white；白底非大陆民用样式 → 不修 |
| dev | v256 | foreign_reference | 皖A7N4268 | yellow；黄底弱/非正向 → 不修 |
| dev | v269 | foreign_reference | 皖FAY6FXU | yellow → 不修 |
| dev | v274 | foreign_reference | 皖A644887 | style unknown（底色不可靠）→ 不修 |
| dev | v286 | hk_macau_truth | 皖MY53631 | low_light（低照度不可靠）→ 不修 |
| test | v092 | mainland_truth | 皖AUJS826 | 字符置信度条件不满足，`conditions_not_met_keep_original` |
| test | v198 | mainland_truth | 皖ANMX103 | 未进入修复（postprocess 为空） |

- 这些拒绝案例证明：**现有样式/低照度/置信度门控在 dev 上挡住了 5 个非大陆 8 位陷阱**（v170/256/269/274/286）；后续候选解码器若绕过视觉门控，必须同时学习/继承这类否决证据，否则会扩大“删除后变合法大陆牌”的风险面。

## 5. 错误原因与系统设计启示

1. **C2 倾斜是当前最大瓶颈**（dev 8/15、test 5/9 错误集中），其次 C5 模糊远距；C1 已饱和。数据增采与候选纠错应优先覆盖这两类而非继续围绕已解决的正常图调参。
2. **错误主体不是修复造成的**：dev 15 个错误 0 个 repair_applied；真正的修复错误只在 test 的 v279 出现 1 次（非大陆弱参考）。因此下一阶段不能只修修复阈值，必须解决字符识别本身的候选歧义与高 trust 误判。
3. **高 trust ≠ 正确**：dev 14/15、test 7/9 错误 trust≥0.80，说明当前 trust 主要是字符置信度+格式证据的启发式综合，缺少“候选间差距/多候选一致性/地区翻转”的惩罚项；这直接支持候选生成+证据融合方向。
4. **省份偏斜是错误放大器**：`皖` 先验导致 5 个 dev 错误直接改省；独立数据必须跨省份平衡，模型/规则不能用同一省份测试集反复调。
5. **港澳/外国误判是独立风险维度**：全 dev 7 个、test 2 个非大陆样本被判 mainland；其中 v279 是“删除修复 + 地区升级”的复合失败，其他 8 个是识别模型/地区规则直接误判。候选解码器需要同时输出 `region_change` 与不确定度，不能只优化大陆 EM。