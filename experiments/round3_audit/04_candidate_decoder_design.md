# 多候选纠错（candidate_decoder）算法设计文档

- 文档性质：只读研究/设计，不修改 `9634d28` 生产代码，不新增规则，不调整任何阈值或权重。
- 目标：把当前 `plate_validator.py` 内的“单字符删除修复”升级为独立的候选生成—证据排序—可信度/地区一致性评估模块；本文件只定义接口与验收方案，不在本轮实现生产代码。

## 1. 设计目标与非目标

### 目标
1. **保留原始结果**：原始 greedy 文本与原始字符置信度永不丢失，作为候选集合中的 `raw` 基线与最终回退。
2. **生成多个候选**：对可疑文本（8 位/超长、低字符置信度、格式非法）产生多个候选文本，而不是直接选一个删除结果。
3. **证据排序**：结合字符/位置置信度、CTC 序列证据、格式合法性、地区文本规则、视觉样式与质量证据、编辑代价进行排序。
4. **不确定时拒答/降级**：当候选分数间隔小、合法候选多、或候选会改变地区判断而视觉证据不足时，保留原始结果或输出 unknown/人工复核，不强行给出唯一答案。
5. **职责分离**：`candidate_decoder.py` 只负责候选生成、特征计算、排序与建议；`plate_validator.py` 继续负责地区/格式/特殊车牌保护与最终校验；pipeline 负责编排与输出契约。

### 非目标（本轮不做）
- 不改 `max_drop_conf=0.85`、`_STYLE_LOW_LIGHT_V=40`、HSV 阈值、`evaluate_auto_region` 规则、检测/识别模型权重；
- 不引入外部车牌字典/人工黑名单来“猜牌照”；
- 不用 test90 调整任何候选权重或阈值；
- 不在本轮新增生产返回键或修改现有固定返回键（接口字段须另立变更评审）。

## 2. 现有模块的问题与边界

当前 `repair_overlong_mainland_text()` 的逻辑是：对 8 位、省份开头、非特殊、普通格式非法的文本，在合法删除候选中选择“被删字符置信度最低且与次低差≥0.10、且低于 0.85”的一个位置删除，否则保留原文。它在 dev 上修复了 3/3 个已应用样本（v051/v196/v240 全部修对），但存在结构性缺口：

1. **单候选输出**：只返回一个 repaired 文本，没有把其他同样合法的删除候选及分数差暴露出来；v279 的 `皖D1UR14` 与 `皖D11R14` 仅差一个字符，删除置信度差 0.1027 刚过阈值，保留均值差仅 0.0147。
2. **地区升级无刹车**：修复前 `皖D11UR14` 的地区回放是 `unknown`，删除后变成合法大陆 `皖D11R14`，修复动作直接解锁 `mainland + format_valid + trust 0.8276`；当前逻辑没有把“地区判定翻转”作为独立证据评估。
3. **字符置信度不是序列概率**：字符均值/被删位置置信度忽略了位置上下文和相邻字符联合概率；模型 CTC logits 实际包含更丰富的候选信息（v279 CTC beam top1 合法候选是 `皖D1UR14`，基线 `皖D11R14` 只排第 2，top1-top2 对数概率差仅 0.2796）。
4. **职责膨胀风险**：继续把删除、候选、地区、可信度都塞入 `plate_validator.py` 会使规则难以独立评估；应把候选生成/排序独立成模块。

## 3. 候选生成层（Candidate Generation）

输入：
- `raw_text`：识别器 greedy 文本（已归一化/保留原值）；
- `raw_char_confidences`：原始每个字符的启发式置信度（长度应与 raw 字符数一致）；
- 可选 `ctc_logits` / `ctc_topk`：当前模型前向得到的 `T×C` logits 或离线抽取的每帧 top-k 类别与 log 概率（**当前生产结果默认不保留 logits，实验阶段需只读采集，不能直接假定线上已有**）；
- `plate_style` 证据与质量标志：`style`、`confidence`、`reliable`、`conflict`、`mainland_style`、亮度/高光/低照度标志；
- `region_text_raw`：独立文本分类器对 raw 文本的纯文本地区结果（如 `mainland`/`unknown`/`foreign`）。

候选来源（按证据可追溯原则分别打标签）：
1. **`raw`**：原样保留，永远是一个候选；
2. **删除候选 `delete_1`**：针对 `len(raw)==8`、省份开头、格式非法、非特殊车牌的输入，枚举删除任意 1 位后通过大陆格式校验的文本；**按文本去重**，同一文本保留删除位置中“删前剩余证据更强”的一条，同时记录所有产生该文本的删除位置（解决 v274 与 v279 的相邻重复字符碰撞）；
3. **CTC beam 候选 `ctc_beam`**：对模型 CTC logits 做 top-k 前缀 beam search（小字符集 top-k），保留前 N 个序列及其对数概率；另对 beam 内通过格式/地区校验的候选打上 `format_region_valid` 标签，避免只搜索单一 greedy 路径；
4. **未来可选：受限替换/插入候选 `substitute_1` / `insert_1`**：仅对低置信度位置，用模型每帧 top-k 类别替换（限制每位置 top-2、总编辑距离≤1），不要用无约束词典穷举；本轮先不实现，仅预留接口与特征字段。

候选对象 schema（建议，未来评审后再定生产输出位置）：
```json
{
  "text": "皖D11R14",
  "origin": "delete_1|ctc_beam|raw|substitute_1",
  "edit_ops": [{"op": "delete", "index": 4, "char": "U", "confidence": 0.4514}],
  "char_confidences": {"mean": 0.7834, "min": 0.3320, "removed_conf": 0.4514},
  "ctc_logprob": -12.345,
  "ctc_rank": 2,
  "format_valid": true,
  "text_region": "mainland",
  "style_evidence": {"style": "blue", "confidence": 0.5594, "reliable": true, "conflict": false},
  "region_change": "unknown->mainland",
  "duplicate_collision_positions": [2, 3],
  "evidence_complete": true
}
```

## 4. 证据与排序层（Feature & Scoring）

建议第一阶段采用“**分组特征 + 单调约束 + 可解释规则**”，不要一开始训练不可解释的大模型；第二阶段再在独立 dev/val 上做轻量校准（例如 logistic/线性权重或小型重排器）。

### 4.1 特征组
| 证据组 | 特征 | 方向/约束 |
|---|---|---|
| 识别序列证据 | `ctc_logprob`、`top1-top2_logprob_margin`、`ctc_rank`；无 logits 时降级为 `char_mean`、`char_min`、`removed_conf`、`kept_mean` | 序列概率优先于纯字符均值；缺失 logits 时标记证据不完整 |
| 编辑/字符串证据 | 编辑操作数（先限制 ≤1）、删除位置是否合法、是否尾部截断、候选剩余字符置信度均值/最小值、碰撞次数 | 同等条件下编辑代价越低越可信 |
| 格式/规则证据 | 大陆普通/新能源格式合法性、特殊车牌保护标记、原始文本格式合法性 | 格式合法是候选进入终选的前提，不是充分条件 |
| 地区一致性 | raw 文本地区、候选文本地区、`region_change` 类型（`unknown→mainland`、`foreign→mainland`、`mainland→mainland` 等）、matched_rule | 不允许无强证据时把 unknown/foreign 升级为 mainland |
| 视觉样式证据 | `plate_style.style/confidence/reliable/conflict/mainland_style`、低照度/过曝/高光比例 | 仅作证据组，不作单点绝对规则；可与 1.1 节规则对齐 |
| 图像质量/告警 | 低置信度字符、模糊/低对比/低亮度/角点异常、检测置信度 | 作为不确定度输入，不直接等于错误 |
| 候选歧义 | 不同合法候选数量、top1-top2 margin、碰撞候选数 | 候选多/margin 小 → 不确定度升高 |

### 4.2 排序与决策规则（建议）
1. 先对候选按“合法格式 + 编辑操作成本”过滤/分组，不允许仅因为某个候选格式合法就无条件采用；
2. 候选排序默认使用 CTC 序列对数概率（若可用），否则使用可解释的字符置信度特征；
3. 计算 `ambiguity`：不同合法候选数、top1-top2 margin、候选来源分歧（delete_1 top1 与 ctc_beam top1 是否一致）；
4. **安全否决（硬约束）**：
   - 若 `region_change` 是 `unknown/foreign/港澳 → mainland` 且视觉证据为 `unknown/low_light/overexposed/conflict/reliable=false` 或可靠性不足 → 不升级为 mainland（保持 raw/unknown，标记 `region_upgrade_blocked`）；
   - 若候选 top1-top2 margin 低于独立 dev 校准的阈值，或不同来源 top1 不一致且 margin 小 → 输出不确定/人工复核（可保留 raw 文本但不提升地区/可信度）；
   - 若候选与完全不同的非大陆模板（含字符集外字符的参考文本）冲突，标记 `foreign_template_possible`，不能强制选大陆候选；
   - 原始文本已正确合法时不主动做样式性替换，除非独立验证显示明确增益且不改变地区。
5. **阈值策略**：所有阈值（margin、置信度、否决条件）只能在新的 round3 独立 dev 上拟合、val 上冻结，最终 test_final 仅评价一次；**禁止使用 test90/v279 反向设定阈值**。

## 5. 基于现有数据的可行性证据（dev210 + v279 单案例）

### 5.1 删除候选与 CTC beam 的一致性（dev 9 个 8 位非法样本）

| 样本组 | 数量 | 发现 |
|---|---:|---|
| dev 满足“8 位、省份开头、格式非法、有 8 个原始字符置信度” | 9 | 8 个有合法单删候选（v170 为 0），8/8 均存在 ≥2 个不同合法候选；1 个有重复文本碰撞（v274） |
| dev 真实修复成功 | 3（v051/v196/v240） | 按字符均值 top1 均命中 GT（3/3）；按 CTC beam 合法候选 top1 也均命中 GT（3/3）；字符均值 top1-top2 margin 0.0159–0.0300，CTC top1-top2 logprob margin 1.229–8.859（相对比值 3.42–7035） |
| dev 非大陆 8 位陷阱（现有门控拦截） | 6（v170/256/263/269/274/286） | 5 个有 4–7 个合法单删候选，CTC beam 内合法候选 5–59 个；top1 仍是大陆样式字符串，没有任何候选等于弱参考真值；说明仅靠候选生成/字符排序不能区分陷阱，需要视觉/地区否决 |

### 5.2 v279 作为拒绝案例的证据
- 单删候选 5 个不同文本：`皖D11R14`（rank1 by kept mean）、`皖D1UR14`（rank2，均值仅差 0.0147；removed-conf 差 0.1027）、`皖D11UR1`、`皖D11UR4`、`皖D11U14`；
- CTC beam 合法候选 22 个：top1 `皖D1UR14`，基线结果 `皖D11R14` rank2（相对 0.756），top1-top2 对数概率差仅 0.2796（相对比 1.323）；
- 原始文本回放地区 `unknown`，修复后 `mainland`，`format_valid=True`，trust 0.8276 → **属于高不确定候选却触发地区升级**；安全否决规则应将它降级为 unknown/复核，而不是强行返回大陆牌。

### 5.3 计算成本初步测量
- 当前基线 dev210 推理平均耗时约 6.7 ms/张（上一轮基准报告），而本实验用纯 Python 实现的 top-k=6、beam=256 前缀 beam search 单样本耗时 **70.6–91.0 ms**（10 个案例实测），若每次触发都对全部样本跑 beam，延迟不可接受。
- 触发面很小：dev210 中只有 9/210（4.3%）是 len8 非法样本；但即使只对触发样本执行朴素 Python beam，单次仍增加 ~70–90 ms，会拉高 P95。实现阶段需优先做：向量化/剪枝/限制 top-k 与 beam 宽度/仅对可疑样本运行；先以触发条件统计与延迟基线作为门槛。

### 5.4 可行性判断
- **正向证据**：候选生成不是空想——3/3 个 dev 真修复样本 GT 均在单删候选且 CTC top1，序列 margin 明显；候选框架能在不改变 raw 的前提下量化歧义，v279 这类样本的 margin/候选分歧可被显式捕获。
- **风险证据**：dev 已修复样本只有 3 个、非大陆陷阱 6 个（全被现有门控挡住）、test90 v279 是唯一地区升级错误；样本量太小，不能现在用数据拟合复杂权重或声称一定提升整牌准确率。候选数量多、相邻重复碰撞、非大陆字符集外文本无法恢复、朴素 beam 延迟高，都是实际约束。
- **结论**：值得进入“受控离线原型（不接入默认生产路径）”阶段；在独立数据满足下方验收门槛前，不改 `src/` 生产代码。

## 6. 推荐模块边界与未来接入方式

- 新模块位置（未来）：`src/candidate_decoder.py`，纯函数式接口建议：
  ```python
  generate_candidates(raw_text, raw_char_confidences, ctc_logits=None, plate_style=None, ...)
      -> list[Candidate]
  score_and_select(candidates, region_ctx, quality_ctx, config)
      -> CandidateDecision(chosen_text, decision="keep_raw|accept|uncertain", reason_codes, ...)
  ```
- `plate_validator.py` 不承担候选生成/排序；仅在候选决策后做最终格式、特殊车牌、地区规则校验；若不引入生产返回键，实验阶段可先输出到独立审计/离线文件，正式接入时按接口变更流程评审（可考虑 `postprocess.candidates` 或独立 trace，需单独批准）。
- 可配置开关 + 默认回退：候选模块异常或证据缺失时回退当前 9634d28 行为，保证回归安全。