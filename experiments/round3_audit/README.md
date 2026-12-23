# Round-3 独立数据审计与多候选纠错可行性研究

- 冻结基准：`9634d28 feat: improve plate region validation and correction`
- 状态：只读审计；**未修改任何生产代码、模型权重、阈值、test90 数据，未提交 Git**；所有输出仅写入本目录。
- 复现命令（在仓库根目录执行）：

```powershell
.venv\Scripts\python.exe experiments\round3_audit\audit.py
.venv\Scripts\python.exe experiments\round3_audit\logits_feasibility.py
```

## 报告索引

| 文件 | 内容 |
|---|---|
| `01_data_distribution_report.md` | 数据集结构、地区/颜色/类型/质量分布、标注 caveat、重复与泄漏审计 |
| `02_error_case_analysis.md` | dev210/test90 指标、按场景错误分布、15 个 dev 错误逐例、非大陆误判池、修复成功/失败/地区改变案例 |
| `03_v279_risk_analysis.md` | v279 案例卡片、失败链条、5 个单删候选与 CTC beam 候选分析、dev 同族 8 位陷阱 |
| `04_candidate_decoder_design.md` | `candidate_decoder` 候选生成/证据排序/拒绝策略设计、可行性数据与成本证据 |
| `05_experiment_plan_and_decision.md` | 独立 R3-Independent 数据集设计、指标与验收门槛、是否进入代码实现阶段的结论 |

## 数据产物

| 文件 | 内容 |
|---|---|
| `data_distribution.json` | 数据集分布统计 |
| `leakage_audit.json` | 路径、SHA256、dHash、group/plate_text 跨 split 审计 |
| `prediction_audit.json` | 分 split / scope / cat / source / style 指标与预测分布 |
| `correction_audit.json` | 修复结果、地区回放改变、拒绝的 8 位样本、高 trust 错误 |
| `candidate_feasibility.json` | dev 9 个 len8 非法样本与 v279 的单删候选分析 |
| `ctc_candidate_feasibility.json` | 10 个案例的真实 CTC logits 离线 prefix beam 候选与耗时 |
| `error_cases_dev.csv` | dev 15 个大陆错误逐例明细 |
| `correction_cases.csv` | 全部 4 个已应用修复案例（dev 3 + test 1） |
| `rejected_len8_cases.csv` | 满足结构条件但未应用修复的 7 个 8 位样本 |
| `audit_run.log` / `logits_run.log` | 运行日志 |

## 核心结论

1. 当前 dev210 大陆整牌 118/133（88.72%）、字符 97.42%；test90 为 48/57（84.21%）、字符 94.24%；数据强偏斜（`皖` 约占大陆真值 88%–89%，大陆真值全部来自 CCPD，车辆颜色无人工真值）。
2. 数据划分未发现跨 dev↔test 重复/分组泄漏；但存在 6 组 test↔blind 配对、13 组同 split 多行 group，以及预训练权重与 CCPD 同源无法本地排除的结构性风险。
3. dev 15 个大陆错误全部不是删除修复造成的，10 个替换、3 个 mixed、2 个 deletion，14/15 trust≥0.80；错误集中在 C2（8/15），且省份先验 `皖` 造成 5 个改省错误。
4. 删除修复在 dev 3/3 修对（v051/v196/v240），0 次改错；全数据仅 4 次应用（含 v279 风险）。v279 是 `unknown→mainland` 地区升级复合风险，dev 另有 6 个同族 8 位非大陆样本目前被视觉/低照度门控拦住。
5. 多候选纠错有真实信号（dev 3 个修复样本真值均为 CTC 合法候选 top1，logprob margin 1.23–8.86），但样本太小、歧义多且朴素 Python beam 70–90ms/样本；结论是**进入受控离线原型研究，不直接写生产代码**，先建 R3-Independent 数据并过 G0–G5 门槛。