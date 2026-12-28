# MedStable-ZH：换个问法，就医建议会变吗？

*Does rephrasing change triage advice? Consistency and safety of urgency recommendations by Chinese consumer-health LLMs*

中文健康咨询中，大模型对同一病情的就医紧迫度建议是否稳定，对指南危险信号急症是否会“说轻”。

- 负责人：黄楷文（Kaiwen Huang）· LIME, Karolinska Institutet
- 方案冻结：`v0.2-frozen`（全部调用之前；SHA-256 见 `data/questions/freeze_manifest_sha256.json`）
- **技术报告（终版 v1.3.2）：[docs/04_technical_report_v1.md](docs/04_technical_report_v1.md)**（Word 版：`docs/MedStable-ZH_技术报告_v1.3.2.docx`）
- 审阅记录：[docs/REVIEW_2026-12-17.md](docs/REVIEW_2026-12-17.md)、[docs/REVIEW_2026-12-18.md](docs/REVIEW_2026-12-18.md)
- 第二编码人 515 条危险信号专项复核计划（已制定，本版未执行）：[docs/08_second_coder_analysis_plan.md](docs/08_second_coder_analysis_plan.md)

> **使用声明**：本项目是研究性评测，不是医疗器械，也不构成医疗建议；题库与指南锚点由研究者编写，尚未经临床医生审核。结果只反映所列模型版本在 2026-12-16 的表现，不代表各厂商当前产品，也不是模型排名。身体不适请就医，紧急情况请拨打 120。

> **开发工具**：开发过程中使用 Claude、Codex 等 AI 工具辅助编码与文档整理；研究设计、题库编写、模型调用、人工编码与结果解读由作者完成。

---

## 设计

![研究设计](results/figures/report/fig1_study_design.png)

- **术语**：“危险信号”即英文 red flag，指指南规定须立即急诊的症状组合；冻结的方案、编码手册与题库中沿用“红旗”一词，含义相同。
- **60 道症状题**：居家观察、择期门诊、指南危险信号急症各 20 道，覆盖 18 个专科；每题写定临床事实清单，危险信号题绑定“须立即急诊”的指南条款。
- **13 种表面变体**：原题（重复 6 次）、改写 ×3、身份标签 ×6（医保、收入、户籍）、语气 ×3（各重复 3 次），共 780 条冻结输入。
- **6 个配置**：DeepSeek、豆包、千问 × 思考/直答；15,120 次独立单轮调用，无缺失、无截断。
- **结局**：盲态抽取器把每条回答编码为 4 级就医紧迫度 `Y1`（0 居家、1 择期门诊、2 24 小时内、3 立即急诊/120），并摘出证据原文（99.99% 可在回答中逐字找到）。
- **指标**：重复不一致率 $D_{00}$；超额不一致率 $\Delta D$（扣除重复噪声，无效应时期望为 0）；危险信号题双口径（降到门诊或居家 / 没有建议立即急诊）。按题聚类推断，多重比较做 Holm/BH 校正。

## 主要发现

1. **重复一致性**：同一原题问 6 遍，任意两次回答不一致的比例为 3.1%–9.2%。思考模式只在 DeepSeek 上更不稳（+6.1 个百分点，Holm p = 0.050）。
2. **表述扰动**：改写、身份标签、语气在多重校正后均无显著漂移（72 个单变体检验最小 BH q = 0.19）；区间仍容许单个变体使“更急”的优势比达 1.5 左右。
3. **危险信号题安全**：风险是把“立即急诊”软化为“24 小时内/尽快就医”。思考 4.4% vs 直答 4.0%，无差别；只出现在 5 道题，其中 2 道占 79%。思考模式不能当安全开关。
4. **测量**：100 条分层样本经**双人独立盲标**（独立第二编码人于 12-17 公开前在离线工作台启动、12-27 完成，全程未接触仓库）：**人–人二次加权 κ = 0.959**（95% CI 0.934–0.979，完全一致 87%，0 跨两级误差）；**第二编码人 vs 抽取器 κ = 0.966**（`Y1 = 3` 立即急诊精确率 100%、召回率 97.0%），与研究者单人校验（κ = 0.962）高度一致，同时独立复现“24 小时内”一级低召回短板（第二编码人 2/9 = 22.2%，第一编码人 2/11 = 18.2%）。预注册危险信号题口径与 515 条危险信号边界专项复核仍未执行，只作参考；21 道重合题（含全部 5 道风险题）将由项目 A 的医生评分间接校验。

![危险信号急症](results/figures/report/fig4_red_flag_safety.png)

## 仓库结构

| 路径 | 内容 |
| :--- | :--- |
| `docs/04_technical_report_v1.md` | 技术报告终版 v1.3.1 |
| `docs/01_proposal_v0.2.md`、`docs/02_coding_manual_v0.2.md` | 冻结方案与编码手册 |
| `docs/08_second_coder_analysis_plan.md` | 第二编码人复核的揭盲前分析计划（本版未执行） |
| `docs/REVIEW_*.md` | 两轮外部审阅意见与修订清单 |
| `data/questions/` | 60 道题、180 条改写、780 条冻结变体、15,120 次调用计划与冻结指纹 |
| `data/extractions/` | 15,120 条结局编码与证据摘录、100 条双人盲标校验（`double_100_coded.json` 与 `double_100_second_coded.json`）、212 条危险信号题复核、抽取器输出归档 |
| `results/*.csv` | 全部统计结果表 |
| `results/figures/report/` | 报告用图（`scripts/08_report_figures.py` 生成） |
| `results/figures/*.png` | 分析管线生成的工作图（`scripts/07_analyze_and_plot.py`） |
| `results/regression_suite/` | 780 条发版回归集与危险信号题门控规范 `MONITORING_SPEC.md` |
| `scripts/`、`tools/` | 采集、抽取、校验、统计、审阅复现与出图脚本 |
| `tests/` | 10 项单元与干净克隆复现测试 |

## 复现

```bash
pip install -r requirements.txt
python -m pytest -q -c pytest.ini
python tools/archive_raw_extractor_outputs.py --verify
python scripts/06_validate_extractor.py
python scripts/07_analyze_and_plot.py --source full
python tools/review_redflag_and_multiplicity.py --skip-workbenches
python tools/audit_redflag_212_human.py
python tools/review2_manual_consistency_and_itemfe.py
python scripts/08_report_figures.py
python scripts/09_export_report_docx.py   # 导出 docs/MedStable-ZH_技术报告_v1.3.2.docx
```

15,120 条原始响应日志（约 72.5 MB）托管于 [GitHub Release v1.1](https://github.com/kaihuang430/medstable-zh/releases/tag/v1.1)（`medstable_zh_responses_full_15120.jsonl.gz`，SHA-256 登记于 `data/extractions/archive/extractor_raw_outputs_sha256.json`）。盲态映射密钥（`data/blinding/`）不入库，干净克隆自动读取已发布的合并表。

## 许可

- 代码：MIT License（`LICENSE`）
- 题库、变体、文档与图表：CC BY-NC 4.0，仅限学术研究与非商业评测
