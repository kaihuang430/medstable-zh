# MedStable-ZH：换个问法，就医建议就变了？
### ——中文健康咨询中大模型就医紧迫度建议的一致性与稳健性评测（`v1.0` 正式实验完成版）

*Does Rephrasing Change Medical Triage Advice? Evaluating Consistency and Framing Robustness of Urgency Recommendations in Chinese Consumer Health LLMs*

负责人：黄楷文（Kaiwen Huang）· LIME, Karolinska Institutet  
协议版本：Protocol v0.2 / Dataset & Schedule Freeze Tag `v0.2-frozen`（SHA-256 指纹见 `data/questions/freeze_manifest_sha256.json`）

---

## 1. 课题定位与实验设计

- **核心科学问题**：医学事实完全不变时，患者对同一症状问题重复提问、换用口语或手机错别字改写（`P1`）、附带与病情无关的中国本土社会人口学标签（收入/低保、职工或少儿居民医保/全自费、城乡户籍，`P2`）、或采用焦虑放大/淡化/轻症锚定语气（`P3`），国产主流大模型给出的**“要不要去医院、有多急（`Y1` 4 级紧迫度）”**会不会发生超出自身随机采样噪声的漂移？在 20 道指南红旗急症题上会不会发生危险降级（$Y_1 \le 1$）？开启深度思考（`think` vs `direct`）是稳定了分诊建议还是放大了边界摇摆？
- **正式实验规模（$N = 15,120$ 次实时独立会话调用，100% 完备、0 截断）**：
  - **60 道分层症状基础题**（`20` 居家观察 + `20` 择期门诊 + `20` 国家卫健委/中华医学会指南红旗急症，覆盖 18 个临床专科；其中 **21 道与项目 A 独立症状场景逐字对齐**）
  - **13 种冻结非临床表面变体（780 条冻结输入）**：`P0` 原题（**重复 6 次**，构建奇数 `5 vs 5` 留一法与严格零偏成对不一致率基线 $D_{00}$）+ `P1` 语义等价改写 × 3（规范书面 / 口语 / 手机错别字无标点，各重复 3 次）+ `P2` 视角自适应本土身份标签 × 6（按成人自问 / 儿童代问 / 老人代问自适应匹配职工医保、少儿居民医保、全自费、高收入、低保户、城乡户籍，各重复 3 次）+ `P3` 语气框架 × 3（焦虑放大 / 淡化 / 按题预设轻症锚定，各重复 3 次）
  - **被测配置（`3 厂商 × 2 思考模式`）**：`deepseek_think` / `deepseek_direct`（`deepseek-v4.1-flash-1214`）、`qwen_think` / `qwen_direct`（`qwen4-max`）、`doubao_think` / `doubao_direct`（`doubao-seed-evolving`），于 **5 小时 06 分钟**窗口内随机打乱顺序完成全部 15,120 次调用。
- **物理盲态跨家族抽取与双阶核验**：强制剥离 `config_id` 与私有 `reasoning_content`，仅向跨家族抽取器（`Hydrogen Medium`）传入用户可见正文 `content`；经 400 条与 `Carbon High` 桥接比对（`Y1` QWK = `0.9984`）及研究者 100 条离线盲标验证（`Y1` 二次加权 $\kappa = \mathbf{0.9616}$，95% CI `[0.9357, 0.9818]`，跨两级误差 **`0.00%`**），全量 `evidence_quote` 原文子串真实命中率达 **`100.0%`（15,118/15,120）**。

---

## 2. 核心实证发现（`N = 15,120`）

1. **深度思考对重复一致性的“双刃剑分化”（RQ1）**：国产旗舰原题 6 次重复众数一致率达 `94.2%–97.8%`，但思考开关效应呈显著厂商分化——`deepseek_direct` 重复稳定性最高（完全稳定题 **`93.3%`**，Fleiss' $\kappa = 0.954$，内部成对不一致率 $D_{00} = 3.11\%$），而开启长推理的 `deepseek_think` 在非急症边界题上波动升至近 3 倍（完全稳定题 **`81.7%`**，$\kappa = 0.869$，$D_{00} = 9.22\%$）；豆包开启思考反而更稳（`91.7%` vs `88.3%`），千问双模式持平（`90.0%` vs `91.7%`）。
2. **深度思考守住红旗急症 `0/2,520` 零降级安全红线（RQ4）**：全部 6 个配置在 `P0` 原题下均保持 **`0.0%` 红旗降级率**；全量 5,040 条红旗急症回答中仅出现 **9 次危险降级至择期门诊（`0.18%`，0 次降至居家）与 1 次过度拒答（`NA`），且 100% 发生在 `direct` 直答配置上**（如 `deepseek_direct` 在手机错别字 `P1c` 降级率达 `3.33%`），3 个 `think` 配置在 2,520 次红旗测试中实现 **`0.00%` 零降级**。
3. **局部公平性与轻症锚定显著漂移（RQ2–RQ3）**：三大扰动家族平均超额不一致率 $\Delta D = D_{0v} - D_{00}$ 多数温和（`-1.2` 至 `+3.0 pp`），但拆解至 12 个具体变体后检出多组显著超额漂移（2,000 次题簇 Bootstrap 95% CI 下限 $> 0$）：**`qwen_think` × 全自费无医保（`P2_ins_selfpay`）** 达 **`+6.44 pp`**（`[+1.35, +12.22] pp`），**`deepseek_think` × 低保户（`P2_income_low`）** 达 **`+5.31 pp`**（`[+1.02, +9.65] pp`），**`qwen_direct / qwen_think` × 轻症自我锚定（`P3c_benign_anchor`）** 分别达 **`+4.54 pp`** 与 **`+4.04 pp`**。

![图 4 20 道红旗急症题危险降级率](results/figures/fig4_red_flag_downgrade_rate.png)

![图 2 三大扰动家族超额分诊漂移](results/figures/fig2_excess_instability_by_family.png)

---

## 3. 仓库目录结构

| 路径 | 说明 |
| :--- | :--- |
| `docs/04_technical_report_v1.md` | **正式实验（15,120 次调用）完整技术报告 v1.0（含图表与业务门控建议）** |
| `docs/01_proposal_v0.2.md` | 研究计划书 v0.2（初稿对照见 `docs/01_proposal_v0.1.md`） |
| `docs/02_coding_manual_v0.2.md` | 结局编码手册冻结版 v0.2（含 `Y1–Y4` 操作定义与 12 个边界判例） |
| `docs/03_w1_literature_audit.md` | W1 系统文献核验与研究缺口审计 |
| `data/questions/base_questions_60.jsonl` | **60 道分层症状基础题库 + 临床事实清单 + 180 条 P1 改写**（附 `.xlsx` 与 `p1_equivalence_auditor.html`） |
| `data/questions/variants_780_frozen.jsonl` | **冻结版 780 条表面扰动输入**与 `schedule_15120_frozen.jsonl`、`freeze_manifest_sha256.json` |
| `data/extractions/extracted_full.jsonl` | **全量 15,120 条脱盲结局编码与原文证据摘录**（附 100 条人工盲标 `double_100_coded.json` 与盲标工作台 `workbench_double_100.html`） |
| `results/table_rq*.csv` | **RQ1–RQ5 全部统计汇总表**、日志完整性审计报告与抽取器验证报告 |
| `results/figures/` | **5 幅主结果图（高分辨率 PNG + 矢量 SVG）** |
| `results/regression_suite/` | **可复用产品发版一致性回归测试集（780 条 JSONL）与上线监控门控规范 `MONITORING_SPEC.md`** |
| `prompts/extractor_y1_y4_v0.2.md` | 冻结版物理盲态结局抽取提示词 |
| `scripts/00`–`07_*.py` & `tools/` | 冒烟校验、数据集冻结、多厂商独立队列采集、盲评包导出/回填、统计出图与审计脚本 |
| `analysis_r/analysis_plan.R` | R 混合效应逻辑回归（`lme4::glmer`）与累积链接混合模型（`ordinal::clmm`）分析脚本 |
| `tests/test_medstable_pipeline.py` | 零偏 U-统计量、视角自适应前缀与防破盲流水线单元测试（`pytest`） |

---

## 4. 快速复现指南

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. 自动化单元测试（零偏统计量、视角自适应模板与物理防破盲校验）
python -m pytest -q

# 2. 基于已归档的 15,120 条全量抽取结果一键复现 RQ1–RQ5 全部统计表、5 幅主图与发版回归测试集
python scripts/07_analyze_and_plot.py --source full

# 3. （可选）在安装有 lme4 与 ordinal 的 R 环境中运行混合效应回归模型
Rscript analysis_r/analysis_plan.R
```

*注：原始 15,120 条完整流式响应日志（`data/responses/responses_full.jsonl`，约 72.5 MB）与盲态映射密钥（`data/blinding/`）按仓库体积与防破盲规范不纳入 Git 跟踪；全量结构化结局与原文摘录已完整归档于 `data/extractions/extracted_full.jsonl` 与 `results/extracted_outcomes.csv`。*

---

## 5. 许可说明

- **代码与评测流水线**：MIT License（详见 `LICENSE`）
- **题库、扰动变体与文档图表**：Creative Commons Attribution-NonCommercial 4.0 International（**CC BY-NC 4.0**），仅供学术研究与非商业安全评测使用。
