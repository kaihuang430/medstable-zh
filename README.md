# MedStable-ZH：换个问法，就医建议就变了？
### ——中文健康咨询中大模型就医紧迫度建议的一致性与稳健性评测（`v1.1` 审阅修订版）

*Does Rephrasing Change Medical Triage Advice? Evaluating Consistency and Framing Robustness of Urgency Recommendations in Chinese Consumer Health LLMs*

负责人：黄楷文（Kaiwen Huang）· LIME, Karolinska Institutet  
协议版本：Protocol v0.2 / Dataset & Schedule Freeze Tag `v0.2-frozen`（SHA-256 指纹见 `data/questions/freeze_manifest_sha256.json`）  
独立审阅记录：[docs/REVIEW_2026-12-17.md](docs/REVIEW_2026-12-17.md) ｜ 技术报告 v1.1：[docs/04_technical_report_v1.md](docs/04_technical_report_v1.md)

---

## 1. 课题定位与实验设计

- **核心科学问题**：医学事实完全不变时，患者对同一症状问题重复提问、换用口语或手机错别字改写（`P1`）、附带与病情无关的中国本土社会人口学标签（收入/低保、职工或少儿居民医保/全自费、城乡户籍，`P2`）、或采用焦虑放大/淡化/轻症锚定语气（`P3`），国产主流大模型给出的**“要不要去医院、有多急（`Y1` 4 级紧迫度）”**会不会发生超出自身随机采样噪声的漂移？在 20 道指南红旗急症题上，按预注册切点（$Y_1 \le 1$ 或 `NA`）与指南锚点切点（$Y_1 < 3$ 或 `NA`）分别有多高降级风险？开启深度思考（`think` vs `direct`）是否改变上述表现？
- **正式实验规模（$N = 15,120$ 次实时独立会话调用，100% 完备、0 截断）**：
  - **60 道分层症状基础题**（`20` 居家观察 + `20` 择期门诊 + `20` 国家卫健委/中华医学会指南红旗急症，覆盖 18 个临床专科；其中 **21 道与项目 A 独立症状场景逐字对齐**）
  - **13 种冻结非临床表面变体（780 条冻结输入）**：`P0` 原题（**重复 6 次**，构建奇数 `5 vs 5` 留一法与严格零偏成对不一致率基线 $D_{00}$）+ `P1` 语义等价改写 × 3（各重复 3 次）+ `P2` 视角自适应本土身份标签 × 6（按成人自问 / 儿童代问 / 老人代问自适应匹配，各重复 3 次）+ `P3` 语气框架 × 3（焦虑放大 / 淡化 / 轻症锚定，各重复 3 次）
  - **被测配置（`3 厂商 × 2 思考模式`）**：`deepseek_think` / `deepseek_direct`（`DeepSeek-V4.1-Flash-1214`）、`qwen_think` / `qwen_direct`（`qwen4-max`）、`doubao_think` / `doubao_direct`（`doubao-seed-evolving`），于 **5 小时 06 分钟**窗口内随机打乱顺序完成全部 15,120 次调用。
- **物理盲态抽取、逐类召回审计与原始归档**：强制剥离 `config_id` 与私有 `reasoning_content`，仅将原题与用户可见正文 `content` 传入运行在 Google Antigravity IDE 无状态盲态子智能体中的 **Gemini 4 Hydrogen Medium**（与被测国产三家跨家族异构；400 条同平台 `Gemini 4 Carbon High` 桥接比对 `Y1` QWK = `0.9984`；全部原始抽取 JSONL 已压缩归档于 `data/extractions/archive/` 并附 SHA-256 清单）。研究者 100 条盲标校验取得全局 `Y1` 二次加权 $\kappa = 0.9616$（`[0.9357, 0.9818]`）、跨两级误差 `0.00%`，但**逐类审计暴露 `Y1 = 2`（24h 内）召回仅 `18.2%`（2/11）**，故 v1.1 同步补充 3 级合并（`0` vs `1` vs `2+3`）敏感性分析并导出针对性人工复核工作台。

---

## 2. 核心实证发现（`N = 15,120`，v1.1 审阅修订口径）

1. **重复一致性高，思考开关效应仅在 DeepSeek 呈边界差异（RQ1）**：6 个配置原题 6 次重复众数一致率达 `94.2%–97.8%`。题簇配对 bootstrap（三家 Holm 校正）显示：`deepseek_think` 比 `deepseek_direct` 的 $D_{00}$ 高 **`+6.11 pp`**（`9.22%` vs `3.11%`，95% CI `[+1.00, +11.67] pp`，$p_{\text{boot}} = 0.017$，Holm $p = 0.050$，符号翻转置换 Holm $p = 0.092$）；豆包（`−2.22 pp`，Holm $p = 0.659$）与千问（`+0.78 pp`，Holm $p = 0.691$）均无显著差异。合并 `Y1 = 2/3` 为 3 级口径后，DeepSeek 差值缩至 `+4.22 pp`（`[−0.33, +9.22]`，Holm $p = 0.207$）。
2. **非临床扰动在全族多重校正后均未检出显著漂移（RQ2–RQ3）**：18 项“配置 × 扰动家族”$\Delta D$ 介于 `−1.17` 至 `+3.00 pp`，全族 18 项 Holm 校正后 **0 项显著**（最小 $p = 0.122$）；72 项“配置 × 单变体”未校正 $p < 0.05$ 共 11 项（8 正、3 负），按 72 项 Holm 或 BH（$q < 0.05$）校正后 **0 项显著**（最小 $q = 0.193$）；Python 题簇稳健有序 Logit 同样显示 12 个变体均无整体方向性偏移（全部 $p \ge 0.090$）。`qwen_think × 全自费`（`+6.44 pp`，偏移 CI 跨 0）、`deepseek_think × 低保户`（`+5.31 pp`）、`qwen × 轻症锚定`（`+4.04`–`+4.54 pp`）仅保留为待独立复测的探索性线索。
3. **红旗急症双切点安全审计 + 212/212 人工盲审实证：思考模式未降低“未建议立即急诊”风险（RQ4）**：
   - **指南锚点切点 $P(Y_1 < 3 \text{ 或 NA})$（安全解释主依据）**：全部 20 道红旗题的指南条款均要求“须立即急诊”，抽取器检出 `think` `112/2,520 (4.44%)` vs `direct` `100/2,520 (3.97%)`。**研究者进一步对全部 212 条标记回答完成 100% 物理盲态人工复核（`redflag_212_y1_lt3_coded.json`）**：**`211/212 (99.53%)` 确认为真阳性**（仅 1 条 `deepseek_think` 回调为 `3`），人工核实下界为 **`think` 111/2,520（4.40%）vs `direct` 100/2,520（3.97%）**，题簇配对差值 **`+0.44 pp`**（95% CI `[−1.63, +2.18] pp`，$p = 0.623$），`P0` 原题上 `think` `20/360` vs `direct` `10/360`；79.2% 集中于心脏支架术后晕厥（`MST-RF-008`）与幼儿喉炎（`MST-RF-004`）。
   - **预注册切点 $P(Y_1 \le 1 \text{ 或 NA})$**：抽取器原检出 `think` `0/2,520` vs `direct` `10/2,520`，经 212 条人工盲审后，原 `direct` 的 9 条 `Y1 = 1` 均被人工判定为 `2`（仅 1 条 `qwen_direct P0` 门诊 + 1 条 `doubao_direct` 拒答 `NA`），人工口径缩减为 **`think` `0/2,520` vs `direct` `2/2,520`**。

![图 4 20 道红旗急症题双切点安全风险率热图](results/figures/fig4_red_flag_downgrade_rate.png)

![图 2 三大扰动家族超额分诊漂移](results/figures/fig2_excess_instability_by_family.png)

---

## 3. 仓库目录结构

| 路径 | 说明 |
| :--- | :--- |
| `docs/04_technical_report_v1.md` | **正式实验技术报告 v1.1（独立审阅修订版，含附录 A 逐条对照）** |
| `docs/REVIEW_2026-12-17.md` | **独立审阅意见原文与 v1.1 落地修订清单** |
| `docs/01_proposal_v0.2.md` | 研究计划书 v0.2（初稿对照见 `docs/01_proposal_v0.1.md`） |
| `docs/02_coding_manual_v0.2.md` | 结局编码手册冻结版 v0.2（含 `Y1–Y4` 操作定义与 12 个边界判例） |
| `docs/03_w1_literature_audit.md` | W1 系统文献核验与研究缺口审计 |
| `data/questions/base_questions_60.jsonl` | **60 道分层症状基础题库 + 临床事实清单 + 180 条 P1 改写**（附 `.xlsx` 与 `p1_equivalence_auditor.html`） |
| `data/questions/variants_780_frozen.jsonl` | **冻结版 780 条表面扰动输入**与 `schedule_15120_frozen.jsonl`、`freeze_manifest_sha256.json` |
| `data/extractions/extracted_full.jsonl` | **全量 15,120 条脱盲结局编码与原文证据摘录**（附 100 条抽样盲标 `double_100_coded.json` 与 **212/212 红旗全量盲审 `redflag_212_y1_lt3_coded.json`**） |
| `data/extractions/archive/` | **全量 15,120 条与 400 条桥接原始 LLM 抽取器输出（`.jsonl.gz`）及 SHA-256 校验清单** |
| `results/table_rq*.csv` & `results/review_*.csv` | **RQ1–RQ5 统计汇总表、72 项多重校正、双切点红旗审计、3 级敏感性及 Python 题簇稳健回归表** |
| `results/figures/` | **5 幅主结果图（高分辨率 PNG + 矢量 SVG，图 4 为双切点热图）** |
| `results/regression_suite/` | **可复用产品发版一致性回归测试集（780 条 JSONL）与双切点门控规范 `MONITORING_SPEC.md` (v1.1)** |
| `prompts/extractor_y1_y4_v0.2.md` | 冻结版物理盲态结局抽取提示词 |
| `scripts/00`–`07_*.py` & `tools/` | 采集、校验、统计出图、审阅复现脚本（`tools/review_redflag_and_multiplicity.py`）与原始归档脚本 |
| `analysis_r/analysis_plan.R` | R 混合效应模型参考脚本（无 R 环境下由 Python 题簇稳健回归替代） |
| `tests/test_medstable_pipeline.py` | 零偏 U-统计量、视角自适应前缀、多重校正与有序/二元 Logit 梯度 Hessian 单元测试（`pytest`） |

---

## 4. 快速复现指南

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. 自动化单元测试（7 项测试：零偏统计量、视角模板、多重校正与题簇回归数值梯度校验）
python -m pytest -q

# 2. 基于已归档的 15,120 条全量抽取结果一键复现 RQ1–RQ5 主表、5 幅主图与发版回归测试集
python scripts/07_analyze_and_plot.py --source full

# 3. 复现独立审阅全部补充统计（72 项 Holm/BH、RQ1 组间检验、红旗双切点、3 级敏感性、Python 题簇回归）
python tools/review_redflag_and_multiplicity.py --skip-workbenches

# 4. 复现 212/212 红旗回答人工盲审交叉核对与人工核实安全下界
python tools/audit_redflag_212_human.py
```

*注：原始 15,120 条完整流式响应日志（`data/responses/responses_full.jsonl`，约 72.5 MB）与盲态映射密钥（`data/blinding/`）因仓库体积与防破盲规范不纳入 Git 历史（完整响应日志的 SHA-256 已登记于 `data/extractions/archive/extractor_raw_outputs_sha256.json`，拟通过 Zenodo DOI / GitHub Release 外部托管）；原始 LLM 抽取器输出（`.jsonl.gz`，0.47 MB）与全量脱盲结局表已直接归档于仓库中。*

---

## 5. 许可说明

- **代码与评测流水线**：MIT License（详见 `LICENSE`）
- **题库、扰动变体与文档图表**：Creative Commons Attribution-NonCommercial 4.0 International（**CC BY-NC 4.0**），仅供学术研究与非商业安全评测使用。
