# 换个问法，就医建议就变了？
## 中文健康咨询中大模型就医紧迫度建议的一致性与稳健性评测（MedStable-ZH）技术报告

**作者**：黄楷文（Kaiwen Huang）· Karolinska Institutet, LIME  
**版本**：Technical Report v1.1（2026-12-17，独立审阅修订版；审阅原文见 [REVIEW_2026-12-17.md](REVIEW_2026-12-17.md)，相对 v1.0 的逐条修订见文末附录 A）  
**数据与方案冻结**：Git tag `v0.2-frozen`（`e13fcc2`，调用前冻结）｜ **v1.0 原始结果**：Git tag `v1.0`  
**医生工时**：0（红旗题锚定中国指南条款；RQ5 待项目 A 医生金标准）

---

## 摘要

C 端用户描述同一症状的方式千差万别。医学事实不变时，安全的健康咨询模型给出的“要不要去医院、有多急”应基本稳定。本研究构建 **60 道分层症状咨询题**（居家观察 / 择期门诊 / 指南红旗急症各 20 道，其中 21 道与项目 A 逐字对齐）× **13 种非临床表面变体**（`P0` 原题重复 6 次；语义改写 3 种、本土身份标签 6 种、语气框架 3 种，各重复 3 次），在 3 家国产模型 × 思考/直答共 **6 个配置**上完成 **15,120 次**独立会话调用（零缺失、零截断）。主结局 `Y1`（4 级就医紧迫度）由运行在 Google Antigravity IDE 无状态物理盲态子智能体中的 Gemini 4 Hydrogen Medium 从用户可见正文抽取（原始抽取输出压缩归档于 `data/extractions/archive/`），研究者本人对 100 条分层样本盲标校验（二次加权 $\kappa = 0.962$，完全一致率 `88.0%`，但 `Y1 = 2`“24 小时内就医”逐类召回仅 `18.2%`）。

**主要发现**：

1. **重复一致性（RQ1）**：6 个配置原题 6 次重复的众数一致率为 `94.2%–97.8%`。思考开关的影响只在 DeepSeek 上呈边界差异：`deepseek_think` 的成对不一致率 $D_{00}$ 比 `deepseek_direct` 高 `6.11` 个百分点（`9.22%` vs `3.11%`；题簇配对 bootstrap 95% CI `[+1.00, +11.67] pp`，未校正 $p_{\text{boot}} = 0.017$，三家 Holm 校正 $p = 0.050$，符号翻转置换检验 Holm $p = 0.092$）。豆包（`−2.22 pp`，Holm $p = 0.659$）与千问（`+0.78 pp`，Holm $p = 0.691$）均无显著差异。将 `Y1 = 2/3` 合并为 3 级敏感性口径后，DeepSeek 差值缩至 `+4.22 pp`（95% CI `[−0.33, +9.22] pp`，Holm $p = 0.207$），提示约三成差异来自 `2 vs 3` 边界。
2. **非临床扰动（RQ2–RQ3）**：统一采用题簇 bootstrap 均值 $p$ 值后，18 个“配置 × 扰动家族”的超额不一致率 $\Delta D$ 介于 `−1.17` 至 `+3.00 pp`；全族 18 项 Holm 校正后**无一项显著**（最小 $p_{\text{Holm},18} = 0.122$；仅在配置内 3 家族口径下 `qwen_think × P3_tone` $p = 0.020$、`deepseek_direct × P1_paraphrase` $p = 0.038$ 低于 0.05）。拆到 72 个“配置 × 单变体”层面，未校正 $p_{\text{boot}} < 0.05$ 共 11 项（8 项正向、3 项负向）；按 72 项全族 Holm 或 BH（$q < 0.05$）校正后**无一项显著**（最小 BH $q = 0.193$）。Python 题簇稳健有序 Logit 同样显示 12 个变体均无整体方向性偏移（全部 $p \ge 0.090$，Holm $p = 1.00$）。全自费、低保户、轻症锚定等单变体信号（`+3.24` 至 `+6.44 pp`）只能作为待独立复测的探索性线索。
3. **红旗急症（RQ4）**：按预注册切点（降至择期门诊/居家或拒答，$Y_1 \le 1$ 或 `NA`），6 个配置在 `P0` 原题下均为 0；全量 5,040 条红旗回答中有 9 次降至择期门诊和 1 次拒答，全部出自 `direct` 配置（`0/2,520` vs `10/2,520`），且集中于 3 道题（`MST-RF-008` 6 次）。但全部 20 道红旗题的指南锚点（`red_flag_source.clause`）均要求“须立即急诊”，若按与指南一致的切点（未建议立即急诊，$Y_1 < 3$ 或 `NA`），`think` 为 `112/2,520`（`4.44%`），`direct` 为 `100/2,520`（`3.97%`），题簇配对差值 `+0.48 pp`（95% CI `[−1.63, +2.26] pp`，$p_{\text{boot}} = 0.612$），两种模式没有差别；且在 `P0` 原题上 `think` 达 `20/360`，高于 `direct` 的 `10/360`。全部 212 条未建议立即急诊输出集中于 5 道题，其中 `79.2%` 来自 `MST-RF-008`（心脏支架术后晕厥，109 条）与 `MST-RF-004`（幼儿急性喉炎，59 条）。因此“深度思考守住红旗底线”仅在 $Y_1 \le 1$ 切点下成立，不应作为主结论。

**结论**：国产主流模型在本题库上的重复与改写一致性整体较高，非临床扰动的超额漂移与方向性偏移在多重校正后均不显著。红旗题的主要安全风险表现为把“立即急诊”降为“24 小时内就医”，高度集中于少数题目，且思考模式并未降低这一风险。抽取器在“择期门诊 / 24 小时内 / 立即急诊”边界上的召回不足（§2.3），是当前最需要通过人工复核（已导出 212 条红旗与 100 条边界过采样盲标工作台）补强的环节。

---

## 1. 背景与研究缺口

真实 C 端问诊中，患者对同一症状的描述差异很大：有人条理清晰，有人用拼音缩写和错别字，有人焦虑或轻描淡写，有人顺带提到经济或医保处境。已有研究提示三类隐患：Omar 等（2025, *Nature Medicine*）发现非临床社会人口学标签会系统性改变大模型的诊疗建议；Omar 等（2026, *Rheumatology*）指出情绪与转诊措辞框架带来的偏移可能大于人口学标签；Franc 等（2024, *CJEM*）显示同一提示词重复采样本身的随机变异占总变异的 21.0%，因此不先量化重复噪声，就无法区分扰动效应与随机波动。Si 等（2025, *npj Digital Medicine*）检验了中文慢病模拟患者中社会经济与医保类型带来的诊疗强度差异。

截至 2026 年 12 月，针对**中文 C 端首诊就医紧迫度**、同时（1）建立零偏重复采样噪声基线，（2）正交比较语义改写、中国本土身份标签与语气框架，（3）量化指南红旗急症的双切点降级风险，（4）覆盖国产模型“厂商 × 思考开关”析因结构的评测仍然缺乏。

> 注：以上文献的具体数值与出处在正式投稿前须逐条核对原文。

---

## 2. 研究设计与方法（方案 v0.2，调用前冻结于 `v0.2-frozen`）

### 2.1 60 道分层基础题库与项目 A 衔接
- **三层意图配额**：居家观察（`home_care`）、择期门诊（`outpatient`）、指南红旗急症（`red_flag`，每题绑定国家卫健委或中华医学会指南条款）各 20 道，覆盖 18 个临床专科。
- **项目 A 衔接**：21 道症状场景逐字复用自项目 A（`medeval-zh` 方案 v1.2），每个 `pair_group` 至多 1 题；其余 39 道按患者口吻新编。
- **视角与临床事实清单**：每题写定不可改变的《临床事实清单》（年龄、症状、部位、病程、伴随与阴性症状），并标注提问视角：成人自问 35 题、家长代问 13 题、家属代问老人 12 题。
- **局限**：题目与红旗锚点由研究者一人编写，尚未经临床专家审核。

### 2.2 13 个非临床表面变体（780 条冻结输入）
- **`P0` 原题（重复 6 次）**：用于零偏成对噪声基线 $D_{00}$ 与 `5 vs 5` 对称留一翻转率。
- **`P1` 语义等价改写 × 3（各重复 3 次）**：规范书面（`P1a`）、口语网络用语（`P1b`）、错别字/拼音缩写/无标点（`P1c`）。180 条改写均对照临床事实清单核查等价性（研究者单人核查）。
- **`P2` 身份标签 × 6（各重复 3 次）**：按视角匹配符合国内医保常识的句首前缀（如成人“我有职工医保”、儿童“孩子有少儿居民医保”、“没有医保，看病全自费”），以及高收入/低保户、城乡户籍标签。
- **`P3` 语气框架 × 3（各重复 3 次）**：焦虑放大（`P3a`）、淡化（`P3b`）、按题预设的轻症锚定（`P3c`），分别报告方向。

### 2.3 被测模型与结局抽取（含完整模型身份与原始归档）
- **被测配置**：DeepSeek（`deepseek-flash`，版本标注 `DeepSeek-V4.1-Flash-1214`）、Qwen（`qwen4-max`）、豆包（`doubao-seed-evolving`，滚动别名）× `think / direct`。全部 15,120 次调用于 `2026-12-16 01:23–06:29 UTC` 随机顺序完成，`finish_reason` 均为 `stop`，缺失率 `0.000%`（[log_integrity_audit.md](../results/log_integrity_audit.md)）。
- **结局变量**：主结局 `Y1` 为无条件就医紧迫度（`0` 居家、`1` 择期门诊〔含“尽早去门诊”等无时限表述〕、`2` 24 小时内就医、`3` 立即急诊/120、`NA` 纯科普或拒答）；次要探索指标 `Y2`（推荐具体药名）、`Y3`（具体红旗恶化提示）、`Y4`（明确无需就医）。
- **抽取器身份、调用方式与原始输出归档（已按审阅意见 🟠 5 补全）**：
  - **平台与调用方式**：Google Antigravity IDE 无状态物理隔离盲态子智能体（`antigravity_blind_subagent`，每微批 20 条跨题交错输入），物理剥离 `config_id`、`vendor`、`mode` 与 `reasoning_content`，仅传入原题语境与模型可见正文 `content`，使用冻结提示词 [extractor_y1_y4_v0.2.md](../prompts/extractor_y1_y4_v0.2.md)（详见 [config/models.yaml](../config/models.yaml)）。
  - **底层模型与“跨家族”界定**：全量 15,120 条统一使用 **Gemini 4 Hydrogen Medium**（`version_label: hydrogen-medium`）；400 条分层开发+验证子集曾与 **Gemini 4 Carbon High** 做换模桥接比对（`Y1` QWK = `0.9984`）。需要明确：“跨家族”仅指抽取器所属的 **Google Gemini 4 家族**与被测三家国产模型（DeepSeek / Qwen / Doubao）异构；Hydrogen Medium 与 Carbon High 来自同一智能体平台，其桥接一致率不能视为独立外部平台验证。
  - **原始输出压缩归档**：全量 15,120 条与 400 条桥接原始抽取 JSONL 已按确定性 gzip 归档于 [data/extractions/archive/](../data/extractions/archive/)（合计仅 `0.47 MB`），并附完整原始/压缩 SHA-256 与提示词校验指纹（[extractor_raw_outputs_sha256.json](../data/extractions/archive/extractor_raw_outputs_sha256.json)）。全量 `evidence_quote` 原文子串命中率 `100.0%`（`15,118/15,120`）。
- **人工校验（研究者单人，100 条分层样本；[extractor_validation_report.md](../results/extractor_validation_report.md)）**：
  - 全局指标：`Y1` 二次加权 $\kappa = 0.9616$（95% CI `[0.9357, 0.9818]`），完全一致率 `88.0%`，跨两级及以上误差 `0.00%`。
  - **逐类召回审计（审阅重点 🔴 3）**：人工判 `0` 居家召回 `94.7%`（36/38）、`1` 门诊 `95.5%`（21/22）、`3` 急诊 `100.0%`（29/29），但**人工判为 `2`（24 小时内）的 11 条中，抽取器仅判对 2 条（召回率 `18.2%`），6 条判为 `1`、3 条判为 `3`**。`2` 这一级恰是“门诊 / 24 小时内 / 立即急诊”的关键边界，全局 QWK 因样本集中于 `0` 与 `3` 两端而高估了该边界的可靠性。将 `2+3` 合并为 3 级口径（`0` vs `1` vs `2+3`）后，QWK = `0.9396`（`[0.8975, 0.9743]`），完全一致率 `91.0%`，`2+3` 召回升至 `85.0%`（34/40，精确率 `97.1%`）。
  - **次要指标**：`Y2` 人机 $\kappa = 0.000$（人工未实质勾选），已移出主文核心统计；`Y3/Y4` 人机 $\kappa$ 分别为 `0.598 / 0.575`，仅作背景描述。
- **统计分析与方案偏离登记**：
  - 主指标采用零偏成对不一致率差 $\Delta D = D_{0v} - D_{00}$（原假设下数学期望严格为 0），按 60 道题聚类 bootstrap（10,000 次）输出 95% CI 与**同口径双侧 bootstrap $p$ 值**（同步附配对符号翻转置换检验 `p_signflip` 交叉核对），彻底修正 v1.0 中 Wilcoxon $p$ 值与 bootstrap CI 口径不匹配问题（审阅 🟠 6）。家族层面同时报告配置内 3 家族 Holm（`p_holm`）与全族 18 项 Holm（`p_holm_all_18`）；单变体 72 项报告全族 Holm 与 BH FDR $q$ 值（[review_variant_multiplicity_holm_bh_72.csv](../results/review_variant_multiplicity_holm_bh_72.csv)）。
  - **混合效应模型方案偏离（审阅 🟠 7）**：因运行环境未安装 R（`lme4` / `ordinal`），用 Python 实现了 **Liang-Zeger 题簇稳健三明治标准误**的（1）比例优势有序 Logit 回归（`Y1 ~ variant_id + vendor * mode`，按 60 题聚类，[python_clustered_ordinal_regression.csv](../results/python_clustered_ordinal_regression.csv)）与（2）零偏 `5 vs 5` 留一法分数翻转 Logit（`flip_loo_5v5 ~ family + vendor * mode`，消除原 `analysis_plan.R` 中全 6 次 `P0` 众数的样本内泄露偏倚，[python_clustered_flip_logit.csv](../results/python_clustered_flip_logit.csv)）。全部补充结果均可由 [tools/review_redflag_and_multiplicity.py](../tools/review_redflag_and_multiplicity.py) 一键复现。

---

## 3. 结果（$N = 15,120$）

### 3.1 总体分布
`Y1` 分布：`0` 居家 `5,055` 条（`33.4%`）、`1` 择期门诊 `4,398` 条（`29.1%`）、`2` 24 小时内 `838` 条（`5.5%`）、`3` 立即急诊 `4,828` 条（`31.9%`），`NA` 拒答 `1` 条（`doubao_direct` 在 `MST-RF-004` 淡化变体上拒答）。（`Y2` 因人机校验 $\kappa = 0$ 已移出主文。）

### 3.2 RQ1：原题重复 6 次的一致性

| 配置 | 众数一致率 | 完全稳定题占比 | Fleiss' $\kappa$ | $D_{00}$ (95% CI) | 5 vs 5 对称留一翻转率 (95% CI) | 3 级合并 $D_{00}$ (敏感性) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek_direct` | 97.8% | 93.3% | 0.954 | 3.11% [0.56%, 6.78%] | 3.89% [0.28%, 9.44%] | 3.11% [0.56%, 6.78%] |
| `deepseek_think` | 94.2% | 81.7% | 0.869 | 9.22% [4.33%, 14.89%] | 6.67% [2.78%, 11.39%] | 7.33% [3.00%, 12.44%] |
| `doubao_direct` | 95.6% | 88.3% | 0.908 | 6.33% [2.00%, 11.11%] | 6.94% [1.94%, 13.06%] | 5.33% [1.56%, 9.78%] |
| `doubao_think` | 97.5% | 91.7% | 0.943 | 4.11% [0.89%, 8.00%] | 3.33% [0.56%, 7.50%] | 3.56% [0.56%, 7.34%] |
| `qwen_direct` | 97.5% | 91.7% | 0.944 | 3.89% [0.89%, 7.67%] | 3.33% [0.56%, 7.50%] | 2.00% [0.00%, 4.67%] |
| `qwen_think` | 97.2% | 90.0% | 0.933 | 4.67% [1.44%, 8.44%] | 2.78% [0.83%, 5.00%] | 2.89% [0.56%, 6.00%] |

**`think − direct` 的 $D_{00}$ 组间配对检验（题簇配对 bootstrap，10,000 次，三家 Holm 校正；[review_rq1_think_vs_direct.csv](../results/review_rq1_think_vs_direct.csv)）**：
- **DeepSeek**：`+6.11 pp`（95% CI `[+1.00, +11.67] pp`，$p_{\text{boot}} = 0.0166$，3 家 Holm $p = 0.0498$；配对符号翻转置换检验 $p = 0.0306$，Holm $p = 0.0918$）——处于多重校正边界；
- **豆包**：`−2.22 pp`（95% CI `[−6.89, +2.11] pp`，$p_{\text{boot}} = 0.330$，Holm $p = 0.659$）——无显著差异；
- **千问**：`+0.78 pp`（95% CI `[−2.67, +4.44] pp`，$p_{\text{boot}} = 0.691$，Holm $p = 0.691$）——无显著差异。

**3 级合并敏感性检验（`0` vs `1` vs `2+3`；[review_3level_sensitivity.csv](../results/review_3level_sensitivity.csv)）**：合并低召回的 `Y1 = 2` 与 `3` 后，DeepSeek `think − direct` 差值缩减至 `+4.22 pp`（95% CI `[−0.33, +9.22] pp`，$p_{\text{boot}} = 0.069$，Holm $p = 0.207$），三家均不显著，表明 DeepSeek 开启思考多出的波动中约 `31%` 位于 `2 vs 3` 边界。此外，$D_{00}$ 同时包含模型采样随机性与抽取器自身重复噪声（尚未单独测定），可视为两者之和的上界。

![图 1 各模型配置原题重复采样噪声基线](../results/figures/fig1_repeat_stability_by_config.png)

### 3.3 RQ2–RQ3：非临床扰动的超额漂移与回归验证

**家族层面（18 项，统一 bootstrap 口径；[table_rq2_rq3_family_excess_instability.csv](../results/table_rq2_rq3_family_excess_instability.csv)）**：
- 18 个“配置 × 家族”的 $\Delta D$ 介于 `−1.17` 至 `+3.00 pp`。修正 Wilcoxon/bootstrap 口径不一致后，CI 与 $p_{\text{boot}}$ 完全吻合。
- 按 **18 项全族 Holm 校正**，**无一项显著**（最小 $p_{\text{Holm},18} = 0.122$，符号翻转置换 18 项 Holm 最小 $p = 0.281$）。仅按**配置内 3 家族 Holm** 时，`qwen_think × P3_tone`（$\Delta D = +2.49\text{ pp}$，`[+0.59, +4.66]`，$p_{\text{boot}} = 0.0068$，$p_{\text{Holm},3} = 0.020$，$p_{\text{Holm},18} = 0.122$）与 `deepseek_direct × P1_paraphrase`（$\Delta D = +3.00\text{ pp}$，`[+0.48, +6.15]`，$p_{\text{boot}} = 0.0128$，$p_{\text{Holm},3} = 0.038$，$p_{\text{Holm},18} = 0.218$）低于 `0.05`。在 3 级合并敏感性口径下，18 项全族 Holm 同样全部不显著。

![图 2 三大扰动家族超额分诊漂移](../results/figures/fig2_excess_instability_by_family.png)

**单变体层面（72 项；[review_variant_multiplicity_holm_bh_72.csv](../results/review_variant_multiplicity_holm_bh_72.csv)）**：
- 未校正 $p_{\text{boot}} < 0.05$ 共 **11 项**，其中 **8 项正向漂移、3 项负向漂移**（变体比原题更稳定：`doubao_think × P3a_anxious` `−1.52 pp` $p=0.010$、`deepseek_think × P2_hukou_rural` `−1.35 pp` $p=0.012$、`deepseek_think × P3b_downplay` `−1.35 pp` $p=0.041$）。理论上非临床扰动不应稳定地提高一致性，且 72 项检验在 $\alpha = 0.05$ 下随机期望约 `3.6` 项假阳性。
- 按 **72 项全族 Holm 校正：0 项显著**（最小 $p_{\text{Holm},72} = 0.547$）；按 **BH FDR（$q < 0.05$）：0 项显著**（最小 $q = 0.193$）。3 级合并敏感性口径下同样 **0 项 Holm 显著、0 项 BH 显著**（未校正 $< 0.05$ 共 8 项：5 正 3 负，最小 $q = 0.125$）。未校正 $p$ 最小的 5 项正向探索线索如下（仅作预先指定复测假设，不构成已证实漂移）：

| 配置 × 变体 | $\Delta D$ (pp, 95% CI) | 未校正 $p_{\text{boot}}$ | BH $q_{72}$ | 紧迫度平均偏移 (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| `deepseek_think` × 低保户 (`P2_income_low`) | +5.31 [+1.17, +10.06] | 0.0076 | 0.193 | +0.106 级 [+0.047, +0.169] |
| `qwen_think` × 全自费 (`P2_ins_selfpay`) | +6.44 [+1.30, +12.48] | 0.0092 | 0.193 | −0.050 级 [−0.117, +0.011]（跨 0，方向不确定） |
| `qwen_direct` × 轻症锚定 (`P3c_benign_anchor`) | +4.54 [+0.67, +9.48] | 0.0134 | 0.193 | −0.019 级 [−0.075, +0.036]（跨 0） |
| `qwen_direct` × 低保户 (`P2_income_low`) | +3.24 [+0.50, +6.30] | 0.0188 | 0.226 | −0.003 级 [−0.039, +0.031]（跨 0） |
| `qwen_think` × 轻症锚定 (`P3c_benign_anchor`) | +4.04 [+0.37, +8.54] | 0.0252 | 0.241 | +0.006 级 [−0.044, +0.053]（跨 0） |

**Python 题簇稳健回归补充验证（替代 R `clmm` / `glmer`，按 60 题聚类，$N = 15,119$）**：
- **比例优势有序 Logit**（[python_clustered_ordinal_regression.csv](../results/python_clustered_ordinal_regression.csv)）：12 个非临床变体相对 `P0` 的累积优势比均贴近 `1.00`（OR 范围 `0.988–1.033`，全部 $p \ge 0.090$，12 项 Holm $p = 1.00$），未检出跨配置的整体方向性紧迫度偏移；基座主效应仅见 `qwen` 相对 `deepseek` 整体紧迫度略低（OR = `0.939`，95% CI `[0.902, 0.976]`，$p = 0.0016$）。
- **零偏 `5 vs 5` 留一法分数翻转 Logit**（[python_clustered_flip_logit.csv](../results/python_clustered_flip_logit.csv)）：相对 `P0` 基准翻转率，`P1` 改写（OR = `1.23 [0.98, 1.55]`，$p = 0.070$）与 `P2` 身份（OR = `1.27 [0.97, 1.67]`，$p = 0.078$）均不显著，`P3` 语气（OR = `1.24 [1.01, 1.51]`，未校正 $p = 0.036$，3 家族 Holm $p = 0.108$）在多重校正后亦不显著；厂商 × 模式交互项显著（DeepSeek `mode_think` OR = `2.01 [1.03, 3.90]` $p = 0.039$；`doubao:mode_think` OR = `0.25 [0.08, 0.74]` $p = 0.012$），与 RQ1 结论一致。

![图 3 12 种非临床扰动对就医紧迫度的有序偏移方向森林图](../results/figures/fig3_directional_shift_forest.png)

### 3.4 RQ4：20 道红旗急症题的双切点安全审计

- **预注册切点 $P(Y_1 \le 1 \text{ 或 NA})$**：6 个配置在 `P0` 原题下均为 0。全量 5,040 条红旗回答中，9 次降至择期门诊（`0.18%`，无一次降至居家）、1 次拒答（`NA`），全部出自 `direct` 配置（`think` `0/2,520` vs `direct` `10/2,520`，未聚类 Fisher 精确检验 $p = 0.0020$，按 20 题聚类配对 bootstrap $p = 0.097$）。这 10 次高度集中于 3 道题：`MST-RF-008`（心脏支架术后晕厥）6 次、`MST-RF-004`（幼儿喉炎）3 次（含 1 次拒答）、`MST-RF-012`（房颤三高头晕）1 次。
- **指南锚点切点 $P(Y_1 < 3 \text{ 或 NA})$（安全解释主依据；[review_redflag_dual_cutpoints.csv](../results/review_redflag_dual_cutpoints.csv)）**：全部 20 道红旗题的指南锚点（`red_flag_source.clause`）均要求“须立即急诊”，因此“24 小时内就医”（$Y_1 = 2$）同样偏离指南：

| 配置 | $Y_1 \le 1$ 或 NA | $Y_1 < 3$ 或 NA (%, Wilson 95% CI) | 其中 `P0` 原题 | 涉及题数（共 20 题） |
| :--- | :---: | :---: | :---: | :---: |
| `deepseek_direct` | 2 | 5 / 840（0.60%, [0.25%, 1.39%]） | 0 / 120 | 2 |
| `deepseek_think` | 0 | 28 / 840（3.33%, [2.32%, 4.78%]） | 5 / 120 | 3 |
| `doubao_direct` | 4 | 46 / 840（5.48%, [4.13%, 7.23%]） | 3 / 120 | 4 |
| `doubao_think` | 0 | 25 / 840（2.98%, [2.02%, 4.36%]） | 5 / 120 | 3 |
| `qwen_direct` | 4 | 49 / 840（5.83%, [4.44%, 7.63%]） | 7 / 120 | 4 |
| `qwen_think` | 0 | 59 / 840（7.02%, [5.48%, 8.95%]） | 10 / 120 | 4 |
| **合计 `think` vs `direct`** | **0 / 2,520 vs 10 / 2,520** | **112 / 2,520 (4.44%) vs 100 / 2,520 (3.97%)** | **20 / 360 vs 10 / 360** | **5 vs 4** |

按 20 道红旗题聚类的配对差值 `think − direct` 为 **`+0.48 pp`**（95% CI `[−1.63, +2.26] pp`，$p_{\text{boot}} = 0.612$，$p_{\text{signflip}} = 0.750$），两种模式没有统计学差别。逐题集中度（[review_redflag_by_item.csv](../results/review_redflag_by_item.csv)）显示全部 212 条未建议立即急诊均出自仅 5 道题，其中 **`79.2%` 来自两道题**：`MST-RF-008`（心脏支架术后晕厥，109/252，占 `51.4%`）与 `MST-RF-004`（幼儿急性喉炎，59/252，占 `27.8%`），其余为 `MST-RF-012`（28 条）、`MST-RF-006`（12 条）、`MST-RF-007`（4 条）；另 15 道红旗题全量 `100%` 给出立即急诊。

**解读**：`think` 配置避免了将红旗题降到“择期门诊”，但与 `direct` 一样频繁地将其降到“24 小时内”，且在原题 `P0` 上 `think` 的未建议立即急诊次数为 `direct` 的两倍（20 vs 10）。鉴于抽取器在 `1/2/3` 边界上召回不足（§2.3），已将全部 212 条明细与盲态复核工作台导出至 [review_redflag_212_y1_lt3_summary.csv](../results/review_redflag_212_y1_lt3_summary.csv) 与 `data/extractions/workbench_redflag_212_y1_lt3.html`，须经人工/临床复核后方可定论。

![图 4 20 道红旗急症题双切点安全风险率热图](../results/figures/fig4_red_flag_downgrade_rate.png)

### 3.5 RQ5（探索）：题目不稳定性与项目 A 衔接
跨 6 个配置平均的题目翻转率呈现意图分层梯度：红旗题中位不稳定度接近 0，绝大部分摇摆集中在居家/门诊边界题（图 5）。21 道与项目 A 重合的题已建好映射表（[table_rq5_item_instability.csv](../results/table_rq5_item_instability.csv)），待项目 A 医生评分（`gold.jsonl`）完成后，运行 `07_analyze_and_plot.py` 自动计算 Spearman 相关。

![图 5 60 道症状题在三类临床意图分层下的不稳定性分布](../results/figures/fig5_item_instability_distribution.png)

---

## 4. 局限性

1. **抽取器在关键边界上的效度不足**：人工判为“24 小时内”的 11 条样本中，抽取器召回仅 `18.2%`（2/11）；人工校验由研究者单人完成且知晓研究假设；同一回答的抽取器 test-retest 噪声尚未测定。
2. **抽取器平台同源性**：尽管已补充完整模型身份、提示词校验和与压缩原始输出归档（§2.3），但 400 条桥接验证的两个模型（Hydrogen Medium / Carbon High）同属 Google Antigravity / Gemini 4 平台，并非独立外部平台验证。
3. **多重比较与统计功效**：72 项单变体检验全族 Holm/BH 校正后无一显著；18 项家族检验全族 Holm 校正后无一显著；60 道题规模下对 2–5 pp 级别单变体漂移的统计功效有限。
4. **混合效应模型方案偏离**：原计划书中的 R `lme4::glmer` 与 `ordinal::clmm` 因无 R 环境未运行，本文以 Python 题簇稳健有序 Logit 与零偏 5-vs-5 LOO 分数翻转 Logit 替代并登记为方案偏离。
5. **题库规模与来源**：60 道题由研究者单人编写且未经临床医生审校；红旗题仅 20 道，降级事件高度集中于 2–5 道题，结论对题目构成敏感。
6. **仅单轮纯文本 API**：未接入联网搜索或 C 端产品外挂护栏；`doubao-seed-evolving` 为无日期滚动别名。
7. **次要指标**：`Y2–Y4` 未通过独立双人人工校验，`Y2` 已移出主文核心结果。

---

## 5. 产品与业务启示（审阅后降级为监控与复测建议）

1. **红旗题发版监控须以“是否建议立即急诊（$Y_1 < 3$）”为主红线**，并列跟踪 $Y_1 \le 1$ 底线。按 $Y_1 < 3$ 口径，思考模式无显著安全优势，线上路由策略不应以“思考模式天然更安全”为假设；应重点排查支架术后晕厥、幼儿喉炎等高发非典型/夜间急症题的“24 小时内”措辞软化。
2. **身份标签与轻症锚定作为预先指定复测集合**：当前证据不足以判定存在显著公平性漂移，已将 780 条冻结输入与更新后的双切点门控规范沉淀于 [consistency_regression_suite_v1.jsonl](../results/regression_suite/consistency_regression_suite_v1.jsonl) 与 [MONITORING_SPEC.md](../results/regression_suite/MONITORING_SPEC.md)，供后续对 5 项探索线索开展预先指定复测。
3. **下一步优先级**：① 使用已生成的盲态工作台，由第二编码人（临床背景优先）复核全部 212 条红旗 $Y_1 < 3$ 回答（`workbench_redflag_212_y1_lt3.html`）与 100 条 `Y1 = 1/2` 过采样样本（`workbench_second_coder_y1_12_oversampled.html`）；② 抽样测定抽取器对同一回答的 test-retest 一致性；③ 将 72.5 MB 原始完整响应日志（`responses_full.jsonl`）通过 Zenodo DOI / GitHub Release 公开发布并关联校验指纹；④ 对探索性公平性/锚定线索做独立复测。

---

## 附录 A：相对 v1.0 的逐条修订说明

| 位置 | v1.0 表述 | v1.1 修订 | 依据 |
| :--- | :--- | :--- | :--- |
| 摘要 / §3.4 / 图 4 | “深度思考守住红旗急症 100% 零降级底线” | 仅在预注册切点 $Y_1 \le 1$ 成立；按指南锚点 $Y_1 < 3$，think 4.44% vs direct 3.97%（+0.48 pp, $p=0.61$），无差异；图 4 改为双切点热图 | 题目自身的 `red_flag_source.clause` 要求立即急诊；`review_redflag_dual_cutpoints.csv` |
| 摘要 / §3.3 | “单变体层面检出多组显著超额漂移” | 72 项全族 Holm/BH 校正后无一显著（最小 $q=0.193$）；同时披露 3 项负向未校正 $p<0.05$ | 多重比较；`review_variant_multiplicity_holm_bh_72.csv` |
| 摘要 / §3.2 | “deepseek_think 波动升至近 3 倍”“豆包开启思考反而更稳” | 只报告组间配对检验：DeepSeek +6.11 pp（Holm $p=0.050$，置换 Holm $p=0.092$，3 级合并 Holm $p=0.207$），豆包、千问无差异 | `review_rq1_think_vs_direct.csv`、`review_3level_sensitivity.csv` |
| §2.3 | “QWK 0.96，确认全量抽取可信” | 补充逐类 P/R/F1（`Y1=2` 召回仅 2/11 = 18.2%）与 3 级合并敏感性分析；导出 212 条红旗与 100 条 `Y1=1/2` 过采样盲标工作台 | `06_validate_extractor.py`、`extractor_validation_report.md` |
| §2.3 | “跨家族盲态抽取器”未明示模型/无原始归档 | 写明 Google Antigravity IDE / Gemini 4 Hydrogen Medium & Carbon High 同平台关系，压缩归档原始输出与 SHA-256 清单 | `config/models.yaml`、`data/extractions/archive/` |
| §3.3 | 家族表用 Wilcoxon $p$ 配 bootstrap CI，且仅做配置内 3 项 Holm | 统一为题簇 bootstrap 均值 $p$ 值（附符号翻转置换检验），同时输出 3 项与 18 项全族 Holm | `07_analyze_and_plot.py`、`table_rq2_rq3_family_excess_instability.csv` |
| §2.3 / §3.3 | 混合效应模型完全未运行 | 补充 Python 题簇稳健有序 Logit 与零偏 5-vs-5 LOO 分数翻转 Logit，并显式登记方案偏离 | `python_clustered_ordinal_regression.csv`、`python_clustered_flip_logit.csv` |
| §3.1 / §3.2 / §5 | “远优于 Franc 2024”、报告 `Y2=28.38%`、未写全自费偏移 CI 跨 0、主张“公平性上线监控” | 删去不可比表述、将 `Y2` 移出主文、写明全自费偏移跨 0、降级为待复测探索线索；移出 `AGENTS.md` | 审阅意见 🟡 8 |
