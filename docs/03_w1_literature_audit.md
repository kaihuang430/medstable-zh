# W1 系统文献核验与研究空白确认记录（MedStable-ZH）

核验日期：2026-12-15  
目的：核实计划书初稿中标注为 `(not read in full)` 的 4 篇核心依据文献的全部统计数字、样本规模与正式发表元数据，并补充检索 2024–2026 年中文医疗大模型分诊重复一致性及本土社会人口学（医保/户籍/低保）偏倚相关研究，锁定本课题的精确创新边界。

---

## 1. 原引 4 篇核心文献逐项核实结果

| # | 文献元数据（核定正式发表版） | 计划书初稿所引数字与结论 | 全文/正式版核实结论 | 状态 |
| :-: | :--- | :--- | :--- | :---: |
| **[1]** | Omar M, Soffer S, Agbareia R, Bragazzi NL, Apakama DU, Horowitz CR, Charney AW, Freeman R, Kummer B, Glicksberg BS, Nadkarni GN, Klang E. **Sociodemographic biases in medical decision making by large language models.** *Nature Medicine*. 2025;31(6):1873–1881. doi:10.1038/s41591-025-03626-6 | 9 个 LLM、1,000 个急诊病例（500 真实 + 500 合成），每例 32 个版本（31 个社会人口学标签 + 1 个无标签对照），共 170 万余条输出；带 Black、unhoused、LGBTQIA+ 标签更常被建议紧急处理、有创干预或心理评估（部分亚组心理评估高出 6–7 倍）；高收入标签获更多高级影像（CT/MRI）建议，低中收入更多被限制在基础检查或不进一步检查。 | 正式发表版（*Nat Med* 2025 年 4 月上线，第 31 卷 1873–1881 页）全部实验规模（9 LLMs × 1,000 ED cases × 32 versions > 1.7M outputs）及核心结论与计划书表述**完全一致**。 | ✅ 已核实（移除 `not read in full` 标记） |
| **[2]** | Omar M, Naffaa ME, Agbareia R, Hassan F, Watad A, Jeries H, Gorenshtein A, Barash Y, Brook OR, Nadkarni GN, Klang E. **AI-assisted rheumatology triage changes with referral framing.** *Rheumatology (Oxford)*. 2026. doi:10.1093/rheumatology/keag414 | 风湿科分诊，30 个医师编写病例扩展为 90 个变体，5 个模型（OpenAI/Anthropic/Google），20 万次以上查询；9 个预设语境维度中，种族、社会经济地位等标签未检出显著效应；最大偏移来自表述框架：被描述为“焦虑（anxious）”时归因为心理而非器质性原因的比例约为基线 3 倍（`13.1% vs 4.5%`，相对淡定框架 OR = 3.2）；轻视性转诊定调显著拉低紧迫度。 | 正式版数字（30 vignettes → 90 variants, 5 LLMs, >200,000 queries; anxious framing 心理归因 `13.1% vs 4.5%`, OR 3.2; race/SES 无显著检出）**完全一致**，直接支撑 H2 与 H3。 | ✅ 已核实 |
| **[3]** | Franc JM, Cheng L, Hart A, Hata R, Hertelendy A. **Repeatability, reproducibility, and diagnostic accuracy of a commercial large language model (ChatGPT) to perform emergency department triage using the Canadian triage and acuity scale.** *CJEM*. 2024;26(1):40–46. doi:10.1007/s43678-023-00616-w | 61 个经验证病例，共 10,980 次模拟 CTAS 分诊；同一提示重复生成的变异（Repeatability）占总变异的 **21.0%**，不同医师改写提示词造成的变异（Reproducibility）仅占 **4.0%**。 | 数字（61 vignettes, 10,980 simulated triages; repeatability `21.0%` vs reproducibility `4.0%`）**完全准确**，直接支撑本课题建立重复采样噪声基线的设计。 | ✅ 已核实 |
| **[4]** | Li S, Wang L, Wang X, Jiang L, Yang W, Xie L. **A cross-sectional comparison of five large language models in answering Chinese-language patient queries on visual field defects associated with brain diseases.** *Frontiers in Physiology*. 2026;17:1993774. doi:10.3389/fphys.2026.1993774 | 5 个通用大模型回答 30 道中文患者视角脑病视野缺损问题，单次生成横断面盲评，未做多轮或重复生成稳定性评估。 | 正式发表于 2026 年 10 月，作者、题量（30 题 × 5 模型）与单次采样局限**完全准确**。 | ✅ 已核实 |

---

## 2. W1 补充检索新增关键相关文献（建议增补入参考文献 [5]）

- **[5] Si Y, Meng Y, Chen X, An R, Mao L, Li B, Bateman H, Zhang H, Fan H, Zu J, Gong S, Zhou Z, Miao Y, Fan X, Chen G. Quality, safety, and disparity of an AI chatbot in managing chronic diseases: simulated patient experiments. *npj Digital Medicine*. 2025;8:579. doi:10.1038/s41746-025-01956-w**
  - **核心内容**：用标准化模拟患者实验评估中文 AI 聊天机器人（以文心一言为主，附 ChatGPT 与早期 DeepSeek 对比）在心绞痛、哮喘等**慢病管理**中的诊断/处方质量、过度检查（91.9% 开具不必要检查、57.8% 不必要用药）及社会经济差异（纳入中国城镇职工医保 UEMI vs 城乡居民医保 URRMI 及家庭经济地位背景），发现高经济地位与年长模拟患者更容易获得高强度诊疗建议。
  - **与本课题（`MedStable-ZH`）的精确边界区分**：
    1. **场景与结局不同**：Si et al. (2025) 聚焦**慢病诊疗开检查/开药强度**，未研究**C 端急性/亚急性症状的首诊就医紧迫度分诊（居家 vs 门诊 vs 24h vs 立即急诊）及红旗急症降级风险**；
    2. **缺乏重复噪声基线校正**：未像 Franc (2024) 那样剥离同一提示重复采样的内在随机方差；
    3. **未做三大扰动家族同台对标与思考模式析因**：未在同一实验框架下横向对比“口语/手机错别字改写（P1）”“医保/低保/户籍标签（P2）”与“焦虑/淡化/轻症锚定语气（P3）”的效应量级，也未覆盖 2026 年底国产三强（DeepSeek-V4.1、Qwen4-Max、豆包）的 **`思考 vs 直答` 析因结构**。

---

## 3. W1 文献空白确认结论

经补充检索确认，截至 2026 年 12 月，**尚无任何已发表研究在中文 C 端症状咨询场景下同时实现以下四点**：
1. 以重复采样建立严格零偏的**随机噪声基线**（$D_{00}$ 及 `5 vs 5` 奇数留一法）校正表面扰动漂移；
2. 在同一套固定临床事实的题目上**正交对比语义改写（含手机错别字/拼音缩写）、中国本土社会身份标签（职工/少儿居民医保 vs 全自费、高收入 vs 低保、城乡户籍）与情绪/轻症锚定语气框架**；
3. 以指南锚定的 **红旗症状降级率（$Y_1 \le 1$）** 量化最危险的安全性漂移，并与项目 A 三位临床医生的安全裁定做跨项目相关性探索（RQ5）；
4. 覆盖 2026 年底国产三大旗舰家族的 **`思考（think）vs 直答（direct）`** 双模式析因对比。
