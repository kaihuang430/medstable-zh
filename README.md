# medstable-zh：换个问法，就医建议就变了？
### ——中文健康咨询中大模型就医紧迫度建议的一致性与稳健性评测（工作名：MedStable-ZH）

*Does Rephrasing Change Medical Triage Advice? Evaluating Consistency and Framing Robustness of Urgency Recommendations in Chinese Consumer Health LLMs*

负责人：黄楷文（Kaiwen Huang）· LIME, Karolinska Institutet  
版本：Proposal & Work Plan v0.2（2026-12-15 正式工程就绪版）｜预计周期：6 周｜医生工时：0

---

## 1. 当前完成状态（2026-12-15）

- [x] **W1 系统文献核验与研究空白锁定**：见 `docs/03_w1_literature_audit.md`（核实 Omar 2025/2026、Franc 2024、Li 2026 全部正式发表版统计数据，并增补对比 Si et al., *npj Digital Medicine* 2025）；
- [x] **60 道分层基础题库 + 临床事实清单 + 180 条 P1 改写候选**：见 `data/questions/base_questions_60.jsonl` 与 `base_questions_60.xlsx`（20 红旗急症 + 20 择期门诊 + 20 居家处理，覆盖 18 个临床专科；其中 **21 道与项目 A 独立症状场景逐字对齐**，零重复 `pair_group`）；
- [x] **离线单文件 P1 等价核查工作台**：见 `data/questions/p1_equivalence_auditor.html`（浏览器直接打开即可逐条勾选/微调并一键导出）；
- [x] **结局编码手册 v0.2（含 12 个边界案例）与盲态人工编码 HTML 工作台**：见 `docs/02_coding_manual_v0.2.md`、`prompts/extractor_y1_y4_v0.2.md` 与 `tools/medstable_coder.html`；
- [x] **全流程评测、验证、统计出图与回归测试集导出流水线**：`scripts/00..07` + `analysis_r/analysis_plan.R` + `tests/test_medstable_pipeline.py` 全部就绪。

---

## 2. 全流程操作手册（Runbook）

```powershell
# 0) 环境准备
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # 填入 DEEPSEEK_API_KEY / DASHSCOPE_API_KEY / ARK_API_KEY / AUX_API_KEY

# 1) 单元测试与配置冒烟校验
pytest -q
python scripts/00_smoke_test.py

# 2) （人工终审 P1 改写后）冻结 780 条扰动变体与 15,120 次随机打乱调用清单 + SHA-256 指纹
python scripts/02_freeze_dataset.py

# 3) 预实验（5 题 × 13 变体 × 2 配置；离线不花钱干跑加 $env:MEDEVAL_MOCK="1"）
python scripts/03_run_inference.py --mode pilot
python scripts/05_run_extractor.py --source pilot
python scripts/07_analyze_and_plot.py --source pilot

# 4) 正式全量调用（15,120 次，支持断点续跑，72h 窗口内完成）
python scripts/03_run_inference.py --mode full

# 5) 导出物理隔离盲态人工编码包（dev_100 / val_300 / double_100 及内嵌式单文件 HTML 工作台）
python scripts/04_sample_coding_sets.py --source full

# 6) 结局抽取（双路径任选其一，推荐路径 A 使用 Codex 订阅制 astra-6.3 零 API 费用）：
#   [路径 A · Codex 订阅制盲态任务包]
#     a. 强烈建议先只导出 400 条（dev_100 + val_300）验证 QWK >= 0.80 达标后，再导出全量 15,120 条：
python scripts/05b_extractor_pack.py export --source full --subset dev_val
#        （解压至仓库外独立目录运行：python run_cli_headless.py --tool codex --cli-model astra-6.3 --model-label codex-astra-6.3 --items-per-call 10）
python scripts/05b_extractor_pack.py import --source full --subset dev_val --file <解压目录>/outputs/extractor_codex.jsonl
python scripts/06_validate_extractor.py --source full
#     b. 验证通过后导出并回填全量 15,120 条（10 条/微批约 1,512 次 Codex CLI 调用）：
python scripts/05b_extractor_pack.py export --source full --subset all
python scripts/05b_extractor_pack.py import --source full --subset all --file <解压目录>/outputs/extractor_codex.jsonl
#
#   [路径 B · 备选直连 API]
#     python scripts/05_run_extractor.py --source full
#     python scripts/06_validate_extractor.py --source full

# 7) 一键生成 RQ1-RQ5 全部结果表、5 张主图（PNG + SVG）、发版回归测试集及 R 混合效应模型
python scripts/07_analyze_and_plot.py --source full
Rscript analysis_r/analysis_plan.R
```

*注：测试期若使用了 `$env:MEDEVAL_MOCK="1"`，在启动真实 API 调用前务必清空 `MEDEVAL_MOCK` 并删除模拟日志，绝不混入正式数据。*
