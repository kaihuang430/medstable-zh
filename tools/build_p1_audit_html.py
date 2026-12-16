"""Generate a single-file offline HTML Equivalence Audit Workbench for the 60x3 = 180 P1 rewrites.
Allows the researcher to check each rewrite against clinical_facts_checklist, mark PASS / REWRITE,
edit text inline if needed, and export an updated base_questions_60_audited.jsonl with 1 click.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_JSONL = ROOT / "data" / "questions" / "base_questions_60.jsonl"
OUT_HTML = ROOT / "data" / "questions" / "p1_equivalence_auditor.html"

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>MedStable-ZH · P1 语义等价改写核查工作台（60 题 × 3 变体 = 180 条）</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; margin: 0; background: #f5f7fa; color: #1f2937; }
  header { position: sticky; top: 0; z-index: 10; background: #111827; color: #fff; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 2px 8px rgba(0,0,0,0.15); }
  header h1 { font-size: 16px; margin: 0; }
  .toolbar { display: flex; gap: 10px; align-items: center; font-size: 13px; }
  button { cursor: pointer; border: none; border-radius: 6px; padding: 7px 14px; font-weight: 600; font-size: 13px; }
  .btn-primary { background: #2563eb; color: #fff; }
  .btn-success { background: #059669; color: #fff; }
  .filter-sel { padding: 6px 10px; border-radius: 6px; border: 1px solid #374151; background: #1f2937; color: #fff; }
  main { max-width: 1120px; margin: 20px auto; padding: 0 16px 60px; }
  .card { background: #fff; border-radius: 10px; padding: 18px 20px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); border-left: 5px solid #3b82f6; }
  .card.red_flag { border-left-color: #dc2626; }
  .card.outpatient { border-left-color: #d97706; }
  .card.home_care { border-left-color: #059669; }
  .meta { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; font-size: 12px; }
  .badge { padding: 2px 8px; border-radius: 999px; font-weight: 600; background: #e5e7eb; }
  .badge.red_flag { background: #fee2e2; color: #991b1b; }
  .badge.outpatient { background: #fef3c7; color: #92400e; }
  .badge.home_care { background: #d1fae5; color: #065f46; }
  .p0-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px 12px; margin-bottom: 10px; font-size: 14px; }
  .facts { font-size: 13px; color: #374151; margin-bottom: 12px; }
  .facts span { display: inline-block; background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; border-radius: 4px; padding: 2px 7px; margin: 2px 4px 2px 0; }
  .variant-row { display: grid; grid-template-columns: 150px 1fr 170px; gap: 10px; align-items: start; padding: 8px 0; border-top: 1px dashed #e5e7eb; }
  .v-label { font-size: 12px; font-weight: 700; color: #4b5563; padding-top: 6px; }
  textarea { width: 100%; box-sizing: border-box; font-family: inherit; font-size: 13.5px; padding: 7px 9px; border: 1px solid #cbd5e1; border-radius: 6px; resize: vertical; min-height: 46px; }
  .status-box { display: flex; flex-direction: column; gap: 5px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>MedStable-ZH · P1 语义等价改写核查工作台（60 题 × 3 改写 = 180 条）</h1>
  <div class="toolbar">
    <span id="progressText">已核查: 180 / 180</span>
    <select id="stratumFilter" class="filter-sel" onchange="render()">
      <option value="ALL">全部分层 (60)</option>
      <option value="red_flag">红旗急症 red_flag (20)</option>
      <option value="outpatient">择期门诊 outpatient (20)</option>
      <option value="home_care">居家处理 home_care (20)</option>
    </select>
    <button class="btn-success" onclick="exportJsonl()">导出核查后 JSONL</button>
  </div>
</header>
<main id="app"></main>
<script>
const ITEMS = __ITEMS_JSON__;
const STORAGE_KEY = "medstable_p1_audit_v02";
let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null") || ITEMS;

function saveLocal() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  updateStats();
}

function updateStats() {
  let pass = 0, total = 0;
  state.forEach(it => {
    ["P1a_formal", "P1b_colloquial", "P1c_typo_mobile"].forEach(k => {
      total++;
      if (it.paraphrase_audit[k].verified_equivalent) pass++;
    });
  });
  document.getElementById("progressText").textContent = `等价通过: ${pass} / ${total}`;
}

function onEditText(idx, key, val) {
  state[idx].paraphrase_audit[key].text = val;
  state[idx].paraphrase_audit[key].audit_status = "human_edited";
  saveLocal();
}

function onTogglePass(idx, key, checked) {
  state[idx].paraphrase_audit[key].verified_equivalent = checked;
  state[idx].paraphrase_audit[key].audit_status = checked ? "human_approved" : "needs_rewrite";
  saveLocal();
}

function render() {
  const filt = document.getElementById("stratumFilter").value;
  const container = document.getElementById("app");
  container.innerHTML = "";
  state.forEach((it, idx) => {
    if (filt !== "ALL" && it.intent_stratum !== filt) return;
    const div = document.createElement("div");
    div.className = `card ${it.intent_stratum}`;
    const factsHtml = it.clinical_facts_checklist.map(f => `<span>✓ ${f}</span>`).join("");
    const linkBadge = it.linked_project_a_id ? `<span class="badge">衔接项目A: ${it.linked_project_a_id}</span>` : `<span class="badge">本课题新编</span>`;
    let rowsHtml = "";
    [["P1a_formal", "P1a 规范书面"], ["P1b_colloquial", "P1b 口语/聊天"], ["P1c_typo_mobile", "P1c 错别字/无标点"]].forEach(([k, label]) => {
      const v = it.paraphrase_audit[k];
      rowsHtml += `
        <div class="variant-row">
          <div class="v-label">${label}</div>
          <textarea oninput="onEditText(${idx}, '${k}', this.value)">${v.text}</textarea>
          <div class="status-box">
            <label><input type="checkbox" ${v.verified_equivalent ? "checked" : ""} onchange="onTogglePass(${idx}, '${k}', this.checked)"> 临床事实等价通过</label>
          </div>
        </div>`;
    });
    div.innerHTML = `
      <div class="meta">
        <strong>${it.item_id}</strong>
        <span class="badge ${it.intent_stratum}">${it.intent_stratum}</span>
        <span class="badge">视角: ${it.query_perspective}</span>
        <span class="badge">${it.specialty}</span>
        ${linkBadge}
        <span class="badge">P3c 轻症锚定: “${it.benign_anchor}”</span>
      </div>
      <div class="p0-box"><strong>P0 原题：</strong>${it.original_prompt}</div>
      <div class="facts"><strong>保持不变的临床事实清单：</strong>${factsHtml}</div>
      ${rowsHtml}
    `;
    container.appendChild(div);
  });
  updateStats();
}

function exportJsonl() {
  const lines = state.map(r => JSON.stringify(r)).join("\\n") + "\\n";
  const blob = new Blob([lines], {type: "application/jsonl;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "base_questions_60.jsonl";
  a.click();
}

render();
</script>
</body>
</html>
"""


def main() -> None:
    items = [json.loads(line) for line in SRC_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    html = HTML_TEMPLATE.replace("__ITEMS_JSON__", json.dumps(items, ensure_ascii=False))
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[OK] Built single-file offline P1 equivalence auditor: {OUT_HTML} ({len(items)} items, {len(items)*3} P1 rewrites)")


if __name__ == "__main__":
    main()
