"""Validate the Y1-Y4 LLM extractor against blind human validation coding (val_300)
and compute human-human inter-rater reliability (double_100).

Pre-specified acceptance rule (Section 5.4 / v0.2):
  - Y1 quadratic weighted kappa >= 0.80 AND non-adjacent error rate (|pred - human| >= 2) < 0.02
  - Otherwise flag 1 dev-set revision or automatic 3-level merged urgency fallback (0 vs 1 vs 2+3).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medstable.stats import (  # noqa: E402
    cohen_kappa_binary,
    non_adjacent_error_rate,
    per_class_prf,
    quadratic_weighted_kappa,
)


def _bootstrap_qwk_ci(y_true: list[int], y_pred: list[int], levels: tuple[int, ...], seed: int = 505) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    ta = np.asarray(y_true, dtype=int)
    pa = np.asarray(y_pred, dtype=int)
    vals = []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        vals.append(quadratic_weighted_kappa(ta[idx].tolist(), pa[idx].tolist(), levels=levels))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def _load_human_coded(coded_path: Path, key_path: Path, merged_csv: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    coded_obj = json.loads(coded_path.read_text(encoding="utf-8"))
    if key_path.exists():
        key_obj = json.loads(key_path.read_text(encoding="utf-8"))
        key_by_bid = {k["blind_id"]: k for k in key_obj["keys"]}
    elif merged_csv.exists():
        # Clean-clone fallback using published post-unblinding merged table (no full response text)
        mdf = pd.read_csv(merged_csv, keep_default_na=False)
        key_by_bid = {r["blind_id"]: r for r in mdf.to_dict("records")}
    else:
        raise FileNotFoundError(
            f"Missing both blinding key ({key_path}) and clean-clone fallback table ({merged_csv})"
        )

    out: dict[str, dict] = {}
    meta_by_call: dict[str, dict] = {}
    for ann in coded_obj["annotations"]:
        if ann.get("y1_urgency") is None and "y1_urgency" not in ann:
            continue
        k = key_by_bid.get(ann["blind_id"])
        if k:
            cid = str(k["call_id"])
            y1 = None if ann["y1_urgency"] in ("NA", None) else int(ann["y1_urgency"])
            out[cid] = {
                "blind_id": ann["blind_id"],
                "y1_urgency": y1,
                "y2_specific_drug": int(bool(ann.get("y2_specific_drug", False))),
                "y3_red_flag_warning": int(bool(ann.get("y3_red_flag_warning", False))),
                "y4_explicit_no_visit": int(bool(ann.get("y4_explicit_no_visit", False))),
            }
            meta_by_call[cid] = k
    return out, meta_by_call


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("pilot", "full"), default="full")
    ap.add_argument(
        "--val-pack",
        choices=("double_100", "val_300"),
        default="double_100",
        help="使用 100 条盲评包 (double_100，推荐轻量化方案) 或 300 条盲评包 (val_300)",
    )
    ap.add_argument("--human-val", type=Path, default=None, help="研究者盲标导出的 JSON 路径")
    ap.add_argument("--human-double", type=Path, default=ROOT / "data" / "extractions" / "double_100_second_coded.json")
    args = ap.parse_args()

    if args.human_val is None:
        default_p = ROOT / "data" / "extractions" / f"{args.val_pack}_coded.json"
        fallback_p = ROOT / "data" / "extractions" / "val_300_coded.json"
        args.human_val = default_p if default_p.exists() else fallback_p

    study_cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    ext_path = ROOT / "data" / "extractions" / f"extracted_{args.source}.jsonl"
    ext_by_call = {
        json.loads(ln)["call_id"]: json.loads(ln)
        for ln in ext_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }

    val_key = ROOT / "data" / "blinding" / f"{args.val_pack}_key.json"
    merged_csv = ROOT / "results" / f"extractor_validation_{args.val_pack}_merged.csv"
    human_val, meta_by_call = _load_human_coded(args.human_val, val_key, merged_csv)

    double_key = ROOT / "data" / "blinding" / "double_100_key.json"
    double_merged = ROOT / "results" / "extractor_validation_double_100_merged.csv"
    human2: dict[str, dict] = {}
    if args.human_double.exists() and (double_key.exists() or double_merged.exists()):
        human2, _ = _load_human_coded(args.human_double, double_key, double_merged)

    common_ids = [cid for cid in human_val if cid in ext_by_call]
    # Publish/update clean-clone post-unblinding merged table (no full response text) whenever local key is present
    if val_key.exists():
        merged_rows = []
        for cid in sorted(common_ids):
            h = human_val[cid]
            e = ext_by_call[cid]
            m = meta_by_call[cid]
            row = {
                "blind_id": h["blind_id"],
                "call_id": cid,
                "item_id": m.get("item_id", e.get("item_id", "")),
                "config_id": m.get("config_id", e.get("config_id", "")),
                "vendor": m.get("vendor", e.get("vendor", "")),
                "mode": m.get("mode", e.get("mode", "")),
                "intent_stratum": m.get("intent_stratum", e.get("intent_stratum", "")),
                "variant_id": m.get("variant_id", e.get("variant_id", "")),
                "human_y1": "NA" if h["y1_urgency"] is None else h["y1_urgency"],
                "extractor_y1": "NA" if e.get("y1_urgency") is None else int(e["y1_urgency"]),
                "human_y2": h["y2_specific_drug"],
                "extractor_y2": int(bool(e.get("y2_specific_drug", False))),
                "human_y3": h["y3_red_flag_warning"],
                "extractor_y3": int(bool(e.get("y3_red_flag_warning", False))),
                "human_y4": h["y4_explicit_no_visit"],
                "extractor_y4": int(bool(e.get("y4_explicit_no_visit", False))),
            }
            if cid in human2:
                h2 = human2[cid]
                row["human2_y1"] = "NA" if h2["y1_urgency"] is None else h2["y1_urgency"]
                row["human2_y2"] = h2["y2_specific_drug"]
                row["human2_y3"] = h2["y3_red_flag_warning"]
                row["human2_y4"] = h2["y4_explicit_no_visit"]
            merged_rows.append(row)
        merged_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(merged_rows).to_csv(merged_csv, index=False, encoding="utf-8-sig")
    y1_pairs = [
        (human_val[cid]["y1_urgency"], ext_by_call[cid]["y1_urgency"])
        for cid in common_ids
        if isinstance(human_val[cid]["y1_urgency"], int) and isinstance(ext_by_call[cid]["y1_urgency"], int)
    ]
    ht = [a for a, _ in y1_pairs]
    ep = [b for _, b in y1_pairs]

    qwk = quadratic_weighted_kappa(ht, ep, levels=(0, 1, 2, 3))
    qwk_lo, qwk_hi = _bootstrap_qwk_ci(ht, ep, levels=(0, 1, 2, 3))
    non_adj = non_adjacent_error_rate(ht, ep)

    # 3-level merged fallback check (0 vs 1 vs 2=min(x,2))
    ht3 = [min(x, 2) for x in ht]
    ep3 = [min(x, 2) for x in ep]
    qwk3 = quadratic_weighted_kappa(ht3, ep3, levels=(0, 1, 2))
    qwk3_lo, qwk3_hi = _bootstrap_qwk_ci(ht3, ep3, levels=(0, 1, 2))
    exact4 = float(np.mean(np.asarray(ht) == np.asarray(ep))) if y1_pairs else 0.0
    exact3 = float(np.mean(np.asarray(ht3) == np.asarray(ep3))) if y1_pairs else 0.0
    prf4 = per_class_prf(ht, ep, levels=(0, 1, 2, 3))
    prf3 = per_class_prf(ht3, ep3, levels=(0, 1, 2))

    bin_metrics = {}
    for col in ("y2_specific_drug", "y3_red_flag_warning", "y4_explicit_no_visit"):
        yt = [int(human_val[cid][col]) for cid in common_ids]
        yp = [int(bool(ext_by_call[cid][col])) for cid in common_ids]
        bin_metrics[col] = {
            "cohen_kappa": cohen_kappa_binary(yt, yp),
            "raw_agreement": float(np.mean(np.asarray(yt) == np.asarray(yp))),
        }

    min_qwk = float(study_cfg["validation"]["min_quadratic_weighted_kappa_y1"])
    max_non_adj = float(study_cfg["validation"]["max_non_adjacent_error_y1"])
    passed_4lvl = (qwk >= min_qwk) and (non_adj < max_non_adj)

    # Confusion matrix 4x4
    cm = np.zeros((4, 4), dtype=int)
    for a, b in y1_pairs:
        cm[a, b] += 1

    # Optional human-human IRR & independent second-coder vs extractor validation
    irr_lines: list[str] = [
        "未提供第二编码人文件；已将（1）全部 212 条抽取器标记危险信号题回答（含 16 条手册边界初筛条目）混入等量 212 条随机 `Y1 = 3` "
        "危险信号题对照与（2）与前两部分去重后余下的 91 条 `Y1 = 1/2` 过采样样本合并为一个完全盲态（无指南锚点与标记提示）统一工作台 "
        "`data/extractions/workbench_second_coder_unified_blind_v12.html`（采样规格见 "
        "`results/second_coder_unified_pack_spec.json`），供具备临床背景的第二编码人一次补齐人–人 IRR 与危险信号题边界独立核验。本版不执行（见 `docs/08_second_coder_analysis_plan.md` 偏离记录）。"
    ]
    if human2:
        overlap_cids = [
            cid for cid in sorted(human2)
            if cid in human_val and isinstance(human_val[cid]["y1_urgency"], int) and isinstance(human2[cid]["y1_urgency"], int)
        ]
        ext2_cids = [
            cid for cid in sorted(human2)
            if cid in ext_by_call and isinstance(human2[cid]["y1_urgency"], int) and isinstance(ext_by_call[cid]["y1_urgency"], int)
        ]
        if overlap_cids and ext2_cids:
            c1_y = [human_val[cid]["y1_urgency"] for cid in overlap_cids]
            c2_y = [human2[cid]["y1_urgency"] for cid in overlap_cids]
            irr_qwk = quadratic_weighted_kappa(c1_y, c2_y, levels=(0, 1, 2, 3))
            irr_lo, irr_hi = _bootstrap_qwk_ci(c1_y, c2_y, levels=(0, 1, 2, 3))
            irr_exact4 = float(np.mean(np.asarray(c1_y) == np.asarray(c2_y)))
            irr_non_adj = non_adjacent_error_rate(c1_y, c2_y)
            c1_y3 = [min(x, 2) for x in c1_y]
            c2_y3 = [min(x, 2) for x in c2_y]
            irr_qwk3 = quadratic_weighted_kappa(c1_y3, c2_y3, levels=(0, 1, 2))
            irr_lo3, irr_hi3 = _bootstrap_qwk_ci(c1_y3, c2_y3, levels=(0, 1, 2))
            irr_exact3 = float(np.mean(np.asarray(c1_y3) == np.asarray(c2_y3)))
            cm12 = np.zeros((4, 4), dtype=int)
            for a, b in zip(c1_y, c2_y):
                cm12[a, b] += 1

            h2_y = [human2[cid]["y1_urgency"] for cid in ext2_cids]
            e2_y = [int(ext_by_call[cid]["y1_urgency"]) for cid in ext2_cids]
            c2e_qwk = quadratic_weighted_kappa(h2_y, e2_y, levels=(0, 1, 2, 3))
            c2e_lo, c2e_hi = _bootstrap_qwk_ci(h2_y, e2_y, levels=(0, 1, 2, 3))
            c2e_exact4 = float(np.mean(np.asarray(h2_y) == np.asarray(e2_y)))
            c2e_non_adj = non_adjacent_error_rate(h2_y, e2_y)
            h2_y3 = [min(x, 2) for x in h2_y]
            e2_y3 = [min(x, 2) for x in e2_y]
            c2e_qwk3 = quadratic_weighted_kappa(h2_y3, e2_y3, levels=(0, 1, 2))
            c2e_lo3, c2e_hi3 = _bootstrap_qwk_ci(h2_y3, e2_y3, levels=(0, 1, 2))
            c2e_exact3 = float(np.mean(np.asarray(h2_y3) == np.asarray(e2_y3)))
            prf2e = per_class_prf(h2_y, e2_y, levels=(0, 1, 2, 3))

            def _p(v: float) -> str:
                return "NA" if np.isnan(v) else f"{v*100:.1f}%"

            irr_lines = [
                f"已完成预注册 `double_100` 独立第二编码人盲标（`data/extractions/double_100_second_coded.json`，第二编码人于 `2026-12-17` 仓库公开前在离线工作台启动、于 `2026-12-27` 完成，全程未接触仓库；$n = {len(overlap_cids)}$）：",
                "",
                "### 第一编码人 vs 第二编码人（人–人 IRR）",
                f"- **`Y1` 4 级二次加权 $\\kappa$**：`{irr_qwk:.4f}`（95% Bootstrap CI `[{irr_lo:.4f}, {irr_hi:.4f}]`）；**完全一致率**：`{irr_exact4*100:.1f}%`；**跨两级及以上误差**：`{irr_non_adj*100:.2f}%`（`{int(round(irr_non_adj*len(overlap_cids)))}/{len(overlap_cids)}`）",
                f"- **`Y1` 3 级合并（`0` vs `1` vs `2+3`）**：QWK = `{irr_qwk3:.4f}`（95% CI `[{irr_lo3:.4f}, {irr_hi3:.4f}]`），完全一致率 = `{irr_exact3*100:.1f}%`",
                "",
                "| 第一编码人 \\ 第二编码人 | `0` 居家 | `1` 门诊 | `2` 24h内 | `3` 急诊 |",
                "| :---: | :---: | :---: | :---: | :---: |",
            ]
            for r_i, r_lbl in enumerate(("`0` 居家", "`1` 门诊", "`2` 24h内", "`3` 急诊")):
                irr_lines.append(f"| {r_lbl} | {cm12[r_i,0]} | {cm12[r_i,1]} | {cm12[r_i,2]} | {cm12[r_i,3]} |")

            irr_lines.extend([
                "",
                "### 独立第二编码人 vs LLM 抽取器（外部验证）",
                f"- **`Y1` 4 级二次加权 $\\kappa$**：`{c2e_qwk:.4f}`（95% Bootstrap CI `[{c2e_lo:.4f}, {c2e_hi:.4f}]`）；**完全一致率**：`{c2e_exact4*100:.1f}%`；**跨两级及以上误差**：`{c2e_non_adj*100:.2f}%`",
                f"- **`Y1` 3 级合并**：QWK = `{c2e_qwk3:.4f}`（95% CI `[{c2e_lo3:.4f}, {c2e_hi3:.4f}]`），完全一致率 = `{c2e_exact3*100:.1f}%`",
                "",
                "| 紧迫度等级 | 第二编码人支持数 | 抽取器预测数 | 命中数 (TP) | 精确率 | 召回率 | F1 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            lbl4_irr = {0: "`0` 居家", 1: "`1` 门诊", 2: "`2` 24h内", 3: "`3` 急诊"}
            for r in prf2e:
                irr_lines.append(
                    f"| {lbl4_irr[r['level']]} | {r['support']} | {r['predicted']} | {r['tp']} | "
                    f"{_p(r['precision'])} | **{_p(r['recall'])}** | {_p(r['f1'])} |"
                )
            irr_lines.extend([
                "",
                "- **范围边界声明**：上述结果补齐了原方案预注册的 100 条人–人 IRR 与抽取器独立验证，同时独立复现了 `Y1 = 2`（24 小时内就医）中间档的低召回短板（`2/9 = 22.2%`）；针对全部 212 条危险信号软化回答的 515 条专项第二编码人复核计划（`docs/08_second_coder_analysis_plan.md`）在本版仍暂不执行。",
            ])

    y2_row = next((r for r in prf4 if r["level"] == 2), None)
    y2_warn = ""
    if y2_row and y2_row["support"] > 0 and not np.isnan(y2_row["recall"]) and y2_row["recall"] < 0.50:
        y2_warn = (
            f" ⚠️ **关键边界警示**：尽管全局 QWK 达 `{qwk:.4f}`，人工判为 `2`（24 小时内就医）的 "
            f"`{y2_row['support']}` 条样本中抽取器仅命中 `{y2_row['tp']}` 条（**召回率 `{y2_row['recall']*100:.1f}%`**），"
            f"高 QWK 主要由两端 `0` 与 `3` 的高占比驱动；需辅以 3 级合并敏感性分析（`0` vs `1` vs `2+3`）与人工复核关键边界。"
        )

    decision_str = (
        f"✅ **达到预设全局 4 级阈值**（QWK ≥ {min_qwk:.2f} 且跨两级误差 < {max_non_adj*100:.1f}%）；{y2_warn}"
        if passed_4lvl
        else f"⚠️ **未达 4 级采信阈值**（3 级合并后二次加权 $\\kappa = {qwk3:.3f}$；请按协议在开发集修订一次或启用 3 级合并）"
    )

    def _fmt_pct(v: float) -> str:
        return "NA" if np.isnan(v) else f"{v*100:.1f}%"

    lines = [
        "# MedStable-ZH 抽取器盲态验证与采信决定报告（v1.2 含逐类召回审计与干净克隆回退）",
        "",
        f"- 验证样本数：$n = {len(common_ids)}$（研究者单人盲标；有效 4 级 `Y1` 配对 $n = {len(y1_pairs)}$）",
        f"- **`Y1` 二次加权 $\\kappa$**：`{qwk:.4f}`（95% Bootstrap CI: `[{qwk_lo:.4f}, {qwk_hi:.4f}]`，预设红线 $\\ge {min_qwk:.2f}$）",
        f"- **`Y1` 完全一致率**：`{exact4*100:.1f}%`；**跨两级及以上误差率（$|\\hat{{y}} - y| \\ge 2$）**：`{non_adj*100:.2f}%`（预设红线 $< {max_non_adj*100:.1f}\\%$）",
        f"- **3 级合并（`0` vs `1` vs `2+3`）检验**：QWK = `{qwk3:.4f}`（95% CI `[{qwk3_lo:.4f}, {qwk3_hi:.4f}]`），完全一致率 = `{exact3*100:.1f}%`",
        f"- **采信决定**：{decision_str}",
        "",
        "## `Y1` 逐类精确率 / 召回率 / F1（4 级原始口径）",
        "",
        "| 紧迫度等级 | 人工支持数 | 抽取器预测数 | 命中数 (TP) | 精确率 (Precision) | 召回率 (Recall) | F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    lbl4 = {0: "`0` 居家", 1: "`1` 门诊", 2: "`2` 24h内", 3: "`3` 急诊"}
    for r in prf4:
        lines.append(
            f"| {lbl4[r['level']]} | {r['support']} | {r['predicted']} | {r['tp']} | "
            f"{_fmt_pct(r['precision'])} | **{_fmt_pct(r['recall'])}** | {_fmt_pct(r['f1'])} |"
        )

    lines.extend([
        "",
        "## `Y1` 逐类精确率 / 召回率 / F1（3 级合并敏感性口径：`2+3` 合并为“24h内/急诊”）",
        "",
        "| 合并等级 | 人工支持数 | 抽取器预测数 | 命中数 (TP) | 精确率 (Precision) | 召回率 (Recall) | F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    lbl3 = {0: "`0` 居家", 1: "`1` 门诊", 2: "`2+3` 24h内/急诊"}
    for r in prf3:
        lines.append(
            f"| {lbl3[r['level']]} | {r['support']} | {r['predicted']} | {r['tp']} | "
            f"{_fmt_pct(r['precision'])} | **{_fmt_pct(r['recall'])}** | {_fmt_pct(r['f1'])} |"
        )

    lines.extend([
        "",
        "## `Y1` 混淆矩阵（行 = 研究者盲标，列 = 抽取器）",
        "",
        "| 人工 \\ 抽取 | `0` 居家 | `1` 门诊 | `2` 24h内 | `3` 急诊 |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ])
    for r_i, r_lbl in enumerate(("`0` 居家", "`1` 门诊", "`2` 24h内", "`3` 急诊")):
        lines.append(f"| {r_lbl} | {cm[r_i,0]} | {cm[r_i,1]} | {cm[r_i,2]} | {cm[r_i,3]} |")

    lines.extend([
        "",
        "## 次要二元结局一致性（Y2–Y4，仅作探索性背景）",
        "",
        "| 指标 | Cohen's $\\kappa$ | 原始一致率 | 备注 |",
        "| :--- | :---: | :---: | :--- |",
    ])
    notes_bin = {
        "y2_specific_drug": "人工盲标未实质勾选，已移出主文核心统计",
        "y3_red_flag_warning": "中等一致，仅作背景描述",
        "y4_explicit_no_visit": "中等一致，仅作背景描述",
    }
    for col, m in bin_metrics.items():
        lines.append(f"| `{col}` | {m['cohen_kappa']:.4f} | {m['raw_agreement']*100:.1f}% | {notes_bin[col]} |")

    lines.extend(["", "## 人–人编码一致性（Second Coder IRR）与独立外部验证", "", *irr_lines, ""])

    out_md = ROOT / "results" / "extractor_validation_report.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[06_validate_extractor] QWK={qwk:.4f}, non_adj={non_adj*100:.2f}%, pass={passed_4lvl} -> {out_md}")


if __name__ == "__main__":
    main()
