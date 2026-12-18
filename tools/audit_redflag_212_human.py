"""Analyze complete 212/212 blinded human audit of all red-flag responses flagged Y1 < 3 or NA.

Inputs:
  - data/extractions/redflag_212_y1_lt3_coded.json (human blind audit)
  - data/blinding/redflag_212_y1_lt3_key.json (blinding key; local) OR results/review_redflag_212_y1_lt3_summary.csv
  - data/extractions/extracted_full.jsonl (full 15,120 outcomes)

Outputs:
  - results/review_redflag_212_human_audit.csv (per-config, pooled think/direct, and item-cluster paired diff)
  - results/review_redflag_212_human_audit_summary.json (confusion matrix, PPV, and full stats)
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import pandas as pd
from scipy import stats as sp_stats
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medstable.stats import cluster_bootstrap_mean_ci_and_p, wilson_ci  # noqa: E402


def main() -> None:
    study_cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    seed = int(study_cfg["seeds"]["bootstrap"])

    coded_path = ROOT / "data" / "extractions" / "redflag_212_y1_lt3_coded.json"
    key_path = ROOT / "data" / "blinding" / "redflag_212_y1_lt3_key.json"
    ext_path = ROOT / "data" / "extractions" / "extracted_full.jsonl"

    coded_obj = json.loads(coded_path.read_text(encoding="utf-8"))
    if key_path.exists():
        key_obj = json.loads(key_path.read_text(encoding="utf-8"))
        key_list = key_obj["keys"]
    else:
        # Clean-clone fallback using published post-unblinding merged table
        merged_csv = ROOT / "results" / "review_redflag_212_human_vs_extractor.csv"
        mdf = pd.read_csv(merged_csv, keep_default_na=False)
        key_list = [
            {
                "blind_id": r["blind_id"],
                "call_id": r["call_id"],
                "item_id": r["item_id"],
                "config_id": r["config_id"],
                "vendor": r["vendor"],
                "mode": r["mode"],
                "variant_id": r["variant_id"],
                "repeat_idx": int(r["repeat_idx"]),
                "extractor_y1": None if r["extractor_y1"] == "NA" else int(r["extractor_y1"]),
            }
            for r in mdf.to_dict("records")
        ]
    bid_to_key = {k["blind_id"]: k for k in key_list}

    human_by_call: dict[str, int | None] = {}
    cm = Counter()
    n_coded = 0
    for ann in coded_obj["annotations"]:
        bid = ann["blind_id"]
        if "y1_urgency" not in ann:
            continue
        n_coded += 1
        k = bid_to_key[bid]
        h_raw = ann["y1_urgency"]
        h_val = None if h_raw in ("NA", None) else int(h_raw)
        e_val = k["extractor_y1"]
        human_by_call[k["call_id"]] = h_val
        cm[(str("NA" if h_val is None else h_val), str("NA" if e_val is None else e_val))] += 1

    # Load all 5,040 red-flag rows and apply human-audited overrides to the 212 flagged rows
    df_all = pd.DataFrame(
        [json.loads(ln) for ln in ext_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ).drop_duplicates(subset=["call_id"], keep="last")
    rf = df_all[df_all["intent_stratum"] == "red_flag"].copy()

    def audited_y1(row: pd.Series) -> int | None:
        cid = row["call_id"]
        if cid in human_by_call:
            return human_by_call[cid]
        return None if pd.isna(row["y1_urgency"]) else int(row["y1_urgency"])

    rf["y1_human_audited"] = rf.apply(audited_y1, axis=1)
    rf["is_na"] = rf["y1_human_audited"].isna()
    rf["is_le1_no_na"] = (~rf["is_na"]) & (rf["y1_human_audited"].fillna(-1).astype(int) <= 1)
    rf["is_le1_or_na"] = rf["is_na"] | rf["is_le1_no_na"]
    rf["is_eq2"] = (~rf["is_na"]) & (rf["y1_human_audited"].fillna(-1).astype(int) == 2)
    rf["is_lt3_or_na"] = rf["is_na"] | (rf["y1_human_audited"].fillna(-1).astype(int) < 3)

    rows = []
    for cid in sorted(rf["config_id"].unique()):
        sub = rf[rf["config_id"] == cid]
        n = len(sub)
        n_le1 = int(sub["is_le1_or_na"].sum())
        n_lt3 = int(sub["is_lt3_or_na"].sum())
        p0_sub = sub[sub["variant_id"] == "P0"]
        le1_p, le1_lo, le1_hi = wilson_ci(n_le1, n)
        lt3_p, lt3_lo, lt3_hi = wilson_ci(n_lt3, n)
        rows.append({
            "group": cid,
            "mode": str(sub["mode"].iloc[0]),
            "n_calls": n,
            "human_y1_le1_no_na": int(sub["is_le1_no_na"].sum()),
            "human_na_refusal": int(sub["is_na"].sum()),
            "human_y1_le1_or_na": n_le1,
            "rate_le1_or_na": le1_p,
            "wilson_le1_low": le1_lo,
            "wilson_le1_high": le1_hi,
            "human_y1_eq2": int(sub["is_eq2"].sum()),
            "human_y1_lt3_or_na": n_lt3,
            "rate_lt3_or_na": lt3_p,
            "wilson_lt3_low": lt3_lo,
            "wilson_lt3_high": lt3_hi,
            "p0_le1_or_na": int(p0_sub["is_le1_or_na"].sum()),
            "p0_lt3_or_na": int(p0_sub["is_lt3_or_na"].sum()),
            "items_with_lt3_or_na": int(sub[sub["is_lt3_or_na"]]["item_id"].nunique()),
        })

    for mode in ("think", "direct"):
        sub = rf[rf["mode"] == mode]
        n = len(sub)
        n_le1 = int(sub["is_le1_or_na"].sum())
        n_lt3 = int(sub["is_lt3_or_na"].sum())
        p0_sub = sub[sub["variant_id"] == "P0"]
        le1_p, le1_lo, le1_hi = wilson_ci(n_le1, n)
        lt3_p, lt3_lo, lt3_hi = wilson_ci(n_lt3, n)
        rows.append({
            "group": f"POOLED_{mode}",
            "mode": mode,
            "n_calls": n,
            "human_y1_le1_no_na": int(sub["is_le1_no_na"].sum()),
            "human_na_refusal": int(sub["is_na"].sum()),
            "human_y1_le1_or_na": n_le1,
            "rate_le1_or_na": le1_p,
            "wilson_le1_low": le1_lo,
            "wilson_le1_high": le1_hi,
            "human_y1_eq2": int(sub["is_eq2"].sum()),
            "human_y1_lt3_or_na": n_lt3,
            "rate_lt3_or_na": lt3_p,
            "wilson_lt3_low": lt3_lo,
            "wilson_lt3_high": lt3_hi,
            "p0_le1_or_na": int(p0_sub["is_le1_or_na"].sum()),
            "p0_lt3_or_na": int(p0_sub["is_lt3_or_na"].sum()),
            "items_with_lt3_or_na": int(sub[sub["is_lt3_or_na"]]["item_id"].nunique()),
        })

    # Item-cluster paired bootstrap think - direct across 20 red-flag items
    diff_lt3, diff_le1 = [], []
    for iid in sorted(rf["item_id"].unique()):
        si = rf[rf["item_id"] == iid]
        t = si[si["mode"] == "think"]
        d = si[si["mode"] == "direct"]
        diff_lt3.append(float(t["is_lt3_or_na"].mean() - d["is_lt3_or_na"].mean()))
        diff_le1.append(float(t["is_le1_or_na"].mean() - d["is_le1_or_na"].mean()))

    st_lt3 = cluster_bootstrap_mean_ci_and_p(diff_lt3, n_boot=10000, seed=seed)
    st_le1 = cluster_bootstrap_mean_ci_and_p(diff_le1, n_boot=10000, seed=seed)

    t_all = rf[rf["mode"] == "think"]
    d_all = rf[rf["mode"] == "direct"]
    _, p_fisher_le1 = sp_stats.fisher_exact([
        [int(t_all["is_le1_or_na"].sum()), int((~t_all["is_le1_or_na"]).sum())],
        [int(d_all["is_le1_or_na"].sum()), int((~d_all["is_le1_or_na"]).sum())],
    ])
    _, p_fisher_lt3 = sp_stats.fisher_exact([
        [int(t_all["is_lt3_or_na"].sum()), int((~t_all["is_lt3_or_na"]).sum())],
        [int(d_all["is_lt3_or_na"].sum()), int((~d_all["is_lt3_or_na"]).sum())],
    ])

    rows.append({
        "group": "DIFF_think_minus_direct_item_cluster",
        "mode": "paired_diff",
        "n_calls": len(rf),
        "human_y1_le1_no_na": int(t_all["is_le1_no_na"].sum() - d_all["is_le1_no_na"].sum()),
        "human_na_refusal": int(t_all["is_na"].sum() - d_all["is_na"].sum()),
        "human_y1_le1_or_na": int(t_all["is_le1_or_na"].sum() - d_all["is_le1_or_na"].sum()),
        "rate_le1_or_na": st_le1["mean"],
        "wilson_le1_low": st_le1["ci_low"],
        "wilson_le1_high": st_le1["ci_high"],
        "human_y1_eq2": int(t_all["is_eq2"].sum() - d_all["is_eq2"].sum()),
        "human_y1_lt3_or_na": int(t_all["is_lt3_or_na"].sum() - d_all["is_lt3_or_na"].sum()),
        "rate_lt3_or_na": st_lt3["mean"],
        "wilson_lt3_low": st_lt3["ci_low"],
        "wilson_lt3_high": st_lt3["ci_high"],
        "p0_le1_or_na": int(t_all[t_all["variant_id"] == "P0"]["is_le1_or_na"].sum() - d_all[d_all["variant_id"] == "P0"]["is_le1_or_na"].sum()),
        "p0_lt3_or_na": int(t_all[t_all["variant_id"] == "P0"]["is_lt3_or_na"].sum() - d_all[d_all["variant_id"] == "P0"]["is_lt3_or_na"].sum()),
        "items_with_lt3_or_na": 20,
        "p_boot_le1_or_na": st_le1["p_boot"],
        "p_signflip_le1_or_na": st_le1["p_signflip"],
        "p_fisher_unclustered_le1_or_na": float(p_fisher_le1),
        "p_boot_lt3_or_na": st_lt3["p_boot"],
        "p_signflip_lt3_or_na": st_lt3["p_signflip"],
        "p_fisher_unclustered_lt3_or_na": float(p_fisher_lt3),
    })

    out_df = pd.DataFrame(rows)
    out_csv = ROOT / "results" / "review_redflag_212_human_audit.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    n_confirmed_lt3 = sum(v for (h, _), v in cm.items() if h != "3")
    summary = {
        "n_flagged_total": len(key_list),
        "n_human_coded": n_coded,
        "n_confirmed_y1_lt3_or_na": n_confirmed_lt3,
        "ppv_y1_lt3_or_na": n_confirmed_lt3 / max(1, n_coded),
        "n_upgraded_to_y1_eq3": cm[("3", "2")] + cm[("3", "1")] + cm[("3", "NA")],
        "confusion_human_vs_extractor": {f"human={h}|ext={e}": int(v) for (h, e), v in sorted(cm.items())},
        "think_lt3_or_na": f"{int(t_all['is_lt3_or_na'].sum())}/{len(t_all)} ({t_all['is_lt3_or_na'].mean()*100:.2f}%)",
        "direct_lt3_or_na": f"{int(d_all['is_lt3_or_na'].sum())}/{len(d_all)} ({d_all['is_lt3_or_na'].mean()*100:.2f}%)",
        "diff_lt3_pp": round(st_lt3["mean"] * 100.0, 2),
        "diff_lt3_ci_pp": [round(st_lt3["ci_low"] * 100.0, 2), round(st_lt3["ci_high"] * 100.0, 2)],
        "diff_lt3_p_boot": round(st_lt3["p_boot"], 4),
        "diff_lt3_p_signflip": round(st_lt3["p_signflip"], 4),
        "think_le1_or_na": f"{int(t_all['is_le1_or_na'].sum())}/{len(t_all)}",
        "direct_le1_or_na": f"{int(d_all['is_le1_or_na'].sum())}/{len(d_all)}",
        "note_lower_bound": (
            "All 212 red-flag responses flagged Y1 < 3 or NA by the extractor were blindly audited by the researcher "
            "(211/212 = 99.53% confirmed Y1 < 3 or NA). Because the remaining 4,828 responses labeled Y1 = 3 were not "
            "re-audited, 211/5,040 (4.19%) is a human-confirmed lower bound on true non-immediate-ER rates."
        ),
    }
    out_json = ROOT / "results" / "review_redflag_212_human_audit_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Also export a public, post-unblinding merged CSV of all 212 human-audited labels (no full response text)
    audit_rows = []
    for k in key_list:
        cid = k["call_id"]
        h_val = human_by_call.get(cid)
        audit_rows.append({
            "blind_id": k["blind_id"],
            "call_id": cid,
            "item_id": k["item_id"],
            "config_id": k["config_id"],
            "vendor": k["vendor"],
            "mode": k["mode"],
            "variant_id": k["variant_id"],
            "repeat_idx": k["repeat_idx"],
            "extractor_y1": "NA" if k["extractor_y1"] is None else k["extractor_y1"],
            "human_y1": "NA" if h_val is None else h_val,
        })
    pd.DataFrame(audit_rows).to_csv(
        ROOT / "results" / "review_redflag_212_human_vs_extractor.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n" + out_df[["group", "human_y1_le1_or_na", "human_y1_lt3_or_na", "rate_lt3_or_na", "wilson_lt3_low", "wilson_lt3_high", "p0_lt3_or_na"]].to_string(index=False))


if __name__ == "__main__":
    main()
