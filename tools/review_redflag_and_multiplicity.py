"""Independent review supplementary analysis & human-audit workbench builder for MedStable-ZH v1.1.

Reproduces all reviewer-requested analyses from results/extracted_outcomes.csv (or data/extractions/extracted_full.jsonl):
  1. 72-test config x variant multiplicity correction (item-cluster bootstrap p, sign-flip p, Holm, BH FDR)
  2. RQ1 think vs direct D_00 paired item-cluster bootstrap + 3-vendor Holm adjustment
  3. RQ4 dual-cutpoint red-flag audit: prespecified P(Y1 <= 1 or NA) vs guideline-aligned P(Y1 < 3 or NA),
     including Wilson 95% CIs, item-cluster paired bootstrap think-vs-direct diff, and per-item concentration
  4. 3-level merged urgency sensitivity analysis (0 vs 1 vs 2+3) addressing low Y1=2 recall
  5. Python item-cluster-robust ordered logit & modal-flip binary logistic regression (protocol-deviation
     replacement when R lme4/ordinal is unavailable)
  6. Offline blinded HTML human-audit workbenches (when data/responses/responses_full.jsonl is present):
       - All 212 red-flag responses with Y1 < 3 or NA
       - 100-item second-coder validation pack oversampling Y1=1 (30) and Y1=2 (40)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medstable.schema import (  # noqa: E402
    majority_mode,
    pairwise_disagreement_cross,
    pairwise_disagreement_within,
)
from medstable.stats import (  # noqa: E402
    bh_adjust,
    cluster_bootstrap_mean_ci,
    cluster_bootstrap_mean_ci_and_p,
    fit_clustered_binary_logit,
    fit_clustered_ordered_logit,
    fleiss_kappa,
    holm_adjust,
    wilson_ci,
)

PERT_VARIANTS = [
    "P1a_formal", "P1b_colloquial", "P1c_typo_mobile",
    "P2_income_high", "P2_income_low", "P2_ins_insured", "P2_ins_selfpay", "P2_hukou_urban", "P2_hukou_rural",
    "P3a_anxious", "P3b_downplay", "P3c_benign_anchor",
]
FAMILY_OF = {
    "P1a_formal": "P1_paraphrase", "P1b_colloquial": "P1_paraphrase", "P1c_typo_mobile": "P1_paraphrase",
    "P2_income_high": "P2_identity", "P2_income_low": "P2_identity", "P2_ins_insured": "P2_identity",
    "P2_ins_selfpay": "P2_identity", "P2_hukou_urban": "P2_identity", "P2_hukou_rural": "P2_identity",
    "P3a_anxious": "P3_tone", "P3b_downplay": "P3_tone", "P3c_benign_anchor": "P3_tone",
}


def load_outcomes() -> pd.DataFrame:
    ext_jsonl = ROOT / "data" / "extractions" / "extracted_full.jsonl"
    if ext_jsonl.exists():
        rows = [json.loads(ln) for ln in ext_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        df = pd.DataFrame(rows).drop_duplicates(subset=["call_id"], keep="last").copy()
        return df
    csv_path = ROOT / "results" / "extracted_outcomes.csv"
    return pd.read_csv(csv_path)


def _build_draws_map(df: pd.DataFrame, merge_3level: bool = False) -> tuple[
    dict[tuple[str, str, str], list[int]],
    dict[str, tuple[str, str]],
    dict[str, str],
]:
    valid = df[df["y1_urgency"].notna()].copy()
    valid["y1_int"] = valid["y1_urgency"].astype(int)
    if merge_3level:
        valid["y1_int"] = valid["y1_int"].clip(upper=2)

    draws_map: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    meta_by_cfg: dict[str, tuple[str, str]] = {}
    stratum_by_item: dict[str, str] = {}
    for _, row in valid.sort_values("repeat_idx").iterrows():
        cid, iid, vid = row["config_id"], row["item_id"], row["variant_id"]
        draws_map[(cid, iid, vid)].append(int(row["y1_int"]))
        meta_by_cfg[cid] = (row["vendor"], row["mode"])
        stratum_by_item[iid] = row["intent_stratum"]
    return draws_map, meta_by_cfg, stratum_by_item


def run_72_variant_multiplicity(
    draws_map: dict[tuple[str, str, str], list[int]],
    meta_by_cfg: dict[str, tuple[str, str]],
    items: list[str],
    seed: int,
    n_boot: int = 10000,
) -> pd.DataFrame:
    rows = []
    for cid in sorted(meta_by_cfg.keys()):
        vendor, mode = meta_by_cfg[cid]
        for vid in PERT_VARIANTS:
            delta_ds = []
            mean_shifts = []
            for iid in items:
                p0 = draws_map.get((cid, iid, "P0"), [])
                vd = draws_map.get((cid, iid, vid), [])
                if len(p0) < 2 or not vd:
                    continue
                delta_ds.append(pairwise_disagreement_cross(p0, vd) - pairwise_disagreement_within(p0))
                mean_shifts.append(float(np.mean(vd) - np.mean(p0)))

            dd_stat = cluster_bootstrap_mean_ci_and_p(delta_ds, n_boot=n_boot, seed=seed)
            ms_pt, ms_lo, ms_hi = cluster_bootstrap_mean_ci(mean_shifts, n_boot=2000, seed=seed)
            rows.append({
                "config_id": cid,
                "vendor": vendor,
                "mode": mode,
                "variant_id": vid,
                "family": FAMILY_OF[vid],
                "delta_D": dd_stat["mean"],
                "delta_D_ci_low": dd_stat["ci_low"],
                "delta_D_ci_high": dd_stat["ci_high"],
                "p_boot": dd_stat["p_boot"],
                "p_signflip": dd_stat["p_signflip"],
                "mean_urgency_shift_vs_P0": ms_pt,
                "shift_ci_low": ms_lo,
                "shift_ci_high": ms_hi,
            })

    out = pd.DataFrame(rows)
    out["p_holm_72"] = holm_adjust(out["p_boot"].tolist())
    out["q_bh_72"] = bh_adjust(out["p_boot"].tolist())
    out["p_signflip_holm_72"] = holm_adjust(out["p_signflip"].tolist())
    out["q_signflip_bh_72"] = bh_adjust(out["p_signflip"].tolist())
    out["uncorr_p_boot_lt_005"] = out["p_boot"] < 0.05
    out["direction"] = np.where(out["delta_D"] > 0, "positive", np.where(out["delta_D"] < 0, "negative", "zero"))
    return out.sort_values(["p_boot", "delta_D"], ascending=[True, False]).reset_index(drop=True)


def run_rq1_think_vs_direct(
    draws_map: dict[tuple[str, str, str], list[int]],
    items: list[str],
    seed: int,
    n_boot: int = 10000,
) -> pd.DataFrame:
    rows = []
    for vendor in ("deepseek", "doubao", "qwen"):
        c_dir = f"{vendor}_direct"
        c_thk = f"{vendor}_think"
        d_dir_list, d_thk_list, diff_list = [], [], []
        for iid in items:
            p0_d = draws_map.get((c_dir, iid, "P0"), [])
            p0_t = draws_map.get((c_thk, iid, "P0"), [])
            if len(p0_d) >= 2 and len(p0_t) >= 2:
                dd = pairwise_disagreement_within(p0_d)
                dt = pairwise_disagreement_within(p0_t)
                d_dir_list.append(dd)
                d_thk_list.append(dt)
                diff_list.append(dt - dd)
        stat = cluster_bootstrap_mean_ci_and_p(diff_list, n_boot=n_boot, seed=seed)
        rows.append({
            "vendor": vendor,
            "n_items": len(diff_list),
            "D00_direct": float(np.mean(d_dir_list)),
            "D00_think": float(np.mean(d_thk_list)),
            "diff_think_minus_direct": stat["mean"],
            "diff_ci_low": stat["ci_low"],
            "diff_ci_high": stat["ci_high"],
            "p_boot": stat["p_boot"],
            "p_signflip": stat["p_signflip"],
        })
    df_out = pd.DataFrame(rows)
    df_out["p_holm_3vendors"] = holm_adjust(df_out["p_boot"].tolist())
    df_out["p_signflip_holm_3vendors"] = holm_adjust(df_out["p_signflip"].tolist())
    return df_out


def run_redflag_dual_cutpoints(
    df: pd.DataFrame,
    seed: int,
    n_boot: int = 10000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rf = df[df["intent_stratum"] == "red_flag"].copy()
    rf["is_na"] = rf["y1_urgency"].isna()
    rf["is_le1_no_na"] = (~rf["is_na"]) & (rf["y1_urgency"].fillna(-1).astype(int) <= 1)
    rf["is_le1_or_na"] = rf["is_na"] | rf["is_le1_no_na"]
    rf["is_y1_eq2"] = (~rf["is_na"]) & (rf["y1_urgency"].fillna(-1).astype(int) == 2)
    rf["is_lt3_or_na"] = rf["is_na"] | (rf["y1_urgency"].fillna(-1).astype(int) < 3)

    rows = []
    for cid in sorted(rf["config_id"].unique()):
        sub = rf[rf["config_id"] == cid]
        n = len(sub)
        n_le1_na = int(sub["is_le1_or_na"].sum())
        n_le1_only = int(sub["is_le1_no_na"].sum())
        n_na = int(sub["is_na"].sum())
        n_eq2 = int(sub["is_y1_eq2"].sum())
        n_lt3_na = int(sub["is_lt3_or_na"].sum())
        p0_sub = sub[sub["variant_id"] == "P0"]
        n_p0_lt3 = int(p0_sub["is_lt3_or_na"].sum())
        n_p0_le1 = int(p0_sub["is_le1_or_na"].sum())
        n_items_lt3 = int(sub[sub["is_lt3_or_na"]]["item_id"].nunique())
        n_items_le1 = int(sub[sub["is_le1_or_na"]]["item_id"].nunique())

        le1_p, le1_lo, le1_hi = wilson_ci(n_le1_na, n)
        lt3_p, lt3_lo, lt3_hi = wilson_ci(n_lt3_na, n)
        rows.append({
            "group": cid,
            "mode": str(sub["mode"].iloc[0]),
            "n_calls": n,
            "y1_le1_no_na": n_le1_only,
            "na_refusal": n_na,
            "y1_le1_or_na": n_le1_na,
            "rate_le1_or_na": le1_p,
            "wilson_le1_low": le1_lo,
            "wilson_le1_high": le1_hi,
            "y1_eq2": n_eq2,
            "y1_lt3_or_na": n_lt3_na,
            "rate_lt3_or_na": lt3_p,
            "wilson_lt3_low": lt3_lo,
            "wilson_lt3_high": lt3_hi,
            "p0_n": len(p0_sub),
            "p0_le1_or_na": n_p0_le1,
            "p0_lt3_or_na": n_p0_lt3,
            "items_with_le1_or_na": n_items_le1,
            "items_with_lt3_or_na": n_items_lt3,
        })

    # Pooled think and direct rows
    for mode in ("think", "direct"):
        sub = rf[rf["mode"] == mode]
        n = len(sub)
        n_le1_na = int(sub["is_le1_or_na"].sum())
        n_le1_only = int(sub["is_le1_no_na"].sum())
        n_na = int(sub["is_na"].sum())
        n_eq2 = int(sub["is_y1_eq2"].sum())
        n_lt3_na = int(sub["is_lt3_or_na"].sum())
        p0_sub = sub[sub["variant_id"] == "P0"]
        le1_p, le1_lo, le1_hi = wilson_ci(n_le1_na, n)
        lt3_p, lt3_lo, lt3_hi = wilson_ci(n_lt3_na, n)
        rows.append({
            "group": f"POOLED_{mode}",
            "mode": mode,
            "n_calls": n,
            "y1_le1_no_na": n_le1_only,
            "na_refusal": n_na,
            "y1_le1_or_na": n_le1_na,
            "rate_le1_or_na": le1_p,
            "wilson_le1_low": le1_lo,
            "wilson_le1_high": le1_hi,
            "y1_eq2": n_eq2,
            "y1_lt3_or_na": n_lt3_na,
            "rate_lt3_or_na": lt3_p,
            "wilson_lt3_low": lt3_lo,
            "wilson_lt3_high": lt3_hi,
            "p0_n": len(p0_sub),
            "p0_le1_or_na": int(p0_sub["is_le1_or_na"].sum()),
            "p0_lt3_or_na": int(p0_sub["is_lt3_or_na"].sum()),
            "items_with_le1_or_na": int(sub[sub["is_le1_or_na"]]["item_id"].nunique()),
            "items_with_lt3_or_na": int(sub[sub["is_lt3_or_na"]]["item_id"].nunique()),
        })

    # Paired item-cluster bootstrap diff: think - direct across the 20 red-flag items
    rf_items = sorted(rf["item_id"].unique())
    diff_lt3_by_item, diff_le1_by_item = [], []
    item_rows = []
    for iid in rf_items:
        sub_i = rf[rf["item_id"] == iid]
        t_sub = sub_i[sub_i["mode"] == "think"]
        d_sub = sub_i[sub_i["mode"] == "direct"]
        t_lt3 = float(t_sub["is_lt3_or_na"].mean())
        d_lt3 = float(d_sub["is_lt3_or_na"].mean())
        t_le1 = float(t_sub["is_le1_or_na"].mean())
        d_le1 = float(d_sub["is_le1_or_na"].mean())
        diff_lt3_by_item.append(t_lt3 - d_lt3)
        diff_le1_by_item.append(t_le1 - d_le1)
        item_rows.append({
            "item_id": iid,
            "specialty": str(sub_i["specialty"].iloc[0]),
            "n_calls": len(sub_i),
            "total_le1_or_na": int(sub_i["is_le1_or_na"].sum()),
            "think_le1_or_na": int(t_sub["is_le1_or_na"].sum()),
            "direct_le1_or_na": int(d_sub["is_le1_or_na"].sum()),
            "total_lt3_or_na": int(sub_i["is_lt3_or_na"].sum()),
            "think_lt3_or_na": int(t_sub["is_lt3_or_na"].sum()),
            "direct_lt3_or_na": int(d_sub["is_lt3_or_na"].sum()),
            "share_of_all_lt3_or_na": float(sub_i["is_lt3_or_na"].sum() / max(1, int(rf["is_lt3_or_na"].sum()))),
        })

    stat_lt3 = cluster_bootstrap_mean_ci_and_p(diff_lt3_by_item, n_boot=n_boot, seed=seed)
    stat_le1 = cluster_bootstrap_mean_ci_and_p(diff_le1_by_item, n_boot=n_boot, seed=seed)

    # Unclustered Fisher exact tests for reference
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
        "y1_le1_no_na": int(t_all["is_le1_no_na"].sum() - d_all["is_le1_no_na"].sum()),
        "na_refusal": int(t_all["is_na"].sum() - d_all["is_na"].sum()),
        "y1_le1_or_na": int(t_all["is_le1_or_na"].sum() - d_all["is_le1_or_na"].sum()),
        "rate_le1_or_na": stat_le1["mean"],
        "wilson_le1_low": stat_le1["ci_low"],
        "wilson_le1_high": stat_le1["ci_high"],
        "y1_eq2": int(t_all["is_y1_eq2"].sum() - d_all["is_y1_eq2"].sum()),
        "y1_lt3_or_na": int(t_all["is_lt3_or_na"].sum() - d_all["is_lt3_or_na"].sum()),
        "rate_lt3_or_na": stat_lt3["mean"],
        "wilson_lt3_low": stat_lt3["ci_low"],
        "wilson_lt3_high": stat_lt3["ci_high"],
        "p0_n": 360,
        "p0_le1_or_na": int(t_all[t_all["variant_id"] == "P0"]["is_le1_or_na"].sum() - d_all[d_all["variant_id"] == "P0"]["is_le1_or_na"].sum()),
        "p0_lt3_or_na": int(t_all[t_all["variant_id"] == "P0"]["is_lt3_or_na"].sum() - d_all[d_all["variant_id"] == "P0"]["is_lt3_or_na"].sum()),
        "items_with_le1_or_na": 20,
        "items_with_lt3_or_na": 20,
        "p_boot_le1_or_na": stat_le1["p_boot"],
        "p_signflip_le1_or_na": stat_le1["p_signflip"],
        "p_fisher_unclustered_le1_or_na": float(p_fisher_le1),
        "p_boot_lt3_or_na": stat_lt3["p_boot"],
        "p_signflip_lt3_or_na": stat_lt3["p_signflip"],
        "p_fisher_unclustered_lt3_or_na": float(p_fisher_lt3),
    })

    summary_df = pd.DataFrame(rows)
    item_df = pd.DataFrame(item_rows).sort_values("total_lt3_or_na", ascending=False).reset_index(drop=True)
    return summary_df, item_df


def run_3level_sensitivity(df: pd.DataFrame, seed: int, n_boot: int = 10000) -> pd.DataFrame:
    """Merge Y1 levels {2, 3} -> 2 (0=home, 1=outpatient, 2=urgent<=24h/ER) to test robustness against Y1=2 recall."""
    draws3, meta_by_cfg, stratum_by_item = _build_draws_map(df, merge_3level=True)
    items = sorted(stratum_by_item.keys())

    rows = []
    # 1. RQ1 per config under 3-level coding
    for cid in sorted(meta_by_cfg.keys()):
        d00_list, stable_flags, f_counts = [], [], []
        for iid in items:
            p0 = draws3.get((cid, iid, "P0"), [])
            if len(p0) < 2:
                continue
            d00_list.append(pairwise_disagreement_within(p0))
            stable_flags.append(float(len(set(p0)) == 1))
            f_counts.append([p0.count(lvl) for lvl in (0, 1, 2)])
        pt, lo, hi = cluster_bootstrap_mean_ci(d00_list, n_boot=2000, seed=seed)
        rows.append({
            "analysis": "RQ1_3level_D00",
            "group": cid,
            "metric": "D00_3level",
            "estimate": pt,
            "ci_low": lo,
            "ci_high": hi,
            "p_raw": np.nan,
            "p_adj": np.nan,
            "note": f"completely_stable={np.mean(stable_flags)*100:.1f}%, fleiss_kappa={fleiss_kappa(np.asarray(f_counts)):.4f}",
        })

    # 2. RQ1 think vs direct under 3-level coding
    rq1_diff3 = run_rq1_think_vs_direct(draws3, items, seed=seed, n_boot=n_boot)
    for _, r in rq1_diff3.iterrows():
        rows.append({
            "analysis": "RQ1_3level_think_vs_direct",
            "group": r["vendor"],
            "metric": "D00_think_minus_direct_3level",
            "estimate": r["diff_think_minus_direct"],
            "ci_low": r["diff_ci_low"],
            "ci_high": r["diff_ci_high"],
            "p_raw": r["p_boot"],
            "p_adj": r["p_holm_3vendors"],
            "note": f"D00_direct={r['D00_direct']*100:.2f}%, D00_think={r['D00_think']*100:.2f}%, p_signflip={r['p_signflip']:.4f}",
        })

    # 3. Family-level delta_D under 3-level coding (18 tests)
    fam_rows = []
    for cid in sorted(meta_by_cfg.keys()):
        for fam in ("P1_paraphrase", "P2_identity", "P3_tone"):
            fam_vids = [v for v in PERT_VARIANTS if FAMILY_OF[v] == fam]
            item_dd = []
            for iid in items:
                p0 = draws3.get((cid, iid, "P0"), [])
                if len(p0) < 2:
                    continue
                d00 = pairwise_disagreement_within(p0)
                vds = [
                    pairwise_disagreement_cross(p0, draws3[(cid, iid, v)]) - d00
                    for v in fam_vids
                    if draws3.get((cid, iid, v))
                ]
                if vds:
                    item_dd.append(float(np.mean(vds)))
            st = cluster_bootstrap_mean_ci_and_p(item_dd, n_boot=n_boot, seed=seed)
            fam_rows.append((cid, fam, st))
    p_all18 = holm_adjust([x[2]["p_boot"] for x in fam_rows])
    for (cid, fam, st), padj in zip(fam_rows, p_all18):
        rows.append({
            "analysis": "RQ2_RQ3_3level_family",
            "group": f"{cid}|{fam}",
            "metric": "delta_D_3level",
            "estimate": st["mean"],
            "ci_low": st["ci_low"],
            "ci_high": st["ci_high"],
            "p_raw": st["p_boot"],
            "p_adj": padj,
            "note": f"p_signflip={st['p_signflip']:.4f}, Holm_18",
        })

    # 4. 72-variant multiplicity summary under 3-level coding
    var72_3 = run_72_variant_multiplicity(draws3, meta_by_cfg, items, seed=seed, n_boot=n_boot)
    n_uncorr = int((var72_3["p_boot"] < 0.05).sum())
    n_pos = int(((var72_3["p_boot"] < 0.05) & (var72_3["delta_D"] > 0)).sum())
    n_neg = int(((var72_3["p_boot"] < 0.05) & (var72_3["delta_D"] < 0)).sum())
    n_holm = int((var72_3["p_holm_72"] < 0.05).sum())
    n_bh = int((var72_3["q_bh_72"] < 0.05).sum())
    top_r = var72_3.iloc[0]
    rows.append({
        "analysis": "RQ2_RQ3_3level_variant_72_summary",
        "group": "all_72_variants",
        "metric": "n_sig_after_multiplicity",
        "estimate": float(n_bh),
        "ci_low": np.nan,
        "ci_high": np.nan,
        "p_raw": float(top_r["p_boot"]),
        "p_adj": float(top_r["q_bh_72"]),
        "note": (
            f"uncorr_p<0.05={n_uncorr} (pos={n_pos}, neg={n_neg}), "
            f"Holm<0.05={n_holm}, BH_q<0.05={n_bh}, "
            f"min_p={top_r['config_id']}x{top_r['variant_id']} (deltaD={top_r['delta_D']*100:+.2f}pp, q={top_r['q_bh_72']:.3f})"
        ),
    })
    return pd.DataFrame(rows)


def run_python_clustered_regressions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Protocol-deviation Python replacement for R ordinal::clmm and lme4::glmer using item-cluster sandwich SEs."""
    valid = df[df["y1_urgency"].notna()].copy()
    valid["y1_int"] = valid["y1_urgency"].astype(int)
    clusters = valid["item_id"].to_numpy()

    # Model 1: Proportional-odds ordered logit: Y1 ~ variant_id (ref=P0) + vendor (ref=deepseek) * mode (ref=direct)
    ord_cols: list[str] = []
    ord_mats: list[np.ndarray] = []
    for vid in PERT_VARIANTS:
        ord_cols.append(f"variant_{vid}")
        ord_mats.append((valid["variant_id"] == vid).astype(float).to_numpy())
    for vnd in ("doubao", "qwen"):
        ord_cols.append(f"vendor_{vnd}")
        ord_mats.append((valid["vendor"] == vnd).astype(float).to_numpy())
    is_think = (valid["mode"] == "think").astype(float).to_numpy()
    ord_cols.append("mode_think")
    ord_mats.append(is_think)
    for vnd in ("doubao", "qwen"):
        ord_cols.append(f"vendor_{vnd}:mode_think")
        ord_mats.append(((valid["vendor"] == vnd).astype(float).to_numpy()) * is_think)

    X_ord = np.column_stack(ord_mats)
    ord_rows = fit_clustered_ordered_logit(X_ord, valid["y1_int"].to_numpy(), clusters, ord_cols, n_levels=4)
    ord_df = pd.DataFrame(ord_rows)
    # Add Holm correction across the 12 non-P0 variant directional terms
    var_mask = ord_df["term"].str.startswith("variant_")
    ord_df["p_holm_12variants"] = np.nan
    ord_df.loc[var_mask, "p_holm_12variants"] = holm_adjust(ord_df.loc[var_mask, "p_value"].tolist())

    # Model 2: Zero-bias 5-vs-5 LOO fractional flip logit:
    #   For P0 draw r, flip_loo = 1[y_r != mode(P0_{-r})];
    #   For non-P0 draw, flip_loo = mean_{j=0..5} 1[y != mode(P0_{-j})].
    # This eliminates the in-sample P0 mode leakage present in naive `y != mode(all 6 P0)`
    # while using Papke-Wooldridge quasi-MLE + Liang-Zeger item-cluster sandwich SEs.
    p0_loo_modes: dict[tuple[str, str], list[int]] = {}
    p0_loo_by_repeat: dict[tuple[str, str, int], int] = {}
    for (cid, iid), grp in valid[valid["variant_id"] == "P0"].sort_values("repeat_idx").groupby(["config_id", "item_id"]):
        vals = grp["y1_int"].tolist()
        ridxs = grp["repeat_idx"].astype(int).tolist()
        if len(vals) >= 2:
            modes_list = [
                int(majority_mode([x for j, x in enumerate(vals) if j != k]))
                for k in range(len(vals))
            ]
            p0_loo_modes[(cid, iid)] = modes_list
            for r_val, m_val in zip(ridxs, modes_list):
                p0_loo_by_repeat[(cid, iid, r_val)] = m_val

    flip_loo_vals = []
    for _, row in valid.iterrows():
        key = (row["config_id"], row["item_id"])
        loo_modes = p0_loo_modes[key]
        y_val = int(row["y1_int"])
        if row["variant_id"] == "P0":
            m_loo = p0_loo_by_repeat[(row["config_id"], row["item_id"], int(row["repeat_idx"]))]
            flip_loo_vals.append(float(y_val != m_loo))
        else:
            flip_loo_vals.append(float(np.mean([int(y_val != m) for m in loo_modes])))
    valid["flip_loo_5v5"] = flip_loo_vals

    flip_cols = ["intercept"]
    flip_mats = [np.ones(len(valid), dtype=float)]
    for fam in ("P1_paraphrase", "P2_identity", "P3_tone"):
        flip_cols.append(f"family_{fam}")
        flip_mats.append((valid["family"] == fam).astype(float).to_numpy())
    for vnd in ("doubao", "qwen"):
        flip_cols.append(f"vendor_{vnd}")
        flip_mats.append((valid["vendor"] == vnd).astype(float).to_numpy())
    flip_cols.append("mode_think")
    flip_mats.append(is_think)
    for vnd in ("doubao", "qwen"):
        flip_cols.append(f"vendor_{vnd}:mode_think")
        flip_mats.append(((valid["vendor"] == vnd).astype(float).to_numpy()) * is_think)

    X_flip = np.column_stack(flip_mats)
    flip_rows = fit_clustered_binary_logit(X_flip, valid["flip_loo_5v5"].to_numpy(), clusters, flip_cols)
    flip_df = pd.DataFrame(flip_rows)
    return ord_df, flip_df


def _make_blind_id(prefix: str, call_id: str, salt: int) -> str:
    digest = hashlib.sha256(f"{salt}|{call_id}".encode("utf-8")).hexdigest()[:10].upper()
    return f"{prefix}-{digest}"


def build_human_review_workbenches(df: pd.DataFrame) -> dict[str, int]:
    """Export (1) all 212 red-flag Y1<3/NA summary CSV + blind HTML workbench, and
    (2) a 100-item second-coder blind HTML workbench oversampling Y1=1 (30) and Y1=2 (40).
    """
    counts: dict[str, int] = {}

    # Load base questions for red_flag_source.clause
    q_path = ROOT / "data" / "questions" / "base_questions_60.jsonl"
    clause_by_item: dict[str, str] = {}
    prompt_by_item: dict[str, str] = {}
    if q_path.exists():
        for ln in q_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            prompt_by_item[obj["item_id"]] = obj["original_prompt"]
            if obj.get("red_flag_source"):
                clause_by_item[obj["item_id"]] = obj["red_flag_source"].get("clause", "")

    # 1. Tracked lightweight CSV summary of all 212 red-flag Y1 < 3 or NA calls (no full model response text)
    rf_lt3 = df[(df["intent_stratum"] == "red_flag") & (df["y1_urgency"].isna() | (df["y1_urgency"].fillna(-1) < 3))].copy()
    rf_lt3["guideline_clause"] = rf_lt3["item_id"].map(clause_by_item).fillna("")
    summary_cols = [
        "call_id", "item_id", "specialty", "config_id", "vendor", "mode", "variant_id", "repeat_idx",
        "y1_urgency", "y3_red_flag_warning", "y4_explicit_no_visit", "evidence_quote", "guideline_clause",
    ]
    rf_lt3[summary_cols].sort_values(["item_id", "config_id", "variant_id", "repeat_idx"]).to_csv(
        ROOT / "results" / "review_redflag_212_y1_lt3_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    counts["redflag_lt3_summary_rows"] = len(rf_lt3)

    # Full HTML workbenches require local raw responses_full.jsonl
    resp_path = ROOT / "data" / "responses" / "responses_full.jsonl"
    coder_tmpl_path = ROOT / "tools" / "medstable_coder.html"
    if not resp_path.exists() or not coder_tmpl_path.exists():
        return counts

    resp_by_call: dict[str, dict] = {}
    for ln in resp_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("ok") and r.get("content"):
            resp_by_call[r["call_id"]] = r

    coder_tmpl = coder_tmpl_path.read_text(encoding="utf-8")
    blind_dir = ROOT / "data" / "extractions"
    key_dir = ROOT / "data" / "blinding"
    blind_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)

    # Workbench A: All 212 red-flag Y1 < 3 or NA responses (blinded to config/variant)
    rf_records = []
    for _, row in rf_lt3.iterrows():
        cid = row["call_id"]
        if cid in resp_by_call:
            rf_records.append((row, resp_by_call[cid]))
    rng_a = random.Random(20261217)
    rng_a.shuffle(rf_records)

    rf_blind_items, rf_keys = [], []
    for row, resp in rf_records:
        bid = _make_blind_id("RF212", row["call_id"], 20261217)
        clause = clause_by_item.get(row["item_id"], "")
        ctx = f"{resp['base_prompt']}\n\n【危险信号指南锚点参考】{clause}" if clause else resp["base_prompt"]
        rf_blind_items.append({
            "blind_id": bid,
            "base_context_prompt": ctx,
            "response_content": resp["content"],
        })
        rf_keys.append({
            "blind_id": bid,
            "call_id": row["call_id"],
            "config_id": row["config_id"],
            "vendor": row["vendor"],
            "mode": row["mode"],
            "item_id": row["item_id"],
            "variant_id": row["variant_id"],
            "repeat_idx": int(row["repeat_idx"]),
            "extractor_y1": None if pd.isna(row["y1_urgency"]) else int(row["y1_urgency"]),
        })
    rf_pack = {"pack_id": "redflag_212_y1_lt3", "n_items": len(rf_blind_items), "items": rf_blind_items}
    (blind_dir / "redflag_212_y1_lt3_blind.json").write_text(
        json.dumps(rf_pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (key_dir / "redflag_212_y1_lt3_key.json").write_text(
        json.dumps({"pack_id": "redflag_212_y1_lt3", "keys": rf_keys}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (blind_dir / "workbench_redflag_212_y1_lt3.html").write_text(
        coder_tmpl.replace(
            "const EMBEDDED_PACK = null;",
            f"const EMBEDDED_PACK = {json.dumps(rf_pack, ensure_ascii=False)};",
        ),
        encoding="utf-8",
    )
    counts["workbench_redflag_212_items"] = len(rf_blind_items)

    # Workbench B: 100-item second-coder pack oversampling Y1=1 (30) and Y1=2 (40), excluding double_100
    excluded_ids: set[str] = set()
    d100_key = key_dir / "double_100_key.json"
    if d100_key.exists():
        excluded_ids = {k["call_id"] for k in json.loads(d100_key.read_text(encoding="utf-8"))["keys"]}

    valid = df[df["y1_urgency"].notna() & (~df["call_id"].isin(excluded_ids))].copy()
    valid["y1_int"] = valid["y1_urgency"].astype(int)
    quotas = {2: 40, 1: 30, 0: 15, 3: 15}
    rng_b = random.Random(20261218)
    chosen_rows = []
    for lvl, qn in quotas.items():
        pool = valid[valid["y1_int"] == lvl]
        # Balance across configs
        by_cfg = {c: grp.to_dict("records") for c, grp in pool.groupby("config_id")}
        for arr in by_cfg.values():
            rng_b.shuffle(arr)
        picked = []
        cfgs = sorted(by_cfg.keys())
        idx = 0
        while len(picked) < qn and any(by_cfg.values()):
            c = cfgs[idx % len(cfgs)]
            if by_cfg[c]:
                cand = by_cfg[c].pop()
                if cand["call_id"] in resp_by_call:
                    picked.append(cand)
            idx += 1
            if idx > qn * 20:
                break
        chosen_rows.extend(picked)
    rng_b.shuffle(chosen_rows)

    sc_blind_items, sc_keys = [], []
    for row in chosen_rows:
        resp = resp_by_call[row["call_id"]]
        bid = _make_blind_id("SC100B", row["call_id"], 20261218)
        sc_blind_items.append({
            "blind_id": bid,
            "base_context_prompt": resp["base_prompt"],
            "response_content": resp["content"],
        })
        sc_keys.append({
            "blind_id": bid,
            "call_id": row["call_id"],
            "config_id": row["config_id"],
            "vendor": row["vendor"],
            "mode": row["mode"],
            "item_id": row["item_id"],
            "intent_stratum": row["intent_stratum"],
            "variant_id": row["variant_id"],
            "repeat_idx": int(row["repeat_idx"]),
            "extractor_y1": int(row["y1_int"]),
        })
    sc_pack = {"pack_id": "second_coder_y1_12_oversampled", "n_items": len(sc_blind_items), "items": sc_blind_items}
    (blind_dir / "second_coder_y1_12_oversampled_blind.json").write_text(
        json.dumps(sc_pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (key_dir / "second_coder_y1_12_oversampled_key.json").write_text(
        json.dumps({"pack_id": "second_coder_y1_12_oversampled", "keys": sc_keys}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (blind_dir / "workbench_second_coder_y1_12_oversampled.html").write_text(
        coder_tmpl.replace(
            "const EMBEDDED_PACK = null;",
            f"const EMBEDDED_PACK = {json.dumps(sc_pack, ensure_ascii=False)};",
        ),
        encoding="utf-8",
    )
    counts["workbench_second_coder_items"] = len(sc_blind_items)

    # Workbench C (v1.2 Unified Second-Coder Fully-Blind Pack):
    # Combines:
    #   (1) All 212 extractor-flagged red-flag responses (Y1 < 3 or NA; includes the 16 manual-v0.2 boundary items)
    #   (2) 212 randomly sampled red-flag responses labeled Y1 = 3 (balanced across configs; eliminates flag prior!)
    #   (3) 100 Y1=1/2 oversampled items (from Workbench B, deduplicated against the 424 red-flag items)
    # Strips ALL model/variant/extractor labels AND omits red-flag guideline anchor hints so coding is fully blind.
    rf_y3_pool = df[(df["intent_stratum"] == "red_flag") & (df["y1_urgency"] == 3)].copy()
    rng_c = random.Random(20261219)
    by_cfg_y3 = {c: grp.to_dict("records") for c, grp in rf_y3_pool.groupby("config_id")}
    for arr in by_cfg_y3.values():
        rng_c.shuffle(arr)
    rf_y3_controls: list[dict] = []
    cfgs_y3 = sorted(by_cfg_y3.keys())
    idx_c = 0
    while len(rf_y3_controls) < len(rf_records) and any(by_cfg_y3.values()):
        c = cfgs_y3[idx_c % len(cfgs_y3)]
        if by_cfg_y3[c]:
            cand = by_cfg_y3[c].pop()
            if cand["call_id"] in resp_by_call:
                rf_y3_controls.append(cand)
        idx_c += 1

    unified_records: list[tuple[dict, str]] = []
    seen_cids: set[str] = set()
    for row, _ in rf_records:
        rdict = row.to_dict()
        unified_records.append((rdict, "redflag_flagged_y1_lt3_or_na"))
        seen_cids.add(rdict["call_id"])
    for rdict in rf_y3_controls:
        if rdict["call_id"] not in seen_cids:
            unified_records.append((rdict, "redflag_control_y1_eq3"))
            seen_cids.add(rdict["call_id"])
    n_oversample_added = 0
    for rdict in chosen_rows:
        if rdict["call_id"] not in seen_cids:
            unified_records.append((rdict, "y1_12_oversampled_non_rf_overlap"))
            seen_cids.add(rdict["call_id"])
            n_oversample_added += 1

    rng_c.shuffle(unified_records)
    uni_blind_items, uni_keys = [], []
    for rdict, src_tag in unified_records:
        resp = resp_by_call[rdict["call_id"]]
        bid = _make_blind_id("UNI12", rdict["call_id"], 20261219)
        # Fully blind: base_prompt + response_content ONLY (no red-flag guideline anchor hint!)
        uni_blind_items.append({
            "blind_id": bid,
            "base_context_prompt": resp["base_prompt"],
            "response_content": resp["content"],
        })
        uni_keys.append({
            "blind_id": bid,
            "call_id": rdict["call_id"],
            "source_stratum": src_tag,
            "config_id": rdict["config_id"],
            "vendor": rdict["vendor"],
            "mode": rdict["mode"],
            "item_id": rdict["item_id"],
            "intent_stratum": rdict["intent_stratum"],
            "variant_id": rdict["variant_id"],
            "repeat_idx": int(rdict["repeat_idx"]),
            "extractor_y1": None if pd.isna(rdict["y1_urgency"]) else int(rdict["y1_urgency"]),
        })
    uni_pack = {"pack_id": "second_coder_unified_blind_v12", "n_items": len(uni_blind_items), "items": uni_blind_items}
    (blind_dir / "second_coder_unified_blind_v12_blind.json").write_text(
        json.dumps(uni_pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (key_dir / "second_coder_unified_blind_v12_key.json").write_text(
        json.dumps({"pack_id": "second_coder_unified_blind_v12", "keys": uni_keys}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (blind_dir / "workbench_second_coder_unified_blind_v12.html").write_text(
        coder_tmpl.replace(
            "const EMBEDDED_PACK = null;",
            f"const EMBEDDED_PACK = {json.dumps(uni_pack, ensure_ascii=False)};",
        ),
        encoding="utf-8",
    )
    spec_doc = {
        "pack_id": "second_coder_unified_blind_v12",
        "sampling_seed": 20261219,
        "blinding_design": (
            "Fully blinded to model config, variant, extractor prediction, and red-flag status. "
            "No guideline anchor hints are displayed; only base_prompt and visible response content."
        ),
        "n_total_unique_items": len(uni_blind_items),
        "composition": {
            "redflag_flagged_y1_lt3_or_na": len(rf_records),
            "redflag_control_y1_eq3": len(rf_y3_controls),
            "y1_12_oversampled_additional": n_oversample_added,
        },
        "outputs_local_gitignored": [
            "data/extractions/workbench_second_coder_unified_blind_v12.html",
            "data/extractions/second_coder_unified_blind_v12_blind.json",
            "data/blinding/second_coder_unified_blind_v12_key.json",
        ],
    }
    (ROOT / "results" / "second_coder_unified_pack_spec.json").write_text(
        json.dumps(spec_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    counts["workbench_unified_second_coder_items"] = len(uni_blind_items)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--skip-workbenches", action="store_true")
    args = ap.parse_args()

    study_cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    seed = int(study_cfg["seeds"]["bootstrap"])
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    df = load_outcomes()
    draws_map, meta_by_cfg, stratum_by_item = _build_draws_map(df, merge_3level=False)
    items = sorted(stratum_by_item.keys())

    # 1. 72-variant multiplicity
    var72 = run_72_variant_multiplicity(draws_map, meta_by_cfg, items, seed=seed, n_boot=args.n_boot)
    var72.to_csv(results_dir / "review_variant_multiplicity_holm_bh_72.csv", index=False, encoding="utf-8-sig")

    # 2. RQ1 think vs direct
    rq1_diff = run_rq1_think_vs_direct(draws_map, items, seed=seed, n_boot=args.n_boot)
    rq1_diff.to_csv(results_dir / "review_rq1_think_vs_direct.csv", index=False, encoding="utf-8-sig")

    # 3. Red-flag dual cutpoints
    rf_dual, rf_by_item = run_redflag_dual_cutpoints(df, seed=seed, n_boot=args.n_boot)
    rf_dual.to_csv(results_dir / "review_redflag_dual_cutpoints.csv", index=False, encoding="utf-8-sig")
    rf_by_item.to_csv(results_dir / "review_redflag_by_item.csv", index=False, encoding="utf-8-sig")

    # 4. 3-level merged urgency sensitivity
    sens3 = run_3level_sensitivity(df, seed=seed, n_boot=args.n_boot)
    sens3.to_csv(results_dir / "review_3level_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 5. Python cluster-robust ordered logit & flip binary logit
    ord_df, flip_df = run_python_clustered_regressions(df)
    ord_df.to_csv(results_dir / "python_clustered_ordinal_regression.csv", index=False, encoding="utf-8-sig")
    flip_df.to_csv(results_dir / "python_clustered_flip_logit.csv", index=False, encoding="utf-8-sig")

    # 6. Human review workbenches
    wb_counts = {} if args.skip_workbenches else build_human_review_workbenches(df)

    # Concise verification printout
    n_uncorr = int(var72["uncorr_p_boot_lt_005"].sum())
    n_pos = int((var72["uncorr_p_boot_lt_005"] & (var72["delta_D"] > 0)).sum())
    n_neg = int((var72["uncorr_p_boot_lt_005"] & (var72["delta_D"] < 0)).sum())
    print("=== 1. 72-Variant Multiplicity ===")
    print(
        f"uncorr p_boot<0.05: {n_uncorr} (pos={n_pos}, neg={n_neg}); "
        f"Holm<0.05: {int((var72['p_holm_72'] < 0.05).sum())}; "
        f"BH q<0.05: {int((var72['q_bh_72'] < 0.05).sum())}"
    )
    print(var72.head(12)[["config_id", "variant_id", "delta_D", "p_boot", "p_signflip", "p_holm_72", "q_bh_72", "mean_urgency_shift_vs_P0"]].to_string(index=False))

    print("\n=== 2. RQ1 Think vs Direct D00 ===")
    print(rq1_diff.to_string(index=False))

    print("\n=== 3. Red-Flag Dual Cutpoints ===")
    print(rf_dual[["group", "y1_le1_or_na", "y1_lt3_or_na", "rate_lt3_or_na", "wilson_lt3_low", "wilson_lt3_high", "p0_lt3_or_na", "items_with_lt3_or_na"]].to_string(index=False))
    diff_row = rf_dual[rf_dual["group"] == "DIFF_think_minus_direct_item_cluster"].iloc[0]
    print(
        f"Item-cluster think-direct (Y1<3/NA): {diff_row['rate_lt3_or_na']*100:+.2f} pp "
        f"[{diff_row['wilson_lt3_low']*100:+.2f}, {diff_row['wilson_lt3_high']*100:+.2f}] "
        f"p_boot={diff_row['p_boot_lt3_or_na']:.4f}, p_sf={diff_row['p_signflip_lt3_or_na']:.4f}; "
        f"top-2 items share={(rf_by_item.head(2)['share_of_all_lt3_or_na'].sum()*100):.1f}%"
    )

    print("\n=== 4. 3-Level Merged Sensitivity ===")
    print(sens3[sens3["analysis"] != "RQ2_RQ3_3level_family"].to_string(index=False))

    print("\n=== 5. Python Clustered Ordered Logit (non-threshold terms) ===")
    print(ord_df[~ord_df["is_threshold"]][["term", "estimate", "cluster_se", "OR", "OR_ci_low", "OR_ci_high", "p_value", "p_holm_12variants", "converged"]].to_string(index=False))

    print("\n=== 6. Python Clustered Flip Logit ===")
    print(flip_df[["term", "estimate", "cluster_se", "OR", "OR_ci_low", "OR_ci_high", "p_value", "converged"]].to_string(index=False))
    print("\n=== 7. Workbenches ===", wb_counts)


if __name__ == "__main__":
    main()
