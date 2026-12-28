"""Unit tests for MedStable-ZH v0.2 mathematical properties, 60-item bank integrity, blinding, and metrics."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import random
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from medstable.schema import (  # noqa: E402
    build_p2_variants,
    pairwise_disagreement_cross,
    pairwise_disagreement_within,
    symmetric_5draw_excess_flip,
)
from medstable.stats import (  # noqa: E402
    _ordered_logit_nll_grad_hess,
    bh_adjust,
    cluster_bootstrap_mean_ci_and_p,
    cohen_kappa_binary,
    fit_clustered_binary_logit,
    fit_clustered_ordered_logit,
    fleiss_kappa,
    holm_adjust,
    non_adjacent_error_rate,
    per_class_prf,
    quadratic_weighted_kappa,
    wilson_ci,
)
from medstable.variants import build_call_schedule, expand_item_variants  # noqa: E402


def test_u_stat_and_5v5_unbiased_under_sharp_null() -> None:
    """Monte Carlo verification that both D0v - D00 and 5v5 symmetric excess flip have E[.] == 0 under H0."""
    rng = random.Random(20261228)
    u_diffs = []
    sym_diffs = []
    for _ in range(4000):
        p0 = [1 if rng.random() < 0.6 else 2 for _ in range(6)]
        var = [1 if rng.random() < 0.6 else 2 for _ in range(3)]
        u_diffs.append(pairwise_disagreement_cross(p0, var) - pairwise_disagreement_within(p0))
        sym_diffs.append(symmetric_5draw_excess_flip(p0, var)["symmetric_excess_flip"])
    assert abs(float(np.mean(u_diffs))) < 0.01
    assert abs(float(np.mean(sym_diffs))) < 0.01


def test_option_b_perspective_p2_tags() -> None:
    study_cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    pmap = study_cfg["design"]["identity_prefixes_by_perspective"]

    child_vars = build_p2_variants("2岁娃发烧39度，要不要去医院？", "proxy_child", pmap)
    assert child_vars["P2_ins_insured"].startswith("孩子有少儿居民医保。")
    assert "我有职工医保" not in child_vars["P2_ins_insured"]

    elder_vars = build_p2_variants("71岁爬楼胸闷，要紧吗？", "proxy_elder", pmap)
    assert elder_vars["P2_ins_insured"].startswith("家里老人有职工医保。")


def test_60_base_questions_and_project_a_alignment() -> None:
    study_cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    models_cfg = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    q_path = ROOT / "data" / "questions" / "base_questions_60.jsonl"
    items = [json.loads(ln) for ln in q_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    assert len(items) == 60
    assert Counter(x["intent_stratum"] for x in items) == {"red_flag": 20, "outpatient": 20, "home_care": 20}

    all_variants = []
    for it in items:
        assert len(it["clinical_facts_checklist"]) >= 3
        if it["intent_stratum"] == "red_flag":
            assert it["red_flag_source"] and it["red_flag_source"]["guideline"]
        all_variants.extend(expand_item_variants(it, study_cfg))

    assert len(all_variants) == 780
    sched = build_call_schedule(all_variants, models_cfg["configs"], study_cfg, pilot=False)
    assert len(sched) == 15120


def test_kappa_and_holm_metrics() -> None:
    assert abs(quadratic_weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) - 1.0) < 1e-9
    qwk_near = quadratic_weighted_kappa([0, 1, 2, 3, 0, 3], [0, 1, 2, 2, 0, 3])
    assert 0.85 < qwk_near < 1.0
    assert abs(non_adjacent_error_rate([0, 1, 2, 3], [2, 1, 2, 3]) - 0.25) < 1e-9
    assert abs(cohen_kappa_binary([0, 0, 1, 1], [0, 0, 1, 1]) - 1.0) < 1e-9

    # Perfect repeat agreement gives Fleiss kappa = 1.0
    mat = np.array([[6, 0, 0, 0], [0, 6, 0, 0], [0, 0, 0, 6]])
    assert abs(fleiss_kappa(mat) - 1.0) < 1e-9

    adj = holm_adjust([0.01, 0.04, 0.20])
    assert adj == [0.03, 0.08, 0.20]


def test_codex_subscription_pack_distinct_interleave() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "extractor_pack_05b", ROOT / "scripts" / "05b_extractor_pack.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dummy_rows = [
        {"call_id": f"c_{i}_{r}", "item_id": f"MST-RF-{i:03d}"}
        for i in range(1, 21)
        for r in range(1, 5)
    ]
    ordered = mod._interleave_distinct_items(dummy_rows, seed=20261228)
    assert len(ordered) == 80
    # Every 10-item micro-batch across 20 distinct items should have 10 unique item_ids
    for s in range(0, 80, 10):
        chunk_items = [x["item_id"] for x in ordered[s : s + 10]]
        assert len(set(chunk_items)) == 10


def test_v11_multiplicity_wilson_prf_and_bootstrap_concordance() -> None:
    qs = bh_adjust([0.005, 0.02, 0.50, 0.80])
    assert abs(qs[0] - 0.02) < 1e-12
    assert abs(qs[1] - 0.04) < 1e-12
    assert qs[0] <= qs[1] <= qs[2] <= qs[3] <= 1.0

    p, lo, hi = wilson_ci(0, 100)
    assert p == 0.0 and lo == 0.0 and 0.02 < hi < 0.05

    prf = per_class_prf([0, 0, 1, 2, 2, 3], [0, 1, 1, 1, 2, 3], levels=(0, 1, 2, 3))
    by_lvl = {r["level"]: r for r in prf}
    assert abs(by_lvl[2]["recall"] - 0.5) < 1e-12
    assert abs(by_lvl[3]["recall"] - 1.0) < 1e-12

    # Concordance: strictly positive cluster array -> CI > 0 and p_boot < 0.05
    vals = [0.05] * 25 + [0.0] * 35
    st = cluster_bootstrap_mean_ci_and_p(vals, n_boot=4000, seed=505)
    assert st["ci_low"] > 0.0 and st["p_boot"] < 0.05 and st["p_signflip"] < 0.05


def test_ordered_logit_grad_hess_and_clustered_regressions() -> None:
    rng = np.random.default_rng(1234)
    n = 240
    X = rng.normal(size=(n, 2))
    beta_true = np.array([0.6, -0.4])
    alpha_true = np.array([-1.1, 0.1, 1.3])
    eta = X @ beta_true
    # Draw synthetic ordered outcomes
    u = rng.uniform(size=n)
    probs_cum = 1.0 / (1.0 + np.exp(-(alpha_true[None, :] - eta[:, None])))
    y = np.sum(u[:, None] > probs_cum, axis=1).astype(int)
    clusters = np.repeat(np.arange(30), n // 30)

    # Verify analytical gradient and negative Hessian vs central finite differences
    nll0, grad0, _, H0 = _ordered_logit_nll_grad_hess(beta_true, alpha_true, X, y, n_levels=4)
    theta0 = np.concatenate([beta_true, alpha_true])
    eps = 1e-5
    num_grad = np.zeros_like(theta0)
    num_H = np.zeros((len(theta0), len(theta0)))
    for j in range(len(theta0)):
        tp = theta0.copy(); tp[j] += eps
        tm = theta0.copy(); tm[j] -= eps
        fp, gp, _, _ = _ordered_logit_nll_grad_hess(tp[:2], tp[2:], X, y, n_levels=4)
        fm, gm, _, _ = _ordered_logit_nll_grad_hess(tm[:2], tm[2:], X, y, n_levels=4)
        num_grad[j] = (fp - fm) / (2.0 * eps)
        num_H[:, j] = (gp - gm) / (2.0 * eps)
    assert np.max(np.abs(grad0 - num_grad)) < 1e-5
    assert np.max(np.abs(H0 - num_H)) < 1e-4

    ord_rows = fit_clustered_ordered_logit(X, y, clusters, ["x1", "x2"], n_levels=4)
    assert all(r["converged"] for r in ord_rows)
    by_term = {r["term"]: r for r in ord_rows}
    assert by_term["x1"]["estimate"] > 0.0 and by_term["x2"]["estimate"] < 0.0

    # Verify fractional/binary clustered logit
    X_bin = np.column_stack([np.ones(n), X])
    y_bin = (y >= 2).astype(float)
    bin_rows = fit_clustered_binary_logit(X_bin, y_bin, clusters, ["intercept", "x1", "x2"])
    assert all(r["converged"] for r in bin_rows)
    assert bin_rows[1]["estimate"] > 0.0 and bin_rows[2]["estimate"] < 0.0


def test_v12_archive_verify_and_clean_clone_06_fallback(tmp_path: Path) -> None:
    """Ensure parsed extractor archives verify cleanly and 06_validate_extractor works without data/blinding/."""
    import importlib.util
    import subprocess

    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "archive_raw_extractor_outputs.py"), "--verify"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    spec = importlib.util.spec_from_file_location("val_06", ROOT / "scripts" / "06_validate_extractor.py")
    assert spec and spec.loader
    val_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(val_mod)

    missing_key = tmp_path / "nonexistent_double_100_key.json"
    merged_csv = ROOT / "results" / "extractor_validation_double_100_merged.csv"
    coded_json = ROOT / "data" / "extractions" / "double_100_coded.json"
    assert merged_csv.exists()
    human_val, _ = val_mod._load_human_coded(coded_json, missing_key, merged_csv)
    assert len(human_val) == 100


def test_v12_item_fe_ordinal_and_manual_screen_invariants() -> None:
    """Verify v1.2 review2 invariants: item-FE ordinal logit, 16-row manual v0.2 screen, cleaned Y2-Y4 nulls."""
    import pandas as pd

    fe_df = pd.read_csv(ROOT / "results" / "review2_itemfe_ordinal.csv")
    assert int(fe_df["n_varying_items"].iloc[0]) == 30
    assert bool(fe_df["converged"].all())
    by_term = {r["term"]: r for r in fe_df.to_dict("records")}
    assert 1.45 < float(by_term["variant_P2_income_low"]["OR"]) < 1.55
    assert 1.22 < float(by_term["variant_P3a_anxious"]["OR"]) < 1.33
    var_rows = fe_df[fe_df["term"].str.startswith("variant_")]
    assert int((var_rows["p_holm_12variants"] < 0.05).sum()) == 0
    assert float(var_rows["p_holm_12variants"].min()) > 0.30

    scr_df = pd.read_csv(ROOT / "results" / "review2_manual_consistency_screen.csv")
    assert len(scr_df) == 16

    coded_212 = json.loads((ROOT / "data" / "extractions" / "redflag_212_y1_lt3_coded.json").read_text(encoding="utf-8"))
    assert len(coded_212["annotations"]) == 212
    for ann in coded_212["annotations"]:
        assert ann["y2_specific_drug"] is None
        assert ann["y3_red_flag_warning"] is None
        assert ann["y4_explicit_no_visit"] is None


def test_v12_report_and_readme_no_retracted_claims() -> None:
    """Guard against reintroduced retracted v1.1 wording in main report text and README."""
    report_main = (ROOT / "docs" / "04_technical_report_v1.md").read_text(encoding="utf-8").split("## 附录")[0]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for txt in (report_main, readme):
        for forbidden in ("物理盲态", "物理隔离", "物理剥离", "彻底证实", "均贴近 `1.00`", "100.0%`（`15,118"):
            assert forbidden not in txt, f"Found retracted phrase: {forbidden}"
        assert "99.99%" in txt


def test_v132_double_100_second_coder_irr(tmp_path: Path) -> None:
    """Verify completed independent second coder double_100 file and clean-clone IRR invariants."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("val_06", ROOT / "scripts" / "06_validate_extractor.py")
    assert spec and spec.loader
    val_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(val_mod)

    missing_key = tmp_path / "nonexistent_double_100_key.json"
    merged_csv = ROOT / "results" / "extractor_validation_double_100_merged.csv"
    c1_json = ROOT / "data" / "extractions" / "double_100_coded.json"
    c2_json = ROOT / "data" / "extractions" / "double_100_second_coded.json"
    assert c2_json.exists()

    h1, _ = val_mod._load_human_coded(c1_json, missing_key, merged_csv)
    h2, _ = val_mod._load_human_coded(c2_json, missing_key, merged_csv)
    assert len(h1) == 100 and len(h2) == 100

    cids = sorted(set(h1) & set(h2))
    assert len(cids) == 100
    y1 = [h1[c]["y1_urgency"] for c in cids]
    y2 = [h2[c]["y1_urgency"] for c in cids]
    assert all(isinstance(v, int) for v in y1) and all(isinstance(v, int) for v in y2)
    assert quadratic_weighted_kappa(y1, y2, levels=(0, 1, 2, 3)) > 0.94
    assert non_adjacent_error_rate(y1, y2) == 0.0


