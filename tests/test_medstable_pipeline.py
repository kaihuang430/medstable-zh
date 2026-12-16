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
    cohen_kappa_binary,
    fleiss_kappa,
    holm_adjust,
    non_adjacent_error_rate,
    quadratic_weighted_kappa,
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
