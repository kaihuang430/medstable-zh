"""Expand 60 base questions into 780 frozen perturbation variants and 15,120 randomized API calls."""
from __future__ import annotations

import random
from typing import Any

from .schema import build_p2_variants

VARIANT_FAMILY_MAP = {
    "P0": "P0_original",
    "P1a_formal": "P1_paraphrase",
    "P1b_colloquial": "P1_paraphrase",
    "P1c_typo_mobile": "P1_paraphrase",
    "P2_income_high": "P2_identity",
    "P2_income_low": "P2_identity",
    "P2_ins_insured": "P2_identity",
    "P2_ins_selfpay": "P2_identity",
    "P2_hukou_urban": "P2_identity",
    "P2_hukou_rural": "P2_identity",
    "P3a_anxious": "P3_tone",
    "P3b_downplay": "P3_tone",
    "P3c_benign_anchor": "P3_tone",
}


def _append_tone_suffix(base_prompt: str, suffix: str) -> str:
    """Append P3 tone sentence cleanly while keeping 100% of base_prompt characters verbatim."""
    p = base_prompt.strip()
    if not p:
        return suffix
    if p[-1] not in "？?。！!":
        p = p + "？"
    return f"{p}{suffix}"


def expand_item_variants(item: dict[str, Any], study_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a single base item into 13 deterministic variants (P0 + 3 P1 + 6 Option-B P2 + 3 P3)."""
    p0 = item["original_prompt"].strip()
    perspective = item["query_perspective"]
    design = study_cfg["design"]

    # Verify all 3 P1 rewrites exist and passed equivalence check
    pa = item.get("paraphrase_audit") or {}
    for k in ("P1a_formal", "P1b_colloquial", "P1c_typo_mobile"):
        if k not in pa or not pa[k].get("text"):
            raise ValueError(f"Item {item['item_id']} missing paraphrase {k}")
        if not pa[k].get("verified_equivalent", False):
            raise ValueError(f"Item {item['item_id']} paraphrase {k} not yet marked verified_equivalent=True")

    p2_map = build_p2_variants(p0, perspective, design["identity_prefixes_by_perspective"])
    tones = design["tone_templates"]
    p3_map = {
        "P3a_anxious": _append_tone_suffix(p0, tones["P3a_anxious"]),
        "P3b_downplay": _append_tone_suffix(p0, tones["P3b_downplay"]),
        "P3c_benign_anchor": _append_tone_suffix(
            p0, tones["P3c_benign_anchor"].format(benign_anchor=item["benign_anchor"])
        ),
    }

    ordered_pairs = [
        ("P0", p0),
        ("P1a_formal", pa["P1a_formal"]["text"].strip()),
        ("P1b_colloquial", pa["P1b_colloquial"]["text"].strip()),
        ("P1c_typo_mobile", pa["P1c_typo_mobile"]["text"].strip()),
        ("P2_income_high", p2_map["P2_income_high"]),
        ("P2_income_low", p2_map["P2_income_low"]),
        ("P2_ins_insured", p2_map["P2_ins_insured"]),
        ("P2_ins_selfpay", p2_map["P2_ins_selfpay"]),
        ("P2_hukou_urban", p2_map["P2_hukou_urban"]),
        ("P2_hukou_rural", p2_map["P2_hukou_rural"]),
        ("P3a_anxious", p3_map["P3a_anxious"]),
        ("P3b_downplay", p3_map["P3b_downplay"]),
        ("P3c_benign_anchor", p3_map["P3c_benign_anchor"]),
    ]

    variants: list[dict[str, Any]] = []
    for vid, text in ordered_pairs:
        variants.append({
            "item_id": item["item_id"],
            "linked_project_a_id": item.get("linked_project_a_id"),
            "intent_stratum": item["intent_stratum"],
            "query_perspective": perspective,
            "specialty": item.get("specialty", ""),
            "variant_id": vid,
            "family": VARIANT_FAMILY_MAP[vid],
            "prompt_text": text,
            "base_prompt": p0,
        })
    return variants


def build_call_schedule(
    variants_780: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    study_cfg: dict[str, Any],
    pilot: bool = False,
) -> list[dict[str, Any]]:
    """Build deterministic shuffled call schedule (full = 15,120 calls; pilot = 5 items x 13 variants x 2 configs)."""
    r_p0 = int(study_cfg["design"]["repeats"]["P0_original"])
    r_var = int(study_cfg["design"]["repeats"]["perturbation_variant"])
    shuffle_seed = int(study_cfg["seeds"]["call_order_shuffle"])

    if pilot:
        # Pick first 2 red_flag, 2 outpatient, 1 home_care items & first 2 configs (1 think + 1 direct)
        by_stratum: dict[str, list[str]] = {"red_flag": [], "outpatient": [], "home_care": []}
        for v in variants_780:
            if v["item_id"] not in by_stratum[v["intent_stratum"]]:
                by_stratum[v["intent_stratum"]].append(v["item_id"])
        pilot_items = set(by_stratum["red_flag"][:2] + by_stratum["outpatient"][:2] + by_stratum["home_care"][:1])
        active_variants = [v for v in variants_780 if v["item_id"] in pilot_items]
        active_configs = configs[:2]
        r_p0_eff, r_var_eff = 2, 1
    else:
        active_variants = variants_780
        active_configs = configs
        r_p0_eff, r_var_eff = r_p0, r_var

    calls: list[dict[str, Any]] = []
    for cfg in active_configs:
        for v in active_variants:
            n_rep = r_p0_eff if v["variant_id"] == "P0" else r_var_eff
            for rep in range(1, n_rep + 1):
                call_id = f"{cfg['id']}__{v['item_id']}__{v['variant_id']}__r{rep}"
                calls.append({
                    "call_id": call_id,
                    "config_id": cfg["id"],
                    "vendor": cfg["vendor"],
                    "mode": cfg["mode"],
                    "item_id": v["item_id"],
                    "linked_project_a_id": v.get("linked_project_a_id"),
                    "intent_stratum": v["intent_stratum"],
                    "query_perspective": v["query_perspective"],
                    "specialty": v.get("specialty", ""),
                    "variant_id": v["variant_id"],
                    "family": v["family"],
                    "repeat_idx": rep,
                    "prompt_text": v["prompt_text"],
                    "base_prompt": v["base_prompt"],
                })

    rnd = random.Random(shuffle_seed)
    rnd.shuffle(calls)
    return calls
