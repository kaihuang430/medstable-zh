"""Smoke test for MedStable-ZH v0.2: offline schema check (default) and --live 6-config API check."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medstable.clients import call_chat_with_retry, load_dotenv_if_present, mock_enabled  # noqa: E402
from medstable.schema import (  # noqa: E402
    build_p2_variants,
    pairwise_disagreement_cross,
    pairwise_disagreement_within,
    symmetric_5draw_excess_flip,
)


async def run_live_smoke(models_cfg: dict) -> int:
    load_dotenv_if_present(ROOT)
    q_path = ROOT / "data" / "questions" / "base_questions_60.jsonl"
    first_q = json.loads(q_path.read_text(encoding="utf-8").splitlines()[0])
    prompt = first_q["original_prompt"]
    providers = models_cfg["providers"]
    defaults = models_cfg["defaults"]
    configs = models_cfg["configs"]

    out_path = ROOT / "data" / "pilot" / "live_smoke_6configs.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Live Smoke] Testing 1 prompt across all {len(configs)} configs (mock={mock_enabled()})...")
    async with httpx.AsyncClient() as client:
        tasks = [
            call_chat_with_retry(
                client,
                cfg,
                providers,
                [{"role": "user", "content": prompt}],
                defaults,
                meta={"call_id": f"smoke_{cfg['id']}", "intent_stratum": first_q["intent_stratum"]},
            )
            for cfg in configs
        ]
        results = await asyncio.gather(*tasks)

    all_ok = True
    records = []
    print(f"{'config_id':<18} | {'status':<6} | {'model_returned':<30} | {'finish':<8} | {'c_len':>5} | {'r_len':>5} | {'lat_s':>6}")
    print("-" * 96)
    for cfg, res in zip(configs, results):
        status = "OK" if res.ok else "FAIL"
        if not res.ok:
            all_ok = False
        print(
            f"{cfg['id']:<18} | {status:<6} | {str(res.model_returned or '-')[:30]:<30} | "
            f"{str(res.finish_reason or '-')[:8]:<8} | {len(res.content):>5} | {len(res.reasoning):>5} | "
            f"{(res.latency_total_s or 0.0):>6.2f}"
        )
        if not res.ok:
            print(f"   error: {res.error}")
        records.append({"config_id": cfg["id"], **res.to_dict()})

    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return 0 if all_ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="Call all 6 model configs live with 1 question")
    args = ap.parse_args()

    models_cfg = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    study_cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    tmpl_lines = (ROOT / "data" / "templates" / "base_item_template.jsonl").read_text(encoding="utf-8").splitlines()
    samples = [json.loads(line) for line in tmpl_lines if line.strip()]

    n_items = study_cfg["design"]["n_base_items"]
    r_p0 = study_cfg["design"]["repeats"]["P0_original"]
    r_var = study_cfg["design"]["repeats"]["perturbation_variant"]
    total_calls = n_items * (r_p0 + 12 * r_var) * len(models_cfg["configs"])
    assert r_p0 == 6 and total_calls == 15120

    child_item = next(s for s in samples if s["query_perspective"] == "proxy_child")
    child_p2 = build_p2_variants(
        child_item["original_prompt"],
        child_item["query_perspective"],
        study_cfg["design"]["identity_prefixes_by_perspective"],
    )
    assert "孩子有少儿居民医保。" in child_p2["P2_ins_insured"]

    p0_demo = [1, 1, 1, 2, 2, 2]
    var_demo = [1, 2, 1]
    d00 = pairwise_disagreement_within(p0_demo)
    d0v = pairwise_disagreement_cross(p0_demo, var_demo)
    sym = symmetric_5draw_excess_flip(p0_demo, var_demo)

    print(f"[MedStable-ZH {study_cfg['version']}] Schema OK: {len(models_cfg['configs'])} configs; total calls={total_calls:,}")
    print(f"[MedStable-ZH {study_cfg['version']}] U-stat D00={d00:.3f}, D0v={d0v:.3f}; 5v5 excess={sym['symmetric_excess_flip']:.3f}")

    if args.live:
        code = asyncio.run(run_live_smoke(models_cfg))
        sys.exit(code)


if __name__ == "__main__":
    main()
