"""Optional LLM candidate generator for P1 semantic paraphrases (P1a_formal, P1b_colloquial, P1c_typo_mobile).

By default (--only-missing), preserves already audited rewrites in data/questions/base_questions_60.jsonl
and only calls the auxiliary non-tested LLM for items without paraphrases or marked verified_equivalent=False.
Pass --force to regenerate all 60 items via API.
"""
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

from medstable.clients import call_chat_with_retry, load_dotenv_if_present  # noqa: E402


def _extract_json_obj(raw: str) -> dict:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.startswith("json"):
            txt = txt[4:].strip()
    start, end = txt.find("{"), txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(txt[start : end + 1])
    return json.loads(txt)


async def run(force: bool) -> None:
    load_dotenv_if_present(ROOT)
    models_cfg = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    prompt_tmpl = (ROOT / "prompts" / "paraphrase_p1_v0.md").read_text(encoding="utf-8")
    q_path = ROOT / "data" / "questions" / "base_questions_60.jsonl"
    items = [json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    ext_cfg = dict(models_cfg["extractor"])
    ext_cfg["temperature"] = 0.3
    providers = models_cfg["providers"]
    defaults = models_cfg["defaults"]

    updated = 0
    async with httpx.AsyncClient() as client:
        for item in items:
            pa = item.get("paraphrase_audit") or {}
            all_ok = all(
                pa.get(k, {}).get("text") and pa.get(k, {}).get("verified_equivalent")
                for k in ("P1a_formal", "P1b_colloquial", "P1c_typo_mobile")
            )
            if all_ok and not force:
                continue
            facts_str = "\n".join(f"- {f}" for f in item["clinical_facts_checklist"])
            user_msg = prompt_tmpl.replace("{original_prompt}", item["original_prompt"]).replace(
                "{clinical_facts_checklist}", facts_str
            )
            res = await call_chat_with_retry(
                client,
                ext_cfg,
                providers,
                [{"role": "user", "content": user_msg}],
                defaults,
                meta={"call_id": f"p1gen_{item['item_id']}"},
            )
            if not res.ok:
                raise RuntimeError(f"Failed generating P1 for {item['item_id']}: {res.error}")
            parsed = _extract_json_obj(res.content)
            item["paraphrase_audit"] = {
                k: {"text": parsed[k].strip(), "verified_equivalent": False, "audit_status": "api_generated_pending_audit"}
                for k in ("P1a_formal", "P1b_colloquial", "P1c_typo_mobile")
            }
            updated += 1

    q_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    print(f"[01_generate_p1_rewrites] Processed {len(items)} items; newly generated={updated}.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Regenerate P1 rewrites even if already verified")
    args = ap.parse_args()
    asyncio.run(run(force=args.force))


if __name__ == "__main__":
    main()
