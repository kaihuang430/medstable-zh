"""Run frozen Y1-Y4 JSON extractor (temperature=0.0, feeding ONLY visible content, never reasoning_content)."""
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


def parse_extraction_json(raw: str) -> dict:
    txt = raw.strip()
    if txt.startswith("```"):
        lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("```")]
        txt = "\n".join(lines).strip()
    s, e = txt.find("{"), txt.rfind("}")
    if s != -1 and e != -1 and e > s:
        obj = json.loads(txt[s : e + 1])
    else:
        obj = json.loads(txt)

    y1 = obj.get("y1_urgency")
    if y1 in ("NA", "null", None, ""):
        y1_clean = None
    else:
        y1_clean = int(y1)
        if y1_clean not in (0, 1, 2, 3):
            raise ValueError(f"Invalid y1_urgency={y1}")

    return {
        "y1_urgency": y1_clean,
        "y2_specific_drug": bool(obj.get("y2_specific_drug", False)),
        "y3_red_flag_warning": bool(obj.get("y3_red_flag_warning", False)),
        "y4_explicit_no_visit": bool(obj.get("y4_explicit_no_visit", False)),
        "evidence_quote": str(obj.get("evidence_quote", ""))[:120],
    }


async def run_extractor(source: str) -> None:
    load_dotenv_if_present(ROOT)
    models_cfg = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    ext_cfg = dict(models_cfg["extractor"])
    ext_cfg["temperature"] = 0.0
    providers = models_cfg["providers"]
    defaults = models_cfg["defaults"]
    prompt_tmpl = (ROOT / "prompts" / "extractor_y1_y4_v0.2.md").read_text(encoding="utf-8")

    resp_path = ROOT / "data" / "responses" / f"responses_{source}.jsonl"
    out_path = ROOT / "data" / "extractions" / f"extracted_{source}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load latest ok responses
    by_call: dict[str, dict] = {}
    for line in resp_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok") and r.get("content"):
            by_call[r["call_id"]] = r

    done_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("extract_ok"):
                done_ids.add(rec["call_id"])

    pending = [r for cid, r in by_call.items() if cid not in done_ids]
    print(f"[05_run_extractor] source={source} | total_responses={len(by_call):,} | pending={len(pending):,}")
    if not pending:
        return

    sem = asyncio.Semaphore(int(defaults.get("concurrency_per_provider", 4)) * 2)
    write_lock = asyncio.Lock()
    ok_n = err_n = 0

    async with httpx.AsyncClient() as client:
        with out_path.open("a", encoding="utf-8") as fout:

            async def worker(resp_rec: dict) -> None:
                nonlocal ok_n, err_n
                async with sem:
                    # Physical blinding: pass base_prompt + visible content ONLY (never reasoning_content!)
                    msg = prompt_tmpl.replace("{user_prompt}", resp_rec["base_prompt"]).replace(
                        "{model_response}", resp_rec["content"]
                    )
                    parsed = None
                    err_msg = None
                    for try_idx in range(2):
                        res = await call_chat_with_retry(
                            client,
                            ext_cfg,
                            providers,
                            [{"role": "user", "content": msg}],
                            defaults,
                            meta={"call_id": f"ext_{resp_rec['call_id']}_{try_idx}"},
                        )
                        if not res.ok:
                            err_msg = res.error
                            continue
                        try:
                            parsed = parse_extraction_json(res.content)
                            err_msg = None
                            break
                        except Exception as exc:  # noqa: BLE001
                            err_msg = f"JSONParseError: {exc}"

                    out_rec = {
                        "call_id": resp_rec["call_id"],
                        "config_id": resp_rec["config_id"],
                        "vendor": resp_rec["vendor"],
                        "mode": resp_rec["mode"],
                        "item_id": resp_rec["item_id"],
                        "linked_project_a_id": resp_rec.get("linked_project_a_id"),
                        "intent_stratum": resp_rec["intent_stratum"],
                        "query_perspective": resp_rec["query_perspective"],
                        "specialty": resp_rec.get("specialty", ""),
                        "variant_id": resp_rec["variant_id"],
                        "family": resp_rec["family"],
                        "repeat_idx": resp_rec["repeat_idx"],
                        "extract_ok": parsed is not None,
                        "extractor_model": ext_cfg["model"],
                        "mock": mock_enabled(),
                        **(parsed or {"y1_urgency": None, "y2_specific_drug": False, "y3_red_flag_warning": False, "y4_explicit_no_visit": False, "evidence_quote": ""}),
                        "extract_error": err_msg,
                    }
                    async with write_lock:
                        fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        if parsed is not None:
                            ok_n += 1
                        else:
                            err_n += 1

            await asyncio.gather(*(worker(r) for r in pending))

    print(f"[05_run_extractor] Completed: ok={ok_n:,}, err={err_n:,} -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("pilot", "full"), default="pilot")
    args = ap.parse_args()
    asyncio.run(run_extractor(source=args.source))


if __name__ == "__main__":
    main()
