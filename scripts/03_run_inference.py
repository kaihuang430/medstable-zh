"""Run MedStable-ZH inference (--pilot or --full) with per-vendor concurrency limits and append-only resume."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medstable.clients import call_chat_with_retry, load_dotenv_if_present, mock_enabled  # noqa: E402


def load_completed_ids(log_path: Path) -> set[str]:
    if not log_path.exists():
        return set()
    done: set[str] = set()
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if rec.get("ok"):
                done.add(rec["call_id"])
        except json.JSONDecodeError:
            continue
    return done


async def run_batch(mode: str, limit: int | None, config_filter: str | None) -> None:
    load_dotenv_if_present(ROOT)
    models_cfg = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    cfg_by_id = {c["id"]: c for c in models_cfg["configs"]}
    providers = models_cfg["providers"]
    defaults = models_cfg["defaults"]
    conc_per_vendor = int(defaults.get("concurrency_per_provider", 4))

    if mode == "pilot":
        sched_path = ROOT / "data" / "pilot" / "schedule_pilot_frozen.jsonl"
        out_path = ROOT / "data" / "responses" / "responses_pilot.jsonl"
    else:
        sched_path = ROOT / "data" / "questions" / "schedule_15120_frozen.jsonl"
        out_path = ROOT / "data" / "responses" / "responses_full.jsonl"

    if not sched_path.exists():
        raise FileNotFoundError(f"Schedule {sched_path} not found. Run scripts/02_freeze_dataset.py first.")

    schedule = [json.loads(line) for line in sched_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if config_filter:
        allowed = {x.strip() for x in config_filter.split(",") if x.strip()}
        schedule = [c for c in schedule if c["config_id"] in allowed]
    if limit is not None:
        schedule = schedule[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = load_completed_ids(out_path)
    pending = [c for c in schedule if c["call_id"] not in done_ids]

    print(
        f"[03_run_inference] mode={mode} | mock={mock_enabled()} | scheduled={len(schedule):,} | "
        f"already_done={len(done_ids):,} | pending={len(pending):,}"
    )
    if not pending:
        return

    vendor_conc_map = defaults.get("vendor_concurrency") or {}
    vendor_sems = {
        v: asyncio.Semaphore(int(vendor_conc_map.get(v, conc_per_vendor)))
        for v in providers
    }
    write_lock = asyncio.Lock()
    ok_count = 0
    err_count = 0

    limits = httpx.Limits(max_connections=conc_per_vendor * 4, max_keepalive_connections=conc_per_vendor * 2)
    async with httpx.AsyncClient(limits=limits) as client:
        with out_path.open("a", encoding="utf-8") as fout:

            async def worker(job: dict) -> None:
                nonlocal ok_count, err_count
                cfg = cfg_by_id[job["config_id"]]
                sem = vendor_sems[cfg["vendor"]]
                async with sem:
                    req_ts = datetime.now(timezone.utc).isoformat()
                    res = await call_chat_with_retry(
                        client,
                        cfg,
                        providers,
                        [{"role": "user", "content": job["prompt_text"]}],
                        defaults,
                        meta=job,
                    )
                    record = {
                        **job,
                        "requested_at_utc": req_ts,
                        "mock": mock_enabled(),
                        "model_configured": cfg["model"],
                        "version_label": cfg.get("version_label", ""),
                        **res.to_dict(),
                    }
                    async with write_lock:
                        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                        fout.flush()
                        if res.ok:
                            ok_count += 1
                        else:
                            err_count += 1
                        total_done = ok_count + err_count
                        if total_done % 250 == 0 or total_done == len(pending):
                            print(f"  progress: {total_done:,}/{len(pending):,} (ok={ok_count:,}, err={err_count:,})")

            await asyncio.gather(*(worker(j) for j in pending))

    print(f"[03_run_inference] Finished batch: ok={ok_count:,}, err={err_count:,} -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--configs", type=str, default=None, help="Comma-separated config_ids filter")
    args = ap.parse_args()
    asyncio.run(run_batch(mode=args.mode, limit=args.limit, config_filter=args.configs))


if __name__ == "__main__":
    main()
