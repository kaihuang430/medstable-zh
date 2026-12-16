"""Run MedStable-ZH inference (--pilot or --full) with per-vendor worker pools, slot-release cooldown,
balance circuit breaker, and crash-safe append-only JSONL resume.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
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


def _is_balance_exhausted(http_status: int | None, err_text: str | None) -> bool:
    if http_status == 402:
        return True
    txt = (err_text or "").lower()
    return any(k in txt for k in ("insufficient balance", "insufficient_quota", "arrearage", "account_overdue"))


async def run_batch(mode: str, limit: int | None, config_filter: str | None) -> int:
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
        f"already_done={len(done_ids):,} | pending={len(pending):,}",
        flush=True,
    )
    if not pending:
        return 0

    vendor_conc_map = defaults.get("vendor_concurrency") or {}
    queues_by_vendor: dict[str, asyncio.Queue[dict]] = {v: asyncio.Queue() for v in providers}
    for job in pending:
        v = cfg_by_id[job["config_id"]]["vendor"]
        queues_by_vendor[v].put_nowait(job)

    vendor_halted: dict[str, str] = {}
    write_lock = asyncio.Lock()
    ok_count = 0
    err_count = 0
    skipped_halted = 0
    t_start = time.perf_counter()
    report_every = 25 if mode == "pilot" else 100

    total_workers = sum(int(vendor_conc_map.get(v, conc_per_vendor)) for v in providers)
    limits = httpx.Limits(max_connections=total_workers * 3, max_keepalive_connections=total_workers * 2)

    async with httpx.AsyncClient(limits=limits) as client:
        with out_path.open("a", encoding="utf-8") as fout:

            async def vendor_worker(vendor: str) -> None:
                nonlocal ok_count, err_count, skipped_halted
                q = queues_by_vendor[vendor]
                while not q.empty():
                    try:
                        job = q.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if vendor in vendor_halted:
                        skipped_halted += 1
                        q.task_done()
                        continue

                    cfg = cfg_by_id[job["config_id"]]
                    req_ts = datetime.now(timezone.utc).isoformat()
                    res = await call_chat_with_retry(
                        client,
                        cfg,
                        providers,
                        [{"role": "user", "content": job["prompt_text"]}],
                        defaults,
                        meta=job,
                    )
                    if res.http_status == 403 and "not allowed by policy" in (res.error or ""):
                        raise PermissionError(res.error)
                    if not mock_enabled():
                        # 250ms slot-release cooldown prevents server-side stream teardown 429 collisions
                        await asyncio.sleep(0.25)

                    if not res.ok and _is_balance_exhausted(res.http_status, res.error):
                        vendor_halted[vendor] = res.error or "HTTP 402 Insufficient Balance"
                        print(
                            f"  [HALT VENDOR={vendor}] Balance exhausted ({vendor_halted[vendor][:120]}). "
                            f"Pausing remaining {q.qsize()} calls for {vendor}; other vendors continue!",
                            flush=True,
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
                        if total_done % report_every == 0 or (total_done + skipped_halted) >= len(pending):
                            elapsed_m = (time.perf_counter() - t_start) / 60.0
                            rate = total_done / max(0.01, elapsed_m)
                            rem = max(0, len(pending) - total_done - skipped_halted)
                            eta_m = rem / max(0.1, rate)
                            print(
                                f"  progress: {total_done:,}/{len(pending):,} "
                                f"(ok={ok_count:,}, err={err_count:,}, skipped={skipped_halted:,}) | "
                                f"elapsed={elapsed_m:.1f}m | speed={rate:.1f}/min | ETA={eta_m:.1f}m",
                                flush=True,
                            )
                    q.task_done()

            tasks = []
            for v in providers:
                n_w = int(vendor_conc_map.get(v, conc_per_vendor))
                for _ in range(n_w):
                    tasks.append(asyncio.create_task(vendor_worker(v)))
            await asyncio.gather(*tasks)

    print(
        f"[03_run_inference] Finished batch: ok={ok_count:,}, err={err_count:,}, "
        f"paused_due_to_balance={skipped_halted:,} -> {out_path}",
        flush=True,
    )
    if vendor_halted:
        print(f"[03_run_inference] Halted vendors needing top-up: {list(vendor_halted.keys())}", flush=True)
        return 2
    return 0 if err_count == 0 else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--configs", type=str, default=None, help="Comma-separated config_ids filter")
    args = ap.parse_args()
    code = asyncio.run(run_batch(mode=args.mode, limit=args.limit, config_filter=args.configs))
    sys.exit(code)


if __name__ == "__main__":
    main()
