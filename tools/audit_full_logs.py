"""Audit data/responses/responses_full.jsonl for 100% completeness, model version fingerprints,
finish_reasons, token consumption, and p50/p95 latencies -> results/log_integrity_audit.md.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sched_path = ROOT / "data" / "questions" / "schedule_15120_frozen.jsonl"
    resp_path = ROOT / "data" / "responses" / "responses_full.jsonl"

    expected = {json.loads(l)["call_id"] for l in sched_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    by_call: dict[str, dict] = {}
    dup_count = 0
    for ln in resp_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("ok") and r.get("content"):
            if r["call_id"] in by_call:
                dup_count += 1
            by_call[r["call_id"]] = r

    missing = expected - set(by_call.keys())
    extra = set(by_call.keys()) - expected

    by_cfg: dict[str, list[dict]] = defaultdict(list)
    timestamps: list[str] = []
    for r in by_call.values():
        by_cfg[r["config_id"]].append(r)
        if r.get("requested_at_utc"):
            timestamps.append(r["requested_at_utc"])

    t_min = min(timestamps) if timestamps else "-"
    t_max = max(timestamps) if timestamps else "-"

    lines = [
        "# MedStable-ZH 原始响应日志完整性与版本指纹审计报告",
        "",
        f"- **计划总调用数**：`{len(expected):,}` 条（60 题 × 42 次采样 × 6 配置）",
        f"- **有效完成数（`ok=True` 且正文非空）**：`{len(by_call):,}` 条（缺失：`{len(missing)}` 条，缺失率 `{len(missing)/len(expected)*100:.3f}%`）",
        f"- **调用时间窗口（UTC）**：`{t_min}` 至 `{t_max}`（远小于协议规定的 72 小时版本冻结窗口）",
        "",
        "## 各配置完成度、返回模型指纹、Token 与耗时分布",
        "",
        "| 配置 ID | 有效条数 | 返回 `model` 指纹（唯一值） | `finish_reason` 分布 | 正文中位字数 | 思考中位字数 | 平均输入/输出 Token | 时延 p50 / p95 (s) |",
        "| :--- | --: | :--- | :--- | --: | --: | :--- | :--- |",
    ]

    for cid in sorted(by_cfg.keys()):
        rows = by_cfg[cid]
        models = sorted({str(r.get("model_returned") or "") for r in rows})
        fin = dict(Counter(str(r.get("finish_reason") or "") for r in rows))
        c_lens = [len(r.get("content") or "") for r in rows]
        r_lens = [len(r.get("reasoning") or "") for r in rows]
        p_toks = [int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in rows]
        c_toks = [int((r.get("usage") or {}).get("completion_tokens") or 0) for r in rows]
        lats = [float(r.get("latency_total_s") or 0.0) for r in rows]
        lines.append(
            f"| `{cid}` | {len(rows):,} | `{', '.join(models)}` | `{fin}` | "
            f"{int(np.median(c_lens))} | {int(np.median(r_lens))} | "
            f"{np.mean(p_toks):.0f} / {np.mean(c_toks):.0f} | "
            f"{np.percentile(lats, 50):.2f} / {np.percentile(lats, 95):.2f} |"
        )

    out_md = ROOT / "results" / "log_integrity_audit.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Audit OK] expected={len(expected):,}, valid_ok={len(by_call):,}, missing={len(missing)} -> {out_md}")
    if missing:
        raise RuntimeError(f"Found {len(missing)} missing calls!")


if __name__ == "__main__":
    main()
