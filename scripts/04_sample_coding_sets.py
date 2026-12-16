"""Sample stratified blind human coding sets (dev_100, val_300, double_100) and generate standalone HTML workbenches.

Strictly strips config_id, vendor, mode, model_returned, variant_id, family, and reasoning_content from blind packs!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _make_blind_id(prefix: str, call_id: str, salt: int) -> str:
    digest = hashlib.sha256(f"{salt}|{call_id}".encode("utf-8")).hexdigest()[:10].upper()
    return f"{prefix}-{digest}"


def _stratified_sample(records: list[dict], target_n: int, seed: int) -> list[dict]:
    if len(records) <= target_n:
        out = list(records)
        random.Random(seed).shuffle(out)
        return out
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        buckets[(r["config_id"], r["intent_stratum"])].append(r)
    rnd = random.Random(seed)
    for b in buckets.values():
        rnd.shuffle(b)

    keys = sorted(buckets.keys())
    per_bucket = target_n // len(keys)
    chosen: list[dict] = []
    leftovers: list[dict] = []
    for k in keys:
        b = buckets[k]
        chosen.extend(b[:per_bucket])
        leftovers.extend(b[per_bucket:])
    rnd.shuffle(leftovers)
    chosen.extend(leftovers[: max(0, target_n - len(chosen))])
    rnd.shuffle(chosen)
    return chosen


def _export_blind_pack(
    pack_id: str,
    sampled: list[dict],
    seed: int,
    blind_dir: Path,
    key_dir: Path,
    coder_html_template: str,
) -> None:
    blind_items = []
    key_items = []
    for r in sampled:
        bid = _make_blind_id(pack_id.upper(), r["call_id"], seed)
        # Strict physical blinding: NO config, NO vendor, NO reasoning, NO variant_id!
        blind_items.append({
            "blind_id": bid,
            "base_context_prompt": r["base_prompt"],
            "response_content": r["content"],
        })
        key_items.append({
            "blind_id": bid,
            "call_id": r["call_id"],
            "config_id": r["config_id"],
            "vendor": r["vendor"],
            "mode": r["mode"],
            "item_id": r["item_id"],
            "intent_stratum": r["intent_stratum"],
            "variant_id": r["variant_id"],
            "family": r["family"],
            "repeat_idx": r["repeat_idx"],
        })

    pack_obj = {"pack_id": pack_id, "n_items": len(blind_items), "items": blind_items}
    (blind_dir / f"{pack_id}_blind.json").write_text(
        json.dumps(pack_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (key_dir / f"{pack_id}_key.json").write_text(
        json.dumps({"pack_id": pack_id, "keys": key_items}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    embedded_html = coder_html_template.replace(
        "const EMBEDDED_PACK = null;",
        f"const EMBEDDED_PACK = {json.dumps(pack_obj, ensure_ascii=False)};",
    )
    (blind_dir / f"workbench_{pack_id}.html").write_text(embedded_html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("pilot", "full"), default="full")
    args = ap.parse_args()

    study_cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    resp_path = ROOT / "data" / "responses" / f"responses_{args.source}.jsonl"
    if not resp_path.exists():
        raise FileNotFoundError(f"Responses file {resp_path} not found.")

    # Deduplicate by call_id keeping latest ok=True
    by_id: dict[str, dict] = {}
    for line in resp_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok") and r.get("content"):
            by_id[r["call_id"]] = r
    records = list(by_id.values())

    dev_n = min(int(study_cfg["validation"]["extractor_dev_n"]), len(records) // 3 or len(records))
    dev_records = _stratified_sample(records, dev_n, int(study_cfg["seeds"]["extractor_dev_100"]))
    dev_ids = {r["call_id"] for r in dev_records}

    remaining = [r for r in records if r["call_id"] not in dev_ids]
    val_n = min(int(study_cfg["validation"]["extractor_val_n"]), len(remaining))
    val_records = _stratified_sample(remaining, val_n, int(study_cfg["seeds"]["extractor_val_300"]))

    double_n = min(int(study_cfg["validation"]["second_coder_n"]), len(val_records))
    double_records = _stratified_sample(val_records, double_n, int(study_cfg["seeds"]["second_coder_100"]))

    blind_dir = ROOT / "data" / "extractions"
    key_dir = ROOT / "data" / "blinding"
    blind_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    coder_tmpl = (ROOT / "tools" / "medstable_coder.html").read_text(encoding="utf-8")

    _export_blind_pack("dev_100", dev_records, study_cfg["seeds"]["extractor_dev_100"], blind_dir, key_dir, coder_tmpl)
    _export_blind_pack("val_300", val_records, study_cfg["seeds"]["extractor_val_300"], blind_dir, key_dir, coder_tmpl)
    _export_blind_pack("double_100", double_records, study_cfg["seeds"]["second_coder_100"], blind_dir, key_dir, coder_tmpl)

    print(
        f"[04_sample_coding_sets] Exported blind packs & HTML workbenches: "
        f"dev={len(dev_records)}, val={len(val_records)}, double={len(double_records)}"
    )


if __name__ == "__main__":
    main()
