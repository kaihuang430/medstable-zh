"""Freeze the 60x13 = 780 perturbation variants and deterministic 15,120-call schedule with SHA-256 manifest."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medstable.variants import build_call_schedule, expand_item_variants  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    models_cfg = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    study_cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    base_path = ROOT / "data" / "questions" / "base_questions_60.jsonl"
    items = [json.loads(line) for line in base_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if len(items) != int(study_cfg["design"]["n_base_items"]):
        raise ValueError(f"Expected {study_cfg['design']['n_base_items']} base items, found {len(items)}")

    variants_780 = []
    for it in items:
        variants_780.extend(expand_item_variants(it, study_cfg))

    assert len(variants_780) == 60 * 13

    var_path = ROOT / "data" / "questions" / "variants_780_frozen.jsonl"
    var_path.write_text("\n".join(json.dumps(v, ensure_ascii=False) for v in variants_780) + "\n", encoding="utf-8")

    schedule_full = build_call_schedule(variants_780, models_cfg["configs"], study_cfg, pilot=False)
    schedule_pilot = build_call_schedule(variants_780, models_cfg["configs"], study_cfg, pilot=True)

    sched_full_path = ROOT / "data" / "questions" / "schedule_15120_frozen.jsonl"
    sched_pilot_path = ROOT / "data" / "pilot" / "schedule_pilot_frozen.jsonl"
    sched_pilot_path.parent.mkdir(parents=True, exist_ok=True)

    sched_full_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in schedule_full) + "\n", encoding="utf-8"
    )
    sched_pilot_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in schedule_pilot) + "\n", encoding="utf-8"
    )

    manifest = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_version": study_cfg["version"],
        "n_base_items": len(items),
        "n_variants": len(variants_780),
        "n_full_calls": len(schedule_full),
        "n_pilot_calls": len(schedule_pilot),
        "sha256": {
            "base_questions_60.jsonl": sha256_file(base_path),
            "variants_780_frozen.jsonl": sha256_file(var_path),
            "schedule_15120_frozen.jsonl": sha256_file(sched_full_path),
            "config/models.yaml": sha256_file(ROOT / "config" / "models.yaml"),
            "config/study.yaml": sha256_file(ROOT / "config" / "study.yaml"),
            "prompts/extractor_y1_y4_v0.2.md": sha256_file(ROOT / "prompts" / "extractor_y1_y4_v0.2.md"),
        },
    }
    manifest_path = ROOT / "data" / "questions" / "freeze_manifest_sha256.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[02_freeze_dataset] Frozen {len(variants_780)} variants -> {var_path.name}")
    print(f"[02_freeze_dataset] Full schedule={len(schedule_full):,} calls; Pilot schedule={len(schedule_pilot):,} calls")
    print(f"[02_freeze_dataset] SHA-256 manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
