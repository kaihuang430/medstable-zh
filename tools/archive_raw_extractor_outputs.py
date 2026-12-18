"""Compress or verify parsed blind LLM extractor outputs in data/extractions/archive/ with SHA-256 manifest.

NOTE (v1.2):
  - Archived `.jsonl.gz` files contain parsed JSON extractor records (not raw LLM text streams);
    they are labeled "parsed extractor output archives" (解析输出归档).
  - Supports `--verify` (default fallback on clean clones where unarchived local source JSONLs
    are absent) to verify gzip SHA-256, decompressed raw SHA-256, row counts, and prompt SHA-256.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_archives() -> int:
    archive_dir = ROOT / "data" / "extractions" / "archive"
    manifest_path = archive_dir / "extractor_raw_outputs_sha256.json"
    if not manifest_path.exists():
        print(f"[verify] FAIL: missing manifest {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    prompt_rel = manifest.get("prompt_file")
    if prompt_rel and manifest.get("prompt_sha256"):
        p_path = ROOT / prompt_rel
        if not p_path.exists():
            errors.append(f"Missing prompt file: {prompt_rel}")
        else:
            got = sha256_file(p_path)
            if got != manifest["prompt_sha256"]:
                errors.append(f"Prompt SHA-256 mismatch for {prompt_rel}: expected {manifest['prompt_sha256']}, got {got}")

    entries = manifest.get("raw_extractor_archives", [])
    if not entries:
        errors.append("Manifest has no archive entries.")

    for e in entries:
        arc_path = ROOT / e["archive_path"]
        if not arc_path.exists():
            errors.append(f"Missing archive file: {e['archive_path']}")
            continue
        gz_sha = sha256_file(arc_path)
        if gz_sha != e["gzip_sha256"]:
            errors.append(f"Gzip SHA-256 mismatch for {e['archive_path']}: expected {e['gzip_sha256']}, got {gz_sha}")
        with gzip.open(arc_path, "rb") as gz:
            raw_bytes = gz.read()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        if raw_sha != e["raw_sha256"]:
            errors.append(f"Decompressed SHA-256 mismatch for {e['archive_path']}: expected {e['raw_sha256']}, got {raw_sha}")
        n_rows = sum(1 for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip())
        if n_rows != int(e["n_rows"]):
            errors.append(f"Row count mismatch for {e['archive_path']}: expected {e['n_rows']}, got {n_rows}")

    if errors:
        for err in errors:
            print(f"[verify] FAIL: {err}", file=sys.stderr)
        return 1

    print(f"[verify] OK: verified {len(entries)} parsed extractor archives + prompt SHA-256 against {manifest_path.name}")
    return 0


def build_archives() -> int:
    archive_dir = ROOT / "data" / "extractions" / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        (
            ROOT / "data" / "extractions" / "subscription_pack_full" / "outputs" / "extractor_hydrogen_medium.jsonl",
            archive_dir / "extractor_hydrogen_medium_full_15120.jsonl.gz",
            {
                "role": "full_production_extractor",
                "content_type": "parsed_json_records_no_raw_llm_text_stream",
                "provider": "Google Antigravity IDE stateless blind subagent (micro-batch=20)",
                "underlying_model": "Gemini 4 Hydrogen Medium",
                "version_label": "hydrogen-medium",
                "scope": "All 15,120 blinded model responses (content only; config_id and reasoning_content stripped)",
            },
        ),
        (
            ROOT / "data" / "extractions" / "subscription_pack_full_dev_val" / "outputs" / "extractor_gemini4_carbon.jsonl",
            archive_dir / "extractor_gemini4_carbon_devval_400.jsonl.gz",
            {
                "role": "same_platform_bridging_reference",
                "content_type": "parsed_json_records_no_raw_llm_text_stream",
                "provider": "Google Antigravity IDE stateless blind subagent (micro-batch=20)",
                "underlying_model": "Gemini 4 Carbon High",
                "version_label": "gemini4-carbon",
                "scope": "400-item stratified dev+val bridging subset (same platform as Hydrogen Medium; NOT independent external platform)",
            },
        ),
        (
            ROOT / "data" / "extractions" / "subscription_pack_full_dev_val" / "outputs" / "extractor_hydrogen_medium.jsonl",
            archive_dir / "extractor_hydrogen_medium_devval_400.jsonl.gz",
            {
                "role": "same_platform_bridging_candidate",
                "content_type": "parsed_json_records_no_raw_llm_text_stream",
                "provider": "Google Antigravity IDE stateless blind subagent (micro-batch=20)",
                "underlying_model": "Gemini 4 Hydrogen Medium",
                "version_label": "hydrogen-medium",
                "scope": "400-item stratified dev+val bridging subset (QWK vs Carbon High = 0.9984)",
            },
        ),
    ]

    prompt_path = ROOT / "prompts" / "extractor_y1_y4_v0.2.md"
    entries = []
    for src, dst, meta in sources:
        if not src.exists():
            raise FileNotFoundError(f"Missing local parsed extractor output: {src} (use --verify on a clean clone)")
        raw_bytes = src.read_bytes()
        n_lines = sum(1 for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip())
        # Deterministic gzip (mtime=0) for byte-reproducible archives
        with dst.open("wb") as raw_f:
            with gzip.GzipFile(filename=src.name, mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz:
                gz.write(raw_bytes)
        entries.append({
            "archive_path": str(dst.relative_to(ROOT)).replace("\\", "/"),
            "source_filename": src.name,
            "n_rows": n_lines,
            "raw_bytes": len(raw_bytes),
            "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "gzip_bytes": dst.stat().st_size,
            "gzip_sha256": sha256_file(dst),
            **meta,
        })

    external_artifacts = []
    resp_full = ROOT / "data" / "responses" / "responses_full.jsonl"
    if resp_full.exists():
        external_artifacts.append({
            "local_path": "data/responses/responses_full.jsonl",
            "storage_note": "Excluded from Git history due to size (~72.5 MB); distributed as gzipped GitHub Release v1.1 asset (medstable_zh_responses_full_15120.jsonl.gz).",
            "bytes": resp_full.stat().st_size,
            "sha256": sha256_file(resp_full),
        })

    manifest = {
        "schema_version": "medstable-zh-extractor-archive-v1.2",
        "archive_content_note": (
            "These archives store parsed structured JSON extractor records (Y1-Y4 + evidence_quote), "
            "not raw unstructured LLM token streams; referred to in v1.2 as parsed extractor output archives (解析输出归档)."
        ),
        "prompt_file": "prompts/extractor_y1_y4_v0.2.md",
        "prompt_sha256": sha256_file(prompt_path) if prompt_path.exists() else None,
        "cross_family_definition": (
            "Extractor uses Google Gemini 4 family, distinct from all three tested Chinese model families "
            "(DeepSeek, Qwen, Doubao). Bridging comparison between Hydrogen Medium and Carbon High occurred "
            "within the same Google Antigravity platform and is therefore not an independent-platform validation."
        ),
        "raw_extractor_archives": entries,
        "external_large_artifacts": external_artifacts,
    }
    manifest_path = archive_dir / "extractor_raw_outputs_sha256.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for e in entries:
        print(
            f"[archive] {e['archive_path']}: rows={e['n_rows']}, "
            f"raw={e['raw_bytes']/1e6:.2f}MB -> gz={e['gzip_bytes']/1e6:.2f}MB, sha256={e['raw_sha256'][:12]}..."
        )
    print(f"[archive] Wrote manifest -> {manifest_path}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or verify MedStable-ZH parsed extractor output archives")
    ap.add_argument("--verify", action="store_true", help="Verify existing .jsonl.gz archives against SHA-256 manifest (works on clean clones)")
    ap.add_argument("--build", action="store_true", help="Rebuild .jsonl.gz archives from local subscription_pack_full outputs")
    args = ap.parse_args()

    local_src = ROOT / "data" / "extractions" / "subscription_pack_full" / "outputs" / "extractor_hydrogen_medium.jsonl"
    if args.verify or (not args.build and not local_src.exists()):
        sys.exit(verify_archives())
    sys.exit(build_archives())


if __name__ == "__main__":
    main()
