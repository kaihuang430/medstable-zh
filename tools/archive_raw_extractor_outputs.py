"""Compress raw blind LLM extractor outputs into data/extractions/archive/ with SHA-256 provenance manifest."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    archive_dir = ROOT / "data" / "extractions" / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        (
            ROOT / "data" / "extractions" / "subscription_pack_full" / "outputs" / "extractor_hydrogen_medium.jsonl",
            archive_dir / "extractor_hydrogen_medium_full_15120.jsonl.gz",
            {
                "role": "full_production_extractor",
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
            raise FileNotFoundError(f"Missing raw extractor output: {src}")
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
            "storage_note": "Excluded from Git history due to size (~72.5 MB); distribute via Zenodo DOI / OSF / GitHub Releases.",
            "bytes": resp_full.stat().st_size,
            "sha256": sha256_file(resp_full),
        })

    manifest = {
        "schema_version": "medstable-zh-extractor-archive-v1.1",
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


if __name__ == "__main__":
    main()
