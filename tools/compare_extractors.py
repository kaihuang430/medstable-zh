"""Bridging agreement between two blind extractor output files on the same pack (e.g. dev_val 400).

Usage:
  python tools/compare_extractors.py --pack data/extractions/subscription_pack_full_dev_val \
      --ref extractor_gemini4_carbon.jsonl --new extractor_neon_medium.jsonl

Pass rule (pre-specified): Y1 quadratic weighted kappa >= 0.90 and non-adjacent disagreement < 1%.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medstable.stats import cohen_kappa_binary, non_adjacent_error_rate, quadratic_weighted_kappa  # noqa: E402


def load(fp: Path) -> dict[str, dict]:
    out = {}
    for ln in fp.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["blind_id"]] = r["parsed"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    args = ap.parse_args()

    pack = args.pack if args.pack.is_absolute() else ROOT / args.pack
    ref = load(pack / "outputs" / args.ref)
    new = load(pack / "outputs" / args.new)
    common = sorted(set(ref) & set(new))

    y1_pairs = [(ref[b]["y1_urgency"], new[b]["y1_urgency"]) for b in common
                if isinstance(ref[b]["y1_urgency"], int) and isinstance(new[b]["y1_urgency"], int)]
    a = [p[0] for p in y1_pairs]
    b = [p[1] for p in y1_pairs]
    qwk = quadratic_weighted_kappa(a, b)
    non_adj = non_adjacent_error_rate(a, b)
    exact = float(np.mean(np.asarray(a) == np.asarray(b))) if a else 0.0

    print(f"common items: {len(common)} | Y1 pairs: {len(y1_pairs)}")
    print(f"Y1 exact agreement: {exact*100:.1f}% | QWK: {qwk:.4f} | non-adjacent: {non_adj*100:.2f}%")
    for col in ("y2_specific_drug", "y3_red_flag_warning", "y4_explicit_no_visit"):
        ya = [int(ref[x][col]) for x in common]
        yb = [int(new[x][col]) for x in common]
        print(f"{col}: kappa={cohen_kappa_binary(ya, yb):.4f} | agreement={np.mean(np.asarray(ya)==np.asarray(yb))*100:.1f}%")

    cm = np.zeros((4, 4), dtype=int)
    for x, y in y1_pairs:
        cm[x, y] += 1
    print("Y1 confusion (rows=ref, cols=new):")
    print(cm)

    passed = qwk >= 0.90 and non_adj < 0.01 and len(common) >= 380
    print("BRIDGING RESULT:", "PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
