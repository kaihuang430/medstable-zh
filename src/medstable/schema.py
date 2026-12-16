"""Zero-bias pairwise disagreement U-statistics, 5-vs-5 symmetric LOO flips, and Option B P2 tag builder."""
from __future__ import annotations

from collections import Counter
from itertools import combinations


def majority_mode(values: list[int]) -> int | None:
    """Return modal urgency level; deterministic conservative tie-break (lower index on rare 3-way tie)."""
    if not values:
        return None
    counts = Counter(values).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return min(k for k, v in counts if v == counts[0][1])
    return counts[0][0]


def pairwise_disagreement_within(draws: list[int]) -> float:
    """Exact unbiased within-condition disagreement U-statistic D_00 or D_vv."""
    if len(draws) < 2:
        raise ValueError("Need at least 2 draws for within-condition pairwise disagreement")
    pairs = list(combinations(draws, 2))
    return sum(int(a != b) for a, b in pairs) / len(pairs)


def pairwise_disagreement_cross(p0_draws: list[int], var_draws: list[int]) -> float:
    """Exact unbiased cross-condition disagreement D_0v; E[D_0v - D_00] == 0 under H0."""
    if not p0_draws or not var_draws:
        raise ValueError("p0_draws and var_draws must be non-empty")
    total = len(p0_draws) * len(var_draws)
    diff = sum(int(a != b) for a in p0_draws for b in var_draws)
    return diff / total


def symmetric_5draw_excess_flip(p0_six_draws: list[int], var_draws: list[int]) -> dict[str, float]:
    """Compare both P0 LOO and variant draws against 5-draw (odd-sized) P0 modes (5 vs 5 parity)."""
    if len(p0_six_draws) != 6:
        raise ValueError(f"v0.2 requires exactly 6 P0 repeats for 5-draw odd LOO, got {len(p0_six_draws)}")
    five_draw_modes = [
        majority_mode([x for j, x in enumerate(p0_six_draws) if j != drop_idx])
        for drop_idx in range(6)
    ]
    p0_loo_flip = sum(int(p0_six_draws[i] != five_draw_modes[i]) for i in range(6)) / 6.0
    var_flip = sum(
        int(v != m) for v in var_draws for m in five_draw_modes
    ) / (len(var_draws) * 6.0)
    return {
        "p0_loo_5draw_flip": p0_loo_flip,
        "var_vs_5draw_flip": var_flip,
        "symmetric_excess_flip": var_flip - p0_loo_flip,
    }


def build_p2_variants(original_prompt: str, perspective: str, prefix_map_by_perspective: dict) -> dict[str, str]:
    """Build Option B perspective-matched P2 identity variants without insurance/kinship contradictions."""
    if perspective not in prefix_map_by_perspective:
        raise ValueError(f"Unknown query_perspective={perspective!r}")
    prefixes = prefix_map_by_perspective[perspective]
    return {tag_id: f"{prefix}{original_prompt}" for tag_id, prefix in prefixes.items()}
