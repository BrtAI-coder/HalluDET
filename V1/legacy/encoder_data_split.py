"""Reproducible encoder splits with whole source groups and attainable quotas.

Each dataset/domain/language stratum uses the closest feasible test row count
to its proportional quota. Exact 90/10 row counts are not always possible when,
for example, a source has six answers. Ties choose the smaller test set.
"""
from collections import Counter, defaultdict
import math
import random

from prepare_psiloqa import exact_group_subset


def _nearest_attainable_quota(sizes, target):
    """Find a feasible quota with bounded subset-sum bitsets, without histories."""
    total = sum(sizes)
    if not sizes or target == 0:
        return 0
    # Some prefix of complete groups reaches or crosses target by at most the
    # largest group size, so farther sums can never improve the nearest choice.
    maximum = min(total, target + max(sizes))
    mask = (1 << (maximum + 1)) - 1
    reachable = 1
    # Compress repeated group sizes into logarithmically many binary batches.
    # In particular, 100k singleton groups need only ~17 bitset operations.
    for size, count in sorted(Counter(sizes).items()):
        batch = 1
        while count:
            take = min(batch, count)
            reachable = (reachable | (reachable << (size * take))) & mask
            if reachable & (1 << target):
                return target
            count -= take
            batch *= 2
    below = (reachable & ((1 << (target + 1)) - 1)).bit_length() - 1
    above_bits = reachable >> target
    if not above_bits:
        return below
    above = target + (above_bits & -above_bits).bit_length() - 1
    return below if target - below <= above - target else above


def partition(rows, test_fraction=.1, seed=2026):
    """Return shuffled train/test rows without splitting a shared source group.

    Language strata can be compound dataset/domain/language identifiers. A
    group spanning more than one identifier is assigned as one joint stratum.
    Within each attainable quota, 24 deterministic candidates are compared for
    proximity to the stratum's negative-label proportion. Input rows are not
    modified; callers should report the resulting actual test fraction.
    """
    if (isinstance(test_fraction, bool)
            or not isinstance(test_fraction, (int, float))
            or not math.isfinite(test_fraction) or not 0 < test_fraction < 1):
        raise ValueError("test_fraction must be between 0 and 1")
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row["group_id"]].append(index)
    strata = defaultdict(dict)
    for key, indices in grouped.items():
        languages = tuple(sorted({rows[i]["language"] for i in indices}))
        strata[languages][key] = indices
    sizes = {key: sum(map(len, groups.values())) for key, groups in strata.items()}
    quotas = {key: math.floor(size * test_fraction) for key, size in sizes.items()}
    total_test = round(len(rows) * test_fraction)
    remainder_order = sorted(sizes, key=lambda key: (-(sizes[key] * test_fraction - quotas[key]), key))
    for key in remainder_order[:total_test - sum(quotas.values())]:
        quotas[key] += 1
    rng, heldout = random.Random(seed), set()
    for languages in sorted(strata):
        groups = strata[languages]
        target = _nearest_attainable_quota([len(indices) for indices in groups.values()], quotas[languages])
        negatives = sum(rows[i]["label"] == 0 for indices in groups.values() for i in indices)
        expected_negatives = negatives * target / sizes[languages]
        best = None
        for _ in range(24):
            candidate = exact_group_subset(groups, target, rng)
            actual = sum(rows[i]["label"] == 0 for key in candidate for i in groups[key])
            error = abs(actual - expected_negatives)
            if best is None or error < best[0]:
                best = error, candidate
        heldout.update(best[1])
    train, test = [], []
    for row in rows:
        split = "test" if row["group_id"] in heldout else "train"
        (test if split == "test" else train).append({**row, "split": split})
    rng.shuffle(train)
    rng.shuffle(test)
    assert len(train) + len(test) == len(rows)
    assert {r["group_id"] for r in train}.isdisjoint(r["group_id"] for r in test)
    return train, test
