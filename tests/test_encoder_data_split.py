from collections import Counter

import pytest

from encoder_data_split import _nearest_attainable_quota, partition


def records(groups=40, per_group=6, language="RAGTruth-TR/qa/tr"):
    return [{"index": group * per_group + item, "group_id": f"g{group}",
             "language": language, "label": int(item % 2 == 1)}
            for group in range(groups) for item in range(per_group)]


def assert_whole_partition(original, train, test):
    assert len(train) + len(test) == len(original)
    assert Counter(r["index"] for r in train + test) == Counter(r["index"] for r in original)
    assert {r["group_id"] for r in train}.isdisjoint(r["group_id"] for r in test)
    assert all(r["split"] == "train" for r in train)
    assert all(r["split"] == "test" for r in test)
    assert all("split" not in r for r in original)


def test_six_answer_sources_use_nearest_feasible_quota_instead_of_splitting():
    rows = records(groups=2965)
    train, test = partition(rows)
    assert len(rows) == 17790
    # Requested 1779 is exactly between two reachable six-row group totals.
    assert len(test) == 1776
    assert_whole_partition(rows, train, test)


def test_reproducible_shuffle_and_label_balance_at_exact_attainable_quota():
    rows = records()
    train, test = partition(rows, seed=2026)
    assert len(test) == 24
    assert Counter(r["label"] for r in test) == {0: 12, 1: 12}
    assert (train, test) == partition(rows, seed=2026)
    assert (train, test) != partition(rows, seed=2027)
    assert_whole_partition(rows, train, test)


def test_group_shared_across_languages_stays_in_one_partition():
    rows = records(groups=20, per_group=2, language="en")
    for row in rows[1::2]:
        row["language"] = "tr"
    train, test = partition(rows, test_fraction=.2)
    assert len(test) == 8
    assert Counter(r["language"] for r in test) == {"en": 4, "tr": 4}
    assert_whole_partition(rows, train, test)


@pytest.mark.parametrize("sizes,target,expected", [
    ([6, 6, 6], 2, 0), ([6, 6, 6], 4, 6), ([6, 6, 6], 9, 6),
    ([4, 7], 6, 7), ([4, 7], 11, 11), ([1] * 100000, 10000, 10000),
])
def test_nearest_quota_chooses_reachable_sum_in_both_directions(sizes, target, expected):
    assert _nearest_attainable_quota(sizes, target) == expected


def test_empty_rows_return_empty_partitions():
    assert partition([]) == ([], [])


@pytest.mark.parametrize("fraction", [0, 1, -.1, 1.1, float("nan"), float("inf"), True, "0.1"])
def test_invalid_test_fraction_is_rejected(fraction):
    with pytest.raises(ValueError, match="test_fraction"):
        partition(records(groups=2), test_fraction=fraction)
