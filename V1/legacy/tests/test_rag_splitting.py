import copy
import random

import pytest

from rag.dataset import validate_dataset
from rag.splitting import (_choose_components, _maximum_runtime_allocation,
                           finalize_runtime_split, split_records)


def record(index):
    answer = f"Unique claim {index}."
    return {"schema_version": "halludet-rag-1", "id": f"r{index}", "group_id": f"g{index}",
            "split": "train", "language": "tr", "question": f"Question {index}?", "answer": answer,
            "claims": [{"id": "c1", "text": answer, "start": 0, "end": len(answer),
                        "label": "support", "evidence_ids": ["e1"]}],
            "evidence": [{"id": "e1", "url": f"https://example.org/article/{index}", "title": "Fixture",
                          "text": f"Independent source text {index}.", "source_id": f"doc-{index}",
                          "published_at": None, "retrieved_at": "2026-12-06T10:00:00Z"}],
            "metadata": {}}


def assignments(rows):
    return {row["id"]: (row["split"], row["group_id"]) for row in rows}


def test_exact_five_percent_and_input_not_modified():
    original = [record(i) for i in range(200)]
    before = copy.deepcopy(original)
    rows, report = split_records(original, require_exact_test=True)
    assert original == before
    assert report["split_counts"] == {"train": 180, "validation": 10, "test": 10}
    assert report["actual_fractions"]["test"] == .05
    assert report["test_fraction_exact"]
    assert all(row["metadata"]["original_split"] == "train" for row in rows)
    assert validate_dataset(rows)["valid"]


def test_deterministic_under_input_order_and_seed_changes_selection():
    original = [record(i) for i in range(100)]
    first, _ = split_records(original, seed=7)
    reordered, _ = split_records(reversed(original), seed=7)
    other, _ = split_records(original, seed=8)
    assert assignments(first) == assignments(reordered)
    assert assignments(first) != assignments(other)


def test_transitive_evidence_question_and_claim_families_stay_together():
    original = [record(i) for i in range(100)]
    # r0 <-> r1 by source identity, r1 <-> r2 by question, r2 <-> r3 by claim.
    original[1]["evidence"][0]["source_id"] = original[0]["evidence"][0]["source_id"]
    original[2]["question"] = original[1]["question"]
    original[3]["answer"] = original[2]["answer"]
    original[3]["claims"] = copy.deepcopy(original[2]["claims"])
    rows, report = split_records(original, require_exact_test=True)
    assert len({row["split"] for row in rows[:4]}) == 1
    assert len({row["group_id"] for row in rows[:4]}) == 1
    assert report["group_count"] == 97


def test_translation_and_derived_original_claim_identity():
    original = [record(i) for i in range(100)]
    original[0]["metadata"] = {"translation_group_id": "translated-a"}
    original[1]["metadata"] = {"translation_group_id": "translated-a", "original_claim_id": 17,
                               "source_family": "FEVER"}
    original[2]["metadata"] = {"original_claim_id": 17, "origin_dataset": "FEVER"}
    original[3]["metadata"] = {"original_claim_id": 17, "origin_dataset": "unrelated-dataset"}
    rows, report = split_records(original, require_exact_test=True)
    assert len({row["group_id"] for row in rows[:3]}) == 1
    assert rows[3]["group_id"] != rows[2]["group_id"]
    assert report["group_count"] == 98


def test_dataset_name_alone_does_not_join_whole_corpus():
    original = [record(i) for i in range(100)]
    for row in original:
        row["metadata"]["source_family"] = "one-dataset"
    _, report = split_records(original, require_exact_test=True)
    assert report["group_count"] == 100


def test_exact_ratio_impossible_without_breaking_component_is_reported():
    original = [record(i) for i in range(40)]
    for i, row in enumerate(original):
        row["group_id"] = f"ten-record-family-{i // 10}"
    rows, report = split_records(original)
    assert not report["test_fraction_exact"]
    assert report["target_counts"]["test"] == 2
    assert report["split_counts"]["test"] == 0
    assert report["test_records_deviation"] == -2
    with pytest.raises(ValueError, match="without splitting related groups"):
        split_records(original, require_exact_test=True)


def test_exact_fraction_requires_whole_number_of_records():
    with pytest.raises(ValueError, match="integer number"):
        split_records([record(i) for i in range(21)], require_exact_test=True)


def test_heldout_rows_rejected_instead_of_recycled_into_train():
    rows = [record(i) for i in range(20)]
    rows[0]["metadata"].update(training_eligible=False, original_split="official_test")
    with pytest.raises(ValueError, match="external benchmark"):
        split_records(rows)


@pytest.mark.parametrize("kwargs", [{"test_fraction": 0}, {"test_fraction": True},
                                    {"test_fraction": float("nan")}, {"validation_fraction": -.1},
                                    {"test_fraction": .5, "validation_fraction": .5}, {"seed": True}])
def test_invalid_options_rejected(kwargs):
    with pytest.raises(ValueError):
        split_records([record(1)], **kwargs)


def test_bounded_subset_sum_matches_exhaustive_reachable_counts():
    generator = random.Random(2026)
    for _ in range(60):
        sizes = [generator.randint(1, 15) for _ in range(generator.randint(1, 12))]
        possible = {0}
        for size in sizes:
            possible |= {previous + size for previous in possible}
        target = generator.randint(1, sum(sizes))
        selected, count = _choose_components([{"size": size} for size in sizes], target)
        assert count == min(possible, key=lambda value: (abs(value - target), value))
        assert sum(sizes[index] for index in selected) == count


def test_explicit_official_holdout_remains_test_with_exact_five_percent():
    original = [record(i) for i in range(100)]
    original[0]["metadata"].update(training_eligible=False, original_split="official_test")
    rows, report = split_records(original, require_exact_test=True, forced_test_ids=["r0"])
    assert rows[0]["split"] == "test"
    assert rows[0]["metadata"]["training_eligible"] is False
    assert report["split_counts"]["test"] == 5
    assert report["test_fraction_exact"]
    assert report["forced_test_requested_ids"] == 1
    assert report["forced_test_count"] == 1


def test_related_training_eligible_records_follow_forced_test_component():
    original = [record(i) for i in range(100)]
    original[0]["metadata"].update(training_eligible=False, original_split="official_test")
    original[1]["evidence"][0]["source_id"] = original[0]["evidence"][0]["source_id"]
    original[2]["question"] = original[1]["question"]
    rows, report = split_records(original, require_exact_test=True, forced_test_ids=["r0"])
    assert all(row["split"] == "test" for row in rows[:3])
    assert report["forced_test_count"] == 3
    assert report["split_counts"]["test"] == 5
    assert validate_dataset(rows)["valid"]


def test_forced_test_components_cannot_exceed_exact_quota():
    original = [record(i) for i in range(100)]
    for row in original[:6]:
        row["group_id"] = "forced-family"
    with pytest.raises(ValueError, match="exceeding the exact test target"):
        split_records(original, require_exact_test=True, forced_test_ids=["r0"])
    rows, report = split_records(original, forced_test_ids=["r0"])
    assert all(row["split"] == "test" for row in rows[:6])
    assert report["split_counts"]["test"] == 6
    assert not report["test_fraction_exact"]


def test_forced_component_remainder_must_be_achievable_without_group_breaks():
    original = [record(i) for i in range(100)]
    # A forced singleton plus groups of three cannot reach the five-row target.
    for index, row in enumerate(original[1:]):
        row["group_id"] = f"triple-{index // 3}"
    with pytest.raises(ValueError, match="without splitting related groups"):
        split_records(original, require_exact_test=True, forced_test_ids=["r0"])


@pytest.mark.parametrize("forced", ["r0", ["missing"], [None], [True]])
def test_bad_or_unknown_forced_test_ids_are_rejected(forced):
    with pytest.raises(ValueError):
        split_records([record(i) for i in range(20)], forced_test_ids=forced)


def test_document_family_list_joins_pages_individually_across_sources():
    original = [record(i) for i in range(100)]
    original[0]["metadata"].update(source_dataset="feverous", document_family_ids=["wiki:A", "wiki:B"])
    original[1]["metadata"]["source_dataset"] = "fever"
    original[1]["evidence"][0]["source_id"] = "wiki:A"
    original[2]["metadata"].update(source_dataset="other", document_family_ids=["wiki:B", "wiki:C"])
    rows, report = split_records(original, require_exact_test=True)
    assert len({row["group_id"] for row in rows[:3]}) == 1
    assert report["group_count"] == 98


def test_runtime_normalization_41_records_keeps_40_and_reports_one_external():
    original = [record(i) for i in range(41)]
    before = copy.deepcopy(original)
    rows, external, report = finalize_runtime_split(original)
    assert original == before
    assert len(rows) == 40 and len(external) == 1
    assert report["split_counts"] == {"train": 36, "validation": 2, "test": 2}
    assert report["test_fraction_exact"]
    normalization = report["dataset_cohort_normalization"]
    assert normalization["input_records"] == 41
    assert normalization["retained_records"] == 40
    assert normalization["external_records"] == 1
    assert normalization["optimality_proven"]
    assert external[0]["metadata"]["training_eligible"] is False


def test_runtime_excess_official_test_records_reserved_instead_of_trained():
    original = [record(i) for i in range(80)]
    forced = {row["id"] for row in original[:8]}
    for row in original[:8]:
        row["metadata"].update(training_eligible=False, original_split="official_test")
    rows, external, report = finalize_runtime_split(original, forced)
    assert len(rows) == 60 and len(external) == 20
    assert report["split_counts"]["test"] == 3
    assert report["test_fraction_exact"]
    assert all(row["split"] == "test" for row in rows if row["id"] in forced)
    assert len([row for row in rows if row["id"] in forced]) == 3
    assert len([row for row in external if row["id"] in forced]) == 5
    assert report["dataset_cohort_normalization"]["external_forced_test_ids"] == 5


def test_runtime_external_official_component_takes_eligible_relatives_with_it():
    original = [record(i) for i in range(80)]
    original[0]["metadata"].update(training_eligible=False, original_split="official_test")
    # Eight-row component cannot occupy an exact5% test of a <=80-row cohort.
    for row in original[:8]:
        row["group_id"] = "official-related-family"
    rows, external, report = finalize_runtime_split(original, ["r0"])
    external_ids = {row["id"] for row in external}
    assert {f"r{i}" for i in range(8)} <= external_ids
    assert not ({row["id"] for row in rows} & external_ids)
    assert report["dataset_cohort_normalization"]["external_official_component_records"] == 8
    assert validate_dataset(rows)["valid"]


def test_runtime_group_sizes_can_require_smaller_than_nearest_multiple20():
    original = [record(i) for i in range(100)]
    for index, row in enumerate(original):
        row["group_id"] = f"pair-{index // 2}"
    rows, external, report = finalize_runtime_split(original)
    assert len(rows) == 80 and len(external) == 20
    assert report["split_counts"]["test"] == 4
    assert report["dataset_cohort_normalization"]["method"] == "grouped_integer_optimization"
    assert report["dataset_cohort_normalization"]["integer_solution_validated"]
    assert report["dataset_cohort_normalization"]["optimality_proven"]
    assert validate_dataset(rows)["valid"]


def test_runtime_giant_component_refuses_intrinsically_impossible_partition():
    original = [record(i) for i in range(40)]
    for row in original:
        row["group_id"] = "one-giant-family"
    with pytest.raises(ValueError, match="No nonempty exact-5%-test cohort"):
        finalize_runtime_split(original)


def test_runtime_full_cohort_fast_path_retains_standard_report_keys():
    original = [record(i) for i in range(100)]
    rows, external, report = finalize_runtime_split(original)
    assert len(rows) == 100 and not external
    assert "distributions" in report and "split_counts" in report
    assert report["dataset_cohort_normalization"]["method"] == "full_cohort_exact_split"


def test_runtime_allocation_is_globally_optimal_for_small_group_sets():
    generator = random.Random(309)
    for _ in range(35):
        sizes = [generator.randint(1, 12) for _ in range(generator.randint(3, 7))]
        forced = {index for index in range(len(sizes)) if generator.random() < .25}
        # Each state is (test rows, non-test rows, official retained rows).
        possible = {(0, 0, 0)}
        for index, size in enumerate(sizes):
            next_states = set(possible)
            next_states |= {(test + size, non_test, official + (size if index in forced else 0))
                            for test, non_test, official in possible}
            if index not in forced:
                next_states |= {(test, non_test + size, official) for test, non_test, official in possible}
            possible = next_states
        valid = [(20 * test, official) for test, non_test, official in possible if test > 0 and non_test == 19 * test]
        components = [{"size": size} for size in sizes]
        if not valid:
            with pytest.raises(ValueError, match="No nonempty exact-5%-test cohort"):
                _maximum_runtime_allocation(components, forced)
        else:
            test, non_test, report = _maximum_runtime_allocation(components, forced)
            retained = sum(sizes[index] for index in test | non_test)
            official = sum(sizes[index] for index in test & forced)
            assert (retained, official) == max(valid)
            assert report["integer_solution_validated"]
