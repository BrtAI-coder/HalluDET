import json

import pytest

from prepare_encoder_data import parse_hal, align_tag_spans, psiloqa_record, soft_segments, tokenhd_record


def psilo(markup="The capital is [HAL]Paris[/HAL].", answer="The capital is Paris."):
    return {"id": "p1", "annotated_span": markup, "llm_answer": answer, "question": "Capital?",
            "labels": [[15, 20]], "lang": "en", "wiki_url": "https://en.wikipedia.org/wiki/Example",
            "llm_checkpoint": "generator", "wiki_title": "Example"}


def tokenhd(weights=(.1, .8), ids=(1, 2)):
    return {"problem": "p", "raw_answer": "abcd", "correctness": 1, "domain": "code",
            "token_ids": list(ids), "token_weights": list(weights)}


def test_hal_removed_before_offsets_and_multiple_spans_are_preserved():
    text, spans = parse_hal("[HAL]wrong[/HAL] correct [HAL]bad[/HAL]")
    assert text == "wrong correct bad"
    assert spans == [{"start": 0, "end": 5, "label": 1}, {"start": 14, "end": 17, "label": 1}]
    row = psiloqa_record(psilo(), "train")
    assert row["answer"] == "The capital is Paris."
    assert row["answer_label"] == 1 and row["annotations_complete"]
    assert row["answer"][row["char_spans"][0]["start"]:row["char_spans"][0]["end"]] == "Paris"
    assert "[HAL]" not in row["answer"]


@pytest.mark.parametrize("markup", ["[/HAL]bad", "[HAL]bad", "[HAL][/HAL]", "[HAL][HAL]bad[/HAL][/HAL]"])
def test_malformed_hal_is_never_silently_negative(markup):
    with pytest.raises(ValueError):
        parse_hal(markup)


def test_whitespace_only_edits_are_mapped_to_original_answer():
    raw = psilo("The capital is [HAL]Paris[/HAL].", "The  capital\nis Paris.")
    row = psiloqa_record(raw, "validation")
    assert row["metadata"]["annotation_alignment"] == "whitespace_aligned"
    span = row["char_spans"][0]
    assert row["answer"][span["start"]:span["end"]] == "Paris"
    assert row["annotations_complete"] is True


def test_annotator_content_rewrite_refused_for_global_training():
    raw = psilo("The answer is [HAL]Paris[/HAL].", "The capital is Paris.")
    with pytest.raises(ValueError, match="rewrites"):
        psiloqa_record(raw, "test")


def test_soft_token_targets_survive_duplicate_unicode_offsets():
    segments = soft_segments([(0, 1), (0, 1), (1, 3), (3, 4)], [.2, .8, 0., 0.])
    assert segments == [{"start": 0, "end": 1, "label": .5}, {"start": 1, "end": 4, "label": 0.}]


def test_tokenhd_soft_supervision_independent_of_final_correctness():
    row = tokenhd_record(tokenhd(), {"input_ids": [1, 2], "offset_mapping": [(0, 2), (2, 4)]}, 7)
    assert row["answer_label"] == 1
    assert row["token_char_labels"][0]["label"] == pytest.approx(.1)
    assert row["token_char_labels"][1]["label"] == pytest.approx(.8)
    assert row["metadata"]["native_final_answer_label"] == 0
    assert row["metadata"]["disagrees_with_final_correctness"] is True
    assert row["annotations_complete"]


def test_tokenhd_native_prefix_never_labels_uncovered_tail_negative():
    row = tokenhd_record(tokenhd(weights=(.8,), ids=(1,)),
                         {"input_ids": [1, 2], "offset_mapping": [(0, 2), (2, 4)]}, 0)
    assert row["annotations_complete"] is False
    assert row["token_char_labels"] == [{"start": 0, "end": 2, "label": .8}]
    assert row["metadata"]["annotation_alignment"] == "native_prefix_only"


def test_tokenhd_native_mismatch_is_rejected_without_inventing_any_labels():
    with pytest.raises(ValueError, match="do not align"):
        tokenhd_record(tokenhd(), {"input_ids": [3, 4], "offset_mapping": [(0, 2), (2, 4)]}, 0)


def test_tokenhd_clean_prefix_cannot_establish_full_answer_cleanliness():
    with pytest.raises(ValueError, match="unannotated answer tail"):
        tokenhd_record(tokenhd(weights=(.1,), ids=(1,)),
                       {"input_ids": [1, 2], "offset_mapping": [(0, 2), (2, 4)]}, 0)


@pytest.mark.parametrize("weights", [(float("nan"), .1), (-.1, .2), (1.1, .2), (.1,)])
def test_invalid_native_soft_targets_rejected(weights):
    with pytest.raises(ValueError):
        tokenhd_record(tokenhd(weights=weights), {"input_ids": [1, 2], "offset_mapping": [(0, 2), (2, 4)]}, 0)
