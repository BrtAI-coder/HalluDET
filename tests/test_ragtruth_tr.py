import pytest

from prepare_ragtruth_tr import ragtruth_tr_record


def sample(**overrides):
    answer = "Türkiye'nin başkenti İstanbul'dur."
    start = answer.index("İstanbul")
    return {"prompt": "Kaynak: Türkiye'nin başkenti Ankara'dır.\nSoru: Başkent neresi?",
            "answer": answer, "labels": [{"start": start, "end": start + len("İstanbul"),
                                           "label": "Evident Conflict"}],
            "split": "test", "task_type": "QA", "dataset": "ragtruth", "language": "tr", **overrides}


def test_turkish_offsets_context_and_original_split_are_preserved():
    raw = sample()
    row = ragtruth_tr_record(raw, 42)
    assert row["question"] == raw["prompt"]
    assert row["answer"] == raw["answer"]
    assert row["source_split"] == "test"
    assert row["language"] == "tr" and row["dataset"] == "RAGTruth-TR"
    assert row["metadata"]["requires_source_context"] is True
    span, = row["char_spans"]
    assert row["answer"][span["start"]:span["end"]] == "İstanbul"
    assert row["answer_label"] == 1 and row["annotations_complete"] is True


def test_six_answers_share_a_source_group_and_ids_are_stable():
    rows = [ragtruth_tr_record(sample(answer=f"Ankara {i}", labels=[]), i) for i in range(6)]
    assert len({row["source_id"] for row in rows}) == 1
    assert len({row["id"] for row in rows}) == 6
    assert rows[0] == ragtruth_tr_record(sample(answer="Ankara 0", labels=[]), 0)


def test_independently_translated_prompts_use_original_source_groups():
    rows = [ragtruth_tr_record(sample(prompt=f"Aynı kaynağın farklı çevirisi {i}",
                                     _original_source_id="15592", _original_response_id=str(i),
                                     _original_model="generator", _original_span_count=1), i)
            for i in range(6)]
    assert {row["source_id"] for row in rows} == {"ragtruth:15592"}
    assert rows[0]["metadata"]["model_id"] == "generator"


def test_lost_translation_annotations_are_rejected_even_if_result_looks_clean():
    with pytest.raises(ValueError, match="span count differs"):
        ragtruth_tr_record(sample(labels=[], _original_span_count=1), 0)


def test_explicit_clean_annotation_is_negative_with_complete_token_coverage():
    row = ragtruth_tr_record(sample(labels=[]), 0)
    assert row["char_spans"] == [] and row["answer_label"] == 0
    assert row["annotations_complete"] is True


@pytest.mark.parametrize("labels", [None, "[]", [{}], [None],
    [{"start": False, "end": 3, "label": "Conflict"}],
    [{"start": -1, "end": 3, "label": "Conflict"}],
    [{"start": 0, "end": 100, "label": "Conflict"}],
    [{"start": 0, "end": 0, "label": "Conflict"}],
    [{"start": 0, "end": 1, "label": ""}],
    [{"start": 11, "end": 12, "label": "Conflict"}],
])
def test_invalid_annotations_are_never_silently_clean(labels):
    with pytest.raises(ValueError):
        ragtruth_tr_record(sample(labels=labels), 0)


@pytest.mark.parametrize("field,value", [("answer", "[HAL]Ankara[/HAL]"),
    ("prompt", "<HAL>Kaynak</HAL>"), ("task_type", "unknown"), ("split", "validation"),
    ("language", "en"), ("prompt", " "), ("answer", "")])
def test_input_artifacts_and_unknown_schema_are_rejected(field, value):
    with pytest.raises(ValueError):
        ragtruth_tr_record(sample(**{field: value}), 0)


def test_overlapping_binary_spans_are_unioned_and_native_types_retained():
    labels = [{"start": 0, "end": 5, "label": "Evident Conflict"},
              {"start": 3, "end": 8, "label": "Evident Baseless Info"}]
    row = ragtruth_tr_record(sample(labels=labels), 0)
    assert row["char_spans"] == [{"start": 0, "end": 8, "label": 1}]
    assert row["metadata"]["native_labels"] == labels
