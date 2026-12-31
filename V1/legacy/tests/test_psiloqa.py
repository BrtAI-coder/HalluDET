from collections import Counter

import pytest

from prepare_psiloqa import normalize, partition, write_csv


def source_rows():
    return [dict(id=f"{lang}-{source}-{j}", lang=lang, wiki_url=f"https://{lang}.wikipedia.org/wiki/{source}",
                 wiki_title=str(source), llm_checkpoint="generator", question=f"{lang} q{source}-{j}",
                 llm_answer="model answer", labels=[] if j == 0 else [[0, 5]], source_split="train",
                 complexity="easy", wiki_passage="reference, not a model input", golden_answer="gold")
            for lang in ("en", "de", "fr", "ar") for source in range(10) for j in range(3)]


def test_full_dataset_grouped_split_is_exact_reproducible_and_keeps_every_record(tmp_path):
    rows = normalize(source_rows())
    train, test = partition(rows)
    assert len(train) == 108 and len(test) == 12
    assert set(r["group_id"] for r in train).isdisjoint(r["group_id"] for r in test)
    assert set(r["source_id"] for r in train).isdisjoint(r["source_id"] for r in test)
    assert set(r["question"] for r in train).isdisjoint(r["question"] for r in test)
    assert Counter(r["language"] for r in test) == dict.fromkeys(("en", "de", "fr", "ar"), 3)
    assert (train, test) == partition(rows)
    assert len({r["id"] for r in train + test}) == len(rows)
    assert all(r["split"] == "train" for r in train)
    assert all(r["split"] == "test" for r in test)
    assert all("context" not in r and "golden_answer" not in r for r in train + test)
    write_csv(tmp_path / "train.csv", train)


def test_same_question_connects_different_source_groups():
    raw = source_rows()
    raw[3]["question"] = raw[0]["question"]
    rows = normalize(raw)
    assert rows[0]["group_id"] == rows[3]["group_id"]


def test_binary_labels_come_from_annotation_ranges_and_invalid_spans_fail():
    raw = source_rows()
    rows = normalize(raw)
    assert [row["label"] for row in rows[:3]] == [0, 1, 1]
    assert rows[1]["char_spans"] == [{"start": 0, "end": 5, "label": 1}]
    raw[0]["labels"] = [[0, 9999]]
    with pytest.raises(ValueError, match="annotations"):
        normalize(raw)
