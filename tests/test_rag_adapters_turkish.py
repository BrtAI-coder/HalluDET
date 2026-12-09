import pytest

from rag.adapters_turkish import convert_many
from rag.dataset import validate_record
from rag.source_adapters import NeedsReview


STAMP = "2026-12-08T12:00:00Z"


def convert(source, raw):
    rows = convert_many(source, raw, retrieved_at=STAMP, source_revision="a" * 40)
    for row in rows:
        validate_record(row)
    return rows


def test_ragtruth_clean_and_unsupported_sentences_keep_partial_supervision():
    answer = "Duru projesi başladı. Proje 50 köprü tamamladı."
    start = answer.index("50")
    raw = {"prompt": "Duru projesi başladı ve 5 köprü tamamladı.", "answer": answer,
           "labels": [{"start": start, "end": start + 2, "label": "Evident Baseless Info"}],
           "split": "train", "task_type": "Summary", "language": "tr"}
    rows = convert("ragtruth_tr", raw)
    assert len(rows) == 2
    assert rows[0]["claims"][0]["allowed_labels"] == ["support"]
    assert rows[1]["claims"][0]["allowed_labels"] == ["contradiction", "unknown"]
    assert rows[1]["metadata"]["relation_label_complete"] is False
    assert rows[1]["evidence"][0]["text"] == raw["prompt"]
    assert rows[0]["group_id"] == rows[1]["group_id"]
    assert rows[1]["metadata"]["original_answer_span"] == [22, len(answer)]


def test_ragtruth_explicit_conflict_is_not_inferred_from_generic_hallucination():
    raw = {"prompt": "The bridge is open.", "answer": "The bridge is closed.",
           "labels": [{"start": 14, "end": 20, "label": "Subtle Conflict"}], "split": "train"}
    row = convert("ragtruth_tr", raw)[0]
    assert row["claims"][0]["label"] == "contradiction"
    assert row["claims"][0]["allowed_labels"] == ["contradiction"]


def test_ragtruth_rejects_missing_or_invalid_translated_spans():
    raw = {"prompt": "Reference", "answer": "Claim"}
    with pytest.raises(NeedsReview, match="published labels"):
        convert("ragtruth_tr", raw)
    with pytest.raises(NeedsReview, match="outside"):
        convert("ragtruth_tr", dict(raw, labels=[{"start": 0, "end": 200, "label": "Hallucination"}]))


def test_ragtruth_does_not_split_decimal_number():
    raw = {"prompt": "The value is 12.5.", "answer": "The value is 12.5. Another sentence.", "labels": []}
    assert [r["answer"] for r in convert("ragtruth_tr", raw)] == ["The value is 12.5.", "Another sentence."]


def test_ragtruth_original_test_column_overrides_hf_single_train_shard():
    raw = {"prompt": "Reference", "answer": "Claim", "labels": [], "split": "test", "_split": "train"}
    row = convert("ragtruth_tr", raw)[0]
    assert row["metadata"]["original_split"] == "test"
    assert row["metadata"]["training_eligible"] is False


def test_ragtruth_alignment_source_groups_separately_translated_contexts():
    first = convert("ragtruth_tr", {"prompt": "Aynı kaynağın ilk çevirisi.", "answer": "İlk cevap.",
                                     "labels": [], "_source_group_id": "source-7"})[0]
    second = convert("ragtruth_tr", {"prompt": "Aynı kaynağın farklı çevirisi.", "answer": "İkinci cevap.",
                                      "labels": [], "_source_group_id": "source-7"})[0]
    assert first["group_id"] == second["group_id"]
    assert first["metadata"]["document_family_id"] == second["metadata"]["document_family_id"]
    assert first["metadata"]["translation_group_id"] == second["metadata"]["translation_group_id"]
    assert first["metadata"]["grouping_quality"] == "original_source_id"


@pytest.mark.parametrize("source,raw", [
    ("fctr", {"claim_id": "123", "claim": "Örnek iddia.", "evidence": "Açıklama", "label": "yanlış"}),
    ("facturk", {"report_id": "abc", "claim": "Örnek iddia.", "content": "Rapor", "normalised_rating": "False"}),
    ("x_fact", {"claim": "An original claim.", "language": "en", "evidence_1": "Snippet", "label": "false"}),
])
def test_world_verdict_sources_are_explicit_evidence_withheld_abstention(source, raw):
    row = convert(source, raw)[0]
    assert row["evidence"] == []
    assert row["claims"][0]["label"] == "unknown"
    assert row["claims"][0]["allowed_labels"] == ["unknown"]
    assert row["metadata"]["label_quality"] == "constructed_abstention"
    assert row["metadata"]["evidence_withheld"] is True
    assert row["metadata"]["original_world_verdict"] in ("yanlış", "False", "false")
    assert row["metadata"]["reference_available"] is True


def test_xfact_language_and_official_test_preserved():
    row = convert("x_fact", {"claim": "Ein Beispiel.", "language": "de", "label": "true", "_split": "test"})[0]
    assert row["language"] == "de"
    assert row["metadata"]["original_split"] == "test"
    assert row["metadata"]["training_eligible"] is False
    assert row["claims"][0]["label"] == "unknown"  # No evidence, even for world true.


def test_factcheck_url_group_crosses_dataset_boundaries():
    url = "https://teyit.org/analiz/example#details"
    first = convert("fctr", {"claim_id": "f1", "claim": "İddia", "url": url})[0]
    second = convert("facturk", {"report_id": "r1", "claim": "İddia", "url": url})[0]
    assert first["metadata"]["document_family_id"] == second["metadata"]["document_family_id"]


@pytest.mark.parametrize("label,expected", [
    ("supported", ["support"]), ("contradicted", ["contradiction"]),
    ("unverifiable", ["unknown"]), ("partially_supported", ["contradiction", "unknown"]),
])
def test_factbench_uses_actual_four_label_semantics(label, expected):
    raw = {"example_id": "finance_batch04_0362", "context_id": "finance_context_0073",
           "context": "Şirket A pay fiyatı 70, Şirket B pay fiyatı 56 TL.",
           "question": "Fiyatlar?", "claim": "Her iki şirketin fiyatı 70 TL.",
           "gold_label": label, "domain": "finance", "_split": "train"}
    row = convert("tr_factbench", raw)[0]
    assert row["claims"][0]["allowed_labels"] == expected
    assert row["metadata"]["original_context_id"] == "finance_context_0073"
    assert row["evidence"][0]["text"] == raw["context"]
    assert row["question"] == "Fiyatlar?"


def test_factbench_rejects_invented_binary_label_mapping():
    raw = {"id": "1", "context": "Source", "claim": "Claim", "gold_label": "false"}
    with pytest.raises(NeedsReview, match="four-class"):
        convert("tr_factbench", raw)


def test_halluverse_qa_reference_and_edited_pair_are_distinct_but_grouped():
    raw = {"Question": "Örnek başkent?", "QuestionId": "odql_4910", "Answer": "Başkent A.",
           "edited_answer": "Başkent B.", "label": "entity", "_language": "tr", "_split": "train"}
    positive, edited = convert("halluverse_m3", raw)
    assert positive["claims"][0]["allowed_labels"] == ["support"]
    assert edited["claims"][0]["allowed_labels"] == ["contradiction", "unknown"]
    assert positive["id"] != edited["id"] and positive["group_id"] == edited["group_id"]
    assert edited["evidence"][0]["text"] == "Başkent A."
    assert not edited["metadata"]["world_fact_eligible"]
    other = convert("halluverse_m3", dict(raw, _language="en"))[0]
    assert other["id"] != positive["id"]
    assert other["metadata"]["translation_group_id"] == positive["metadata"]["translation_group_id"]


def test_halluverse_summary_schema_and_language_from_published_filename():
    raw = {"id": "train_10562", "summary": "Person2 dislikes the new job.",
           "edited_summary": "Person2 goes to the new job and dislikes it.", "label": "sentence",
           "_source_file_url": "https://huggingface.co/datasets/sabdalja/HalluVerse-M3/resolve/main/FINAL_DATASET/summarization/summ_en.xlsx"}
    rows = convert("halluverse_m3", raw)
    assert len(rows) == 2 and all(row["language"] == "en" for row in rows)
    assert rows[1]["metadata"]["original_task"] == "summary"


def test_halluverse_grammar_zero_is_not_a_correct_label():
    raw = {"QuestionId": "id", "Answer": "Reference", "edited_answer": "Invalid text", "label": 0}
    with pytest.raises(NeedsReview, match="discarded/grammar"):
        convert("halluverse_m3", raw)


@pytest.mark.parametrize("label", [0, 0.0, "0", "0.0", "0.00"])
def test_halluverse_excel_numeric_zero_variants_remain_discarded(label):
    raw = {"QuestionId": "id", "Answer": "Reference", "edited_answer": "Invalid text", "label": label}
    with pytest.raises(NeedsReview, match="discarded/grammar"):
        convert("halluverse_m3", raw)


def test_halluverse_published_hindi_capital_edited_answer_header():
    raw = {"Question": "सवाल?", "QuestionId": "question-7", "Answer": "मूल उत्तर।",
           "Edited_Answer": "बदला हुआ उत्तर।", "label": "entity",
           "_source_file_url": "https://huggingface.co/datasets/sabdalja/HalluVerse-M3/resolve/main/FINAL_DATASET/QA/QA_hi.xlsx"}
    before = dict(raw)
    rows = convert("halluverse_m3", raw)
    assert len(rows) == 2 and rows[1]["answer"] == raw["Edited_Answer"]
    assert all(row["language"] == "hi" for row in rows)
    assert rows[1]["claims"][0]["allowed_labels"] == ["contradiction", "unknown"]
    assert raw == before


def test_halluverse_trailing_label_only_excel_rows_are_not_fabricated_examples():
    raw = {"id": None, "summary": None, "edited_summary": None, "label": "entity"}
    with pytest.raises(NeedsReview, match="label-only spreadsheet row"):
        convert("halluverse_m3", raw)


def test_no_input_mutation_and_missing_claim_has_explicit_review_error():
    raw = {"claim": "An original claim", "language": "en", "label": "false"}
    original = dict(raw)
    convert("x_fact", raw)
    assert raw == original
    with pytest.raises(NeedsReview, match="Missing source text"):
        convert("facturk", {"report_id": "r", "content": "Article but no claim or title"})
