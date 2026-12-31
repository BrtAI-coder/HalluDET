import copy
import json

import pytest

from rag.dataset import validate_record
from rag.source_adapters import NeedsReview, UnsupportedSource, convert, convert_many


STAMP = "2026-12-06T19:00:00Z"


def atif(**updates):
    # Field names/provenance structure are from the publisher's live /rows schema.
    row = {"id": "wiki:train:2941128:1:1:ks", "claim": "Tablet eskidir.",
           "evidence": "Tablet eski bir döneme aittir.", "label": "supported",
           "spans": [{"start": 0, "end": 6, "role": "support"}],
           "atoms": [{"text": "Tablet eskidir.", "label": "supported", "spans": [[0, 6]]}],
           "phenomena": ["contrastive_evidence"], "source": "wikipedia_tr+edit",
           "domain": "encyclopedia", "license": "CC-BY-SA-4.0", "split": "train",
           "meta": json.dumps({"article_id": "2941128", "edited_evidence": True,
                               "passage_key": "2941128:1:1", "title": "İnandıktepe"}), "_row_index": 0}
    row.update(updates)
    return row


def test_atif_preserves_silver_and_edited_source_without_fabricating_real_web_evidence():
    raw = atif()
    original = copy.deepcopy(raw)
    row = convert("atif", raw, retrieved_at=STAMP, source_revision="abc")
    assert validate_record(row) is row
    assert row["answer"] == row["claims"][0]["text"]
    assert row["claims"][0]["end"] == len(row["answer"])
    assert row["metadata"]["label_quality"] == "synthetic_silver"
    assert row["metadata"]["edited_evidence"]
    assert row["metadata"]["world_fact_eligible"] is False
    assert row["evidence"][0]["url"].endswith("/viewer/default/train?row=0")
    assert row["evidence"][0]["published_at"] is None
    assert raw == original


def test_partial_claim_expands_only_explicit_atoms_not_guessed_parent_label():
    raw = atif(label="partial", claim="Tablet eski ve kırmızıdır.", atoms=[
        {"text": "Tablet eskidir.", "label": "supported", "spans": [[0, 6]]},
        {"text": "Tablet kırmızıdır.", "label": "unsupported", "spans": []}])
    with pytest.raises(NeedsReview, match="atom expansion"):
        convert("atif", raw, retrieved_at=STAMP)
    rows = convert_many("atif", raw, retrieved_at=STAMP)
    assert [r["claims"][0]["label"] for r in rows] == ["support", "unknown"]
    assert rows[0]["group_id"] == rows[1]["group_id"]
    assert rows[0]["metadata"]["original_claim_id"] == rows[1]["metadata"]["original_claim_id"]
    assert rows[0]["id"] != rows[1]["id"]


def test_partial_without_atomic_labels_requires_review():
    with pytest.raises(NeedsReview, match="Unmapped"):
        convert("atif", atif(label="partial", atoms=[]), retrieved_at=STAMP)


def test_official_heldout_is_marked_ineligible_for_training():
    row = convert("atif", atif(split="test_numstat"), retrieved_at=STAMP)
    assert row["metadata"]["original_split"] == "test_numstat"
    assert row["metadata"]["training_eligible"] is False


def test_vitaminc_counterfactual_case_and_fever_lineage_are_preserved():
    raw = {"unique_id": "case_1", "case_id": "case", "wiki_revision_id": "925488060",
           "label": "REFUTES", "claim": "The count is two.", "evidence": "The count is three.",
           "page": "Count", "revision_type": "real", "FEVER_id": "18", "_split": "train"}
    row = convert("tals/vitaminc", raw, retrieved_at=STAMP)
    assert row["claims"][0]["label"] == "contradiction"
    assert row["group_id"] == "vitaminc:case:case"
    assert row["metadata"]["translation_group_id"] == "fever:18"
    assert "oldid=925488060" in row["evidence"][0]["url"]
    assert row["evidence"][0]["source_id"] == "wikipedia:en:Count"


def test_vitaminc_synthetic_evidence_has_dataset_provenance_not_a_fake_wikipedia_revision():
    raw = {"unique_id": "case_1", "case_id": "case", "wiki_revision_id": "925488060",
           "label": "SUPPORTS", "claim": "Claim.", "evidence": "Evidence.",
           "page": "Count", "revision_type": "synthetic", "FEVER_id": "", "_row_index": 1}
    row = convert("vitaminc", raw, retrieved_at=STAMP)
    assert row["evidence"][0]["url_kind"] == "dataset_snapshot_locator"
    assert "huggingface.co" in row["evidence"][0]["url"]


@pytest.mark.parametrize("published,expected", [("Supports", "support"), ("Refutes", "contradiction"), ("Neutral", "unknown")])
def test_healthver_three_explicit_relations(published, expected):
    raw = {"id": "2868", "evidence": "A scientific statement.", "claim": "A health claim.",
           "label": published, "topic_ip": "28", "question": "A question?", "_split": "train",
           "_source_file_url": "https://raw.githubusercontent.com/sarrouti/HealthVer/master/data/healthver_train.csv"}
    row = convert("healthver", raw, retrieved_at=STAMP)
    assert row["claims"][0]["label"] == expected
    assert row["metadata"]["label_quality"] == "human"
    assert row["question"] == raw["question"]
    assert row["evidence"][0]["url_kind"] == "dataset_snapshot_locator"


def test_fever_needs_actual_evidence_resolution_and_does_not_use_claim_as_evidence():
    raw = {"id": 62037, "label": "SUPPORTS", "claim": "An actor acted.",
           "evidence": [[[1, 1, "Actor", 0]]]}
    with pytest.raises(NeedsReview, match="Wikipedia dump"):
        convert("fever", raw, retrieved_at=STAMP)
    raw["_resolved_evidence"] = [{"id": "Actor:0", "page": "Actor", "text": "The person was an actor.",
                                   "url": "https://en.wikipedia.org/wiki/Actor"}]
    row = convert("fever", raw, retrieved_at=STAMP)
    assert row["evidence"][0]["text"] != row["answer"]
    assert row["metadata"]["translation_group_id"] == "fever:62037"


def test_blind_test_is_not_invented_unknown():
    with pytest.raises(NeedsReview, match="blind test"):
        convert("fever", {"id": 1, "claim": "Claim."}, retrieved_at=STAMP)
    with pytest.raises(NeedsReview, match="blind test"):
        convert("scifact", {"id": 1, "claim": "Claim."}, retrieved_at=STAMP)


def test_scifact_requires_corpus_and_preserves_full_abstract():
    raw = {"id": 263, "claim": "A scientific claim.",
           "evidence": {"11328820": [{"sentences": [1], "label": "CONTRADICT"}]},
           "cited_doc_ids": [11328820]}
    with pytest.raises(NeedsReview, match="not resolved"):
        convert("scifact", raw, retrieved_at=STAMP)
    raw["_corpus"] = {"11328820": {"title": "A study", "abstract": ["Background.", "Result contradicts claim."]}}
    row = convert("scifact", raw, retrieved_at=STAMP)
    assert row["claims"][0]["label"] == "contradiction"
    assert row["evidence"][0]["text"] == "Background. Result contradicts claim."
    assert row["metadata"]["original_rationales"] == raw["evidence"]
    assert row["evidence"][0]["url_kind"] == "dataset_archive_document_locator"


def test_noinfo_keeps_absence_of_evidence_separate_from_contradiction():
    row = convert("fever", {"id": 2, "claim": "Claim.", "label": "NOT ENOUGH INFO", "evidence": []}, retrieved_at=STAMP)
    assert row["claims"][0]["label"] == "unknown" and row["evidence"] == []


@pytest.mark.parametrize("source", ["ragtruth_tr", "ragbench", "x-fact", "fctr", "facturk", "tr-factbench", "regulation_retrieval"])
def test_binary_or_world_verdicts_are_not_silently_coerced(source):
    if source in ("x-fact", "fctr", "facturk"):
        row = convert(source, {"label": "false", "claim": "Claim.", "evidence": "Text."}, retrieved_at=STAMP)
        assert row["claims"][0]["label"] == "unknown" and not row["evidence"]
        assert row["metadata"]["evidence_withheld"] is True
        assert row["metadata"]["label_quality"] == "constructed_abstention"
        return
    with pytest.raises(NeedsReview):
        convert(source, {"label": "false", "claim": "Claim.", "evidence": "Text."}, retrieved_at=STAMP)


def test_unknown_source_cannot_enter_dataset():
    with pytest.raises(UnsupportedSource):
        convert("unverified-source", {}, retrieved_at=STAMP)
