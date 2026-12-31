import io
import json
import tarfile

import pytest

from rag.adapters_global import convert_many, iter_source
from rag.dataset import validate_record
from rag.source_adapters import NeedsReview
from rag.source_catalog import SOURCE_OVERRIDES, RAGBENCH_CONFIGS


NOW = "2026-12-08T12:00:00Z"


def convert(source, raw):
    rows = convert_many(source, dict(raw, _split=raw.get("_split", "train")), retrieved_at=NOW, source_revision="fixture")
    for row in rows:
        validate_record(row)
    return rows


def test_fever_published_text_keeps_original_identity_and_snapshot():
    row = convert("fever", {"id": "processed-id", "original_id": 123,
        "claim": "Ada wrote a book.", "label": "SUPPORTS",
        "evidence": [["Ada", "2", "Ada wrote a book in 1840."]]})[0]
    assert row["id"] == "fever:123"
    assert row["claims"][0]["label"] == "support"
    assert row["evidence"][0]["text"] == "Ada wrote a book in 1840."
    assert row["evidence"][0]["url_kind"] == "published_2017_fever_snapshot"
    assert row["metadata"]["translation_group_id"] == "fever:123"
    assert row["metadata"]["processing_provider"] == "copenlu/fever_gold_evidence"


def test_fever_nei_does_not_invent_evidence():
    row = convert("fever", {"id": 12, "claim": "An unverifiable claim", "label": "NOT ENOUGH INFO", "evidence": []})[0]
    assert row["claims"][0]["label"] == "unknown" and row["evidence"] == []
    with pytest.raises(NeedsReview):
        convert("fever", {"id": 13, "claim": "Missing source", "label": "SUPPORTS", "evidence": []})


@pytest.mark.parametrize("label,expected", [(0,"support"),(1,"contradiction"),(2,"unknown")])
def test_feverous_numeric_mapping_and_table_context(label, expected):
    row = convert("feverous", {"id": 7, "claim": "Enrollment was 100.", "label": label,
        "evidence": "School [ROW] Enrollment | 200 [SEP] Founded in 1951.", "challenge": "Numerical Reasoning"})[0]
    assert row["claims"][0]["label"] == expected
    assert "[ROW] Enrollment | 200" in row["evidence"][0]["text"]
    assert row["metadata"]["table_context_preserved"]


def ragbench_fixture():
    return {"id": "finqa_1", "question": "What happened?", "response": "The firm grew. Its debt vanished.",
        "documents": ["The firm grew in 2024. Debt remained."],
        "response_sentences": [["a", "The firm grew."],["b", "Its debt vanished."]],
        "sentence_support_information": [{"response_sentence_key": "a.", "fully_supported": True,
                                          "explanation": "SECRET JUDGE RATIONALE"},
                                         {"response_sentence_key": "b.", "fully_supported": False}],
        "unsupported_response_sentence_keys": ["b."], "adherence_score": False,
        "overall_supported_explanation": "SECRET GOLD DECISION", "_source_config": "finqa"}


def test_ragbench_partial_labels_do_not_invent_contradiction_or_feed_judge_text():
    rows = convert("ragbench", ragbench_fixture())
    assert len(rows) == 2
    assert rows[0]["claims"][0]["allowed_labels"] == ["support"]
    assert rows[1]["claims"][0]["allowed_labels"] == ["contradiction", "unknown"]
    assert rows[1]["metadata"]["label_quality"] == "partial_labels"
    assert rows[0]["group_id"] == rows[1]["group_id"]
    assert all("SECRET" not in evidence["text"] for row in rows for evidence in row["evidence"])
    assert all(row["metadata"]["domain"] == "finqa" for row in rows)


def test_ragbench_null_support_uses_explicit_adherence_without_guessing_missing_labels():
    raw = ragbench_fixture()
    raw["response_sentences"] = [["a", "The firm grew."]]
    raw["sentence_support_information"][0]["fully_supported"] = None
    raw["adherence_score"] = True
    assert convert("ragbench", raw)[0]["claims"][0]["label"] == "support"
    raw["adherence_score"] = None
    with pytest.raises(NeedsReview):
        convert("ragbench", raw)


def averitec_fixture(label="Refuted"):
    return {"claim": "A station opened in 1990.", "label": label,
            "justification": "GOLD VERDICT SHOULD NOT ENTER EVIDENCE",
            "fact_checking_article": "https://factchecker.example/verdict",
            "questions": [{"question": "When did the station open?", "answers": [
                {"answer": "1980", "answer_type": "Extractive", "source_url": "https://station.example/history",
                 "cached_source_url": "https://web.archive.org/web/20200101/https://station.example/history"}]}]}


def test_averitec_qa_sources_and_no_verdict_article_leakage():
    row = convert("averitec", averitec_fixture())[0]
    assert row["claims"][0]["label"] == "contradiction"
    text = row["evidence"][0]["text"]
    assert "When did the station open?" in text and "1980" in text
    assert "GOLD VERDICT" not in text and "factchecker.example" not in row["evidence"][0]["url"]
    assert row["evidence"][0]["url"].startswith("https://web.archive.org/")


def test_averitec_conflict_subtype_is_preserved():
    row = convert("averitec", averitec_fixture("Conflicting Evidence/Cherrypicking"))[0]
    assert row["claims"][0]["label"] == "unknown" and row["metadata"]["evidence_conflict"]


def test_climate_uses_pair_labels_and_keeps_official_test():
    rows = convert("climate_fever", {"claim_id": "c4", "claim": "The climate is changing.", "claim_label": 3,
        "_split": "test", "evidences": [{"evidence_id":"Earth:2", "evidence_label": label,
            "article":"Earth", "evidence":f"Evidence sentence {label}", "votes":[]} for label in (0,1,2)]})
    assert [row["claims"][0]["label"] for row in rows] == ["support", "contradiction", "unknown"]
    assert len({row["group_id"] for row in rows}) == 1
    assert all(row["metadata"]["training_eligible"] is False for row in rows)
    assert all(row["metadata"]["original_claim_label"] == 3 for row in rows)


def test_regulation_relevance_is_not_a_truth_label():
    row = convert("regulation_retrieval", {"query-id":"q1", "corpus-id":"d1", "score":1,
        "_query":{"_id":"q1","text":"KDV oranı hangi durumlarda değişir?"},
        "_document":{"_id":"d1","text":"Original Turkish legal ruling text."}})[0]
    assert row["evidence"] == [] and row["claims"][0]["label"] == "unknown"
    assert row["metadata"]["evidence_withheld"] and row["metadata"]["training_weight"] == 0
    assert row["metadata"]["task_role"] == "evidence_pool"
    assert row["metadata"]["evidence_pool_document"]["text"] == "Original Turkish legal ruling text."
    with pytest.raises(NeedsReview):
        convert("regulation_retrieval", {"query-id":"q1", "corpus-id":"d1", "score":1})


def scifact_archive():
    memory = io.BytesIO()
    corpus = [{"doc_id": 1, "title": "Example paper", "abstract": ["The treatment reduced symptoms."]}]
    claims = [{"id":3,"claim":"Treatment reduced symptoms.","cited_doc_ids":[1],
               "evidence":{"1":[{"label":"SUPPORT","sentences":[0]}]}}]
    with tarfile.open(fileobj=memory, mode="w:gz") as archive:
        for name, rows in [("data/corpus.jsonl",corpus),("data/claims_train.jsonl",claims)]:
            content = "\n".join(json.dumps(row) for row in rows).encode()
            entry = tarfile.TarInfo(name);entry.size=len(content)
            archive.addfile(entry,io.BytesIO(content))
    return memory.getvalue()


def test_scifact_archive_stream_is_lazy_ram_only_and_resolves_original_corpus(tmp_path):
    opened = []
    def opener(url,timeout):
        opened.append(url)
        return io.BytesIO(scifact_archive())
    source = {"id":"scifact","source_splits":["train"],
              "remote":{"format":"scifact_archive","url":"https://scifact.example/release.tar.gz"}}
    iterator = iter_source(source,opener=opener)
    assert opened == [] and list(tmp_path.iterdir()) == []
    raw = next(iterator)
    row = convert_many("scifact",raw,retrieved_at=NOW,source_revision=raw["_source_revision"])[0]
    assert row["claims"][0]["label"] == "support"
    assert row["evidence"][0]["text"] == "The treatment reduced symptoms."
    assert raw["_source_revision"].startswith("sha256:")
    iterator.close()
    assert len(opened) == 1 and list(tmp_path.iterdir()) == []


def test_global_catalog_preserves_holdouts_and_all_ragbench_domains():
    assert len(SOURCE_OVERRIDES) == 7 and len(RAGBENCH_CONFIGS) == 12
    assert SOURCE_OVERRIDES["climate_fever"]["source_splits"] == ["test"]
    assert SOURCE_OVERRIDES["regulation_retrieval"]["role"] == "evidence_pool"
    assert not any("target_records" in source for source in SOURCE_OVERRIDES.values())


def test_regulation_stream_joins_real_id_fields_without_disk(monkeypatch,tmp_path):
    import rag.remote
    calls=[]
    def remote(source,**kwargs):
        path=source["remote"]["path"]
        calls.append(path)
        if path.startswith("queries/"):
            yield {"_id":"q7","text":"Örnek mevzuat sorusu"}
        elif path.startswith("corpus/"):
            yield {"_id":"d9","text":"Örnek özgün mevzuat belgesi."}
        else:
            yield {"query-id":"q7","corpus-id":"d9","score":1,"_split":"train"}
    monkeypatch.setattr(rag.remote,"iter_remote_rows",remote)
    source=dict(SOURCE_OVERRIDES["regulation_retrieval"],id="regulation_retrieval")
    raw=next(iter_source(source))
    assert raw["_query"]["text"]=="Örnek mevzuat sorusu"
    assert raw["_document"]["_id"]=="d9"
    assert len(calls)==3 and list(tmp_path.iterdir())==[]


def test_feverous_primary_lineage_join_checks_claim_and_restores_page_families(monkeypatch):
    import rag.remote
    def remote(source,**kwargs):
        if source["id"]=="feverous-original-lineage":
            yield {"id":1,"claim":"A founding date.","label":0,"evidence":[
                {"content":["Example_Person_sentence_0"],"context":[["Example_Person_title","Other_Page_header_cell_0_0_0"]]}]}
            yield {"id":2,"claim":"Original wording.","label":1,"evidence":[
                {"content":["Example_cell_0_0_0"],"context":[]}]}
        else:
            yield {"id":1,"claim":"A founding date.","label":0,"evidence":"A source passage.","_split":"train"}
            yield {"id":2,"claim":"Changed wording.","label":1,"evidence":"A different passage.","_split":"train"}
    monkeypatch.setattr(rag.remote,"iter_remote_rows",remote)
    source=dict(SOURCE_OVERRIDES["feverous"],id="feverous")
    raw=list(iter_source(source))
    assert raw[0]["_lineage"]["status"]=="matched"
    assert raw[1]["_lineage"]["status"]=="unmatched_id_or_claim"
    first=convert("feverous",raw[0])[0]
    assert first["metadata"]["document_family_ids"]==["wikipedia:en:Example Person","wikipedia:en:Other Page"]
    assert first["metadata"]["grouping_quality"]=="official_page_families"
    second=convert("feverous",raw[1])[0]
    assert second["metadata"]["grouping_quality"]=="exact_text_only"
    assert "document_family_ids" not in second["metadata"]


def test_feverous_does_not_accept_processed_label_conflicting_with_original():
    with pytest.raises(NeedsReview,match="differs from the official"):
        convert("feverous",{"id":1,"claim":"A claim.","label":0,"evidence":"A source passage.",
            "_lineage":{"status":"matched","label":1,"document_family_ids":["wikipedia:en:Source"]}})
