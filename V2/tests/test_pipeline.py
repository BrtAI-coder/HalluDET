import pytest

from web_verifier.pipeline import PipelineConfig, WebVerifier, chunk_page, combine_evidence
from web_verifier.planner import PlanningError, validate_claim_plan


class Planner:
    def __init__(self, plan=None):
        self.plan, self.query_calls = plan, []
    def extract(self, question, answer):
        return validate_claim_plan(self.plan or {"claims": [{"text": answer, "source_quotes": [{"text": answer}]}]}, answer)
    def queries(self, claim, question, round_index, **kwargs):
        self.query_calls.append((claim, question, round_index, kwargs))
        return [f"search {claim} {round_index}"]


class Search:
    def __init__(self, pages): self.pages, self.calls = pages, []
    def search(self, query, limit):
        self.calls.append(query)
        return [{"url": key} for key in self.pages][:limit]


class Reader:
    def __init__(self, pages): self.pages, self.calls = pages, []
    def read(self, url):
        self.calls.append(url)
        return {"url": url, "text": self.pages[url]}


class NLI:
    def __init__(self): self.calls = []
    def predict(self, premise, hypothesis):
        self.calls.append((premise, hypothesis))
        if "FALSE" in premise:
            return {"support": .01, "contradiction": .98, "unknown": .01}
        if "NEUTRAL" in premise:
            return {"support": .1, "contradiction": .1, "unknown": .8}
        return {"support": .98, "contradiction": .01, "unknown": .01}


def verifier(texts=(), planner=None, **kwargs):
    pages = {f"https://source{i}.example": text for i, text in enumerate(texts)}
    return WebVerifier(Search(pages), Reader(pages), NLI(), planner or Planner(), **kwargs)


def test_web_only_support_without_question_or_legacy_model():
    model = verifier(["A is true."])
    result = model.verify("", "A is true.")
    assert result["answer_verdict"] == "support"
    assert model.nli.calls == [("A is true.", "A is true.")]
    assert len(result["claims"][0]["research"]) == 1
    assert not any(key in result["claims"][0] for key in ("halludet", "features", "feature_names"))
    assert result["risk_combiner"] == "nli_threshold_baseline"
    assert all(span["label"] == "support" for span in result["span_scores"])


def test_conflicting_sources_abstain_and_continue_at_most_three_rounds():
    model = verifier(["TRUE", "FALSE", "TRUE"])
    result = model.verify("Soru", "İddia")
    assert result["answer_verdict"] == "unknown"
    assert result["claims"][0]["reason"] == "conflicting_evidence"
    assert len(model.planner.query_calls) == 3
    assert len(model.reader.calls) == 3
    assert model.planner.query_calls[1][3]["evidence"]
    assert model.planner.query_calls[1][3]["previous_queries"]


def test_no_evidence_is_unknown_and_bounded():
    model = verifier()
    result = model.verify("", "Claim")
    assert result["answer_verdict"] == "unknown" and result["claims"][0]["reason"] == "no_evidence"
    assert len(model.search.calls) == 3


def test_failed_claim_extraction_has_no_rule_fallback_or_search():
    model = verifier(["TRUE"])
    model.planner.extract = lambda *args: (_ for _ in ()).throw(PlanningError("invalid JSON"))
    result = model.verify("", "First. Second.")
    assert result["claims"] == [] and result["answer_verdict"] == "unknown"
    assert result["errors"][0]["stage"] == "claim_extraction" and not model.search.calls
    assert all(span["label"] == "unknown" for span in result["span_scores"])


@pytest.mark.parametrize("stage", ["queries", "nli", "retrieval", "reader", "search"])
def test_component_failures_are_visible_and_never_become_false_support(stage):
    model = verifier(["TRUE"])
    def fail(*args, **kwargs): raise RuntimeError("component failed")
    obj, attr = {"queries": (model.planner, "queries"), "nli": (model.nli, "predict"),
                 "retrieval": (model.retriever, "rank"), "reader": (model.reader, "read"),
                 "search": (model.search, "search")}[stage]
    setattr(obj, attr, fail)
    result = model.verify("Q", "A")
    assert result["answer_verdict"] == "unknown" and result["claims"][0]["errors"]


def test_low_maximum_score_has_explicit_threshold_reason():
    model = verifier(["ambiguous"])
    model.nli.predict = lambda *args: {"support": .61, "contradiction": .24, "unknown": .15}
    claim = model.verify("Q", "A")["claims"][0]
    assert claim["label"] == "unknown" and claim["probabilities"]["support"] == .61
    assert claim["label_reason"] == "below_decision_threshold"


def test_uncovered_factual_content_prevents_whole_answer_support():
    planner = Planner({"claims": [{"text": "A", "source_quotes": [{"text": "A"}]}]})
    result = verifier(["TRUE"], planner).verify("", "A. B.")
    assert result["claims"][0]["label"] == "support"
    assert result["uncovered_answer_text"] and result["answer_verdict"] == "unknown"


def test_non_factual_intro_does_not_count_as_uncovered_fact():
    planner = Planner({"claims": [{"text": "A", "source_quotes": [{"text": "A"}]}],
                       "non_factual_quotes": [{"text": "Merhaba!"}]})
    result = verifier(["TRUE"], planner).verify("", "Merhaba! A.")
    assert result["answer_verdict"] == "support" and not result["uncovered_answer_text"]
    assert result["span_scores"][0]["label"] == "unknown"


def test_rewritten_claims_map_to_source_quotes_and_share_subject_safely():
    planner = Planner({"claims": [
        {"text": "A was founded in 2010.", "source_quotes": [{"text": "A 2010'da kuruldu"}]},
        {"text": "A is in B.", "source_quotes": [{"text": "A"}, {"text": "B'dedir."}]}]})
    model = verifier(["evidence"], planner)
    model.nli.predict = lambda premise, claim: ({"support": .01, "contradiction": .98, "unknown": .01}
                                               if "2010" in claim else {"support": .98, "contradiction": .01, "unknown": .01})
    result = model.verify("", "A 2010'da kuruldu ve B'dedir.")
    assert result["answer_verdict"] == "contradiction"
    assert result["span_scores"][0]["label"] == "contradiction"
    assert result["span_scores"][-1]["label"] == "support"


def test_identical_syndicated_evidence_does_not_vote_multiple_times():
    model = verifier(["same evidence", "same evidence", "same evidence"])
    claim = model.verify("Q", "A")["claims"][0]
    assert len(claim["evidence"]) == 1 and len(model.nli.calls) == 1


def test_numeric_guard_preserves_original_nli_and_can_be_disabled():
    evidence = "Jupiter has an orbital period of 12 years."
    answer = "Jupiter has an orbital period of 12 days."
    result = verifier([evidence]).verify("", answer)
    item = result["claims"][0]["evidence"][0]
    assert result["answer_verdict"] == "contradiction" and item["original_nli"]["support"] == .98
    result = verifier([evidence], config=PipelineConfig(numeric_checks=False)).verify("", answer)
    assert result["answer_verdict"] == "support"


def test_nli_is_required_instead_of_pretending_to_score_without_model():
    with pytest.raises(ValueError, match="required"):
        WebVerifier(None, None, None, Planner())


def test_chunk_word_limits_and_original_offsets():
    page = {"url": "https://a.example", "text": " ".join(str(i) for i in range(450))}
    chunks = chunk_page(page)
    assert len(chunks) == 3
    for item in chunks:
        assert len(item["text"].split()) <= 200
        assert page["text"][item["page_start"]:item["page_end"]] == item["text"]


@pytest.mark.parametrize("kwargs", [{"max_rounds": 4}, {"max_rounds": 0}, {"decision_threshold": .5},
                                   {"decision_threshold": float("nan")}, {"overlap_words": 200}])
def test_invalid_research_bounds_rejected(kwargs):
    with pytest.raises(ValueError): PipelineConfig(**kwargs)


def test_page_budget_and_shared_page_cache_across_claims():
    planner = Planner({"claims": [{"text": "A", "source_quotes": [{"text": "A"}]},
                                  {"text": "B", "source_quotes": [{"text": "B"}]}]})
    model = verifier(["NEUTRAL " + str(i) for i in range(20)], planner, config=PipelineConfig(max_pages=2))
    result = model.verify("", "A B")
    assert len(model.reader.calls) == 2
    assert all(c["research"][-1]["pages_attempted"] == 2 for c in result["claims"])


def test_dense_retrieval_fuses_lexical_and_dense_candidates():
    class DenseRetriever:
        def rank(self, claim, chunks, limit):
            return [dict(item, retrieval_score=.9) for item in chunks if item["text"] == "NEUTRAL"][:limit]

    result = verifier(["A is true.", "NEUTRAL"], retriever=DenseRetriever()).verify("Q", "A is true.")
    claim = result["claims"][0]
    assert claim["label"] == "support"
    assert {item["text"] for item in claim["evidence"]} == {"A is true.", "NEUTRAL"}
    assert not claim["errors"]


def test_optional_judge_disagreement_is_reported_as_unknown():
    judge = NLI()
    judge.predict = lambda *args: {"support": .01, "contradiction": .98, "unknown": .01}
    claim = verifier(["TRUE"], judge=judge).verify("Q", "A")["claims"][0]
    assert claim["label"] == "unknown" and claim["reason"] == "model_disagreement"
    assert claim["decision"]["primary"]["label"] == "support"
    assert claim["decision"]["judge"]["label"] == "contradiction"
    assert not claim["errors"]


@pytest.mark.parametrize("recover, expected", [(True, "support"), (False, "unknown")])
def test_reader_retries_count_toward_page_budget(recover, expected):
    model = verifier(["TRUE"], config=PipelineConfig(max_pages=2))
    original_read = model.reader.read

    def read(url):
        if not recover or not model.reader.calls:
            model.reader.calls.append(url)
            raise RuntimeError("page unavailable")
        return original_read(url)

    model.reader.read = read
    claim = model.verify("Q", "A")["claims"][0]
    assert claim["label"] == expected
    assert model.reader.calls == ["https://source0.example"] * 2
    assert claim["research"][-1]["pages_attempted"] == 2
    assert sum(error["stage"] == "reader" for error in claim["errors"]) == (1 if recover else 2)


def test_selected_evidence_stays_bounded_across_rounds():
    model = verifier([f"NEUTRAL {i}" for i in range(5)],
                     config=PipelineConfig(max_pages=5, evidence_limit=2))
    claim = model.verify("Q", "A")["claims"][0]
    assert claim["label"] == "unknown"
    assert len(claim["research"]) == 3
    assert claim["research"][-1]["candidate_chunks"] == 5
    assert all(round_info["selected_evidence"] == 2 for round_info in claim["research"])
    assert len(claim["evidence"]) == 2
    assert len(model.nli.calls) == len(set(model.nli.calls))
