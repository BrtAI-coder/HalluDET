from rag.pipeline import RAGVerifier, PipelineConfig, checked_claims, chunk_page, extract_claims
import pytest


class Search:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def search(self, query, limit=5):
        self.calls.append(query)
        return [{"url": p["url"]} for p in self.pages][:limit]


class Reader:
    def __init__(self, pages):
        self.pages = {p["url"]: p for p in pages}

    def read(self, url):
        return self.pages[url]


class NLI:
    def predict(self, premise, hypothesis):
        if "opposite" in premise:
            return {"support": .01, "contradiction": .98, "unknown": .01}
        return {"support": .98, "contradiction": .01, "unknown": .01}


def verifier(texts, **kwargs):
    pages = [{"url": f"https://source{i}.example/page", "title": "fixture", "text": text,
              "source_id": str(i)} for i, text in enumerate(texts)]
    search = Search(pages)
    return RAGVerifier(search, Reader(pages), **kwargs), search


def test_missing_evidence_is_unknown_and_bounded():
    model, search = verifier([], nli=NLI())
    result = model.verify("Soru?", "Bir iddia.")
    assert result["answer_verdict"] == "unknown"
    assert result["claims"][0]["reason"] == "no_evidence"
    assert len(search.calls) <= 6
    assert len(result["claims"][0]["research"]) == 3


def test_support_and_contradiction_use_evidence_as_premise():
    for text, label in [("Bir iddia supported", "support"), ("Bir iddia opposite", "contradiction")]:
        model, _ = verifier([text], nli=NLI())
        result = model.verify("Soru?", "Bir iddia.")
        assert result["answer_verdict"] == label
        assert result["claims"][0]["evidence"][0]["nli"][label] == .98
        assert len(result["claims"][0]["research"]) == 1
        assert result["span_score_kind"] == "claim_projection_not_trained_token_classifier"


def test_conflicting_sources_abstain_even_with_many_supporting_duplicates():
    model, _ = verifier(["Bir iddia supported", "Bir iddia opposite", "Bir iddia supported"], nli=NLI())
    result = model.verify("Soru?", "Bir iddia.")
    assert result["answer_verdict"] == "unknown"
    assert result["claims"][0]["reason"] == "conflicting_evidence"
    assert len(result["claims"][0]["evidence"]) == 2


def test_no_nli_does_not_invent_support_from_matching_text():
    model, _ = verifier(["Bir iddia."])
    result = model.verify("", "Bir iddia.")
    assert result["answer_verdict"] == "unknown"
    assert result["claims"][0]["reason"] == "nli_not_configured"


def test_offsets_preserved_and_gold_metadata_not_passed_through():
    answer = "  Türkiye büyüktür.\nİkinci cümle!"
    claims = extract_claims(answer)
    assert all(answer[c["start"]:c["end"]] == c["text"] for c in claims)
    claims[0].update(label="contradiction", evidence_ids=["secret"])
    checked = checked_claims(answer, claims)
    assert "label" not in checked[0] and "evidence_ids" not in checked[0]
    with pytest.raises(ValueError):
        checked_claims(answer, [dict(claims[0], start=0)])


def test_partial_claim_coverage_cannot_mark_whole_answer_supported():
    model, _ = verifier(["Bir iddia."], nli=NLI())
    result = model.verify("", "Bir iddia. Başka ifade.", [{"text": "Bir iddia.", "start": 0, "end": 10}])
    assert result["claims"][0]["label"] == "support"
    assert result["answer_verdict"] == "unknown" and result["uncovered_answer_text"]
    assert result["span_scores"][-1]["label"] == "unknown"


def test_reader_failures_recorded_without_false_negative():
    model, _ = verifier(["text"], nli=NLI())
    model.reader.read = lambda url: (_ for _ in ()).throw(TimeoutError("fixture"))
    result = model.verify("", "Bir iddia.")
    assert result["answer_verdict"] == "unknown"
    assert result["claims"][0]["errors"][0]["type"] == "TimeoutError"


def test_chunks_preserve_page_offsets_and_bounds():
    page = {"url": "https://example.org/", "text": "a b c d e f g"}
    chunks = chunk_page(page, 4, 1)
    assert [c["text"] for c in chunks] == ["a b c d", "d e f g"]
    assert all(page["text"][c["page_start"]:c["page_end"]] == c["text"] for c in chunks)
    with pytest.raises(ValueError):
        PipelineConfig(max_rounds=4)


def test_nli_failure_preserves_record_and_abstains():
    model, _ = verifier(["Bir iddia."], nli=NLI())
    model.nli.predict = lambda *args: (_ for _ in ()).throw(ValueError("Hypothesis exceeds model window"))
    result = model.verify("", "Bir iddia.")
    assert result["answer_verdict"] == "unknown"
    assert result["claims"][0]["reason"] == "nli_failure"
    assert result["claims"][0]["errors"][0]["stage"] == "nli"


def test_retrieval_failure_preserves_record_and_abstains():
    model, _ = verifier(["Bir iddia."], nli=NLI())
    model.retriever.rank = lambda *args: (_ for _ in ()).throw(RuntimeError("fixture"))
    result = model.verify("", "Bir iddia.")
    assert result["answer_verdict"] == "unknown"
    assert result["claims"][0]["reason"] == "retrieval_failure"


class NumericallyMistakenNLI:
    def predict(self, premise, hypothesis):
        # Reproduces the observed pretrained model's occasional unit mistake.
        return {"support": .8, "contradiction": .15, "unknown": .05}


def test_numeric_hook_corrects_jupiter_days_and_preserves_original_nli():
    evidence = ("One day on Jupiter takes 9.9 hours (the time it takes Jupiter to rotate once), "
                "and Jupiter makes a complete orbit around the Sun in about 12 Earth years (4,333 Earth days).")
    model, _ = verifier([evidence], nli=NumericallyMistakenNLI())
    result = model.verify("Jupiter orbital period?", "Jupiter completes one orbit around the Sun in 12 Earth days.")
    assert result["answer_verdict"] == "contradiction"
    selected = result["claims"][0]["evidence"][0]
    assert selected["original_nli"] == {"support": .8, "contradiction": .15, "unknown": .05}
    assert selected["nli"] == {"support": 0., "contradiction": 1., "unknown": 0.}
    assert selected["numeric_check"]["reason"] == "numeric_unit_conflict"
    assert selected["numeric_check"]["property"] == "orbital_period"


def test_numeric_hook_leaves_supported_years_scores_unchanged():
    evidence = "Jupiter makes a complete orbit around the Sun in about 12 Earth years (4,333 Earth days)."
    model, _ = verifier([evidence], nli=NumericallyMistakenNLI())
    result = model.verify("Jupiter orbital period?", "Jupiter completes one orbit around the Sun in about 12 Earth years.")
    assert result["answer_verdict"] == "support"
    selected = result["claims"][0]["evidence"][0]
    assert selected["nli"] == {"support": .8, "contradiction": .15, "unknown": .05}
    assert "original_nli" not in selected and "numeric_check" not in selected


def test_no_nli_smoke_stays_unknown_even_when_quantity_rule_could_find_conflict():
    evidence = "Jupiter has an orbital period of 12 Earth years."
    model, _ = verifier([evidence])
    result = model.verify("Jupiter orbital period?", "Jupiter has an orbital period of 12 Earth days.")
    assert result["answer_verdict"] == "unknown"
    assert result["claims"][0]["reason"] == "nli_not_configured"
    assert all("numeric_check" not in evidence and "original_nli" not in evidence
               for evidence in result["claims"][0]["evidence"])


@pytest.mark.parametrize("question", ["", " \t\n"])
def test_missing_question_skips_qa_heads_and_sets_existing_feature_mask(question):
    class HeadsMustNotRun:
        def predict(self, *args):
            raise AssertionError("QA heads must not receive an invented or empty question")
    model, _ = verifier(["Bir iddia supported"], nli=NLI(), halludet=HeadsMustNotRun())
    result = model.verify(question, "Bir iddia.")
    claim = result["claims"][0]
    assert result["question"] == question
    assert result["answer_verdict"] == "support"
    assert claim["halludet"] is None and claim["halludet_status"] == "question_missing"
    features = dict(zip(claim["feature_names"], claim["features"]))
    assert [features[f"head_{index}"] for index in range(5)] == [0.] * 5
    assert features["halludet_present"] == 0.
    assert features["nli_support"] == .98 and features["evidence_present"] == 1.


def test_real_question_preserves_qa_head_predictions_and_presence_mask():
    class Heads:
        def __init__(self):
            self.calls = []
        def predict(self, question, answer):
            self.calls.append((question, answer))
            return {"answer_head_probabilities": [.1, .2, .3, .4, .5]}
    heads = Heads()
    model, _ = verifier(["Bir iddia supported"], nli=NLI(), halludet=heads)
    result = model.verify("Gerçek soru?", "Bir iddia.")
    claim = result["claims"][0]
    assert heads.calls == [("Gerçek soru?", "Bir iddia.")]
    assert claim["halludet_status"] == "available"
    features = dict(zip(claim["feature_names"], claim["features"]))
    assert [features[f"head_{index}"] for index in range(5)] == [.1, .2, .3, .4, .5]
    assert features["halludet_present"] == 1.
