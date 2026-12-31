import json
import sys
from types import SimpleNamespace

import pytest

from web_verifier.planner import (MODELS, EndpointGenerator, PlanningError, QwenPlanner, TransformersGenerator,
                                  model_id, parse_json, validate_claim_plan, validate_queries)


class Generator:
    def __init__(self, outputs):
        self.outputs, self.calls = iter(outputs), []

    def generate(self, messages):
        self.calls.append(list(messages))
        return next(self.outputs)


def plan(text, quote, **extra):
    return {"claims": [{"text": text, "source_quotes": [{"text": quote}], **extra}]}


def test_rewritten_atomic_claim_keeps_exact_disjoint_original_spans():
    answer = "A Gözlemevi 2010'da kuruldu ve B kentindedir."
    raw = {"claims": [
        {"text": "A Gözlemevi 2010'da kuruldu.", "source_quotes": [{"text": "A Gözlemevi 2010'da kuruldu"}]},
        {"text": "A Gözlemevi B kentindedir.", "source_quotes": [{"text": "A Gözlemevi"}, {"text": "B kentindedir."}]}]}
    generator = Generator([json.dumps(raw, ensure_ascii=False)])
    result = QwenPlanner(generator).extract("Nerede?", answer)
    assert len(result["claims"]) == 2
    assert result["claims"][1]["text"] not in answer
    for claim in result["claims"]:
        for span in claim["source_spans"]:
            assert answer[span["start"]:span["end"]] == span["text"]
    assert "NEVER drop numbers" in generator.calls[0][0]["content"]


def test_repeated_quote_uses_requested_occurrence():
    raw = {"claims": [{"text": "A", "source_quotes": [{"text": "A", "occurrence": 1}]}]}
    assert validate_claim_plan(raw, "A ve A")["claims"][0]["source_spans"][0]["start"] == 5


def test_small_model_string_quotes_are_grounded_without_rewriting_them():
    value = {"claims": [{"text": "A is in B.", "source_quotes": ["A opened in 2010 and is in B."]}]}
    result = validate_claim_plan(value, "A opened in 2010 and is in B.")
    assert result["claims"][0]["source_spans"][0]["start"] == 0
    with pytest.raises(PlanningError, match="missing quote"):
        validate_claim_plan(value, "Different answer.")
    with pytest.raises(PlanningError, match="Repeated quote"):
        validate_claim_plan({"claims": [{"text": "A", "source_quotes": ["A"]}]}, "A ve A")


def test_verbatim_qwen_claim_can_be_aligned_without_requiring_a_duplicate_quote():
    answer = "Jüpiter Güneş etrafındaki bir turunu 12 Dünya gününde tamamlar."
    result = validate_claim_plan({"claims": [{"text": answer}]}, answer)
    assert result["claims"][0]["source_spans"] == [{"start": 0, "end": len(answer), "text": answer}]
    with pytest.raises(PlanningError, match="source_quotes"):
        validate_claim_plan({"claims": [{"text": "Jüpiter 12 yılda dolanır."}]}, answer)


def test_invalid_json_or_hallucinated_quote_is_retried_without_rules_fallback():
    good = json.dumps(plan("Doğru iddia", "Özgün cevap"))
    generator = Generator([json.dumps(plan("İddia", "Metinde yok")), good])
    result = QwenPlanner(generator).extract("Soru", "Özgün cevap")
    assert len(generator.calls) == 2 and result["claims"][0]["text"] == "Doğru iddia"
    with pytest.raises(PlanningError, match="after 2 attempts"):
        QwenPlanner(Generator(["not JSON", "still not JSON"])).extract("", "Bir. İki.")


def test_model_labels_and_evidence_are_never_accepted():
    result = validate_claim_plan(plan("A", "A", label="support", probabilities={"support": 1}, evidence=["fake"]), "A")
    assert set(result["claims"][0]) == {"id", "text", "source_spans"}


@pytest.mark.parametrize("quote", [{"text": "missing"}, {"text": "A", "occurrence": -1}, {"text": "A", "occurrence": True}, {"text": ""}])
def test_invalid_grounding_is_rejected(quote):
    with pytest.raises(PlanningError):
        validate_claim_plan({"claims": [{"text": "A", "source_quotes": [quote]}]}, "A")


def test_query_planning_receives_evidence_and_previous_searches_and_preserves_numbers():
    generator = Generator(['{"queries":["Jüpiter yörünge süresi 12 gün yıl","Jupiter orbital period 12 days"]}'])
    result = QwenPlanner(generator).queries("Jüpiter 12 günde dolanır.", "Süre?", 1,
        evidence=[{"text": "about 12 years", "url": "https://a.example", "nli": {"unknown": 1}}],
        previous_queries=["Jüpiter süre"])
    data = json.loads(generator.calls[0][1]["content"])
    assert data["round"] == 2 and data["previous_queries"] == ["Jüpiter süre"]
    assert data["evidence"][0]["text"] == "about 12 years" and "12" in result[0]


@pytest.mark.parametrize("value", [{"queries": []}, {"queries": [""]}, {"queries": ["a"] * 3}, {"queries": ["x" * 501]}, {"queries": [3]}])
def test_invalid_queries_rejected(value):
    with pytest.raises(PlanningError):
        validate_queries(value)


def test_fenced_json_accepted_but_prose_or_list_rejected():
    assert parse_json('```json\n{"claims": []}\n```') == {"claims": []}
    for text in ('Here: {"claims": []}', '[]'):
        with pytest.raises(PlanningError):
            parse_json(text)


@pytest.mark.parametrize("choice", MODELS)
def test_official_checkpoint_and_loader_selection(monkeypatch, choice):
    calls = []
    class Model:
        config = SimpleNamespace(_commit_hash="fixed-commit")
        def to(self, device): return self
        def eval(self): return self
        def requires_grad_(self, value):
            assert value is False
            return self
    class Loader:
        def __init__(self, name): self.name = name
        def from_pretrained(self, name, **kwargs):
            calls.append((self.name, name, kwargs))
            return Model()
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Loader("tokenizer"),
        AutoModelForCausalLM=Loader("causal"), Qwen3_5ForCausalLM=Loader("qwen35_text")))
    provider = TransformersGenerator(choice, device="cpu", revision="fixed", cache_dir="cache")
    assert provider.model_name == MODELS[choice] and provider.resolved_revision == "fixed-commit"
    assert calls[1][0] == ("causal" if choice == "qwen3-1.7b" else "qwen35_text")
    assert all(call[2]["revision"] == "fixed" and call[2]["trust_remote_code"] is False for call in calls)


def test_generation_only_decodes_new_tokens_and_does_not_truncate_input():
    import torch
    calls = {}
    class Tokenizer:
        eos_token_id = 9
        def apply_chat_template(self, messages, **kwargs):
            calls["template"] = kwargs
            return "prompt"
        def __call__(self, text, **kwargs):
            assert text.endswith("{")
            return {"input_ids": torch.tensor([[1, 2, 3]])}
        def decode(self, ids, **kwargs):
            calls["decoded"] = ids.tolist()
            return '"queries":["search"]}'
    provider = TransformersGenerator.__new__(TransformersGenerator)
    provider.tokenizer, provider.torch, provider.device = Tokenizer(), torch, "cpu"
    provider.max_input_tokens, provider.max_new_tokens = 4, 16
    def generate(**kwargs):
        assert kwargs["stopping_criteria"]
        return torch.tensor([[1, 2, 3, 4, 5]])
    provider.model = SimpleNamespace(generate=generate)
    assert "queries" in provider.generate([])
    assert calls["decoded"] == [4, 5] and calls["template"]["enable_thinking"] is False
    provider.max_input_tokens = 2
    with pytest.raises(PlanningError, match="not silently truncated"):
        provider.generate([])


def test_unknown_model_and_unsafe_endpoint_rejected():
    with pytest.raises(ValueError): model_id("not-a-model")
    assert model_id("Qwen/Qwen3-1.7B") == "Qwen/Qwen3-1.7B"
    for endpoint in ("file:///tmp/model", "https://key:secret@host/v1", "https://host/v1?key=secret"):
        with pytest.raises(ValueError): EndpointGenerator("qwen3.5-2b", endpoint)


def test_endpoint_sends_selected_model_and_json_contract_without_leaking_key(monkeypatch):
    from web_verifier import planner as module
    calls = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, size):
            return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": '{"queries":["A"]}'}}]}).encode()
    def open_request(request, **kwargs):
        calls.append((request, kwargs))
        return Response()
    monkeypatch.setattr(module, "build_opener", lambda *args: SimpleNamespace(open=open_request))
    generator = EndpointGenerator("qwen3.5-0.8b", "http://localhost:8000/v1", api_key="test-secret")
    assert parse_json(generator.generate([{"role": "user", "content": "data"}])) == {"queries": ["A"]}
    request, options = calls[0]
    body = json.loads(request.data)
    assert body["model"] == "Qwen/Qwen3.5-0.8B"
    assert body["response_format"] == {"type": "json_object"}
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    assert request.get_header("Authorization") == "Bearer test-secret"
    assert "test-secret" not in request.full_url and "test-secret" not in request.data.decode()


def test_endpoint_refuses_truncated_model_output_and_redirects(monkeypatch):
    from web_verifier import planner as module
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, size): return b'{"choices":[{"finish_reason":"length","message":{"content":"{}"}}]}'
    monkeypatch.setattr(module, "build_opener", lambda *args: SimpleNamespace(open=lambda *args, **kwargs: Response()))
    with pytest.raises(PlanningError):
        EndpointGenerator("qwen3-1.7b", "http://localhost:8000/v1").generate([])
    with pytest.raises(PlanningError, match="redirects"):
        module._NoRedirect().redirect_request(None, None, 302, "", {}, "https://elsewhere.example")
