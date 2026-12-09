import copy
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest
import torch

from rag.calibrator import (FEATURE_CONTRACT, LABELS, EvidenceCalibrator, build_features,
                            calibrator_compatibility, load_calibrator, validate_calibrator_provenance)
from rag.providers import DuckDuckGoSearch, ProviderError, SearXNGSearch, WebReader
from rag.web_validation import probe_web, web_readiness


def provenance(search="snapshot"):
    return {"feature_contract": FEATURE_CONTRACT, "search": search, "nli_model": "fixture-nli",
            "nli_revision": None, "nli_resolved_revision": "fixed-commit",
            "retriever": "LexicalRetriever", "retriever_model": None, "retriever_revision": None,
            "reranker": None, "reranker_model": None, "reranker_revision": None,
            "halludet_signature": "fixed-manifest", "pipeline_config": {"decision_threshold": .7},
            "query_generator": "QueryGenerator"}


def test_v2_allows_collection_change_but_reports_unvalidated_distribution_shift():
    model = EvidenceCalibrator()
    model.metadata = {"upstream_provenance": provenance()}
    report = calibrator_compatibility(model, provenance("searxng"))
    assert report["compatible"] and report["verified"]
    assert report["distribution_shift"] and report["empirical_validation_required"]
    assert report["training_search"] == "snapshot" and report["inference_search"] == "searxng"
    assert validate_calibrator_provenance(model, provenance("duckduckgo"))


@pytest.mark.parametrize("field,value", [("nli_model", "changed"), ("nli_resolved_revision", "new-commit"),
                                         ("halludet_signature", "new-heads"), ("retriever", "BGERetriever"),
                                         ("pipeline_config", {"decision_threshold": .99})])
def test_v2_still_rejects_changed_scoring_stack(field, value):
    model = EvidenceCalibrator()
    model.metadata = {"upstream_provenance": provenance()}
    changed = provenance("brave")
    changed[field] = value
    with pytest.raises(ValueError, match="provenance mismatch"):
        validate_calibrator_provenance(model, changed)


def test_legacy_checkpoint_keeps_strict_search_contract_and_missing_is_unverified():
    model = EvidenceCalibrator()
    legacy = provenance()
    del legacy["feature_contract"]
    model.metadata = {"upstream_provenance": legacy}
    assert validate_calibrator_provenance(model, provenance())
    changed = dict(legacy, search="searxng")
    with pytest.raises(ValueError, match="search"):
        validate_calibrator_provenance(model, changed)
    model.metadata = {}
    report = calibrator_compatibility(model, provenance())
    assert report["compatible"] is None and not report["verified"]


def test_revision_alias_is_compatible_only_when_resolved_commit_is_identical():
    model = EvidenceCalibrator()
    model.metadata = {"upstream_provenance": provenance()}
    changed = provenance()
    changed["nli_revision"] = "main"
    assert validate_calibrator_provenance(model, changed)


def test_provider_readiness_does_not_expose_secrets_or_claim_a_network_test():
    report = web_readiness("brave", environ={"BRAVE_SEARCH_API_KEY": "DO_NOT_EXPOSE"})
    assert report["configured"] and not report["network_checked"]
    assert "DO_NOT_EXPOSE" not in json.dumps(report)
    assert web_readiness("brave", environ={})["requirements"] == ["BRAVE_SEARCH_API_KEY"]
    assert web_readiness("duckduckgo", environ={})["configured"]
    assert not web_readiness("searxng", environ={})["configured"]
    assert web_readiness("searxng", searxng_url="http://localhost:8080", environ={})["configured"]


def test_public_search_parses_results_and_detects_challenges(monkeypatch):
    import rag.providers as providers
    document = b'''<a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fevidence">A &amp; B</a>
    <td class="result-snippet">A source <b>snippet</b>.</td>'''
    monkeypatch.setattr(providers, "_fetch", lambda *args, **kwargs: (document, None, "https://lite.duckduckgo.com/"))
    assert DuckDuckGoSearch().search("fixture") == [{"url": "https://example.org/evidence", "title": "A & B", "text": "A source snippet."}]
    monkeypatch.setattr(providers, "_fetch", lambda *args, **kwargs: (b'<form id="challenge-form">challenge</form>', None, ""))
    with pytest.raises(ProviderError, match="challenge"):
        DuckDuckGoSearch().search("fixture")


def test_failed_search_probe_does_not_report_success():
    class FailedSearch:
        def search(self, query, limit=2):
            raise TimeoutError("fixture timeout")
    report = probe_web(search_provider=FailedSearch())
    assert report["status"] == "search_failed" and report["pages_read"] == 0
    assert report["model_quality_validated"] is False


def test_training_save_load_and_live_search_reader_verifier_integration(tmp_path, monkeypatch):
    """Real MLP/HTTP search transport/HTML extraction; deterministic NLI fixture.

    This is an integration regression test, not an accuracy benchmark for a
    pretrained NLI model or a public search engine.
    """
    import rag.providers as providers
    from rag.pipeline import RAGVerifier
    from rag.train_calibrator import train_calibrator_rows

    class SearchHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = json.dumps({"results": [{"url": "https://fixture.example/evidence", "title": "Fixture source"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), SearchHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    original_fetch = providers._fetch
    def fetch(url, **kwargs):
        if url == "https://fixture.example/evidence":
            headers = Message()
            headers["Content-Type"] = "text/html; charset=utf-8"
            return "<html><title>Fixture</title><p>Türkiye'nin başkenti Ankara'dır.</p></html>".encode(), headers, url
        return original_fetch(url, **kwargs)
    monkeypatch.setattr(providers, "_fetch", fetch)
    def rows(prefix, split):
        for repeat in range(8):
            for index, label in enumerate(LABELS):
                scores = dict.fromkeys(LABELS, .02)
                scores[label] = .96
                evidence = [{"url": "https://fixture.example/evidence", "retrieval_score": .5, "nli": scores}]
                yield {"id": f"{prefix}-{repeat}-{index}", "group_id": f"{prefix}-g-{repeat}-{index}",
                       "split": split, "label": label,
                       "features": build_features([.5] * 5, scores, evidence), "provenance": provenance()}
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        output = tmp_path / "model.pt"
        train_calibrator_rows(rows("train", "train"), rows("val", "validation"), output,
                              epochs=40, learning_rate=.01, batch_size=24)
        model = load_calibrator(output)
        compatibility = calibrator_compatibility(model, provenance("searxng"))
        assert compatibility["compatible"] and compatibility["distribution_shift"]
        class FixtureNLI:
            def predict(self, premise, hypothesis):
                assert "Ankara" in premise
                return dict(zip(LABELS, (.96, .02, .02)))
        class FrozenHeads:
            def predict(self, question, answer):
                return {"answer_head_probabilities": [.5] * 5}
        search = SearXNGSearch(f"http://127.0.0.1:{server.server_port}")
        verifier = RAGVerifier(search, WebReader(), FixtureNLI(), halludet=FrozenHeads(), calibrator=model)
        result = verifier.verify("Türkiye'nin başkenti neresi?", "Türkiye'nin başkenti Ankara'dır.")
        assert result["answer_verdict"] == "support"
        assert result["claims"][0]["evidence"][0]["url"] == "https://fixture.example/evidence"
        assert set(path.name for path in tmp_path.iterdir()) == {"model.pt", "model.pt.report.json"}
    finally:
        torch.set_num_threads(previous_threads)
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
