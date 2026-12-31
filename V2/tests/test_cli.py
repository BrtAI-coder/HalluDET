import json
import sys
from types import SimpleNamespace

import pytest

from web_verifier import __main__ as cli
from web_verifier.planner import MODELS, QwenPlanner
from web_verifier.pipeline import WebVerifier
from web_verifier.providers import SnapshotReader, SnapshotSearch


def test_models_command_does_not_load_torch_or_models(monkeypatch):
    monkeypatch.setattr(cli, "make_verifier", lambda *args: pytest.fail("Models loaded"))
    assert cli.main(["models"]) == MODELS


@pytest.mark.parametrize("choice", MODELS)
def test_cli_end_to_end_uses_selected_generative_model_and_nli_only(tmp_path, monkeypatch, choice):
    from test_pipeline import NLI
    from test_planner import Generator
    answer = "A was founded in 2010 and is in B."
    raw = {"claims": [{"text": "A was founded in 2010.", "source_quotes": [{"text": "A was founded in 2010"}]},
                       {"text": "A is in B.", "source_quotes": [{"text": "A"}, {"text": "is in B."}]}],
           "non_factual_quotes": [{"text": "and"}]}
    generator = Generator([json.dumps(raw), '{"queries":["A founding date"]}', '{"queries":["A location"]}'])
    generator.model_name, generator.resolved_revision = MODELS[choice], "planner-commit"
    evidence = [{"url": "https://a.example", "text": "TRUE A date and location"}]
    def make(args, rows):
        assert args.planner_model == choice and rows == evidence
        nli = NLI()
        nli.model_name, nli.resolved_revision = "test-nli", "nli-commit"
        return WebVerifier(SnapshotSearch(rows), SnapshotReader(rows), nli, QwenPlanner(generator))
    monkeypatch.setattr(cli, "make_verifier", make)
    source, output = tmp_path / "input.json", tmp_path / "result.json"
    source.write_text(json.dumps({"question": "Tell me about A", "answer": answer, "evidence": evidence}), encoding="utf-8")
    result = cli.main(["verify", "--input", str(source), "--output", str(output), "--search", "snapshot", "--planner-model", choice])
    assert result["answer_verdict"] == "support" and len(result["claims"]) == 2
    assert json.loads(output.read_text(encoding="utf-8"))["models"]["planner"] == MODELS[choice]
    assert all("halludet" not in c and "features" not in c for c in result["claims"])


@pytest.mark.parametrize("extra", [["--halludet-checkpoint", "old"], ["--calibrator", "old.pt"], ["--planner-model", "wrong"]])
def test_old_model_options_and_unsupported_qwen_rejected(extra):
    with pytest.raises(SystemExit):
        cli.main(["verify", "--answer", "A", "--output", "unused.json", *extra])


def test_invalid_input_is_rejected_before_loading_any_model(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "make_verifier", lambda *args: pytest.fail("Models loaded"))
    source = tmp_path / "input.json"
    source.write_text('{"answer":"A","evidence":[{}]}', encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["verify", "--input", str(source), "--output", str(tmp_path / "out.json")])


def test_live_search_is_default():
    args = cli.make_parser().parse_args(["verify", "--answer", "A", "--output", "out.json"])
    assert args.search == "duckduckgo" and args.planner_model == "qwen3.5-2b"
    assert args.nli_device == "cpu"


def test_module_imports_do_not_include_legacy_detector():
    assert "rag.halludet_bridge" not in sys.modules
    assert "rag.calibrator" not in sys.modules
