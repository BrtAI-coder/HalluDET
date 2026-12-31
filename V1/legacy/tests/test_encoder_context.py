"""Context limits and backward-compatible checkpoint tokenization policies."""
from types import SimpleNamespace

import pytest

import encoder_hallucination as runner


def test_default_context_is_1024_with_dynamic_source_budget_and_new_output():
    settings = runner.parse_settings([])
    assert settings["max_length"] == 1024 and settings["max_question_tokens"] is None
    assert settings["encoder"] == "models/multilingual-mmbert-small"
    assert settings["output_dir"] == "artifacts/encoder-fast"
    overridden = runner.parse_settings(["--max-question-tokens", "700"])
    assert overridden["max_question_tokens"] == 700


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_invalid_explicit_question_budget_rejected(tmp_path, budget):
    import json
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"max_question_tokens": budget}), encoding="utf-8")
    with pytest.raises(ValueError, match="max_question_tokens"):
        runner.parse_settings(["--config", str(config)])


def test_encoder_limit_rejects_1024_for_distilbert_but_accepts_native_long_encoder():
    short = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512))
    long = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=8192))
    tokenizer = SimpleNamespace(model_max_length=8192)
    with pytest.raises(ValueError, match="1024.*512"):
        runner.validate_context_length(short, tokenizer, 1024)
    runner.validate_context_length(long, tokenizer, 1024)
    with pytest.raises(ValueError, match="1024.*512"):
        runner.validate_context_length(long, SimpleNamespace(model_max_length=512), 1024)


def test_checkpoint_question_policy_keeps_legacy_one_third_and_new_dynamic_budget():
    assert runner.checkpoint_question_budget({"settings": {"max_length": 384}}) == 128
    assert runner.checkpoint_question_budget({"settings": {"max_length": 1024,
                                                          "max_question_tokens": None}}) is None
    assert runner.checkpoint_question_budget({"settings": {"max_length": 1024,
                                                          "max_question_tokens": 600}}) == 600
