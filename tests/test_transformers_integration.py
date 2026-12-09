"""Gerçek Transformers forward/generate API'si; rastgele küçük model, indirme yok."""
import math

import pytest
import torch

import llm_hall_v1 as app


def test_transformers_causal_model_without_download(monkeypatch):
    transformers = pytest.importorskip("transformers")
    config = transformers.GPT2Config(vocab_size=16, n_positions=24, n_embd=8, n_layer=1,
                                    n_head=2, bos_token_id=1, eos_token_id=15, pad_token_id=15)
    with torch.random.fork_rng():
        torch.manual_seed(4)
        model = transformers.GPT2LMHeadModel(config).eval()
        model.generation_config.min_new_tokens = 3
    class Tokenizer:
        eos_token_id = pad_token_id = 15
        chat_template = None
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        def convert_ids_to_tokens(self, ids):
            return [str(token) for token in ids]
        def decode(self, ids, **kwargs):
            return " ".join(str(token) for token in ids)
    monkeypatch.setattr(app, "model", model)
    monkeypatch.setattr(app, "tokenizer", Tokenizer())
    monkeypatch.setattr(app, "DEVICE", "cpu")
    monkeypatch.setattr(app, "max_positions", 24)
    monkeypatch.setattr(app, "model_hidden_size", 8)
    monkeypatch.setattr(app, "MAX_NEW_TOKENS", 3)
    monkeypatch.setattr(app, "NUM_SAMPLES", 0)
    monkeypatch.setattr(app, "USE_SELF_EVALUATION", False)
    monkeypatch.setattr(app, "MC_DROPOUT_PASSES", 3)
    monkeypatch.setattr(app, "loaded_model_name", "tiny-integration")
    monkeypatch.setattr(app, "model_revision", "synthetic-test")
    def custom_features(prompt, answer, records, signals):
        return [{"external_retrieval_score": index / 10} for index in range(len(records))]
    result = app.answer_with_signals("test", token_feature_provider=custom_features)
    assert result["token_records"][0]["features"]["context:NLL_avg"] == result["signals"]["NLL_avg"]
    assert result["token_records"][1]["features"]["external_retrieval_score"] == .1
    assert len(result["hidden_state_vector"]) == 8
    assert all(math.isfinite(value) for value in result["hidden_state_vector"])
    assert result["signals"]["token_count"] > 0
    assert result["signals"]["mutual_info_avg"] >= 0
    assert all(not module.training for module in model.modules())
    assert len(result["token_scores"]) == result["signals"]["token_count"]
    assert all(0 <= item["hallucination_score"] <= 1 for item in result["token_scores"])
    assert result["token_hidden_layer"] == 1
    # Actual model activations -> small synthetic probe -> actual generated-token scores.
    import copy
    from token_calibrator import prepare_sequence, train_token_calibrator, TokenTrainingConfig
    annotated = copy.deepcopy(result["token_records"])
    for index, record in enumerate(annotated):
        record["label"] = index % 2
    sequence = prepare_sequence({"question": "synthetic integration", "token_records": annotated,
                                 "model": "tiny-integration", "model_revision": "synthetic-test",
                                 "token_hidden_layer": result["token_hidden_layer"]})
    probe = train_token_calibrator([sequence], TokenTrainingConfig(epochs=5, feature_mode="hidden"))
    learned = app.answer_with_signals("test", token_calibrator=probe)
    assert all(item["method"] == "token_linear_probe" for item in learned["token_scores"])
    assert len(learned["token_scores"]) == len(annotated)
    monkeypatch.setattr(app, "USE_HIDDEN_STATES", False)
    assert app.answer_with_signals("test")["hidden_state_vector"] is None
