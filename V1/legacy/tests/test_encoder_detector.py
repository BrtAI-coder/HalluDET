from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from encoder_detector import (SharedEncoderDetector, aggregate_document, collate_windows,
                              encode_record, ensemble_loss, ensemble_summary, predict_record)


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def tokenizer():
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "what", "is", "city", "abcde", "fghij",
             "Paris", "İstanbul", "Türk", "lirası"]
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", model_max_length=64)


@pytest.fixture
def model(tokenizer):
    transformers = pytest.importorskip("transformers")
    with torch.random.fork_rng():
        torch.manual_seed(12)
        encoder = transformers.BertModel(transformers.BertConfig(
            vocab_size=len(tokenizer), hidden_size=12, intermediate_size=24,
            num_hidden_layers=1, num_attention_heads=3, max_position_embeddings=64))
        detector = SharedEncoderDetector(encoder, dropout=.1)
    return detector


def answer_labels(window):
    return [y for active, y in zip(window["answer_mask"], window["token_labels"]) if active]


def test_binary_span_offsets_label_only_answer_and_any_overlap_is_positive(tokenizer):
    windows = encode_record(tokenizer, {"question": "Paris city", "answer": "Paris is city",
                    "char_spans": [{"start": 1, "end": 3, "label": 1}], "annotations_complete": True,
                    "answer_label": 1}, max_length=32)
    assert len(windows) == 1
    assert answer_labels(windows[0]) == [1., 0., 0.]
    assert all(y == -100 for active, y in zip(windows[0]["answer_mask"], windows[0]["token_labels"]) if not active)
    offsets = [o for active, o in zip(windows[0]["answer_mask"], windows[0]["offsets"]) if active]
    assert offsets == [(0, 5), (6, 8), (9, 13)]


def test_soft_ranges_weight_by_overlap_and_do_not_inherit_global_answer_label(tokenizer):
    record = {"question": "what", "answer": "abcde fghij", "answer_label": 0, "annotations_complete": True,
              "token_char_labels": [{"start": 0, "end": 2, "label": .2}, {"start": 2, "end": 5, "label": .8}]}
    window, = encode_record(tokenizer, record, max_length=32)
    assert answer_labels(window) == pytest.approx([.56, -100.])
    assert window["answer_label"] == 0
    # Explicit soft schema with no coverage stays unknown, even for complete=True.
    record["token_char_labels"] = []
    assert answer_labels(encode_record(tokenizer, record, max_length=32)[0]) == [-100., -100.]


def test_unlabelled_background_and_unicode_offsets(tokenizer):
    answer = "İstanbul Türk lirası"
    record = {"question": "what", "answer": answer, "char_spans": [{"start": 0, "end": 8, "label": 1}]}
    window, = encode_record(tokenizer, record, max_length=32)
    assert answer_labels(window) == [1., -100., -100.]
    assert [answer[a:b] for active, (a, b) in zip(window["answer_mask"], window["offsets"]) if active] == ["İstanbul", "Türk", "lirası"]


def test_overflow_preserves_all_answer_tokens_and_normalizes_overlap_weights(tokenizer):
    answer = " ".join(["Paris"] * 40)
    windows = encode_record(tokenizer, {"question": "what is city", "answer": answer, "char_spans": [],
                                      "annotations_complete": True}, max_length=16, stride=3)
    assert len(windows) > 1
    accumulated = defaultdict(float)
    for window in windows:
        assert len(window["input_ids"]) <= 16
        for key, weight in zip(window["token_keys"], window["token_weights"]):
            if key is not None:
                accumulated[key] += weight
    assert len(accumulated) == 40
    assert list(accumulated.values()) == pytest.approx([1.] * 40)
    assert max(key[1] for key in accumulated) == len(answer)


def test_oversize_question_is_explicit_and_full_answer_still_covered(tokenizer):
    answer = "Paris is city"
    windows = encode_record(tokenizer, {"question": " ".join(["what"] * 50), "answer": answer},
                            max_length=12, stride=96)
    assert all(window["question_truncated"] for window in windows)
    offsets = {offset for window in windows for active, offset in zip(window["answer_mask"], window["offsets"]) if active}
    assert max(end for _, end in offsets) == len(answer)


def test_1024_default_preserves_a_pair_longer_than_512_without_question_cut(tokenizer):
    tokenizer.model_max_length = 8192
    question, answer = " ".join(["what"] * 800), " ".join(["Paris"] * 100)
    window, = encode_record(tokenizer, {"question": question, "answer": answer})
    assert len(window["input_ids"]) == 903
    assert not window["question_truncated"]
    assert sum(window["answer_mask"]) == 100
    assert all(label == -100 for active, label in zip(window["answer_mask"], window["token_labels"]) if not active)


def test_1024_answer_overflow_preserves_all_offsets_and_overlap_weights(tokenizer):
    tokenizer.model_max_length = 8192
    answer = " ".join(["Paris"] * 1400)
    positive_start = len("Paris ") * 1000
    windows = encode_record(tokenizer, {"question": " ".join(["what"] * 650), "answer": answer,
                            "char_spans": [{"start": positive_start, "end": positive_start + 5, "label": 1}],
                            "annotations_complete": True})
    assert len(windows) > 1 and all(len(window["input_ids"]) <= 1024 for window in windows)
    assert all(not window["question_truncated"] for window in windows)
    accumulated = defaultdict(float)
    for window in windows:
        for key, label, weight in zip(window["token_keys"], window["token_labels"], window["token_weights"]):
            if key is not None:
                accumulated[key] += weight
                assert label == float(key[0] == positive_start)
    assert len(accumulated) == 1400
    assert list(accumulated.values()) == pytest.approx([1.] * 1400)
    assert max(key[1] for key in accumulated) == len(answer)


def test_short_answer_receives_only_needed_budget_and_explicit_cap_stays_available(tokenizer):
    tokenizer.model_max_length = 8192
    record = {"question": " ".join(["what"] * 1500), "answer": "Paris city"}
    automatic, = encode_record(tokenizer, record)
    capped, = encode_record(tokenizer, record, max_question_tokens=128)
    assert len(automatic["input_ids"]) == 1024
    assert len(capped["input_ids"]) == 128 + 2 + 3
    assert automatic["question_truncated"] and capped["question_truncated"]
    assert [key for key in automatic["token_keys"] if key is not None] == [key for key in capped["token_keys"] if key is not None]


def test_legacy_explicit_one_third_question_cap_is_preserved(tokenizer):
    tokenizer.model_max_length = 512
    record = {"question": " ".join(["what"] * 200), "answer": " ".join(["Paris"] * 400)}
    legacy = encode_record(tokenizer, record, max_length=384, max_question_tokens=128)
    dynamic = encode_record(tokenizer, record, max_length=384)
    assert all(window["question_truncated"] for window in legacy)
    assert all(not window["question_truncated"] for window in dynamic)
    assert len(legacy[0]["input_ids"]) == len(dynamic[0]["input_ids"]) == 384


def test_unsupported_window_size_requires_long_context_tokenizer(tokenizer):
    tokenizer.model_max_length = 512
    with pytest.raises(ValueError, match="tokenizer sınırı 512"):
        encode_record(tokenizer, {"question": "what", "answer": "Paris"})


def test_count_only_tokenization_does_not_emit_false_model_overflow_warning(tokenizer, caplog):
    tokenizer.model_max_length = 512
    windows = encode_record(tokenizer, {"question": " ".join(["what"] * 800),
                                       "answer": " ".join(["Paris"] * 1000)}, max_length=384)
    assert all(len(window["input_ids"]) <= 384 for window in windows)
    assert "sequence length is longer than" not in caplog.text


def test_real_encoder_forward_accepts_positions_above_512(tokenizer):
    transformers = pytest.importorskip("transformers")
    tokenizer.model_max_length = 8192
    with torch.random.fork_rng():
        torch.manual_seed(21)
        encoder = transformers.BertModel(transformers.BertConfig(
            vocab_size=len(tokenizer), hidden_size=12, intermediate_size=24,
            num_hidden_layers=1, num_attention_heads=3, max_position_embeddings=1024))
        detector = SharedEncoderDetector(encoder)
    answer = " ".join(["Paris"] * 100)
    result = predict_record(detector, tokenizer, " ".join(["what"] * 800), answer)
    assert result["num_windows"] == 1 and not result["question_truncated"]
    assert len(result["token_scores"]) == 100
    assert result["token_scores"][-1]["end"] == len(answer)
    assert 0 <= result["answer_hallucination_score"] <= 1


def test_five_head_shapes_pool_mask_and_gradients_reach_shared_encoder(model, tokenizer):
    record = {"question": "what", "answer": "Paris city", "char_spans": [{"start": 0, "end": 5, "label": 1}],
              "annotations_complete": True, "answer_label": 1}
    windows = encode_record(tokenizer, record, max_length=32)
    batch = collate_windows(tokenizer, windows)
    output = model(**{key: value for key, value in batch.items() if key not in ("token_labels", "token_weights")})
    assert output["token_logits"].shape == (1, 5, len(windows[0]["input_ids"]))
    assert output["answer_logits"].shape == (1, 5)
    result = ensemble_loss(output, batch["token_labels"], [1], token_weights=batch["token_weights"])
    result["loss"].backward()
    assert torch.isfinite(result["loss"])
    assert model.encoder.embeddings.word_embeddings.weight.grad.abs().sum() > 0
    assert all(head.token[-1].weight.grad.abs().sum() > 0 and head.answer[-1].weight.grad.abs().sum() > 0 for head in model.heads)
    with pytest.raises(ValueError, match="beş"):
        SharedEncoderDetector(model.encoder, num_heads=4)


def test_soft_bce_unknown_tokens_and_bootstrap_head_mask():
    logits = torch.zeros(1, 5, 2, requires_grad=True)
    output = {"token_logits": logits, "answer_logits": torch.zeros(1, 5, requires_grad=True)}
    result = ensemble_loss(output, [[.8, -100]], [0], head_sample_mask=[[1, 0, 1, 0, 1]])
    result["token_loss"].backward()
    assert torch.all(logits.grad[:, :, 1] == 0)
    assert torch.all(logits.grad[:, [1, 3]] == 0)
    assert logits.grad[0, 0, 0] < 0  # soft target .8 pushes predicted risk upward
    assert torch.isfinite(result["answer_loss"])


def test_document_answer_aggregation_max_per_head_before_mean():
    probabilities = torch.tensor([[.1, .8, .3, .6, .9], [.7, .2, .5, .5, .1], [.4, .4, .4, .4, .4]])
    output = {"answer_logits": torch.logit(probabilities)}
    aggregated = aggregate_document(output, [0, 0, 1])
    assert aggregated[0].tolist() == pytest.approx([.7, .8, .5, .6, .9])
    assert ensemble_summary(aggregated)["score"].tolist() == pytest.approx([.7, .4])


def test_confidence_is_uncalibrated_entropy_and_agreement_not_risk_itself():
    confident_low = ensemble_summary([.01] * 5)
    confident_high = ensemble_summary([.99] * 5)
    uncertain = ensemble_summary([.5] * 5)
    conflicting = ensemble_summary([.01, .99, .01, .99, .99])
    assert confident_low["score"].item() == pytest.approx(.01)
    assert confident_low["confidence"].item() == pytest.approx(confident_high["confidence"].item(), abs=1e-6)
    assert confident_low["confidence"] > .9
    assert uncertain["confidence"] == 0
    assert conflicting["confidence"] < .05
    assert ensemble_summary([0.] * 5)["confidence"] == 1
    assert ensemble_summary([1.] * 5)["confidence"] == 1


def test_prediction_reports_all_four_scores_and_merges_windows(model, tokenizer):
    model.train()
    answer = " ".join(["Paris"] * 30)
    output = predict_record(model, tokenizer, "what is city", answer, max_length=16, stride=3, batch_size=2)
    assert model.training  # inference restores caller state
    assert output["num_windows"] > 1 and output["num_heads"] == 5
    assert len(output["token_scores"]) == 30
    assert output["confidence_kind"].startswith("uncalibrated")
    assert output["answer_hallucination_score"] == pytest.approx(sum(output["answer_head_probabilities"]) / 5)
    assert 0 <= output["answer_confidence"] <= 1
    for token in output["token_scores"]:
        assert token["hallucination_score"] == pytest.approx(sum(token["head_probabilities"]) / 5)
        assert 0 <= token["confidence"] <= 1
        assert token["text"] == answer[token["start"]:token["end"]]
        assert token["predicted_label"] in (0, 1)


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_padding_ignores_special_question_and_padding_tokens(tokenizer, model, padding_side):
    tokenizer.padding_side = padding_side
    windows = encode_record(tokenizer, {"question": "what", "answer": "Paris"}, max_length=32)
    windows += encode_record(tokenizer, {"question": "what is city", "answer": "Paris is city"}, max_length=32)
    batch = collate_windows(tokenizer, windows)
    assert batch["answer_mask"].sum(dim=1).tolist() == [1, 3]
    assert torch.all(batch["token_weights"][~batch["answer_mask"]] == 0)
    assert torch.all(batch["token_labels"][~batch["answer_mask"]] == -100)
    result = predict_record(model, tokenizer, "what", "Paris is city", max_length=32)
    assert len(result["token_scores"]) == 3


def test_soft_interval_validation_and_no_label_leakage(tokenizer):
    record = {"question": "what", "answer": "Paris", "token_char_labels": [
        {"start": 0, "end": 4, "label": .2}, {"start": 3, "end": 5, "label": .9}]}
    with pytest.raises(ValueError, match="çakışamaz"):
        encode_record(tokenizer, record)
    with pytest.raises(ValueError, match="boş"):
        encode_record(tokenizer, {"question": "what", "answer": " "})


def test_distilbert_encoder_does_not_receive_unsupported_token_types(tokenizer):
    transformers = pytest.importorskip("transformers")
    with torch.random.fork_rng():
        torch.manual_seed(5)
        encoder = transformers.DistilBertModel(transformers.DistilBertConfig(
            vocab_size=len(tokenizer), dim=12, hidden_dim=24, n_layers=1, n_heads=3, max_position_embeddings=64))
        detector = SharedEncoderDetector(encoder)
    result = predict_record(detector, tokenizer, "what", "Paris city", max_length=32)
    assert len(result["token_scores"]) == 2
