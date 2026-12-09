"""Offline regression coverage for document training, first-N and checkpoint CLI."""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import encoder_hallucination as runner
from encoder_detector import SharedEncoderDetector, collate_windows, ensemble_loss, predict_record


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def row(index, split="train", dataset="PsiloQA"):
    return {"format": "encoder-hallucination-v1", "id": f"{split}-{index}", "split": split,
            "dataset": dataset, "group_id": f"{split}-group-{index}", "question": f"{split} question {index}",
            "answer": "Paris city", "answer_label": index % 2, "annotations_complete": True,
            "char_spans": [{"start": 6, "end": 10, "label": 1}] if index % 2 else []}


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(value) + "\n" for value in rows), encoding="utf-8")


def test_first_n_is_applied_before_late_invalid_records_and_preserves_merged_order(tmp_path):
    path = tmp_path / "train.jsonl"
    write_jsonl(path, [row(0, dataset="PsiloQA"), row(1, dataset="TokenHD")])
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{invalid late record\n")
    dataset = runner.JsonlDataset(path, limit=2, expected_split="train")
    assert len(dataset) == 2
    assert [info["dataset"] for info in dataset.info] == ["PsiloQA", "TokenHD"]
    assert [dataset[i]["id"] for i in range(2)] == ["train-0", "train-1"]
    assert dataset.positive_chars == 4 and dataset.negative_chars == 16
    with pytest.raises(json.JSONDecodeError):
        runner.JsonlDataset(path, expected_split="train")


def test_lazy_dataset_rejects_wrong_split_and_bad_limits(tmp_path):
    path = tmp_path / "mixed.jsonl"
    write_jsonl(path, [row(0), row(1, "test")])
    with pytest.raises(ValueError, match="beklenen bölüm"):
        runner.JsonlDataset(path, expected_split="train")
    for limit in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="pozitif"):
            runner.JsonlDataset(path, limit=limit)


def test_rng_replay_matches_full_graph_gradient_with_dropout_and_head_bootstrap():
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8)
            self.embedding = nn.Embedding(20, 8)
            self.dropout = nn.Dropout(.2)

        def forward(self, input_ids, attention_mask, return_dict=True):
            return SimpleNamespace(last_hidden_state=self.dropout(self.embedding(input_ids)))

    class Tokenizer:
        padding_side = "right"

        def pad(self, inputs, **kwargs):
            return {key: torch.tensor([r[key] for r in inputs]) for key in inputs[0]}

    with torch.random.fork_rng():
        torch.manual_seed(8)
        reference = SharedEncoderDetector(Encoder(), dropout=.15).train()
        bounded = copy.deepcopy(reference)
        tokenizer = Tokenizer()
        windows = [{"input_ids": [1, 2, 3 + i, 4 + i], "attention_mask": [1] * 4,
                    "answer_mask": [False, False, True, True],
                    "token_labels": [-100., -100., float(i % 2), float((i + 1) % 2)],
                    "token_weights": [0., 0., .5, 1.]} for i in range(5)]
        initial_rng = torch.get_rng_state()
        outputs = [reference(**runner.model_input(collate_windows(tokenizer, windows[start:start + 2], "cpu")))
                   for start in range(0, 5, 2)]
        combined = {key: torch.cat([output[key] for output in outputs]) for key in outputs[0]}
        mask = torch.tensor([[True, False, True, True, False]])
        expected = ensemble_loss(combined, [w["token_labels"] for w in windows], [1.],
                                window_to_doc=[0] * 5, head_sample_mask=mask,
                                token_weights=[w["token_weights"] for w in windows])
        expected["loss"].backward()
        torch.set_rng_state(initial_rng)
        actual = runner.document_backward(bounded, tokenizer, windows, 1, mask[0],
                                          device="cpu", windows_per_forward=2)
        assert actual == pytest.approx((expected["token_loss"].item(), expected["answer_loss"].item()), abs=1e-6)
        for first, second in zip(reference.parameters(), bounded.parameters()):
            assert first.grad is not None and second.grad is not None
            assert torch.allclose(first.grad, second.grad, atol=1e-6, rtol=1e-5)


def test_streaming_metrics_soft_targets_auc_and_invalid_scores():
    metrics = runner.Metrics()
    metrics.update([.1, .9], [0., 1.], [.8, .8])
    report = metrics.result()
    assert report["accuracy"] == report["auc"] == report["macro_f1"] == 1
    assert report["overall_score"] == 100
    assert report["confusion_matrix"] == {"tn": 1, "fp": 0, "fn": 0, "tp": 1}
    assert report["confidence_correctness_gap"] == pytest.approx(.2)
    assert report["brier_against_soft_targets"] == pytest.approx(.01)
    soft = runner.Metrics()
    soft.update([.4], [.3], [.1])
    assert soft.result()["brier_against_soft_targets"] == pytest.approx(.01)
    assert soft.result()["auc"] is None
    with pytest.raises(ValueError):
        metrics.update([float("nan")], [0.], [.2])


@pytest.mark.parametrize("bad", [
    {"freeze_encoder": "false"}, {"max_length": 16.5}, {"stride": True}, {"seed": 1.5},
    {"epochs": 0}, {"max_train_samples": True}, {"bootstrap_probability": float("nan")},
    {"threshold": float("inf")}, {"learning_rate": True}, {"mode": "invalid"},
    {"device": "gpu"}, {"weight_decay": -.1}, {"unknown_option": 1}, {"encoder": ""},
    {"precision": "invalid"}, {"token_cache": "true"}, {"fast_path": "true"},
    {"prefetch": 1}, {"document_batch_size": 0},
])
def test_json_config_validates_types_choices_and_finite_numbers(tmp_path, bad):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        runner.parse_settings(["--config", str(path)])


def test_config_paths_relative_and_cli_first_n_overrides(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"encoder": "local-encoder", "train_data": "train.jsonl", "output_dir": "result",
                                "max_train_samples": 100, "freeze_encoder": False}), encoding="utf-8")
    settings = runner.parse_settings(["--config", str(path), "--max-train-samples", "7", "--device", "cpu"])
    assert settings["encoder"] == str(tmp_path / "local-encoder")
    assert settings["train_data"] == str(tmp_path / "train.jsonl")
    assert settings["checkpoint"] == str(tmp_path / "result" / "model")
    assert settings["max_train_samples"] == 7 and settings["freeze_encoder"] is False


def test_offline_cli_train_evaluate_use_and_safe_checkpoint(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "train", "test", "question", "0", "1", "Paris", "city"]
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
        pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", model_max_length=32)
    encoder = transformers.BertModel(transformers.BertConfig(vocab_size=len(words), hidden_size=12,
        intermediate_size=24, num_hidden_layers=1, num_attention_heads=3, max_position_embeddings=32))
    original_embeddings = encoder.embeddings.word_embeddings.weight.detach().clone()
    base = tmp_path / "base"
    encoder.save_pretrained(base, safe_serialization=True)
    tokenizer.save_pretrained(base)
    long_prompt = dict(row(1, dataset="TokenHD"), question="source " * 40 + "train question 1")
    write_jsonl(tmp_path / "train.jsonl", [row(0), long_prompt, row(2)])
    write_jsonl(tmp_path / "test.jsonl", [row(0, "test"), row(1, "test", "TokenHD")])
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"encoder": "base", "train_data": "train.jsonl", "test_data": "test.jsonl",
        "output_dir": "output", "cache_dir": "cache", "epochs": 2, "learning_rate": .001, "head_learning_rate": .01,
        "max_length": 16, "stride": 2, "windows_per_forward": 2, "gradient_accumulation": 2,
        "bootstrap_probability": 1., "cpu_threads": 1, "device": "cpu"}), encoding="utf-8")
    training = runner.main(["--config", str(config), "--max-train-samples", "2"])
    assert training["training_samples"] == training["selected_first_n"] == 2
    assert training["encoder_trained"] and training["heads"] == 5
    assert training["source_counts"] == {"PsiloQA": 1, "TokenHD": 1}
    assert training["optimizer_steps"] == 2 and training["runtime"]["precision"] == "fp32"
    assert training["token_cache"]["misses"] == 2 and training["token_cache"]["hits"] == 2
    assert training["question_truncated_documents"] == 1
    assert training["question_truncated_by_dataset"] == {"TokenHD": 1}
    assert training["test_samples_used_for_training"] == 0
    checkpoint = tmp_path / "output" / "model"
    restored, saved_tokenizer, metadata = runner.load_checkpoint(checkpoint, "cpu")
    assert metadata["num_heads"] == 5
    assert not torch.equal(restored.encoder.embeddings.word_embeddings.weight, original_embeddings)
    before = predict_record(restored, saved_tokenizer, "test question", "▁Paris city", max_length=16, stride=2)
    # Redirected Windows PowerShell processes may use cp1254 rather than UTF-8.
    # The summary must still finish after writing its JSON report.
    with io.TextIOWrapper(io.BytesIO(), encoding="cp1254") as console, redirect_stdout(console):
        evaluation = runner.main(["--config", str(config), "--mode", "E"])
    assert evaluation["documents"] == 2 and evaluation["training_overlap_checked"]
    assert evaluation["token"]["samples"] == 4 and evaluation["answer"]["samples"] == 2
    assert set(evaluation["per_dataset"]) == {"PsiloQA", "TokenHD"}
    output = tmp_path / "prediction.json"
    # New encoder token strings can contain a SentencePiece U+2581 marker;
    # redirected Windows output must remain valid JSON instead of crashing.
    with io.TextIOWrapper(io.BytesIO(), encoding="cp1254") as console, redirect_stdout(console):
        predicted = runner.main(["--config", str(config), "--mode", "U", "--question", "test question",
                                 "--answer", "▁Paris city", "--output-json", str(output)])
    assert predicted["answer_hallucination_score"] == pytest.approx(before["answer_hallucination_score"])
    assert predicted["answer_confidence"] == pytest.approx(before["answer_confidence"])
    assert json.loads(output.read_text(encoding="utf-8")) == predicted
    assert all(0 <= token["hallucination_score"] <= 1 and 0 <= token["confidence"] <= 1 for token in predicted["token_scores"])
    write_jsonl(tmp_path / "test.jsonl", [dict(row(0, "test"), question="train question 0")])
    with pytest.raises(ValueError, match="örtüşüyor"):
        runner.main(["--config", str(config), "--mode", "E"])
