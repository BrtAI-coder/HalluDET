"""Gradient and masking checks for fast, batched and RNG-replayed training."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from encoder_detector import SharedEncoderDetector, collate_windows
from encoder_training import document_backward, documents_backward


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class Tokenizer:
    padding_side = "right"

    def pad(self, inputs, **kwargs):
        size = max(len(row["input_ids"]) for row in inputs)
        result = {}
        for key in inputs[0]:
            values = []
            for row in inputs:
                padding = [0] * (size - len(row[key]))
                values.append(padding + row[key] if self.padding_side == "left" else row[key] + padding)
            result[key] = torch.tensor(values)
        return result


class Encoder(nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(64, 8)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask, return_dict=True):
        hidden = self.embedding(input_ids)
        mask = attention_mask[..., None]
        context = (hidden * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True)
        return SimpleNamespace(last_hidden_state=self.dropout(hidden + context))


def model(dropout=0.):
    with torch.random.fork_rng():
        torch.manual_seed(7)
        return SharedEncoderDetector(Encoder(dropout), dropout=dropout).train()


def windows(count, *, length=5, unknown=False):
    result = []
    for index in range(count):
        result.append({"input_ids": [1, 2] + list(range(3 + index, length + 1 + index)),
                       "attention_mask": [1] * length,
                       "answer_mask": [False] * (length - 2) + [True, True],
                       "token_labels": [-100.] * (length - 2) +
                                       ([-100., -100.] if unknown else [.2 + .1 * (index % 2), .8]),
                       "token_weights": [0.] * (length - 2) + [.25, 1.]})
    return result


def inputs(batch):
    return {key: value for key, value in batch.items() if key not in ("token_labels", "token_weights")}


def assert_gradients(first, second, atol=1e-6):
    for (name, a), (_, b) in zip(first.named_parameters(), second.named_parameters()):
        assert a.grad is not None and b.grad is not None, name
        assert torch.allclose(a.grad, b.grad, atol=atol, rtol=2e-5), name


def full_graph(reference, tokenizer, samples, label, mask, *, chunk_size=2,
               token_pos=1.7, answer_pos=.8, token_weight=.6, answer_weight=1.3, scale=.25):
    outputs = []
    batches = []
    for start in range(0, len(samples), chunk_size):
        batch = collate_windows(tokenizer, samples[start:start + chunk_size], "cpu")
        batches.append(batch)
        outputs.append(reference(**inputs(batch)))
    token_logits = torch.cat([output["token_logits"] for output in outputs])
    answer_logits = torch.cat([output["answer_logits"] for output in outputs])
    gold = torch.cat([batch["token_labels"] for batch in batches])
    weights = torch.cat([batch["token_weights"] for batch in batches])
    known = gold != -100
    target = gold.masked_fill(~known, 0.)[:, None, :].expand_as(token_logits)
    factors = known[:, None, :] * weights[:, None, :] * mask[None, :, None]
    denominator = max(float((known * weights).sum()), 1.) * mask.sum().clamp_min(1)
    token = (F.binary_cross_entropy_with_logits(token_logits, target, reduction="none",
             pos_weight=torch.tensor(token_pos)) * factors).sum() / denominator
    selected = answer_logits.max(dim=0).values
    answer = (F.binary_cross_entropy_with_logits(selected, torch.full_like(selected, float(label)),
              reduction="none", pos_weight=torch.tensor(answer_pos)) * mask).sum() / mask.sum().clamp_min(1)
    (scale * (token_weight * token + answer_weight * answer)).backward()
    return token.item(), answer.item()


@pytest.mark.parametrize("count", [1, 2])
def test_single_forward_has_same_dropout_gradients_as_replay_and_fewer_forwards(count):
    first = model(.2)
    second = copy.deepcopy(first)
    samples, mask = windows(count), torch.tensor([1, 0, 1, 1, 0], dtype=torch.float32)
    state = torch.get_rng_state()
    slow_stats, fast_stats = {}, {}
    expected = document_backward(first, Tokenizer(), samples, 1, mask, device="cpu", fast_path=False,
                                 token_pos_weight=1.7, answer_pos_weight=.8, stats=slow_stats)
    torch.set_rng_state(state)
    actual = document_backward(second, Tokenizer(), samples, 1, mask, device="cpu",
                               token_pos_weight=1.7, answer_pos_weight=.8, stats=fast_stats)
    assert actual == pytest.approx(expected, abs=1e-6)
    assert_gradients(first, second)
    assert fast_stats == {"fast_documents": 1, "forward_calls": 1}
    assert slow_stats["forward_calls"] == 2


def test_long_document_rng_replay_matches_weighted_full_graph_with_soft_and_unknown_labels():
    reference = model(.2)
    bounded = copy.deepcopy(reference)
    samples = windows(5)
    samples[1]["token_labels"][-1] = -100.
    mask = torch.tensor([1, 0, 1, 1, 0], dtype=torch.float32)
    state = torch.get_rng_state()
    expected = full_graph(reference, Tokenizer(), samples, 1, mask)
    torch.set_rng_state(state)
    stats = {}
    actual = document_backward(bounded, Tokenizer(), samples, 1, mask, device="cpu", windows_per_forward=2,
        token_pos_weight=1.7, answer_pos_weight=.8, token_loss_weight=.6, answer_loss_weight=1.3,
        scale=.25, return_tensors=True, stats=stats)
    assert tuple(float(value) for value in actual) == pytest.approx(expected, abs=1e-6)
    assert all(not value.requires_grad for value in actual)
    assert_gradients(reference, bounded)
    assert stats == {"replay_documents": 1, "forward_calls": 6}


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_small_document_batch_preserves_per_document_normalization_and_scales(padding_side):
    reference = model()
    batched = copy.deepcopy(reference)
    tokenizer = Tokenizer()
    tokenizer.padding_side = padding_side
    documents = [
        {"windows": windows(1, length=4), "answer_label": 0,
         "head_mask": torch.tensor([1, 1, 0, 0, 1]), "scale": .25},
        {"windows": windows(1, length=7), "answer_label": 1,
         "head_mask": torch.tensor([0, 1, 1, 1, 1]), "scale": .5},
    ]
    documents[0]["windows"][0]["token_weights"][-1] = .05
    expected = [document_backward(reference, tokenizer, d["windows"], d["answer_label"], d["head_mask"],
                device="cpu", scale=d["scale"], token_pos_weight=2.1, answer_pos_weight=.7) for d in documents]
    stats = {}
    actual = documents_backward(batched, tokenizer, documents, device="cpu", windows_per_forward=2,
                                token_pos_weight=2.1, answer_pos_weight=.7, stats=stats)
    for pair, wanted in zip(actual, expected):
        assert pair == pytest.approx(wanted, abs=1e-6)
    assert_gradients(reference, batched)
    assert stats == {"batched_documents": 2, "fast_documents": 2, "forward_calls": 1}


def test_all_unknown_tokens_have_zero_token_loss_but_answer_branch_still_trains():
    detector = model()
    token, answer = document_backward(detector, Tokenizer(), windows(1, unknown=True), 1,
                                      torch.ones(5), device="cpu")
    assert token == 0. and answer > 0.
    assert detector.heads[0].answer[-1].weight.grad.abs().sum() > 0
    assert detector.heads[0].token[-1].weight.grad.abs().sum() == 0


def test_tied_max_answer_windows_choose_first_window_like_original_argmax():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.answer_values = nn.Parameter(torch.zeros(3, 5))
            self.token_values = nn.Parameter(torch.zeros(3, 5, 5))

        def forward(self, input_ids, **kwargs):
            index = input_ids[:, 2] - 3
            return {"token_logits": self.token_values[index], "answer_logits": self.answer_values[index]}

    detector = Tied()
    document_backward(detector, Tokenizer(), windows(3), 1, torch.ones(5), device="cpu", windows_per_forward=3)
    assert detector.answer_values.grad[0].abs().sum() > 0
    assert detector.answer_values.grad[1:].abs().sum() == 0


def test_documents_over_window_budget_use_bounded_sequential_paths():
    detector = model()
    documents = [{"windows": windows(count), "answer_label": i % 2, "head_mask": torch.ones(5), "scale": .5}
                 for i, count in enumerate((1, 5))]
    stats = {}
    values = documents_backward(detector, Tokenizer(), documents, device="cpu", windows_per_forward=2, stats=stats)
    assert len(values) == 2 and stats["forward_calls"] == 7
    assert stats["fast_documents"] == stats["replay_documents"] == 1


def test_autocast_bfloat16_keeps_loss_float32_and_scaler_owns_backward():
    class Scaler:
        def __init__(self):
            self.calls = 0

        def scale(self, loss):
            self.calls += 1
            return loss * 2

    detector, scaler = model(), Scaler()
    values = document_backward(detector, Tokenizer(), windows(1), 1, torch.ones(5), device="cpu",
                               autocast_dtype=torch.bfloat16, grad_scaler=scaler, return_tensors=True)
    assert scaler.calls == 1 and all(value.dtype == torch.float32 for value in values)
    assert all(torch.isfinite(value) for value in values)


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_invalid_window_budget_rejected(budget):
    with pytest.raises(ValueError, match="windows_per_forward"):
        documents_backward(model(), Tokenizer(), [], device="cpu", windows_per_forward=budget)


def test_nonfinite_loss_rejected():
    detector = model()
    with torch.no_grad():
        detector.heads[0].answer[-1].bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="sonlu"):
        document_backward(detector, Tokenizer(), windows(1), 1, torch.ones(5), device="cpu")
