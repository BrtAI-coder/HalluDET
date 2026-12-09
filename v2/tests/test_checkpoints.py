"""Checkpoint tests are offline and never use the user's active GPU training."""
import copy
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from halludet import checkpoints


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 4)

    def forward(self, inputs):
        return self.linear(inputs)

    def save_pretrained(self, folder, safe_serialization=True):
        from safetensors.torch import save_file
        folder = Path(folder)
        folder.mkdir(parents=True)
        (folder / "config.json").write_text('{"model_type":"fixture"}', encoding="utf-8")
        save_file(self.state_dict(), str(folder / "model.safetensors"))


class TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TinyEncoder()
        self.heads = nn.ModuleList(nn.Linear(4, 1) for _ in range(5))
        self.hidden_size, self.num_heads, self.dropout_rate = 4, 5, .1

    def forward(self, inputs):
        hidden = self.encoder(inputs)
        return torch.stack([head(hidden) for head in self.heads]).mean(0)


class TinyTokenizer:
    def save_pretrained(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True)
        (folder / "tokenizer_config.json").write_text('{"fixture":true}', encoding="utf-8")


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    # Use system CPU Torch even on a machine whose separate .venv runs a GPU job.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)


@pytest.fixture
def training():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    model = TinyDetector()
    tokenizer = TinyTokenizer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    return model, tokenizer, optimizer


def update(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    inputs = torch.randn(4, 3) + random.random() + float(np.random.rand())
    loss = model(inputs).square().mean()
    loss.backward()
    optimizer.step()


def test_resume_reproduces_optimizer_parameters_and_all_cpu_rng(tmp_path, training):
    model, tokenizer, optimizer = training
    update(model, optimizer)
    progress = {"epoch": 1, "committed_examples_in_epoch": 4, "total_optimizer_steps": 1}
    settings = {"encoder_revision": "pinned", "seed": 2026, "max_length": 1024, "max_train_samples": 100}
    folder = checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                progress, settings, {"replay_committed_examples": 4})
    assert checkpoints.resolve_checkpoint(tmp_path) == folder
    assert checkpoints.resolve_checkpoint(tmp_path / "latest.json") == folder
    update(model, optimizer)
    expected = copy.deepcopy(model.state_dict())
    expected_random = (random.random(), float(np.random.rand()), torch.rand(3))

    # Initialization and a deterministic stream replay may consume RNG; restore
    # the saved state only after both have finished.
    restored = TinyDetector()
    new_optimizer = torch.optim.AdamW(restored.parameters(), lr=.9, foreach=False)
    loaded = checkpoints.load_training_checkpoint(tmp_path, model=restored, tokenizer=tokenizer,
                expected_settings=settings)
    random.random(); np.random.rand(); torch.rand(9)
    checkpoints.restore_training_state(loaded, new_optimizer)
    assert loaded["progress"] == progress
    assert loaded["stream_state"] == {"replay_committed_examples": 4}
    assert new_optimizer.param_groups[0]["lr"] == .01
    assert new_optimizer.param_groups[0]["foreach"] is False
    update(restored, new_optimizer)
    assert all(torch.equal(expected[key], value) for key, value in restored.state_dict().items())
    actual_random = (random.random(), float(np.random.rand()), torch.rand(3))
    assert actual_random[:2] == expected_random[:2]
    assert torch.equal(actual_random[2], expected_random[2])


def test_training_state_is_weights_only_safe_and_save_does_not_consume_rng(tmp_path, training):
    model, tokenizer, optimizer = training
    before = checkpoints.capture_rng_state()
    expected = (random.random(), float(np.random.randn()), torch.rand(2))
    checkpoints.restore_rng_state(before)
    folder = checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                                                {"optimizer_steps": 0}, {})
    state = torch.load(folder / "training_state.pt", weights_only=True, map_location="cpu")
    assert state["rng"]["numpy"]["algorithm"] == "MT19937"
    assert isinstance(state["rng"]["numpy"]["keys"], list)
    actual = (random.random(), float(np.random.randn()), torch.rand(2))
    assert actual[:2] == expected[:2] and torch.equal(actual[2], expected[2])


def test_interrupted_save_keeps_last_good_checkpoint_and_cleans_staging(tmp_path, training, monkeypatch):
    model, tokenizer, optimizer = training
    good = checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                                                {"optimizer_steps": 1}, {})
    latest = (tmp_path / "latest.json").read_bytes()

    def broken_save(*args, **kwargs):
        raise OSError("simulated disk disconnect")

    monkeypatch.setattr(model.encoder, "save_pretrained", broken_save)
    with pytest.raises(OSError, match="disconnect"):
        checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                                            {"optimizer_steps": 2}, {})
    assert (tmp_path / "latest.json").read_bytes() == latest
    assert checkpoints.resolve_checkpoint(tmp_path) == good
    assert not list(tmp_path.glob("*.partial"))


def test_failed_latest_pointer_write_keeps_old_pointer(tmp_path, training, monkeypatch):
    model, tokenizer, optimizer = training
    good = checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                                                {"optimizer_steps": 1}, {})
    original = checkpoints._atomic_json

    def write(path, value):
        if Path(path).name == "latest.json":
            raise OSError("pointer write interrupted")
        original(path, value)

    monkeypatch.setattr(checkpoints, "_atomic_json", write)
    with pytest.raises(OSError, match="pointer"):
        checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                                            {"optimizer_steps": 2}, {})
    assert checkpoints.resolve_checkpoint(tmp_path) == good
    # The orphaned complete version is recoverable by its explicit path.
    assert len(list(tmp_path.glob("checkpoint-*"))) == 2


def test_corrupt_or_missing_files_are_never_accepted(tmp_path, training):
    model, tokenizer, optimizer = training
    folder = checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                                                 {"optimizer_steps": 1}, {})
    target = folder / "heads.safetensors"
    target.write_bytes(target.read_bytes() + b"broken")
    with pytest.raises(ValueError, match="verification"):
        checkpoints.resolve_checkpoint(tmp_path)
    target.unlink()
    with pytest.raises(ValueError, match="Missing"):
        checkpoints.resolve_checkpoint(folder)


def test_retention_only_removes_completed_owned_children(tmp_path, training):
    model, tokenizer, optimizer = training
    unrelated = tmp_path / "my-model"
    unrelated.mkdir(); (unrelated / "keep.txt").write_text("keep", encoding="utf-8")
    incomplete = tmp_path / "checkpoint-999999999999-aaaaaaaaaaaa"
    incomplete.mkdir(); (incomplete / "partial.txt").write_text("keep", encoding="utf-8")
    saved = [checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
              {"optimizer_steps": i}, {}, keep_last=2) for i in range(4)]
    assert not saved[0].exists() and not saved[1].exists()
    assert saved[2].exists() and saved[3].exists()
    assert unrelated.exists() and incomplete.exists()
    assert checkpoints.resolve_checkpoint(tmp_path) == saved[3]


@pytest.mark.parametrize("changed", [
    {"max_train_samples": 200}, {"epochs": 4}, {"seed": 2},
    {"data_revision": "other"}, {"gradient_accumulation": 8}, {"new_policy": True},
])
def test_resume_rejects_changed_training_contract(changed):
    original = {"max_train_samples": 100, "epochs": 3, "seed": 2026,
                "data_revision": "pinned", "gradient_accumulation": 4}
    with pytest.raises(ValueError, match="Resume settings changed"):
        checkpoints.validate_resume_settings(original, {**original, **changed})


def test_resume_allows_runtime_changes_and_explicit_forks():
    checkpoints.validate_resume_settings({"device": "cuda", "precision": "bf16", "max_train_samples": 100},
                                        {"device": "cpu", "precision": "fp32", "max_train_samples": 100})
    checkpoints.validate_resume_settings({"max_train_samples": 100}, {"max_train_samples": 200},
                                        allow_changes=("max_train_samples",))


def test_latest_cannot_escape_its_directory(tmp_path):
    (tmp_path / "latest.json").write_text(json.dumps({"checkpoint": "../other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="pointer"):
        checkpoints.resolve_checkpoint(tmp_path)


def test_missing_optimizer_requires_explicit_weights_only_handling(tmp_path, training):
    model, tokenizer, _ = training
    folder = checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, None, None,
                                                {"optimizer_steps": 1}, {})
    loaded = checkpoints.load_training_checkpoint(folder, model=TinyDetector(), tokenizer=tokenizer)
    with pytest.raises(ValueError, match="weights-only"):
        checkpoints.restore_training_state(loaded, torch.optim.AdamW(loaded["model"].parameters()))


def test_real_huggingface_encoder_and_fast_tokenizer_auto_load_offline(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from halludet.model import SharedEncoderDetector
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "what": 4, "Paris": 5}, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend,
        unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", model_max_length=64)
    encoder = transformers.BertModel(transformers.BertConfig(vocab_size=6, hidden_size=8,
        intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
        max_position_embeddings=64, hidden_dropout_prob=0., attention_probs_dropout_prob=0.))
    model = SharedEncoderDetector(encoder, dropout=0.).eval()
    inputs = {"input_ids": torch.tensor([[2, 4, 3, 5, 3]]),
              "attention_mask": torch.ones(1, 5, dtype=torch.long),
              "answer_mask": torch.tensor([[False, False, False, True, False]])}
    with torch.no_grad():
        expected = model(**inputs)
    optimizer = torch.optim.AdamW(model.parameters())
    folder = checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                                                {"total_optimizer_steps": 0}, {"max_length": 32})
    loaded = checkpoints.load_training_checkpoint(folder, device="cpu", expected_settings={"max_length": 32})
    restored = loaded["model"].eval()
    with torch.no_grad():
        actual = restored(**inputs)
    assert all(torch.equal(actual[key], expected[key]) for key in expected)
    assert loaded["tokenizer"]("Paris", add_special_tokens=False)["input_ids"] == [5]


def test_cleanup_cannot_delete_outside_the_checkpoint_root(tmp_path):
    root, other = tmp_path / "checkpoints", tmp_path / "unrelated"
    root.mkdir(); other.mkdir()
    (other / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        checkpoints._safe_remove_child(other, root)
    assert (other / "keep.txt").read_text(encoding="utf-8") == "keep"
