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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from halludet import checkpoints


@pytest.mark.parametrize("preferred_exists,legacy_exists", [(False, False), (False, True), (True, False), (True, True)])
def test_checkpoint_directory_uses_browser_safe_writes_and_legacy_resume_without_modifying_files(
        tmp_path, monkeypatch, preferred_exists, legacy_exists):
    preferred = tmp_path / "model_checkpoints"
    legacy = tmp_path / "checkpoints"
    for folder, present in ((preferred, preferred_exists), (legacy, legacy_exists)):
        if present:
            folder.mkdir()
            # Deliberately not a valid pointer: selection must not parse/hash it.
            (folder / "latest.json").write_text("pointer handled by resolver", encoding="utf-8")
            (folder / "keep.txt").write_text(folder.name, encoding="utf-8")
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    monkeypatch.setattr(checkpoints, "resolve_checkpoint", lambda *args, **kwargs:
                        pytest.fail("Directory selection must not resolve or hash model files"))
    expected = preferred if preferred_exists or not legacy_exists else legacy
    assert checkpoints.checkpoint_directory(tmp_path) == expected
    assert checkpoints.checkpoint_directory(tmp_path, for_write=True) == preferred
    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    assert preferred.exists() == preferred_exists and legacy.exists() == legacy_exists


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


def test_legacy_checkpoint_migration_renames_bytes_without_rehashing_model_weights(tmp_path, training, monkeypatch):
    model, tokenizer, optimizer = training
    legacy = tmp_path / "checkpoints"
    folder = checkpoints.save_training_checkpoint(legacy, model, tokenizer, optimizer, None,
                                                {"optimizer_steps": 4}, {})
    (folder / "evaluation.json").write_text('{"accuracy":0.75}', encoding="utf-8")
    before = {path.relative_to(legacy): path.read_bytes() for path in legacy.rglob("*") if path.is_file()}
    original_sha = checkpoints._sha256

    def only_manifest_hash(path):
        assert Path(path).name == "manifest.json", "Migration must not hash large model tensor files"
        return original_sha(path)

    monkeypatch.setattr(checkpoints, "_sha256", only_manifest_hash)
    report = checkpoints.migrate_legacy_checkpoint_directory(tmp_path)
    preferred = tmp_path / "model_checkpoints"
    assert report == {"status": "migrated", "old_directory": str(legacy),
                      "new_directory": str(preferred), "path": str(preferred)}
    assert not legacy.exists() and preferred.is_dir()
    assert {path.relative_to(preferred): path.read_bytes() for path in preferred.rglob("*") if path.is_file()} == before
    assert checkpoints.resolve_checkpoint(preferred, verify=False) == preferred / folder.name
    monkeypatch.setattr(checkpoints, "_sha256", original_sha)
    assert checkpoints.resolve_checkpoint(preferred) == preferred / folder.name


def test_migration_preserves_both_roots_if_preferred_already_exists(tmp_path):
    for name in ("checkpoints", "model_checkpoints"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "keep.txt").write_text(name, encoding="utf-8")
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    report = checkpoints.migrate_legacy_checkpoint_directory(tmp_path)
    assert report["status"] == "existing_preferred" and report["reason"]
    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


def test_migration_fresh_run_does_not_create_any_directories(tmp_path):
    output = tmp_path / "new_run"
    report = checkpoints.migrate_legacy_checkpoint_directory(output)
    assert report["status"] == "not_needed" and not output.exists()


def test_migration_rejects_legacy_symlink_even_when_target_is_missing(tmp_path, monkeypatch):
    legacy = tmp_path / "checkpoints"
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == legacy or original(path))
    with pytest.raises(ValueError, match="symbolic"):
        checkpoints.migrate_legacy_checkpoint_directory(tmp_path)
    assert not legacy.exists() and not (tmp_path / "model_checkpoints").exists()


def test_migration_does_not_replace_preferred_symlink(tmp_path, monkeypatch):
    preferred = tmp_path / "model_checkpoints"
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == preferred or original(path))
    report = checkpoints.migrate_legacy_checkpoint_directory(tmp_path)
    assert report["status"] == "existing_preferred"
    assert list(tmp_path.iterdir()) == []


def test_migration_requires_a_completed_legacy_pointer(tmp_path):
    legacy = tmp_path / "checkpoints"
    legacy.mkdir()
    (legacy / "partial.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="latest.json"):
        checkpoints.migrate_legacy_checkpoint_directory(tmp_path)
    assert (legacy / "partial.txt").read_text(encoding="utf-8") == "keep"
    assert not (tmp_path / "model_checkpoints").exists()


def test_migration_validates_legacy_pointer_before_renaming(tmp_path):
    legacy = tmp_path / "checkpoints"
    legacy.mkdir()
    pointer = legacy / "latest.json"
    pointer.write_text('{"checkpoint":"../outside"}', encoding="utf-8")
    with pytest.raises(ValueError, match="pointer"):
        checkpoints.migrate_legacy_checkpoint_directory(tmp_path)
    assert pointer.read_text(encoding="utf-8") == '{"checkpoint":"../outside"}'
    assert not (tmp_path / "model_checkpoints").exists()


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


def test_zero_retention_preserves_every_checkpoint_and_new_eval_setting_allows_old_resume(tmp_path, training):
    model, tokenizer, optimizer = training
    folders = [checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
               {"optimizer_steps": index}, {}, keep_last=0) for index in range(4)]
    assert all(folder.is_dir() for folder in folders)
    checkpoints.validate_resume_settings({"seed": 2026}, {"seed": 2026, "checkpoint_test_samples": 100})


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


def test_inference_only_loads_saved_weights_without_deserializing_optimizer(tmp_path, training, monkeypatch):
    model, tokenizer, optimizer = training
    folder = checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                                                  {"optimizer_steps": 1}, {"seed": 2026})
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs:
                        pytest.fail("Inference must not deserialize optimizer/RNG payload"))
    loaded = checkpoints.load_training_checkpoint(folder, model=TinyDetector(), tokenizer=tokenizer,
                                                  inference_only=True)
    assert loaded["training_state"] == {}
    assert loaded["settings"]["seed"] == 2026
    assert all(torch.equal(value, loaded["model"].state_dict()[key])
               for key, value in model.state_dict().items())
    with pytest.raises(ValueError, match="inference_only"):
        checkpoints.load_training_checkpoint(folder, model=TinyDetector(), tokenizer=tokenizer,
                                             inference_only=True, restore_rng=True)


def test_model_only_copy_can_be_evaluated_but_cannot_resume_training(tmp_path, training):
    model, tokenizer, optimizer = training
    folder = checkpoints.save_training_checkpoint(tmp_path, model, tokenizer, optimizer, None,
                                                  {"optimizer_steps": 1}, {"seed": 2026})
    (folder / "training_state.pt").unlink()
    with pytest.raises(ValueError, match="training_state.pt"):
        checkpoints.resolve_checkpoint(folder)
    loaded = checkpoints.load_training_checkpoint(folder, model=TinyDetector(), tokenizer=tokenizer,
                                                  inference_only=True)
    assert loaded["settings"]["seed"] == 2026
    assert all(torch.equal(value, loaded["model"].state_dict()[key])
               for key, value in model.state_dict().items())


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
