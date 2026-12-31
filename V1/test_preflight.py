"""Real model preflight is early and does not alter training state."""
from pathlib import Path

import pytest
import torch

from halludet.checkpoints import capture_rng_state
from halludet.preflight import check_model


@pytest.fixture
def detector(tmp_path):
    import tokenizers
    import transformers
    from halludet.model import SharedEncoderDetector
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "two": 4}, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
                                                    cls_token="[CLS]", sep_token="[SEP]", model_max_length=64)
    config = transformers.ModernBertConfig(vocab_size=5, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=64,
        pad_token_id=0, bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3, reference_compile=False)
    encoder = transformers.ModernBertModel(config)
    return SharedEncoderDetector(encoder), tokenizer


def test_real_modernbert_preflight_preserves_rng_parameters_grads_and_individual_modes(detector):
    model, tokenizer = detector
    model.train()
    model.heads[0].eval()
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    modes = [module.training for module in model.modules()]
    rng = capture_rng_state()
    report = check_model(model, tokenizer, device="cpu", max_length=32)
    assert report["status"] == "passed" and report["heads"] == 5 and report["forward_backward"]
    assert torch.equal(torch.get_rng_state(), rng["torch_cpu"])
    assert modes == [module.training for module in model.modules()]
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in before.items())
    assert all(torch.equal(parameter.grad, torch.ones_like(parameter)) for parameter in model.parameters())


def test_failed_preflight_preserves_state_and_reports_early_failure(detector, monkeypatch):
    model, tokenizer = detector
    model.eval()
    model.register_buffer("runtime_counter", torch.tensor(2.))
    rng = torch.get_rng_state()

    def broken(**kwargs):
        torch.rand(10)
        model.runtime_counter.add_(1.)
        model.register_buffer("temporary_runtime_buffer", torch.tensor(9.))
        raise RuntimeError("Python.h: native Triton override")

    monkeypatch.setattr(model.encoder, "forward", broken)
    with pytest.raises(RuntimeError, match="Python.h"):
        check_model(model, tokenizer, device="cpu", max_length=32)
    assert torch.equal(torch.get_rng_state(), rng) and not model.training
    assert all(parameter.grad is None for parameter in model.parameters())
    assert model.runtime_counter.item() == 2 and "temporary_runtime_buffer" not in model._buffers


def test_training_preflight_failure_does_not_touch_existing_checkpoint_or_open_sources(tmp_path, detector, monkeypatch):
    import halludet.trainer as trainer
    from halludet.config import load_config
    model, tokenizer = detector
    settings = load_config(overrides={"output_dir": str(tmp_path / "run"), "device": "cpu", "max_length": 32})
    checkpoint = Path(settings["output_dir"]) / "model_checkpoints"
    checkpoint.mkdir(parents=True)
    latest = checkpoint / "latest.json"
    latest.write_text('{"checkpoint":"unchanged"}', encoding="utf-8")
    monkeypatch.setattr(trainer, "load_training_checkpoint", lambda *args, **kwargs:
                        dict(model=model, tokenizer=tokenizer, progress={}))

    def fail(*args, **kwargs):
        raise RuntimeError("preflight fixture failure")

    monkeypatch.setattr(trainer, "check_model", fail)
    monkeypatch.setattr(trainer, "get_dataset_iterator", lambda *args, **kwargs:
                        pytest.fail("A dataset was opened before preflight passed"))
    with pytest.raises(RuntimeError, match="preflight fixture"):
        trainer.train(settings)
    assert latest.read_text(encoding="utf-8") == '{"checkpoint":"unchanged"}'
    assert list(checkpoint.iterdir()) == [latest]
