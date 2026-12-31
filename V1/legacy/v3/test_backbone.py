"""Notebook runtimes must not need Python.h to load/train ModernBERT."""
from types import SimpleNamespace

import pytest
import torch

from halludet.backbone import load_encoder


@pytest.mark.parametrize("model_type", ["modernbert", "bert"])
def test_native_loading_policy_preserves_assets_and_disables_modernbert_jit(monkeypatch, model_type):
    import transformers
    config = SimpleNamespace(model_type=model_type, reference_compile=True)
    calls = []
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda path, **kw: config)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda path, **kw: calls.append((path, kw)) or "encoder")
    assert load_encoder("local-encoder", local_files_only=True) == "encoder"
    path, options = calls[0]
    assert path == "local-encoder" and options["local_files_only"]
    assert options["config"] is config
    if model_type == "modernbert":
        assert config.reference_compile is False and options["attn_implementation"] == "sdpa"
    else:
        assert config.reference_compile is True and "attn_implementation" not in options


def test_real_modernbert_forward_backward_and_checkpoint_reload_without_compile(tmp_path, monkeypatch):
    import transformers
    import tokenizers
    from halludet.checkpoints import save_training_checkpoint, load_training_checkpoint
    from halludet.model import SharedEncoderDetector

    config = transformers.ModernBertConfig(vocab_size=16, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=64,
        pad_token_id=0, bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3,
        reference_compile=False)
    original = transformers.ModernBertModel(config)
    base = tmp_path / "base"
    # Simulate an old checkpoint that explicitly requests the compiled path.
    original.config.reference_compile = True
    original.save_pretrained(base, safe_serialization=True)

    def no_compiler(*args, **kwargs):
        raise AssertionError("Runtime compilation must not be used by this portable encoder")

    monkeypatch.setattr(torch, "compile", no_compiler)
    # Transformers 4.57 wraps these at module import time. Block their actual
    # execution as well as any new torch.compile invocation.
    from transformers.models.modernbert import modeling_modernbert
    for class_name, method in (("ModernBertEmbeddings", "compiled_embeddings"), ("ModernBertMLP", "compiled_mlp")):
        layer = getattr(modeling_modernbert, class_name)
        if hasattr(layer, method):
            monkeypatch.setattr(layer, method, no_compiler)
    encoder = load_encoder(base, local_files_only=True)
    assert encoder.config.reference_compile is False and encoder.config._attn_implementation == "sdpa"
    assert all(torch.equal(value, encoder.state_dict()[name]) for name, value in original.state_dict().items())
    model = SharedEncoderDetector(encoder, dropout=0.)
    inputs = dict(input_ids=torch.tensor([[2, 4, 3, 5, 3]]), attention_mask=torch.ones(1, 5, dtype=torch.long),
                  answer_mask=torch.tensor([[False, False, False, True, False]]))
    output = model(**inputs)
    (output["answer_logits"].sum() + output["token_logits"].sum()).backward()
    assert encoder.embeddings.tok_embeddings.weight.grad is not None

    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]"))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint = save_training_checkpoint(tmp_path / "checkpoints", model, tokenizer, optimizer, None,
                                          {"total_optimizer_steps": 0}, {})
    restored = load_training_checkpoint(checkpoint)["model"].eval()
    model.eval()
    with torch.no_grad():
        expected, actual = model(**inputs), restored(**inputs)
    assert all(torch.equal(expected[key], actual[key]) for key in expected)
    assert restored.encoder.config.reference_compile is False
