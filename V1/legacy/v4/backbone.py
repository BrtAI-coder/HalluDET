"""Load the encoder without requiring a runtime C/Triton compiler.

Transformers 4.x ModernBERT auto-enables reference_compile when Triton is
installed. Managed GPU notebooks may lack Python development headers even
though CUDA works. Native PyTorch SDPA keeps GPU execution without that JIT
dependency or optional Flash Attention rotary kernels.

The shared runtime policy also disables PyTorch's Python-native CUDA DSL
overrides, which can otherwise JIT ordinary eager bmm inside rotary embeddings.
"""


def load_encoder(path, *, config=None, **options):
    from .runtime import configure_runtime
    configure_runtime()
    from transformers import AutoConfig, AutoModel

    if config is None:
        config_options = {key: options[key] for key in ("revision", "cache_dir", "local_files_only") if key in options}
        config = AutoConfig.from_pretrained(path, **config_options)
    if config.model_type == "modernbert":
        config.reference_compile = False
        options["attn_implementation"] = "sdpa"
    return AutoModel.from_pretrained(path, config=config, **options)
