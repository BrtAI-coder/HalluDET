"""Portable ATen CUDA execution without Python-native DSL/JIT requirements.

Recent PyTorch builds can route even eager torch.bmm to a Triton kernel.
Disabling ModernBERT reference_compile alone does not control that registry.
This policy keeps compiled ATen/CUDA libraries, AMP, SDPA and fused AdamW,
while opting out of optional Python-native CUDA operation overrides.
"""
import importlib
import os
from pathlib import Path
import platform
import sys
import sysconfig


def prepare_environment():
    """Set policy before importing Torch; safe with standard-library-only Python."""
    already_imported = "torch" in sys.modules
    os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    include = sysconfig.get_path("include")
    return {"python": platform.python_version(), "torch_already_imported": already_imported,
            "TORCH_DISABLE_NATIVE_JIT": "1", "TORCH_COMPILE_DISABLE": "1",
            "python_h_present": bool(include and (Path(include) / "Python.h").is_file())}


def _optional_torch_module(torch_module, name):
    """Do not accidentally import a real Torch module when testing a fake one."""
    if getattr(torch_module, "__name__", None) != "torch":
        return None
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name or (exc.name and name.startswith(exc.name + ".")):
            return None
        raise


def configure_runtime(torch_module=None):
    """Apply the policy to newly imported or already initialized Torch.

    The documented python_native API is preferred. Older builds which expose
    only its registry use the equivalent explicit deregistration method.
    Older Torch releases without this feature need only the environment flags.
    Native overrides are process-wide; unrelated notebook GPU operations also
    use ordinary ATen CUDA until their flags are explicitly re-enabled.
    """
    environment = prepare_environment()
    if torch_module is None:
        torch_module = importlib.import_module("torch")
    report = {"environment": environment, "torch": str(getattr(torch_module, "__version__", "unknown")),
              "native_cuda_overrides": "not_available", "method": "environment",
              "cuda_execution": "preserved", "reference_compile": False, "attention": "sdpa"}
    try:
        backends = getattr(torch_module, "backends", None)
        python_native = getattr(backends, "python_native", None)
        if python_native is None:
            python_native = _optional_torch_module(torch_module, "torch.backends.python_native")
        disable = getattr(python_native, "disable_dispatch_keys", None)
        if callable(disable):
            disable("CUDA")
            report.update(native_cuda_overrides="disabled", method="torch.backends.python_native.disable_dispatch_keys")
        else:
            native = getattr(torch_module, "_native", None)
            registry = getattr(native, "registry", None)
            if registry is None:
                registry = _optional_torch_module(torch_module, "torch._native.registry")
            deregister = getattr(registry, "deregister_op_overrides", None)
            if callable(deregister):
                deregister(disable_dispatch_keys="CUDA")
                report.update(native_cuda_overrides="disabled", method="torch._native.registry.deregister_op_overrides")
            elif native is not None or registry is not None:
                raise RuntimeError("Bu PyTorch sürümünün native CUDA kayıtları güvenli şekilde kapatılamadı.")
        # Torch reads TORCH_COMPILE_DISABLE when this config is first imported.
        # Handle a notebook which imported it before the environment cell too.
        dynamo_config = sys.modules.get("torch._dynamo.config")
        if dynamo_config is not None and hasattr(dynamo_config, "disable"):
            dynamo_config.disable = True
    except Exception as exc:
        raise RuntimeError("V4 CUDA uyumluluk ayarı uygulanamadı. Kernel'ı yeniden başlatıp notebook'u "
                           "ilk hücreden çalıştırın. PyTorch native/JIT ayrıntısı: " + str(exc)) from exc
    return report


def smoke_check(device="cuda", precision="auto", torch_module=None):
    """Check the exact failing outer-product bmm plus SDPA, including backward.

    Uses tiny temporary tensors and restores RNG. Does not load a model or
    corpus, change model weights, or silently switch a requested GPU to CPU.
    """
    if torch_module is None:
        prepare_environment()
        torch_module = importlib.import_module("torch")
    torch = torch_module
    policy = configure_runtime(torch)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("Aygıt cpu, cuda veya auto olmalı.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA smoke kontrolü için GPU ve CUDA PyTorch gerekli.")
    if precision not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError("Precision auto/fp32/fp16/bf16 olmalı.")
    if device == "cpu":
        precision, dtype, cuda_devices = "fp32", None, []
    else:
        if precision == "auto":
            precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("GPU BF16 desteklemiyor; auto veya fp16 kullanın.")
        dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        cuda_devices = [torch.cuda.current_device()]
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.enable_grad():
            # Matches HF RoPE: [batch, channels, 1] @ [batch, 1, positions].
            # RoPE runs in FP32 even when the rest of training uses AMP.
            a = torch.randn(2, 8, 1, device=device, dtype=torch.float32, requires_grad=True)
            b = torch.randn(2, 1, 16, device=device, dtype=torch.float32, requires_grad=True)
            product = torch.bmm(a, b)
            if not torch.allclose(product, a * b):
                raise RuntimeError("Outer-product bmm sonucu beklenen değerle uyuşmuyor.")
            product.square().mean().backward()
            if not all(value.grad is not None and torch.isfinite(value.grad).all() for value in (a, b)):
                raise RuntimeError("Outer-product bmm backward sonlu gradient üretmedi.")
            q, k, v = [torch.randn(1, 2, 16, 8, device=device, requires_grad=True) for _ in range(3)]
            with torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None):
                attention = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                loss = attention.float().square().mean()
            loss.backward()
            if not torch.isfinite(attention).all() or not all(
                    value.grad is not None and torch.isfinite(value.grad).all() for value in (q, k, v)):
                raise RuntimeError("SDPA forward/backward sonlu sonuç üretmedi.")
            if device == "cuda":
                torch.cuda.synchronize()
    except Exception as exc:
        raise RuntimeError("V4 aygıt kontrolü başarısız; eğitim başlatılmadı. Kernel'ı yeniden başlatıp "
                           "ilk hücreden çalıştırın. Ayrıntı: " + str(exc)) from exc
    return {"status": "passed", "device": device, "precision": precision,
            "checks": ["outer_product_bmm_forward_backward", "sdpa_forward_backward"], "policy": policy}
