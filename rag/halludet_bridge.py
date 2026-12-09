"""Read-only inference adapter to the project's existing portable V4 model."""
import importlib
import importlib.util
import hashlib
import os
from pathlib import Path
import re
import sys


def _v4_source_path():
    """Find source beside the portable launcher or in the full repository.

    A package loaded by zipimport has no ordinary parent directory containing
    V4. The launcher therefore supplies its own source root explicitly.
    """
    supplied = os.environ.get("HALLUDET_V4_ROOT") or os.environ.get("HALLUDET_V4_SOURCE_DIR")
    root = Path(supplied).expanduser() if supplied else Path(__file__).resolve().parents[1] / "v4"
    path = (root / "halludet.py").resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Existing V4 source not found: {path}")
    return path


def _v4_modules():
    # A private package prevents collisions with another installed halludet.
    path = _v4_source_path()
    # Different uploaded folders must not reuse a prior notebook's modules.
    identity = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
    name = "_halludet_rag_v4_" + identity
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[str(path.parent)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        try:
            spec.loader.exec_module(package)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    runtime = importlib.import_module(name + ".runtime")
    runtime.prepare_environment()
    runtime.configure_runtime()
    return tuple(importlib.import_module(name + "." + module) for module in ("checkpoints", "model", "calibrator_base"))


class HalluDETBridge:
    """Load verified local/Hub weights once and retain the V4 output contract."""
    def __init__(self, checkpoint, device="auto", *, revision=None, cache_dir=None):
        import torch
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        selected = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = selected if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        source = str(checkpoint)
        local = Path(source).expanduser()
        hub_source = bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", source))
        if not local.exists() and not hub_source:
            raise FileNotFoundError(f"Local HalluDET checkpoint not found: {local.resolve()}")
        checkpoints, model_module, base_module = _v4_modules()
        if local.exists():
            path = local.resolve()
            if path.is_dir() and not (path / "manifest.json").is_file() and not (path / "latest.json").is_file():
                path = checkpoints.checkpoint_directory(path)
            self.loaded = checkpoints.load_training_checkpoint(path, device=self.device, inference_only=True)
        else:
            # The existing V4 loader pins the Hub commit, validates model-file
            # paths and hashes, and does not load optimizer state for inference.
            self.loaded = base_module.load_base_checkpoint(source, revision=revision,
                                                           cache_dir=cache_dir, device=self.device)
        self.loaded["model"].eval().requires_grad_(False)
        self._predict = model_module.predict_record

    def predict(self, question, answer):
        if not isinstance(question, str) or not isinstance(answer, str) or not answer.strip():
            raise ValueError("question and a nonempty answer must be strings")
        settings = self.loaded["settings"]
        return self._predict(self.loaded["model"], self.loaded["tokenizer"], question, answer,
            max_length=settings["max_length"], stride=settings["stride"],
            max_question_tokens=settings["max_question_tokens"], batch_size=settings["windows_per_forward"],
            device=self.device, threshold=settings["threshold"])
