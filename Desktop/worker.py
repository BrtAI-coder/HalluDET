"""Run the selected V2 model providers in one persistent desktop worker."""
import gc
import json
import os
import shutil
import tempfile
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if not (HERE / "web_verifier").exists():
    sys.path.insert(0, str(HERE.parent / "V2"))

from service import CUSTOM_MODEL, DEFAULT_NLI
from web_verifier.planner import MODELS as QWEN_MODELS, model_id

ERNIE_MODEL = "Xenova/ernie-m-large-mnli-xnli (INT8)"
ERNIE_REPO = "Xenova/ernie-m-large-mnli-xnli"
ERNIE_REVISION = "2a1875e6dcb605add1c49b8634336edde670d06c"
ERNIE_FOLDER = "xenova-ernie-m-large-mnli-xnli-int8"
ERNIE_FILES = ("config.json", "sentencepiece.bpe.model", "vocab.txt", "onnx/model_int8.onnx")
ERNIE_WEIGHT_BYTES = 562_905_520
protocol = None


def send(kind, **values):
    print(json.dumps({"type": kind, **values}, ensure_ascii=False, allow_nan=False),
          file=protocol, flush=True)


def known_caches():
    """Project and standard Hugging Face cache locations on this computer."""
    launch = Path(os.getenv("HALLUGUARD_LAUNCH_DIR", HERE))
    for parent in (launch, *launch.parents, HERE.parent):
        yield parent / "V2" / ".cache" / "models"
        yield parent / "V1" / "legacy" / "halludet_v4_cache" / "huggingface"
    if os.getenv("HF_HUB_CACHE"):
        yield Path(os.environ["HF_HUB_CACHE"])
    if os.getenv("HF_HOME"):
        yield Path(os.environ["HF_HOME"]) / "hub"
    yield Path.home() / ".cache" / "huggingface" / "hub"


def complete_snapshot(directory):
    """A config-only or partially downloaded cache is not a usable model."""
    snapshots = directory / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = sorted((p for p in snapshots.iterdir() if p.is_dir()),
                        key=lambda path: path.stat().st_mtime, reverse=True)
    ref = directory / "refs" / "main"
    if ref.is_file():
        try:
            preferred = snapshots / ref.read_text(encoding="utf-8").strip()
            if preferred in candidates:
                candidates.remove(preferred)
                candidates.insert(0, preferred)
        except OSError:
            pass
    for snapshot in candidates:
        if not (snapshot / "config.json").is_file():
            continue
        for filename in ("model.safetensors", "pytorch_model.bin"):
            weights = snapshot / filename
            if weights.is_file() and weights.stat().st_size:
                return snapshot
            index = snapshot / (filename + ".index.json")
            if index.is_file():
                try:
                    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                    if shards and all((snapshot / path).is_file() and (snapshot / path).stat().st_size
                                      for path in shards):
                        return snapshot
                except (OSError, ValueError, KeyError, TypeError):
                    continue
    return None


def copy_cached_model(source, target):
    """Import cached weights while preserving the original cache."""
    if target.exists():
        shutil.copytree(source, target, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("blobs", "*.incomplete", "__pycache__", "download.py", "evaluate.py"))
        return
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="seed-") as temporary:
        staging = Path(temporary) / target.name
        shutil.copytree(source, staging,
                        ignore=shutil.ignore_patterns("blobs", "*.incomplete", "__pycache__", "download.py", "evaluate.py"))
        staging.rename(target)


def seed_hf_cache(cache, name):
    """Reuse a complete local Hugging Face checkpoint rather than downloading it again."""
    folder = "models--" + name.replace("/", "--")
    target = cache / folder
    snapshot = complete_snapshot(target)
    if snapshot:
        return snapshot.name
    for root in known_caches():
        source = root / folder
        if source.resolve() == target.resolve() or not complete_snapshot(source):
            continue
        try:
            copy_cached_model(source, target)
        except OSError:
            traceback.print_exc(file=sys.stderr)
            continue
        snapshot = complete_snapshot(target)
        if snapshot:
            return snapshot.name
    return None


def complete_ernie(directory):
    weight = directory / ERNIE_FILES[-1]
    return (all((directory / name).is_file() for name in ERNIE_FILES)
            and weight.stat().st_size == ERNIE_WEIGHT_BYTES)


def ernie_cache(cache):
    target = cache / ERNIE_FOLDER
    if complete_ernie(target):
        return target
    for root in known_caches():
        source = root / ERNIE_FOLDER
        if source.resolve() == target.resolve() or not complete_ernie(source):
            continue
        try:
            copy_cached_model(source, target)
        except OSError:
            traceback.print_exc(file=sys.stderr)
            continue
        if complete_ernie(target):
            return target
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=ERNIE_REPO, revision=ERNIE_REVISION, local_dir=str(target),
                      allow_patterns=list(ERNIE_FILES))
    if not complete_ernie(target):
        raise RuntimeError("ERNIE-M INT8 dosyaları eksik veya indirme tamamlanmadı.")
    return target


def model_signature(job):
    """Capture all inference settings, including custom IDs, for model reuse."""
    planner = job["model"]
    nli = job.get("nli_model", DEFAULT_NLI)
    return (planner, job.get("planner_ollama", "") if planner == CUSTOM_MODEL else "",
            nli, job.get("nli_ollama", "") if nli == CUSTOM_MODEL else "",
            job["device"], job["cache_dir"])


def build_verifier(job, progress=lambda stage: None):
    from web_verifier.ollama_runtime import GenerativeNLI, OllamaGenerator
    from web_verifier.pipeline import WebVerifier
    from web_verifier.planner import QwenPlanner, TransformersGenerator
    from web_verifier.providers import DuckDuckGoSearch, TransformersNLI, WebReader

    planner_choice, planner_ollama, nli_choice, nli_ollama, device, cache_dir = model_signature(job)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    # Avoid importing PyTorch when both selected providers use Ollama/ONNX.
    dedicated_transformer = (nli_choice != ERNIE_MODEL and nli_choice != CUSTOM_MODEL
                              and ":" not in nli_choice)
    if planner_choice != CUSTOM_MODEL or dedicated_transformer:
        import torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))

    progress("İddia ve sorgu modeli hazırlanıyor")
    if planner_choice == CUSTOM_MODEL:
        generator = OllamaGenerator(planner_ollama)
        planner_backend = "ollama"
    else:
        revision = seed_hf_cache(cache, model_id(planner_choice))
        generator = TransformersGenerator(planner_choice, device=device, cache_dir=str(cache), revision=revision)
        planner_backend = "transformers"

    progress("Seçilen NLI modeli hazırlanıyor")
    if nli_choice == ERNIE_MODEL:
        from web_verifier.onnx_nli import ONNXNLI
        nli = ONNXNLI(ernie_cache(cache), model_name=ERNIE_MODEL)
        nli_backend = "onnxruntime"
    elif nli_choice == CUSTOM_MODEL or ":" in nli_choice:
        ollama_id = nli_ollama if nli_choice == CUSTOM_MODEL else nli_choice
        judge = (generator if planner_backend == "ollama" and generator.model_name == ollama_id
                 else OllamaGenerator(ollama_id, max_new_tokens=256))
        nli = GenerativeNLI(judge)
        nli_backend = "ollama"
    elif nli_choice in QWEN_MODELS:
        name = model_id(nli_choice)
        if planner_backend == "transformers" and generator.model_name == name:
            judge = generator
        else:
            revision = seed_hf_cache(cache, name)
            # A second language model uses CPU so the planner retains GPU memory.
            judge = TransformersGenerator(nli_choice, device="cpu", cache_dir=str(cache),
                                          revision=revision, max_new_tokens=256)
        nli = GenerativeNLI(judge)
        nli_backend = "transformers_llm"
    else:
        revision = seed_hf_cache(cache, nli_choice)
        nli = TransformersNLI(nli_choice, device="cpu", cache_dir=str(cache), revision=revision)
        nli_backend = "transformers_nli"

    verifier = WebVerifier(DuckDuckGoSearch(), WebReader(), nli, QwenPlanner(generator))
    metadata = {"planner": generator.model_name, "planner_revision": generator.resolved_revision,
                "planner_backend": planner_backend, "nli": nli.model_name,
                "nli_revision": nli.resolved_revision, "nli_backend": nli_backend}
    return verifier, metadata


def main():
    global protocol
    # Reserve stdout for the application protocol; models may print diagnostics.
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    protocol = sys.stdout
    sys.stdout = sys.stderr
    verifier, signature, metadata = None, None, None
    for line in sys.stdin:
        try:
            job = json.loads(line)
            key = model_signature(job)
            if verifier is None or key != signature:
                verifier = None
                gc.collect()
                if "torch" in sys.modules:
                    torch = sys.modules["torch"]
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                verifier, metadata = build_verifier(job, lambda stage: send("progress", stage=stage))
                signature = key
            send("progress", stage="İddialar çıkarılıyor ve web kanıtları inceleniyor")
            result = verifier.verify(job["question"], job["answer"])
            result["models"] = metadata
            if metadata["nli_backend"] in ("ollama", "transformers_llm"):
                # Categorical judge labels are projected for V2 aggregation.
                result["probability_kind"] = "llm_label_projection"
            result["search"] = "duckduckgo"
            send("result", result=result)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            send("error", error=f"{type(exc).__name__}: {exc}"[:3000])


if __name__ == "__main__":
    main()

