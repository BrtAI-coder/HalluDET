"""CPU inference for the validated Xenova Ernie-M-large INT8 NLI model."""

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from .providers import ProviderError, _nli_label_map


MODEL_NAME = "Xenova/ernie-m-large-mnli-xnli (INT8)"
MODEL_REVISION = "2a1875e6dcb605add1c49b8634336edde670d06c"
WEIGHT_SHA256 = "1a066b5eb6c9bf1ed5f4ec868ba0f933ac76783879fbda4167cbd4b9f1afbe10"


def _runtime():
    try:
        import onnxruntime
    except ModuleNotFoundError as exc:
        if exc.name != "onnxruntime":
            raise
        cached = Path(__file__).resolve().parents[1] / ".cache" / "onnx-runtime"
        if not (cached / "onnxruntime").is_dir():
            raise ImportError("Install onnxruntime for ERNIE-M INT8 inference") from exc
        sys.path.insert(0, str(cached))
        import onnxruntime
    return onnxruntime


class ONNXNLI:
    """A three-label NLI classifier using the packaged ONNX CPU provider."""

    def __init__(self, model_dir, *, model_name=MODEL_NAME, max_length=512):
        import numpy as np
        from ._ernie_m_tokenizer import ErnieMTokenizer

        self.np = np
        self.model_name = model_name
        self.max_length = int(max_length)
        if not 1 <= self.max_length <= 512:
            raise ValueError("ERNIE-M NLI max_length must be between 1 and 512")
        self.device = "cpu"
        root = Path(model_dir)
        weights = root / "onnx" / "model_int8.onnx"
        assets = (weights, root / "config.json", root / "vocab.txt", root / "sentencepiece.bpe.model")
        missing = [str(path) for path in assets if not path.is_file()]
        if missing:
            raise FileNotFoundError("ERNIE-M INT8 assets missing: " + ", ".join(missing))
        config = json.loads((root / "config.json").read_text(encoding="utf-8-sig"))
        labels = config.get("id2label") or {}
        self.label_map = _nli_label_map(SimpleNamespace(num_labels=len(labels), id2label=labels))
        with weights.open("rb") as stream:
            weight_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        self.resolved_revision = MODEL_REVISION if weight_hash == WEIGHT_SHA256 else None
        # Use the official legacy tokenizer from the validated V2 benchmark,
        # whose pair formatting includes two consecutive separators.
        self.tokenizer = ErnieMTokenizer(str(root / "sentencepiece.bpe.model"),
                                         vocab_file=str(root / "vocab.txt"))
        ort = _runtime()
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(weights), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        dtypes = {"tensor(int64)": np.int64, "tensor(int32)": np.int32}
        self.inputs = {}
        for inp in self.session.get_inputs():
            if inp.type not in dtypes:
                raise ProviderError(f"Unsupported ERNIE-M input type: {inp.name} ({inp.type})")
            self.inputs[inp.name] = dtypes[inp.type]

    def predict(self, premise, hypothesis):
        np = self.np
        encoded = self.tokenizer(premise, hypothesis, truncation="only_first",
                                 max_length=self.max_length, return_tensors="np",
                                 return_attention_mask=True, return_token_type_ids=True)
        if any(name not in encoded for name in self.inputs):
            raise ProviderError("ERNIE-M model inputs do not match its tokenizer")
        feed = {name: np.asarray(encoded[name], dtype=dtype)
                for name, dtype in self.inputs.items()}
        logits = np.asarray(self.session.run(None, feed)[0], dtype=np.float64).reshape(-1)
        if logits.shape != (3,) or not np.isfinite(logits).all():
            raise ProviderError("NLI model returned invalid logits")
        exp = np.exp(logits - logits.max())
        probabilities = exp / exp.sum()
        return {self.label_map[index]: float(value) for index, value in enumerate(probabilities)}
