"""Pinned RAGTruth-TR download and answer-span conversion for encoder training.

The complete translated prompt includes the source evidence and is kept verbatim.
Labels describe support by that evidence, rather than unrestricted world truth.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import urllib.request

from detector_support import atomic_write_json

RAGTRUTH_TR_REPO = "newmindai/RAGTruth-TR"
RAGTRUTH_TR_REVISION = "930930e51bfb83abaee2a7bbc930ee9ee553c68a"
RAGTRUTH_TR_FILE = "data/train-00000-of-00001.parquet"
RAGTRUTH_TR_SIZE = 17097014
RAGTRUTH_TR_SHA256 = "6dddc812729de88ef6351a042f0f295360417be85e7793dea5470a4348ab3d6d"
RAGTRUTH_TR_ROWS = 17790
RAGTRUTH_EN_REPO = "ParticleMedia/RAGTruth"
RAGTRUTH_EN_REVISION = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
_EN_FILES = {
    "response.jsonl": (21458735, "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073"),
    "source_info.jsonl": (15117971, "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b"),
}
RAGTRUTH_TR_SOURCE = {
    "repo": RAGTRUTH_TR_REPO,
    "revision": RAGTRUTH_TR_REVISION,
    "license": "MIT",
    "file": RAGTRUTH_TR_FILE,
    "sha256": RAGTRUTH_TR_SHA256,
    "source_rows": RAGTRUTH_TR_ROWS,
    "token_policy": "Verified half-open answer character spans; unmarked answer tokens are zero. Invalid spans or residual HAL markers are rejected.",
    "answer_label_policy": "1 iff at least one source-unsupported answer span is annotated.",
    "input_policy": "Full translated prompt (question/instruction and source evidence) is the question input; answer text and offsets are unchanged.",
    "source_group_policy": "Original English RAGTruth source_id, mapped by pinned release row order after validating total count, split, task and answer-length ratio. Translated prompts are not reliable group identifiers.",
    "upstream_alignment": {"repo": RAGTRUTH_EN_REPO, "revision": RAGTRUTH_EN_REVISION,
                           "source_groups": 2965, "responses_per_source": 6,
                           "checks": "All 17790 rows match upstream split and task; translated/original answer length ratio is within [0.6,1.8]. Changed native span counts are rejected.",
                           "files": {name: {"size": size, "sha256": checksum}
                                     for name, (size, checksum) in _EN_FILES.items()}},
}
_HAL = re.compile(r"(?:</?HAL>|\[/?HAL\])", re.IGNORECASE)
_DOMAINS = {"QA": "rag_qa", "Summary": "rag_summary", "Data2txt": "rag_data2text"}


def source_metadata():
    return dict(RAGTRUTH_TR_SOURCE)


def _digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _fetch(url, path, *, size=None, checksum=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (size is None or path.stat().st_size == size):
        if checksum is None or _digest(path) == checksum:
            return path
    temporary = path.with_suffix(path.suffix + ".partial")
    print(f"[DOWNLOAD] RAGTruth-TR: {path.name}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as target:
        while chunk := source.read(1024 * 1024):
            target.write(chunk)
    if size is not None and temporary.stat().st_size != size:
        raise ValueError("Incomplete RAGTruth-TR download")
    if checksum is not None and _digest(temporary) != checksum:
        raise ValueError("RAGTruth-TR download SHA256 does not match the pinned source")
    temporary.replace(path)
    return path


def download_ragtruth_tr(folder="data/raw/ragtruth_tr"):
    folder = Path(folder)
    base = f"https://huggingface.co/datasets/{RAGTRUTH_TR_REPO}/resolve/{RAGTRUTH_TR_REVISION}"
    path = _fetch(f"{base}/{RAGTRUTH_TR_FILE}", folder / "original" / Path(RAGTRUTH_TR_FILE).name,
                  size=RAGTRUTH_TR_SIZE, checksum=RAGTRUTH_TR_SHA256)
    _fetch(f"{base}/README.md", folder / "README.source.md")
    atomic_write_json(folder / "source.json", RAGTRUTH_TR_SOURCE)
    return path


def _source_alignment(folder):
    base = f"https://raw.githubusercontent.com/{RAGTRUTH_EN_REPO}/{RAGTRUTH_EN_REVISION}/dataset"
    loaded = {}
    for name, (size, checksum) in _EN_FILES.items():
        path = _fetch(f"{base}/{name}", Path(folder) / "original" / name,
                      size=size, checksum=checksum)
        with path.open(encoding="utf-8") as handle:
            loaded[name] = [json.loads(line) for line in handle if line.strip()]
    responses = loaded["response.jsonl"]
    sources = {row["source_id"]: row for row in loaded["source_info.jsonl"]}
    group_counts = Counter(row["source_id"] for row in responses)
    if len(responses) != RAGTRUTH_TR_ROWS or len(group_counts) != 2965 or set(group_counts.values()) != {6}:
        raise ValueError("Pinned English RAGTruth source grouping does not match the translated release")
    return responses, sources


def iter_ragtruth_tr(folder="data/raw/ragtruth_tr"):
    import pyarrow.parquet as pq
    path = download_ragtruth_tr(folder)
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != RAGTRUTH_TR_ROWS:
        raise ValueError("RAGTruth-TR row count does not match the pinned release")
    responses, sources = _source_alignment(folder)
    index = 0
    for batch in parquet.iter_batches(batch_size=256):
        for raw in batch.to_pylist():
            original = responses[index]
            source = sources[original["source_id"]]
            ratio = len(raw["answer"]) / max(1, len(original["response"]))
            if raw["split"] != original["split"] or raw["task_type"] != source["task_type"] or not .6 <= ratio <= 1.8:
                raise ValueError(f"Cannot verify translated/original source alignment at row {index}")
            raw["_original_source_id"] = original["source_id"]
            raw["_original_response_id"] = original["id"]
            raw["_original_model"] = original["model"]
            raw["_original_span_count"] = len(original["labels"])
            yield raw, index
            index += 1


def ragtruth_tr_record(raw, index):
    """Validate native answer offsets without rewriting answer or evidence text."""
    if type(index) is not int or index < 0:
        raise ValueError("RAGTruth-TR row index must be a nonnegative integer")
    prompt, answer = raw.get("prompt"), raw.get("answer")
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(answer, str) or not answer.strip():
        raise ValueError("RAGTruth-TR prompt and answer must be nonempty text")
    if _HAL.search(prompt) or _HAL.search(answer):
        raise ValueError("Residual HAL annotation markers in model input")
    if raw.get("language") != "tr":
        raise ValueError("Expected RAGTruth-TR language=tr")
    task, source_split = raw.get("task_type"), raw.get("split")
    if task not in _DOMAINS:
        raise ValueError("Unknown RAGTruth-TR task_type")
    if source_split not in ("train", "test"):
        raise ValueError("Unknown RAGTruth-TR source split column")
    labels = raw.get("labels")
    if not isinstance(labels, list):
        raise ValueError("RAGTruth-TR labels must be an explicit list, including for clean answers")
    if "_original_span_count" in raw and len(labels) != raw["_original_span_count"]:
        raise ValueError("Translated hallucination span count differs from the original annotation")
    spans, native = [], []
    for label in labels:
        if not isinstance(label, dict):
            raise ValueError("RAGTruth-TR labels must contain span objects")
        start, end, kind = label.get("start"), label.get("end"), label.get("label")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(answer):
            raise ValueError("RAGTruth-TR span is not a valid answer character interval [start,end)")
        if not answer[start:end].strip():
            raise ValueError("RAGTruth-TR hallucination span is empty or whitespace-only")
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("RAGTruth-TR span is missing its native hallucination type")
        native.append({"start": start, "end": end, "label": kind})
        spans.append({"start": start, "end": end, "label": 1})
    # Binary union is sufficient for any-overlap token supervision; keep native
    # annotations separately so overlapping source types are never lost.
    merged = []
    for span in sorted(spans, key=lambda s: (s["start"], s["end"])):
        if merged and span["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], span["end"])
        else:
            merged.append(dict(span))
    normalized_prompt = " ".join(prompt.casefold().split())
    source_id = (f"ragtruth:{raw['_original_source_id']}" if "_original_source_id" in raw
                 else hashlib.sha256(normalized_prompt.encode("utf-8")).hexdigest())
    return {
        "format": "encoder-hallucination-v1", "id": f"ragtruth-tr-{index}",
        "dataset": "RAGTruth-TR", "domain": _DOMAINS[task], "language": "tr",
        "question": prompt, "answer": answer, "answer_label": int(bool(labels)),
        "char_spans": merged, "annotations_complete": True,
        "source_id": source_id, "source_split": source_split,
        "metadata": {"task_type": task, "source_dataset": raw.get("dataset"),
                     "source_row": index, "repo": RAGTRUTH_TR_REPO,
                     "revision": RAGTRUTH_TR_REVISION, "native_labels": native,
                     "native_span_count": len(native), "annotation_alignment": "native_char_offsets",
                     "original_source_id": raw.get("_original_source_id"),
                     "original_response_id": raw.get("_original_response_id"),
                     "model_id": raw.get("_original_model"),
                     "answer_label_policy": "any_source_unsupported_answer_span",
                     "requires_source_context": True},
    }
