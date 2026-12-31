"""On-the-fly supervised adapters; no teacher model is run.

Copied and kept self-contained from the v1 conversion policies. All character
intervals index the unchanged answer, while TokenHD keeps soft targets.
"""
from collections import defaultdict
import hashlib
import math
import re

FORMAT = "encoder-hallucination-v1"
QWEN_REPO = "Qwen/Qwen3-8B"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
RAGTRUTH_TR_REPO = "newmindai/RAGTruth-TR"
RAGTRUTH_TR_REVISION = "930930e51bfb83abaee2a7bbc930ee9ee553c68a"
_HAL = re.compile(r"(?:</?HAL>|\[/?HAL\])", re.IGNORECASE)
_DOMAINS = {"QA": "rag_qa", "Summary": "rag_summary", "Data2txt": "rag_data2text"}



def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def parse_hal(markup):
    """Remove exact [HAL] markers while recording half-open clean-text offsets."""
    if not isinstance(markup, str):
        raise ValueError("Missing annotated_span text")
    pieces, spans, offset, previous, opened = [], [], 0, 0, None
    for match in re.finditer(r"\[/?HAL\]", markup):
        piece = markup[previous:match.start()]
        pieces.append(piece)
        offset += len(piece)
        if match.group() == "[HAL]":
            if opened is not None:
                raise ValueError("Nested [HAL] annotations")
            opened = offset
        else:
            if opened is None or opened == offset:
                raise ValueError("Unmatched or empty [/HAL] annotation")
            spans.append({"start": opened, "end": offset, "label": 1})
            opened = None
        previous = match.end()
    pieces.append(markup[previous:])
    if opened is not None:
        raise ValueError("Unclosed [HAL] annotation")
    return "".join(pieces), spans


def align_tag_spans(clean, original, spans):
    """Keep original answers; never label rewritten/unchecked background as clean."""
    if clean == original:
        return spans, True, "exact"
    clean_chars = [(i, c) for i, c in enumerate(clean) if not c.isspace()]
    original_chars = [(i, c) for i, c in enumerate(original) if not c.isspace()]
    if [c for _, c in clean_chars] == [c for _, c in original_chars]:
        mapping = {a[0]: b[0] for a, b in zip(clean_chars, original_chars)}
        result = []
        for span in spans:
            positions = [mapping[i] for i in range(span["start"], span["end"]) if i in mapping]
            if not positions:
                raise ValueError("Whitespace-only hallucination annotation")
            result.append({"start": positions[0], "end": positions[-1]+1, "label": 1})
        return result, True, "whitespace_aligned"
    # Only uniquely occurring, verbatim positive spans can be safely retained.
    # Other original text may have been rewritten by the annotator, so remains unknown.
    result = []
    for span in spans:
        text = clean[span["start"]:span["end"]]
        if text and original.count(text) == 1:
            start = original.index(text)
            result.append({"start": start, "end": start+len(text), "label": 1})
    result.sort(key=lambda value: value["start"])
    if any(a["end"] > b["start"] for a, b in zip(result, result[1:])):
        result = []
    return result, False, "partial_verbatim" if result else "unavailable_rewritten_annotation"


def psiloqa_record(raw, source_split):
    clean, spans = parse_hal(raw["annotated_span"])
    original = raw["llm_answer"]
    mapped, complete, alignment = align_tag_spans(clean, original, spans)
    if not complete:
        raise ValueError("Annotated text rewrites original answer content; full answer supervision is unverified")
    return {"format": FORMAT, "id": raw["id"], "dataset": "PsiloQA", "domain": "general_qa",
            "language": raw["lang"], "question": raw["question"], "answer": original,
            "answer_label": int(bool(spans)), "char_spans": mapped, "annotations_complete": complete,
            "source_id": raw["wiki_url"], "source_split": source_split,
            "metadata": {"model_id": raw["llm_checkpoint"], "wiki_title": raw["wiki_title"],
                         "annotation_alignment": alignment, "tag_span_count": len(spans),
                         "native_span_count": len(raw["labels"]),
                         "native_answer_label": int(bool(raw["labels"]))}}


def soft_segments(offsets, weights):
    """Average duplicate/overlapping byte-token coverage, including known zero targets."""
    events = defaultdict(lambda: [0., 0])
    for (start, end), value in zip(offsets, weights):
        if start >= end:
            continue
        events[start][0] += value
        events[start][1] += 1
        events[end][0] -= value
        events[end][1] -= 1
    total, count, previous, result = 0., 0, None, []
    for position in sorted(events):
        if previous is not None and previous < position and count:
            value = max(0., min(1., total / count))
            if result and result[-1]["end"] == previous and abs(result[-1]["label"] - value) < 1e-10:
                result[-1]["end"] = position
            else:
                result.append({"start": previous, "end": position, "label": value})
        total += events[position][0]
        count += events[position][1]
        previous = position
    return result


def tokenhd_record(raw, encoded, index, threshold=.5):
    answer, ids, weights = raw["raw_answer"], raw["token_ids"], raw["token_weights"]
    if len(ids) != len(weights) or not ids:
        raise ValueError("Native token IDs/weights are empty or different lengths")
    if any(not isinstance(w, (int, float)) or not math.isfinite(w) or not 0 <= w <= 1 for w in weights):
        raise ValueError("Native token weights must be finite probabilities")
    actual = encoded["input_ids"]
    answer_label = int(any(value >= threshold for value in weights))
    if ids == actual:
        coverage, complete, alignment = len(ids), True, "exact"
    elif ids == actual[:len(ids)]:
        if not answer_label:
            raise ValueError("Native token prefix is clean but unannotated answer tail prevents a full-answer negative label")
        coverage, complete, alignment = len(ids), False, "native_prefix_only"
    else:
        raise ValueError("Native token IDs do not align with raw answer; token and full-answer supervision unverified")
    segments = soft_segments(encoded["offset_mapping"][:coverage], weights[:coverage])
    correctness = raw.get("correctness")
    native_final = int(correctness == -1) if correctness in (-1, 0, 1) else None
    return {"format": FORMAT, "id": f"tokenhd-{raw['domain']}-{index}", "dataset": "TokenHD",
            "domain": raw["domain"], "language": "en", "question": raw["problem"], "answer": answer,
            "answer_label": answer_label, "token_char_labels": segments, "char_spans": [],
            "annotations_complete": complete, "source_id": sha(" ".join(raw["problem"].casefold().split())),
            "source_split": "train", "metadata": {"native_tokenizer": QWEN_REPO,
                "native_tokenizer_revision": QWEN_REVISION, "annotation_alignment": alignment,
                "native_token_count": len(ids), "aligned_native_tokens": coverage,
                "native_correctness": correctness, "native_final_answer_label": native_final,
                "answer_label_policy": "any_native_token_weight_gte_threshold", "answer_label_threshold": threshold,
                "disagrees_with_final_correctness": native_final is not None and native_final != answer_label}}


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
