"""Prepare PsiloQA + TokenHD + RAGTruth-TR for answer and token supervision.

No teacher model inference is needed. TokenHD's native Qwen token labels are
mapped back to character offsets, so any fast encoder tokenizer can reuse them.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
import time
import urllib.request

from detector_support import atomic_write_json
from prepare_datasets import Groups
from prepare_psiloqa import download as download_psiloqa
from encoder_data_split import partition

TOKENHD_REPO = "mr233/TokenHD-training-data"
TOKENHD_REVISION = "b00428d5d779f2ae7b9b857eeecae48b458304ec"
QWEN_REPO = "Qwen/Qwen3-8B"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TOKENHD_FILES = {"tokenhd_math_train.jsonl": 1071449897, "tokenhd_code_train.jsonl": 611079985}
FORMAT = "encoder-hallucination-v1"


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def fetch(url, path, expected_size=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (expected_size is None or path.stat().st_size == expected_size):
        return path
    temporary = path.with_suffix(path.suffix + ".partial")
    start, count = time.monotonic(), 0
    print(f"[DOWNLOAD] {path.name}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as target:
        while chunk := source.read(4 * 1024 * 1024):
            target.write(chunk)
            count += len(chunk)
            if count // (128 * 1024 * 1024) != (count - len(chunk)) // (128 * 1024 * 1024):
                print(f"[DOWNLOAD] {path.name}: {count / 1024**2:.0f} MiB, {time.monotonic()-start:.0f}s", flush=True)
    if expected_size is not None and count != expected_size:
        raise ValueError(f"Incomplete download: {path}, {count} != {expected_size}")
    temporary.replace(path)
    return path


def download_tokenhd(folder):
    folder = Path(folder)
    files = []
    for name, size in TOKENHD_FILES.items():
        files.append(fetch(f"https://huggingface.co/datasets/{TOKENHD_REPO}/resolve/{TOKENHD_REVISION}/{name}",
                           folder / "original" / name, size))
    fetch(f"https://huggingface.co/datasets/{TOKENHD_REPO}/resolve/{TOKENHD_REVISION}/README.md", folder / "README.source.md")
    return files


def load_native_tokenizer(folder):
    from transformers import AutoTokenizer
    folder = Path(folder)
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json", "vocab.json", "merges.txt"):
        fetch(f"https://huggingface.co/{QWEN_REPO}/resolve/{QWEN_REVISION}/{name}", folder / name)
    return AutoTokenizer.from_pretrained(folder, use_fast=True, local_files_only=True)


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


def iter_psiloqa(folder):
    import pyarrow.parquet as pq
    original = Path(folder) / "original"
    if not all((original / f"{s}-00000-of-00001.parquet").exists() for s in ("train", "validation", "test")):
        download_psiloqa(folder)
    for split in ("train", "validation", "test"):
        for batch in pq.ParquetFile(original / f"{split}-00000-of-00001.parquet").iter_batches(batch_size=256):
            for row in batch.to_pylist():
                yield row, split


def iter_tokenhd(files, tokenizer, batch_size=64):
    for path in files:
        with path.open(encoding="utf-8") as handle:
            batch, base = [], 0
            for line in handle:
                if not line.strip():
                    continue
                batch.append(json.loads(line))
                if len(batch) == batch_size:
                    encoded = tokenizer([r["raw_answer"] for r in batch], add_special_tokens=False,
                                        return_offsets_mapping=True, truncation=False)
                    for j, row in enumerate(batch):
                        yield row, {key: value[j] for key, value in encoded.items()}, base+j
                    base += len(batch)
                    batch = []
            if batch:
                encoded = tokenizer([r["raw_answer"] for r in batch], add_special_tokens=False,
                                    return_offsets_mapping=True, truncation=False)
                for j, row in enumerate(batch):
                    yield row, {key: value[j] for key, value in encoded.items()}, base+j


def prepared_base(folder, tokenhd_threshold):
    """Reuse verified normalized base sources without tokenizing 1.7 GB again.

    RAGTruth-TR is always converted afresh; cached old group/split assignments
    are discarded before the combined source groups are rebuilt.
    """
    folder = Path(folder)
    report = json.loads((folder / "dataset_report.json").read_text(encoding="utf-8"))
    if (report.get("format") != FORMAT
            or report.get("psiloqa", {}).get("revision") != "375c3321b8331a689d664f77eb2753c6cdb17159"
            or report.get("tokenhd", {}).get("revision") != TOKENHD_REVISION
            or report.get("tokenhd", {}).get("native_tokenizer_revision") != QWEN_REVISION
            or report.get("tokenhd", {}).get("answer_label_threshold") != tokenhd_threshold):
        raise ValueError("Prepared base versions/label policy differ; rebuild without --reuse-prepared")
    rejects = json.loads((folder / "rejects.json").read_text(encoding="utf-8"))
    return report, [row for row in rejects if row["dataset"] in ("PsiloQA", "TokenHD")]


def iter_prepared_base(folder, report):
    counts, alignments = Counter(), Counter()
    for name in ("train", "test"):
        with (Path(folder) / f"{name}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("dataset") not in ("PsiloQA", "TokenHD"):
                    continue
                if row.get("format") != FORMAT or row.get("split") != name:
                    raise ValueError("Invalid prepared base format or split")
                counts[row["dataset"]] += 1
                alignments[f"{row['dataset']}:{row['metadata']['annotation_alignment']}"] += 1
                row.pop("group_id", None)
                row.pop("split", None)
                yield row
    for name in ("PsiloQA", "TokenHD"):
        if counts[name] != report["accepted_by_dataset"].get(name) or not counts[name]:
            raise ValueError(f"Prepared base count mismatch: {name}")
    expected = {key: value for key, value in report["annotation_alignment"].items()
                if key.startswith(("PsiloQA:", "TokenHD:"))}
    if dict(alignments) != expected:
        raise ValueError("Prepared base annotation counts differ from its report")


def prepare(output_dir="data/encoder", *, seed=2026, test_fraction=.1, tokenhd_threshold=.5,
            psiloqa_dir="data/raw/psiloqa", tokenhd_dir="data/raw/tokenhd",
            ragtruth_tr_dir="data/raw/ragtruth_tr", reuse_prepared=False):
    from prepare_ragtruth_tr import iter_ragtruth_tr, ragtruth_tr_record, source_metadata
    if not 0 <= tokenhd_threshold <= 1:
        raise ValueError("TokenHD answer label threshold must be in [0,1]")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    base_report, base_rejects = prepared_base(output, tokenhd_threshold) if reuse_prepared else (None, [])
    if not reuse_prepared:
        files = download_tokenhd(tokenhd_dir)
        tokenizer = load_native_tokenizer(Path(tokenhd_dir) / "tokenizer")
    groups, small, offsets = Groups(), [], []
    counts, alignments, rejects, disagreements = Counter(), Counter(), list(base_rejects), Counter()
    with tempfile.TemporaryFile(mode="w+b", dir=output) as spool:
        def add(row):
            if not row["question"].strip() or not row["answer"].strip():
                raise ValueError("Empty question or answer")
            grouping = {**row, "split": "train"}
            key = groups.add(grouping)
            row["group_id"] = key
            offsets.append(spool.tell())
            spool.write((compact(row)+"\n").encode("utf-8"))
            small.append({"index": len(small), "group_id": key,
                          "language": f"{row['dataset']}/{row['domain']}/{row['language']}",
                          "order_key": (row["dataset"], str(row["id"])),
                          "label": row["answer_label"]})
            counts[row["dataset"]] += 1
            alignments[f"{row['dataset']}:{row['metadata']['annotation_alignment']}"] += 1
            if row["metadata"].get("disagrees_with_final_correctness"):
                disagreements[row["domain"]] += 1
            if len(small) % 5000 == 0:
                print(f"[PREPARE] {len(small):,} records | {dict(counts)}", flush=True)
        if reuse_prepared:
            for row in iter_prepared_base(output, base_report):
                add(row)
        else:
            for raw, split in iter_psiloqa(psiloqa_dir):
                try:
                    add(psiloqa_record(raw, split))
                except (ValueError, TypeError, KeyError) as exc:
                    rejects.append({"dataset": "PsiloQA", "id": raw.get("id"), "reason": str(exc)})
            for raw, encoded, index in iter_tokenhd(files, tokenizer):
                try:
                    add(tokenhd_record(raw, encoded, index, tokenhd_threshold))
                except (ValueError, TypeError, KeyError) as exc:
                    rejects.append({"dataset": "TokenHD", "id": index, "domain": raw.get("domain"), "reason": str(exc)})
        for raw, index in iter_ragtruth_tr(ragtruth_tr_dir):
            try:
                add(ragtruth_tr_record(raw, index))
            except (ValueError, TypeError, KeyError) as exc:
                rejects.append({"dataset": "RAGTruth-TR", "id": index, "reason": str(exc)})
        small.sort(key=lambda row: row["order_key"])
        for row in small:
            row["group_id"] = groups.root(row["group_id"])
        train, test = partition(small, test_fraction, seed)
        summaries = {}
        for name, selected in (("train", train), ("test", test)):
            stats = {"rows": len(selected), "labels": Counter(), "datasets": Counter(), "domains": Counter(), "languages": Counter()}
            temporary = output / f"{name}.jsonl.tmp"
            with temporary.open("w", encoding="utf-8", newline="\n") as target:
                for info in selected:
                    spool.seek(offsets[info["index"]])
                    row = json.loads(spool.readline())
                    row.update(group_id=info["group_id"], split=name)
                    target.write(compact(row)+"\n")
                    for key, value in (("labels", str(row["answer_label"])), ("datasets", row["dataset"]),
                                       ("domains", row["domain"]), ("languages", row["language"])):
                        stats[key][value] += 1
            temporary.replace(output / f"{name}.jsonl")
            summaries[name] = {key: dict(value) if isinstance(value, Counter) else value for key, value in stats.items()}
        assert {r["group_id"] for r in train}.isdisjoint(r["group_id"] for r in test)
    atomic_write_json(output / "rejects.json", rejects)
    report = {"format": FORMAT, "total": sum(counts.values()), "accepted_by_dataset": dict(counts),
        "rejected": len(rejects), "annotation_alignment": dict(alignments), "seed": seed, "test_fraction": test_fraction,
        "split_protocol": "Grouped approximately 90/10 over combined sources; nearest feasible stratum quotas keep all source responses together. Original source_split is retained; this is not the original benchmark split.",
        "actual_test_fraction": summaries["test"]["rows"] / sum(counts.values()),
        "reused_prepared_base": bool(reuse_prepared),
        "train": summaries["train"], "test": summaries["test"], "source_group_overlap": 0,
        "psiloqa": {"repo": "s-nlp/PsiloQA", "revision": "375c3321b8331a689d664f77eb2753c6cdb17159", "license": "CC-BY-4.0",
                     "token_policy": "Parse [HAL] markers and verify exact original-answer or whitespace-only alignment; malformed, empty and content-rewritten annotations are explicitly excluded and reported."},
        "tokenhd": {"repo": TOKENHD_REPO, "revision": TOKENHD_REVISION, "license": "MIT",
            "native_tokenizer": QWEN_REPO, "native_tokenizer_revision": QWEN_REVISION,
            "token_policy": "Preserve soft hallucination targets; map verified native Qwen token IDs to disjoint character segments. Reject arbitrary token mismatch; prefix-only alignment is accepted only when a positive observed token establishes answer_label=1, leaving uncovered tail unknown.",
            "answer_label_policy": "1 iff any native token soft hallucination target >= threshold; final-answer correctness is separate metadata.",
            "answer_label_threshold": tokenhd_threshold, "disagreements_with_native_final_correctness": dict(disagreements)},
        "ragtruth_tr": source_metadata(),
        "input_policy": "Question and clean original answer are encoder inputs. RAGTruth-TR question contains its full source-grounded prompt, including evidence. HAL tags, reference answers, labels and metadata are supervision only. The encoder's question token budget can truncate long prompts; training/evaluation report this explicitly."}
    atomic_write_json(output / "dataset_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/encoder")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--test-fraction", type=float, default=.1)
    parser.add_argument("--tokenhd-threshold", type=float, default=.5)
    parser.add_argument("--psiloqa-dir", default="data/raw/psiloqa")
    parser.add_argument("--tokenhd-dir", default="data/raw/tokenhd")
    parser.add_argument("--ragtruth-tr-dir", default="data/raw/ragtruth_tr")
    parser.add_argument("--reuse-prepared", action="store_true",
                        help="Reuse verified PsiloQA/TokenHD rows in output-dir; convert RAGTruth-TR afresh")
    args = parser.parse_args(argv)
    prepare(args.output_dir, seed=args.seed, test_fraction=args.test_fraction, tokenhd_threshold=args.tokenhd_threshold,
            psiloqa_dir=args.psiloqa_dir, tokenhd_dir=args.tokenhd_dir,
            ragtruth_tr_dir=args.ragtruth_tr_dir, reuse_prepared=args.reuse_prepared)


if __name__ == "__main__":
    main()
