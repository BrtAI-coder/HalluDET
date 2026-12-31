"""Normalize heterogeneous hallucination corpora to a single, versioned CSV."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from itertools import islice
from pathlib import Path
from urllib.parse import quote

from dataset_features import text_signals, token_text_signals
from detector_support import GENERATION_FIELDS, UNIFIED_FORMAT, atomic_write_json, read_training_csv

FIELDS = ("model_id", "question", "answer", "label", "__dataset_format", "dataset", "split",
          "source_split", "source_id", "group_id", "context", "target_kind", "language", "task_type",
          "model", "model_revision", "tokenizer_id", "tokenizer_revision", "token_hidden_layer", "char_spans", "entity_spans",
          "annotations_complete", "token_records", "sample_answers", "hidden_state", "vocab_size",
          *GENERATION_FIELDS, "metadata")
STRUCTURED = {"char_spans", "entity_spans", "annotations_complete", "token_records",
              "sample_answers", "hidden_state", "context_features"}
SPLITS = {"training": "train", "validation": "validation", "dev": "validation", "valid": "validation",
          "val": "validation", "evaluation": "test", "test": "test", "train": "train", "unspecified": "unspecified"}
RANK = {"train": 0, "unspecified": 1, "validation": 2, "test": 3}

# Known schemas also carry dataset-specific label and split semantics.
HF_ADAPTERS = {
    "pminervini/halueval": "halueval", "patronusai/halubench": "halubench",
    "newmindai/ragtruth-tr": "ragtruth", "fava-uw/fava-data": "fava",
    "obalcells/longfact-annotations": "longfact",
    "obalcells/longfact-augmented-annotations": "longfact",
    "obalcells/healthbench-annotations": "healthbench", "samuelyeh/halluentity": "halluentity",
    "potsawee/wiki_bio_gpt3_hallucination": "selfcheck",
}

# Fields consumed by the adapters may themselves contain numbers or numeric text.
ADAPTER_INPUTS = {
    "response", "labels", "hallucination_label", "annotations", "annotation", "quality",
    "entity", "entity_pos", "entity_label", "token_offsets", "conversation", "passage",
    "user_query", "chatgpt_response", "knowledge", "document", "dialogue_history",
    "right_answer", "right_response", "right_summary", "hallucinated_answer",
    "hallucinated_response", "hallucinated_summary", "completion", "wiki_bio_test_idx",
    "gpt3_sentences", "gpt3_text", "gpt3_text_samples", "source_info",
}


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False, sort_keys=True)


def decoded(value):
    return json.loads(value) if isinstance(value, str) and value.strip() else value


def present(value):
    return value is not None and value != "" and not (isinstance(value, float) and math.isnan(value))


def label(value, mapping=None):
    if value is None or value == "":
        return None
    key = str(value).strip().casefold()
    if mapping is not None:
        table = {str(k).casefold(): v for k, v in mapping.items()}
        if key not in table:
            raise ValueError(f"Unmapped label {value!r}")
        return label(table[key])
    if key in {"0", "0.0", "false"}:
        return 0
    if key in {"1", "1.0", "true"}:
        return 1
    raise ValueError(f"Expected binary label, got {value!r}. Configure label_map.")


def records(path, delimiter=None):
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        csv.field_size_limit(100_000_000)
        yield from read_training_csv(path, delimiter or ("\t" if suffix == ".tsv" else ","))[1]
    elif suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            yield from batch.to_pylist()
    elif suffix in {".json", ".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8-sig") as handle:
            first = next((c for line in handle for c in line if not c.isspace()), "")
            handle.seek(0)
            if suffix == ".json" and first == "[":
                yield from json.load(handle)
            else:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)
    else:
        raise ValueError(f"Unsupported file type: {path}")


def base_row(raw, spec, adapter):
    container_split = spec.get("split", "unspecified")
    row_split = raw.get("split") or container_split
    split = SPLITS[str(row_split).strip().lower()]
    # Both the official container and the record can independently mark a holdout.
    if container_split != "unspecified":
        split = max(split, SPLITS[container_split], key=RANK.get)
    if adapter in {"halubench", "selfcheck", "healthbench"}:
        split = "test"
    result = {k: raw[k] for k in FIELDS if present(raw.get(k))}
    generation = result.get("generation_config")
    if isinstance(generation, str) and generation.lstrip().startswith("{"):
        generation = decoded(generation)
    if isinstance(generation, dict):
        for key in GENERATION_FIELDS:
            if key not in {"generation_config", "signal_pipeline"} and present(generation.get(key)):
                result.setdefault(key, generation[key])
    result.update(model_id=result.get("model_id", result.get("model", spec.get("model_id", ""))),
                  dataset=spec["name"], split=split, source_split=row_split,
                  target_kind=spec.get("target_kind") or raw.get("target_kind") or adapter,
                  __dataset_format=UNIFIED_FORMAT)
    result.setdefault("model", result["model_id"])
    extra = {k: raw[k] for k in spec.get("metadata_fields", ()) if present(raw.get(k))}
    if extra:
        metadata = decoded(result.get("metadata") or {})
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object when metadata_fields are supplied")
        for key, value in extra.items():
            if key in metadata and metadata[key] != value:
                raise ValueError(f"Conflicting metadata: {key}")
        result["metadata"] = {**metadata, **extra}
    for key in STRUCTURED.intersection(result):
        if key == "sample_answers" and isinstance(result[key], str):
            from llm_hall_v1 import parse_sample_answers
            result[key] = parse_sample_answers(result[key])
        else:
            result[key] = decoded(result[key])
    return result


def char_span(answer, start, end, value, text=None):
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(answer):
        raise ValueError("Invalid character span [start,end)")
    if text is not None and answer[start:end] != text:
        raise ValueError(f"Span text disagrees with answer at [{start},{end})")
    return {"start": start, "end": end, "label": value}


FAVA_TAG = re.compile(r"</?(?:entity|relation|contradictory|invented|subjective|unverifiable|mark|delete)>", re.I)


def fava_row(raw):
    # The released synthetic prompt embeds the original passage after the references.
    marker = "Please identify all the errors in the following passage using the references provided and suggest edits:"
    evidence, sep, tail = raw["prompt"].rpartition(marker)
    if not sep or not tail.strip().startswith("Text:"):
        raise ValueError("Unrecognized FAVA prompt template")
    answer = tail.strip()[5:].strip()
    markup = raw["completion"].strip()
    parts, stack, spans = [], [], []
    position = last = 0
    uncertain = False
    for match in FAVA_TAG.finditer(markup):
        part = markup[last:match.start()]
        if "mark" not in stack:
            parts.append(part)
            position += len(part)
        tag = match.group().strip("</>").lower()
        if match.group().startswith("</"):
            if not stack or stack.pop() != tag:
                raise ValueError("Unbalanced FAVA annotation")
            if tag == "delete" and position > start:
                spans.append(char_span(answer, start, position, 1))
        else:
            if tag == "delete":
                start = position
            if tag in {"subjective", "unverifiable"}:
                uncertain = True
            stack.append(tag)
        last = match.end()
    parts.append(markup[last:])
    if stack or "".join(parts) != answer:
        raise ValueError("FAVA annotation does not reconstruct the original answer")
    uncertain = uncertain or (not spans and bool(FAVA_TAG.search(markup)))
    return dict(context=evidence.strip(), question="", answer=answer, char_spans=spans,
                source_id=digest(evidence.strip()), annotations_complete=not uncertain,
                label=1 if spans else (None if uncertain else 0), target_kind="groundedness")


def adapt(raw, spec, source_lookup):
    from labeled_sources import CONVERTERS
    adapter = spec.get("adapter", "generic")
    row = base_row(raw, spec, adapter)
    if adapter in CONVERTERS:
        for converted in CONVERTERS[adapter](raw):
            yield {**row, **converted}
        return
    if adapter == "generic":
        row["question"] = raw.get("question", raw.get("prompt", ""))
        row["answer"] = raw.get("answer", raw.get("response"))
        row["label"] = label(raw.get("label"), spec.get("label_map"))
    elif adapter == "halueval":
        if "hallucination_label" in raw:
            row.update(question=raw["user_query"], answer=raw["chatgpt_response"],
                       label=label(raw["hallucination_label"], {"yes": 1, "no": 0}))
        else:
            for kind, key in [("answer", "question"), ("response", "dialogue_history"), ("summary", "document")]:
                if "right_" + kind in raw:
                    row.update(question=raw[key], context=raw.get("knowledge", ""))
                    yield dict(row, answer=raw["right_" + kind], label=0)
                    yield dict(row, answer=raw["hallucinated_" + kind], label=1)
                    return
            raise ValueError("Unrecognized HaluEval task")
    elif adapter == "fava":
        row.update(fava_row(raw))
    elif adapter == "halubench":
        row.update(context=raw["passage"], label=label(raw["label"], {"pass": 0, "fail": 1}))
    elif adapter == "ragtruth":
        info = source_lookup.get(str(raw.get("source_id")), {})
        answer = raw.get("response", raw.get("answer"))
        spans = [char_span(answer, s["start"], s["end"], 1, s.get("text")) for s in decoded(raw["labels"])]
        complete = raw.get("quality", "good") == "good"
        row.update(question=info.get("prompt") or raw.get("prompt") or raw.get("question"),
                   answer=answer, char_spans=spans, annotations_complete=complete,
                   task_type=info.get("task_type", raw.get("task_type")),
                   label=1 if spans else (0 if complete else None), target_kind="groundedness")
        if not row["question"]:
            raise ValueError("Raw RAGTruth needs source_info joined by source_id")
    elif adapter in {"longfact", "healthbench"}:
        messages = raw["conversation"]
        if len(messages) < 2 or messages[-1]["role"] != "assistant" or messages[-2]["role"] != "user":
            raise ValueError("Expected a user/assistant conversation")
        answer = messages[-1]["content"]
        spans = []
        for ann in raw["annotations"]:
            value = label(ann["label"], {"supported": 0, "not supported": 1, "insufficient information": None})
            if value is not None:
                start = ann["index"]
                spans.append(char_span(answer, start, start + len(ann["span"]), value, ann["span"]))
        row.update(question=messages[-2]["content"], answer=answer, char_spans=spans,
                   annotations_complete=False, context=packed(messages[:-2]) if len(messages) > 2 else "",
                   label=1 if any(s["label"] for s in spans) else None)
    elif adapter == "halluentity":
        answer = raw["response"]
        spans = []
        for text, pos, truth in zip(raw["entity"], raw["entity_pos"], raw["entity_label"], strict=True):
            start, end = (pos["start"], pos["end"]) if isinstance(pos, dict) else pos
            if answer[start:end] != text and answer[start:end+1] == text:
                end += 1
            spans.append(char_span(answer, start, end, 1 - label(truth), text))
        row.update(question=raw["prompt"], answer=answer, char_spans=spans, annotations_complete=False,
                   label=1 if any(s["label"] for s in spans) else None)
    elif adapter == "selfcheck":
        flags = [label(x, {"accurate": 0, "minor_inaccurate": 1, "major_inaccurate": 1}) for x in raw["annotation"]]
        if len(flags) != len(raw["gpt3_sentences"]) or not flags:
            raise ValueError("Missing sentence annotations")
        row.update(question=raw.get("question", ""), answer=raw["gpt3_text"], source_id=raw["wiki_bio_test_idx"],
                   label=max(flags), sample_answers=raw["gpt3_text_samples"])
    else:
        raise ValueError(f"Unknown adapter {adapter!r}")
    yield row


def numeric(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    if not math.isfinite(number):
        raise ValueError("Signals must be finite")
    return number


def input_signals(raw, spec):
    from llm_hall_v1 import CSV_NON_FEATURE_COLUMNS
    from token_calibrator import valid_feature_name
    if "__feature_space" in raw or any(k.startswith("hidden_state_proj:") for k in raw):
        raise ValueError("Expected raw features")
    reserved = (set(FIELDS) | CSV_NON_FEATURE_COLUMNS | {"features", "signals", "response", "labels",
                "hallucination_label", "annotations", "quality", "entity_label", "token_offsets"}
                | {name.lower() for name in spec.get("metadata_fields", ())})
    def safe(key):
        return valid_feature_name(key) and key.lower() not in reserved and not key.startswith("__")
    signals = {}
    def add(key, value):
        if not safe(key):
            raise ValueError(f"Reserved signal name: {key}")
        if not present(value):
            return
        if isinstance(value, (list, dict)):
            entries = enumerate(value) if isinstance(value, list) else value.items()
            for subkey, child in entries:
                if not safe(str(subkey)):
                    raise ValueError(f"Reserved nested signal name: {subkey}")
                add(key + "/" + quote(str(subkey), safe=""), child)
            return
        number = numeric(value)
        if number is None:
            if str(value).strip().lower() == "nan":
                return
            if not isinstance(value, str):
                raise ValueError(f"Unsupported signal type for {key!r}")
            # A sparse indicator for an explicitly declared categorical signal.
            key = key + "=" + quote(value, safe="")
            number = 1.0
        if key in signals and signals[key] != number:
            raise ValueError(f"Conflicting signal: {key}")
        signals[key] = number
    for container in ("signals", "features"):
        for key, value in (decoded(raw.get(container)) or {}).items():
            add(key, value)
    fields = spec.get("signal_fields")
    if fields is not None:
        for key, column in fields.items():
            if not safe(column) or column in spec.get("columns", {}).values():
                raise ValueError(f"Mapped metadata cannot be used as a signal: {column}")
            add(key, raw.get(column))
    else:
        ignored = set(spec.get("columns", {}).values())
        if spec.get("adapter", "generic") != "generic":
            ignored.update(ADAPTER_INPUTS)
        for key, value in raw.items():
            if safe(key) and key not in ignored and numeric(value) is not None:
                add(key, value)
    return signals


def token_ranges(answer, offsets, spans):
    """Use tokenizer character offsets. Two different labels on one piece are ambiguous."""
    result = []
    for span in spans:
        value = label(span["label"])
        if value is None:
            raise ValueError("A span needs a known label")
        start, end = span["start"], span["end"]
        char_span(answer, start, end, value, span.get("text"))
        hits = [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start]
        if not hits:
            raise ValueError("Annotated span has no matching token")
        result.append({"start": hits[0], "end": hits[-1] + 1, "label": value})
    merged = []
    for span in sorted(result, key=lambda s: s["start"]):
        if merged and span["start"] < merged[-1]["end"]:
            if merged[-1]["label"] != span["label"]:
                raise ValueError("Token overlaps conflicting character labels")
            merged[-1]["end"] = max(merged[-1]["end"], span["end"])
        else:
            merged.append(span)
    return merged


def measure_model(row, prompt, signals, app):
    """Score the labeled completion verbatim with the same causal forward as inference."""
    if row.get("token_records") or row.get("hidden_state"):
        raise ValueError("Precomputed token/hidden records already exist. Omit --score-model to import them.")
    if not prompt.strip():
        raise ValueError("A model forward requires the source prompt")
    pieces = app.tokenizer(row["answer"], add_special_tokens=False, return_offsets_mapping=True)
    prompt_ids = app.tokenize_prompt(prompt)["input_ids"][0].tolist()
    annotated = row.get("char_spans") is not None
    result = app.score_answer(prompt_ids, pieces["input_ids"], include_hidden_state=app.USE_HIDDEN_STATES,
                              include_token_details=annotated)
    for key, value in result["signals"].items():
        if key in signals and signals[key] != value:
            raise ValueError(f"Stored feature conflicts with --score-model: {key}")
        signals[key] = value
    row.update(model=app.loaded_model_name, model_revision=app.model_revision,
               hidden_state=result["hidden_state_vector"], token_hidden_layer=result["token_hidden_layer"],
               vocab_size=app.model.config.vocab_size)
    if annotated:
        row["tokenizer_id"] = app.tokenizer.name_or_path
        row["tokenizer_revision"] = app.model_revision
        row["token_records"] = result["token_records"]
        for token, (a, b) in zip(row["token_records"], pieces["offset_mapping"], strict=True):
            token.update(start=a, end=b)


def enrich(row, signals, tokenizer, scorer=None):
    from token_calibrator import enrich_token_records, prepare_sequence
    answer = row.get("answer")
    if answer is not None and not isinstance(answer, str):
        raise ValueError("Expected answer text")
    has_answer = bool(answer and answer.strip())
    if not has_answer and (row.get("char_spans") is not None or not (
            signals or row.get("hidden_state") or row.get("sample_answers") or row.get("token_records"))):
        raise ValueError("Missing answer for character annotations or text measurement")
    prompt = "\n\n".join(t for t in (row.get("context"), row.get("question")) if t)
    if has_answer and scorer is not None and prompt.strip():
        measure_model(row, prompt, signals, scorer)
    derived = text_signals(prompt, answer) if has_answer else {}
    if any(k in signals and signals[k] != v for k, v in derived.items()):
        raise ValueError("Provided signal conflicts with a computed text signal")
    signals.update(derived)
    tokens = row.get("token_records")
    spans = row.get("char_spans")
    if spans is not None:
        for span in spans:
            if label(span["label"]) is None:
                raise ValueError("A character span needs a known label")
            char_span(row["answer"], span["start"], span["end"], span["label"], span.get("text"))
    if spans is not None and tokens:
        offsets = [(r["start"], r["end"]) for r in tokens]
        mapped = token_ranges(row["answer"], offsets, spans)
        if row.get("entity_spans") and row["entity_spans"] != mapped:
            raise ValueError("Token spans disagree with character spans")
        row["entity_spans"] = mapped
    elif spans is not None and tokenizer is not None:
        encoded = tokenizer(row["answer"], add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        row["tokenizer_id"] = tokenizer.name_or_path
        row["tokenizer_revision"] = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
        tokens = [{"index": i, "token_id": tid, "start": offsets[i][0], "end": offsets[i][1], "text": tokenizer.decode([tid], skip_special_tokens=False),
                   "features": {}} for i, tid in enumerate(ids)]
        row["entity_spans"] = token_ranges(row["answer"], offsets, spans)
    if tokens:
        context = dict(signals)
        for key, value in (row.pop("context_features", None) or {}).items():
            if key in context and context[key] != value:
                raise ValueError(f"Conflicting token context feature {key!r}")
            context[key] = value
        row["token_records"] = enrich_token_records(tokens, context, token_text_signals(prompt, tokens))
        prepare_sequence(row)
    elif row.get("entity_spans"):
        raise ValueError("Token-index spans require token_records")
    row.update(signals)
    return row


def digest(value):
    return hashlib.sha256(packed(value).encode()).hexdigest()


class Groups:
    """Connect question variants through explicit group IDs and shared source IDs."""
    def __init__(self):
        self.parent = {}
        self.partitions = {}

    def root(self, key):
        while key != self.parent.get(key, key):
            self.parent[key] = self.parent.get(self.parent[key], self.parent[key])
            key = self.parent[key]
        return key

    def add(self, row):
        question = " ".join((row.get("question") or "").casefold().split())
        keys = []
        if question:
            keys.append(digest(["q", question]))
        elif row.get("answer") and row["answer"].strip():
            keys.append(digest(["a", row["answer"]]))
        if row.get("group_id") not in (None, ""):
            keys.append(digest(["group", row["group_id"]]))
        if row.get("source_id") not in (None, ""):
            keys.append(digest(["source", row["dataset"], str(row["source_id"])]))
        if not keys:
            measures = {k: v for k, v in row.items() if k not in FIELDS}
            keys.append(digest(["measurements", measures, row.get("hidden_state"), row.get("sample_answers"),
                                [r["token_id"] for r in row.get("token_records") or []]]))
        roots = [self.root(k) for k in keys]
        root = min(roots)
        split = max([row["split"]] + [self.partitions.get(k, "train") for k in roots], key=RANK.get)
        for key in roots:
            self.parent[key] = root
        self.partitions[root] = split
        return root


def source_records(spec, folder):
    if ("path" in spec) == ("hf_dataset" in spec):
        raise ValueError("Each source needs exactly one of path or hf_dataset")
    if "path" in spec:
        for row in records(folder / spec["path"], spec.get("delimiter")):
            yield row, spec
    elif "hf_files" in spec:
        from huggingface_hub import hf_hub_download
        for partition, files in spec["hf_files"].items():
            for filename in files:
                path = hf_hub_download(spec["hf_dataset"], filename, repo_type="dataset",
                                       revision=spec.get("revision"))
                source = dict(spec, split=SPLITS[partition])
                for row in islice(records(Path(path)), spec.get("limit_per_file")):
                    yield row, source
    else:
        from datasets import load_dataset
        subsets = load_dataset(spec["hf_dataset"], spec.get("hf_config"),
                               revision=spec.get("revision"), streaming=True)
        for split, stream in subsets.items():
            partition = SPLITS[split]
            if spec.get("split"):
                partition = max(partition, SPLITS[spec["split"]], key=RANK.get)
            source = dict(spec, split=partition)
            for row in stream:
                yield row, source


def merge(manifest, destination, tokenizer=None, scorer=None, rejects_path=None, *, limit_per_file=None):
    destination = Path(destination).resolve()
    folder = Path.cwd()
    paths = set()
    if isinstance(manifest, list):
        specs = manifest
    else:
        manifest = Path(manifest).resolve()
        folder = manifest.parent
        paths.add(manifest)
        config = json.loads(manifest.read_text(encoding="utf-8-sig"))
        specs = config.get("sources") if isinstance(config, dict) else config
    if not isinstance(specs, list) or not specs:
        raise ValueError("Expected a non-empty sources list")
    sources = []
    for spec in specs:
        if isinstance(spec, str):
            spec = {"hf_dataset": spec}
        if not isinstance(spec, dict):
            raise ValueError("Expected a source object or Hugging Face dataset ID")
        spec = dict(spec)
        if limit_per_file is not None:
            if type(limit_per_file) is not int or limit_per_file < 1 or "hf_files" not in spec:
                raise ValueError("--limit-per-file needs a positive limit and an hf_files manifest")
            spec["limit_per_file"] = limit_per_file
        metadata_fields = spec.get("metadata_fields", [])
        if not isinstance(metadata_fields, list) or not all(isinstance(k, str) and k for k in metadata_fields):
            raise ValueError("metadata_fields must be a list of column names")
        if "hf_dataset" in spec:
            dataset_id = spec["hf_dataset"]
            if not isinstance(dataset_id, str) or not dataset_id.strip():
                raise ValueError("Expected a non-empty Hugging Face dataset ID")
            spec.setdefault("name", dataset_id)
            spec.setdefault("adapter", HF_ADAPTERS.get(dataset_id.casefold(), "generic"))
        sources.append(spec)
        paths.update((folder / spec[k]).resolve() for k in ("path", "source_info") if k in spec)
    if destination in paths:
        raise ValueError("CSV output collides with an input file")
    if rejects_path is not None and Path(rejects_path).resolve() in paths | {destination}:
        raise ValueError("Reject report must use a separate path")
    rejected = []
    columns, partitions, counts = set(), Groups(), Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=destination.parent) as spool:
        for spec in sources:
            source_name = spec.get("name") or spec.get("path") or spec["hf_dataset"]
            before = counts[spec["name"]]
            print(f"[DATA] {source_name}", flush=True)
            lookup = {str(r["source_id"]): r for r in records(folder / spec["source_info"])} if "source_info" in spec else {}
            for index, (raw, partition_spec) in enumerate(source_records(spec, folder), 1):
                try:
                    mapped = dict(raw)
                    for canonical, field in spec.get("columns", {}).items():
                        if canonical not in set(FIELDS) | {"signals", "features", "context_features"}:
                            raise ValueError(f"Unknown mapped column {canonical!r}")
                        if field not in raw and canonical in GENERATION_FIELDS:
                            continue
                        mapped[canonical] = raw[field]
                    signals = input_signals(mapped, spec)
                    converted = []
                    for row in adapt(mapped, partition_spec, lookup):
                        if mapped.get("context_features"):
                            row["context_features"] = decoded(mapped["context_features"])
                        converted.append(enrich(row, dict(signals), tokenizer, scorer))
                    for row in converted:
                        columns.update(row)
                        row["group_id"] = partitions.add(row)
                        spool.write(packed(row) + "\n")
                        counts[spec["name"]] += 1
                    if index % 100 == 0:
                        print(f"[DATA] {source_name}: {index}", flush=True)
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    if rejects_path is None:
                        raise ValueError(f"{source_name}, record {index}: {exc}") from exc
                    rejected.append({"source": source_name, "record": index, "reason": str(exc)})
            if "hf_files" in spec and counts[spec["name"]] == before:
                if rejects_path is not None:
                    atomic_write_json(rejects_path, rejected)
                raise ValueError(f"No usable records from {source_name}; inspect the input and rejects report")
        if rejects_path is not None:
            atomic_write_json(rejects_path, rejected)
        if not counts:
            raise ValueError("No records")
        spool.seek(0)
        seen, split_counts = set(), Counter()
        temp = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=destination.parent,
                                             delete=False) as out:
                temp = Path(out.name)
                writer = csv.DictWriter(out, fieldnames=list(FIELDS) + sorted(columns.difference(FIELDS)))
                writer.writeheader()
                for line in spool:
                    row = json.loads(line)
                    root = partitions.root(row["group_id"])
                    row.update(group_id=root, split=partitions.partitions[root])
                    key = digest(row)
                    if key in seen:
                        continue
                    seen.add(key)
                    split_counts[row["split"]] += 1
                    writer.writerow({k: packed(v) if isinstance(v, (list, dict, bool)) else v for k, v in row.items()})
            os.replace(temp, destination)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    return {"sources": dict(counts), "rejected": len(rejected), "rows": len(seen), "splits": dict(split_counts), "csv": str(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest")
    inputs.add_argument("--hf-datasets", nargs="+", metavar="DATASET_ID",
                        help="Merge Hugging Face datasets using their default configs")
    parser.add_argument("--output", default="data/prepared/merged.csv")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--score-model", help="Extract causal LM signals for labeled text")
    parser.add_argument("--include-hidden", action="store_true", help="Store activations with --score-model")
    source.add_argument("--tokenizer", help="Fast tokenizer for answers with character annotations")
    parser.add_argument("--revision")
    parser.add_argument("--rejects", help="Continue past invalid records and write reasons to this JSON file")
    parser.add_argument("--limit-per-file", type=int, help="Smoke test a pinned hf_files manifest")
    args = parser.parse_args()
    tokenizer = None
    scorer = None
    if args.include_hidden and not args.score_model:
        parser.error("--include-hidden requires --score-model")
    if args.score_model:
        import llm_hall_v1 as scorer
        scorer.USE_MODEL_REVISION = args.revision
        scorer.USE_HIDDEN_STATES = args.include_hidden
        scorer.load_test_model(args.score_model)
        tokenizer = scorer.tokenizer
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision, use_fast=True)
    if tokenizer is not None and not tokenizer.is_fast:
        raise ValueError("Character alignment needs a fast tokenizer")
    print(packed(merge(args.manifest or args.hf_datasets, args.output, tokenizer, scorer, args.rejects,
                       limit_per_file=args.limit_per_file)))


if __name__ == "__main__":
    main()
