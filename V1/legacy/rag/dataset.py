"""Versioned, evidence-relative JSONL supervision for HalluDET-RAG.

This module has no model or network dependency. All spans refer to the unchanged
answer using Python Unicode character offsets, start inclusive and end exclusive.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit, urlunsplit


SCHEMA_VERSION = "halludet-rag-1"
LABELS = ("support", "contradiction", "unknown")
SPLITS = ("train", "validation", "calibration", "test")


class DatasetValidationError(ValueError):
    """A row contains invalid or inconsistent supervision."""


def _require(condition, message):
    if not condition:
        raise DatasetValidationError(message)


def _text(value, field, *, empty=False):
    _require(isinstance(value, str) and (empty or bool(value.strip())),
             f"{field} must be a {'possibly empty ' if empty else 'nonempty '}string")


def _timestamp(value, field, *, nullable=False, date_only=False):
    if nullable and value is None:
        return
    _text(value, field)
    try:
        if date_only and len(value) == 10:
            date.fromisoformat(value)
        else:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
            _require(stamp.tzinfo is not None, f"{field} must include a timezone")
    except ValueError as exc:
        raise DatasetValidationError(f"{field} must be an ISO date/time") from exc


def _span(span, answer, field):
    _require(isinstance(span, dict), f"{field} must be an object")
    start, end = span.get("start"), span.get("end")
    _require(type(start) is int and type(end) is int and 0 <= start < end <= len(answer),
             f"{field} must have integer offsets 0 <= start < end <= len(answer)")
    _require(span.get("label") in LABELS, f"{field}.label must be one of {LABELS}")
    return start, end


def validate_record(record):
    """Return the original record, or raise DatasetValidationError; never coerce labels."""
    _require(isinstance(record, dict), "record must be an object")
    _require(record.get("schema_version") == SCHEMA_VERSION, f"schema_version must be {SCHEMA_VERSION}")
    for field in ("id", "group_id", "language", "answer"):
        _text(record.get(field), field)
    _text(record.get("question"), "question", empty=True)
    _require(record.get("split") in SPLITS, f"split must be one of {SPLITS}")
    _require(isinstance(record.get("evidence"), list), "evidence must be a list")
    evidence_ids = set()
    for index, evidence in enumerate(record["evidence"]):
        prefix = f"evidence[{index}]"
        _require(isinstance(evidence, dict), f"{prefix} must be an object")
        for field in ("id", "url", "title", "text", "source_id"):
            _text(evidence.get(field), f"{prefix}.{field}")
        _require(evidence["id"] not in evidence_ids, f"duplicate evidence id: {evidence['id']}")
        evidence_ids.add(evidence["id"])
        try:
            url = urlsplit(evidence["url"])
            valid_url = url.scheme in ("https", "http") and bool(url.hostname) and not url.username and not url.password
        except ValueError:
            valid_url = False
        _require(valid_url, f"{prefix}.url must be an HTTP(S) URL without credentials")
        _require("published_at" in evidence, f"{prefix}.published_at is required (null if unknown)")
        _timestamp(evidence["published_at"], f"{prefix}.published_at", nullable=True, date_only=True)
        _timestamp(evidence.get("retrieved_at"), f"{prefix}.retrieved_at")
    _require(isinstance(record.get("claims"), list) and bool(record["claims"]), "claims must be a nonempty list")
    claim_ids = set()
    for index, claim in enumerate(record["claims"]):
        prefix = f"claims[{index}]"
        start, end = _span(claim, record["answer"], prefix)
        _text(claim.get("id"), f"{prefix}.id")
        _require(claim["id"] not in claim_ids, f"duplicate claim id: {claim['id']}")
        claim_ids.add(claim["id"])
        _require(claim.get("text") == record["answer"][start:end], f"{prefix}.text must equal answer[start:end]")
        allowed = claim.get("allowed_labels", [claim["label"]])
        _require(isinstance(allowed, list) and bool(allowed) and all(value in LABELS for value in allowed)
                 and len(set(allowed)) == len(allowed), f"{prefix}.allowed_labels must be a nonempty unique label subset")
        _require(claim["label"] in allowed, f"{prefix}.label must belong to allowed_labels")
        references = claim.get("evidence_ids")
        _require(isinstance(references, list) and all(isinstance(x, str) for x in references),
                 f"{prefix}.evidence_ids must be a list of ids")
        _require(len(set(references)) == len(references), f"{prefix}.evidence_ids contains duplicates")
        _require(set(references) <= evidence_ids, f"{prefix} references missing evidence ids")
        _require(claim["label"] == "unknown" or bool(references), f"{prefix}: support/contradiction requires evidence")
        _require(bool(references) or set(allowed) == {"unknown"}, f"{prefix}: non-unknown supervision requires evidence")
        if "gold_evidence_sets" in claim:
            groups = claim["gold_evidence_sets"]
            _require(isinstance(groups, list), f"{prefix}.gold_evidence_sets must be a list")
            for group in groups:
                _require(isinstance(group, list) and bool(group) and all(isinstance(x, str) for x in group)
                         and set(group) <= set(references), f"{prefix}.gold_evidence_sets must reference selected evidence")
    scope = record.get("annotation_scope", "claims_only")
    _require(scope in ("claims_only", "partial_spans", "full_spans"), "invalid annotation_scope")
    annotations = record.get("token_annotations", [])
    _require(isinstance(annotations, list), "token_annotations must be a list")
    spans = sorted(_span(span, record["answer"], f"token_annotations[{i}]") for i, span in enumerate(annotations))
    _require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "token_annotations must not overlap")
    if scope == "full_spans":
        covered = set(i for start, end in spans for i in range(start, end))
        _require(all(c.isspace() or i in covered for i, c in enumerate(record["answer"])),
                 "full_spans requires annotations for every non-whitespace answer character")
    if "metadata" in record:
        _require(isinstance(record["metadata"], dict), "metadata must be an object")
    return record


def load_jsonl(path):
    """Read validated records lazily, preserving source line numbers in errors."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                yield validate_record(record)
            except (ValueError, TypeError) as exc:
                raise DatasetValidationError(f"{path}:{number}: {exc}") from exc


def _normalized(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def _digest(value):
    return hashlib.sha256(_normalized(value).encode("utf-8")).hexdigest()


def _identities(record):
    yield "group", record["group_id"]
    if record["question"].strip():
        yield "question", _digest(record["question"])
    for evidence in record["evidence"]:
        yield "source", evidence["source_id"]
        url = urlsplit(evidence["url"])
        yield "url", urlunsplit((url.scheme.lower(), url.netloc.lower(), url.path, url.query, ""))
        yield "evidence_text", _digest(evidence["text"])


def validate_dataset(source):
    """Return counts/errors, including group/question/document split leakage.

    ``source`` is a JSONL path or iterable of records. Domains are deliberately
    not used as split identities: two unrelated pages may share a host.
    """
    rows = load_jsonl(source) if isinstance(source, (str, Path)) else iter(source)
    ids, identities = set(), {}
    labels, splits, errors = Counter(), Counter(), []
    count = claims = 0
    try:
        for index, record in enumerate(rows, 1):
            try:
                validate_record(record)
            except (ValueError, TypeError) as exc:
                errors.append(f"record {index}: {exc}")
                continue
            count += 1
            if record["id"] in ids:
                errors.append(f"duplicate record id: {record['id']}")
            ids.add(record["id"])
            splits[record["split"]] += 1
            claims += len(record["claims"])
            labels.update(claim["label"] for claim in record["claims"])
            for identity in _identities(record):
                previous = identities.get(identity)
                if previous and previous[0] != record["split"]:
                    errors.append(f"split leakage ({identity[0]}): {previous[1]} [{previous[0]}] and {record['id']} [{record['split']}]")
                else:
                    identities[identity] = (record["split"], record["id"])
    except (ValueError, TypeError, OSError) as exc:
        errors.append(str(exc))
    if count == 0:
        errors.append("dataset has no valid records")
    return {"schema_version": SCHEMA_VERSION, "valid": not errors, "record_count": count,
            "claim_count": claims, "split_counts": dict(splits), "label_counts": dict(labels), "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = validate_dataset(args.path)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
