"""Turkish/multilingual source adapters without inventing missing relation gold.

Binary unsupported annotations retain set-valued supervision. Fact-checking
verdicts alone are used only for explicitly constructed evidence-withheld
abstention examples; world false is never relabelled as NLI contradiction.
"""
import json
import re
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

from .source_adapters import NeedsReview, _record, _metadata, _evidence, _hash


SOURCE_URLS = {
    "ragtruth_tr": "https://huggingface.co/datasets/newmindai/RAGTruth-TR",
    "fctr": "https://github.com/firatcekinel/FCTR",
    "facturk": "https://huggingface.co/datasets/ealtuncu/FACTurk",
    "tr_factbench": "https://github.com/EngindalgaMaku/tr-factbench",
    "x_fact": "https://huggingface.co/datasets/utahnlp/x-fact",
    "halluverse_m3": "https://huggingface.co/datasets/sabdalja/HalluVerse-M3",
}
SOURCE_IDS = frozenset(SOURCE_URLS)


def _value(raw, *names):
    for name in names:
        value = raw.get(name)
        if value is not None and str(value).strip():
            return value
    return None


def _text(raw, *names):
    value = _value(raw, *names)
    if not isinstance(value, str) or not value.strip():
        raise NeedsReview("Missing source text field: " + "/".join(names))
    return value.strip()


def _identity(raw, *names):
    value = _value(raw, *names)
    if value is not None:
        return str(value)
    # Stable identity from the original text, independent of source ordering.
    value = _value(raw, "claim", "answer", "Answer", "summary", "title")
    if not isinstance(value, str) or not value.strip():
        raise NeedsReview("A source identity or original claim is required")
    return _hash(value)


def _locator(source, raw, identity):
    base = raw.get("_source_file_url") or SOURCE_URLS[source]
    parsed = urlsplit(base)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise NeedsReview("Source provenance must be an actual HTTP(S) locator")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path,
                       urlencode({"record_id": identity}), ""))


def _meta(source, raw, identity, revision, **extra):
    return _metadata(source, raw, identity, revision, source_url=SOURCE_URLS[source], **extra)


def _entry(source, raw, identity, text, timestamp, *, title=None, source_id=None):
    return _evidence(source, raw, identity, text, retrieved_at=timestamp,
                     title=title, source_id=source_id, url=_locator(source, raw, identity),
                     url_kind="published_dataset_reference")


def _relation_record(source, identity, claim, evidence, meta, group, allowed, *, question="", language="tr"):
    allowed = tuple(dict.fromkeys(allowed))
    label = allowed[0] if len(allowed) == 1 else "unknown"
    row = _record(source, identity, claim, label, evidence, meta, group,
                  question=question, language=language)
    row["claims"][0]["allowed_labels"] = list(allowed)
    row["metadata"]["supervision_kind"] = "singleton" if len(allowed) == 1 else "partial_labels"
    row["metadata"]["relation_label_complete"] = len(allowed) == 1
    return row


def _sentences(text):
    # Split at sentence whitespace, not the decimal point inside a number.
    cursor = 0
    for boundary in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        a, b = cursor, boundary.start()
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            yield a, b, text[a:b]
        cursor = boundary.end()
    a, b = cursor, len(text)
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    if a < b:
        yield a, b, text[a:b]


def _ragtruth(raw, timestamp, revision):
    # The HF release is a single train shard containing the original RAGTruth
    # partition in its own `split` column. Transport `_split=train` must not
    # recycle embedded test examples into training.
    if str(raw.get("split", "")).lower() in ("train", "test", "validation", "dev"):
        raw = dict(raw, _split=str(raw["split"]).lower())
    answer = _text(raw, "answer")
    reference = _text(raw, "prompt")
    spans = raw.get("labels")
    if isinstance(spans, str):
        try:
            spans = json.loads(spans)
        except ValueError as exc:
            raise NeedsReview("RAGTruth labels are invalid JSON") from exc
    if not isinstance(spans, list):
        raise NeedsReview("RAGTruth requires the published labels list, including [] for clean answers")
    for span in spans:
        if not isinstance(span, dict) or type(span.get("start")) is not int or type(span.get("end")) is not int:
            raise NeedsReview("RAGTruth annotation must have integer character offsets")
        if not 0 <= span["start"] < span["end"] <= len(answer):
            raise NeedsReview("RAGTruth annotation lies outside the translated answer")
    parent = _identity(raw, "id", "response_id", "_original_id")
    original_source = _value(raw, "_source_group_id", "_original_source_id", "source_id")
    group = ("ragtruth-source:" + str(original_source) if original_source is not None
             else "ragtruth-reference:" + _hash(reference))
    result = []
    for index, (start, end, claim) in enumerate(_sentences(answer)):
        overlap = [s for s in spans if s["start"] < end and s["end"] > start]
        conflict = any("conflict" in str(s.get("label", "")).lower() for s in overlap)
        allowed = ("support",) if not overlap else (("contradiction",) if conflict else ("contradiction", "unknown"))
        identity = parent + ":sentence:" + str(index)
        entry = _entry("ragtruth_tr", raw, parent, reference, timestamp, source_id=group)
        metadata = _meta("ragtruth_tr", raw, parent, revision, synthetic=False,
                         translated=True, label_quality="published_binary_span_partial" if overlap and not conflict else "published_span_annotation",
                         original_answer_span=[start, end], original_annotation_types=[s.get("label") for s in overlap],
                         original_task_type=raw.get("task_type"), document_family_id=group,
                         original_claim_id="ragtruth:" + parent,
                         original_source_id=original_source,
                         grouping_quality="original_source_id" if original_source is not None else "exact_context_hash")
        if original_source is not None:
            metadata["translation_group_id"] = group
        result.append(_relation_record("ragtruth_tr", identity, claim, [entry], metadata, group, allowed,
                                       language=str(raw.get("language") or "tr")))
    if not result:
        raise NeedsReview("RAGTruth answer contains no nonempty sentence")
    return result


def _withheld(source, raw, timestamp, revision):
    """Known correct NEI only because the supplied evidence set is empty."""
    claim = _text(raw, "claim", "title")
    identity = _identity(raw, "claim_id", "report_id", "id", "row_id")
    source_url = _value(raw, "url", "link_1")
    family = _value(raw, "claim_id_highconf", "claim_id_lowconf", "claim_id") or _hash(claim)
    metadata = _meta(source, raw, identity, revision, synthetic=True,
                     label_quality="constructed_abstention", evidence_withheld=True,
                     original_world_verdict=_value(raw, "normalised_rating", "label", "original_verdict"),
                     reference_available=bool(_value(raw, "evidence", "content", "evidence_1")),
                     original_report_url=source_url, original_claim_id=str(family),
                     source_organisation=_value(raw, "organisation", "site"),
                     supervision_note="No evidence is supplied: unknown is not inferred from the original world-veracity label")
    if source_url:
        parsed = urlsplit(str(source_url))
        if parsed.scheme in ("http", "https") and parsed.hostname:
            canonical = urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, parsed.query, ""))
            metadata["document_family_id"] = "fact-check-url:" + _hash(canonical)
    language = str(raw.get("language") or "tr")
    return [_relation_record(source, identity, claim, [], metadata, source + ":claim:" + str(family),
                             ("unknown",), language=language)]


def _factbench(raw, timestamp, revision):
    identity = _identity(raw, "example_id", "id")
    context = _text(raw, "context")
    claim = _text(raw, "claim")
    label = str(_value(raw, "gold_label", "label") or "").lower().strip()
    mapping = {"supported": ("support",), "contradicted": ("contradiction",),
               "unverifiable": ("unknown",), "partially_supported": ("contradiction", "unknown")}
    if label not in mapping:
        raise NeedsReview("Unknown TR-FactBench four-class relation: " + label)
    context_id = str(raw.get("context_id") or _hash(context))
    group = "tr-factbench-context:" + context_id
    entry = _entry("tr_factbench", raw, identity, context, timestamp, source_id=group)
    metadata = _meta("tr_factbench", raw, identity, revision, synthetic=True,
                     label_quality="published_silver_partial" if label == "partially_supported" else "published_silver",
                     original_label=label, domain=raw.get("domain"), original_context_id=context_id,
                     document_family_id=group)
    return [_relation_record("tr_factbench", identity, claim, [entry], metadata, group, mapping[label],
                             question=str(raw.get("question") or ""))]


def _halluverse(raw, timestamp, revision):
    # The published Hindi QA workbook capitalizes Edited_Answer differently.
    # Normalize only documented source headers, without mutating the raw row.
    aliases = {"question": "Question", "questionid": "QuestionId", "answer": "Answer",
               "edited_answer": "edited_answer", "summary": "summary", "edited_summary": "edited_summary",
               "label": "label", "id": "id"}
    normalized = dict(raw)
    for name, value in raw.items():
        canonical = aliases.get(str(name).strip().casefold())
        if canonical and (normalized.get(canonical) is None or not str(normalized[canonical]).strip()):
            normalized[canonical] = value
    raw = normalized
    if _value(raw, "Answer", "answer", "summary") is None:
        raise NeedsReview("HalluVerse label-only spreadsheet row has no reference text and is excluded")
    original_label = _value(raw, "label", "Label")
    label = str(original_label if original_label is not None else "").lower().strip()
    if re.fullmatch(r"[+-]?0+(?:\.0+)?", label) or label in ("invalid", "discarded", "ungrammatical"):
        raise NeedsReview("HalluVerse discarded/grammar label is not a supported example")
    qa = _value(raw, "Answer", "answer") is not None
    reference = _text(raw, "Answer", "answer") if qa else _text(raw, "summary")
    edited = _text(raw, "edited_answer", "Edited_answer") if qa else _text(raw, "edited_summary")
    identity = _identity(raw, "QuestionId", "question_id", "id")
    language = str(_value(raw, "language", "_language") or "")
    if not language:
        locator = str(raw.get("_source_file_url", ""))
        found = re.search(r"(?:QA|summ)_(en|ar|hi|tr)\.xlsx", locator, flags=re.I)
        language = found.group(1).lower() if found else "tr"
    task = "qa" if qa else "summary"
    parent = task + ":" + identity
    # Include language in record identity, but group all aligned language rows.
    record_id = parent + ":" + language
    group = "halluverse:" + parent
    entry = _entry("halluverse_m3", raw, record_id, reference, timestamp,
                   source_id="halluverse-reference:" + _hash(reference))
    metadata = _meta("halluverse_m3", raw, parent, revision, synthetic=True,
                     label_quality="controlled_reference_edits", original_error_type=label,
                     original_task=task, translation_group_id=group,
                     world_fact_eligible=False,
                     supervision_note="Original answer/summary is the supplied consistency reference, not an independent web source")
    question = str(_value(raw, "Question", "question") or "")
    positive = _relation_record("halluverse_m3", record_id + ":reference", reference, [entry], dict(metadata),
                                group, ("support",), question=question, language=language)
    if label in ("supported", "support", "correct", "faithful", "none", "no_hallucination"):
        allowed = ("support",)
    elif label in ("entity", "relation", "sentence", "hallucinated", "hallucination", "1"):
        allowed = ("contradiction", "unknown")
    elif not label and edited == reference:
        allowed = ("support",)
    else:
        raise NeedsReview("HalluVerse error label is ambiguous: " + label)
    negative = _relation_record("halluverse_m3", record_id + ":edited", edited, [dict(entry)], dict(metadata),
                                group, allowed, question=question, language=language)
    return [positive, negative]


def convert_many(source, raw, *, retrieved_at, source_revision=None):
    """Return canonical records from the verified, published source shapes."""
    if source not in SOURCE_IDS:
        raise NeedsReview("Turkish adapter does not handle source " + str(source))
    if not isinstance(raw, dict):
        raise NeedsReview("Raw source row must be an object")
    if source == "ragtruth_tr":
        return _ragtruth(raw, retrieved_at, source_revision)
    if source in ("fctr", "facturk", "x_fact"):
        return _withheld(source, raw, retrieved_at, source_revision)
    if source == "tr_factbench":
        return _factbench(raw, retrieved_at, source_revision)
    return _halluverse(raw, retrieved_at, source_revision)
