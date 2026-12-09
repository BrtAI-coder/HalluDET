"""Conservative adapters from published evidence labels to HalluDET-RAG rows.

No models run here and no source is fetched. Unknown is a relation to the given
evidence, never a guessed real-world verdict. Unsupported schemas are quarantined
through NeedsReview rather than manufacturing labels or evidence.
"""
from copy import deepcopy
import hashlib
import json
import re
from urllib.parse import quote, urlencode, urlsplit, urlunsplit, parse_qsl

from .dataset import validate_record


class NeedsReview(ValueError):
    """The published row cannot safely become three-class supervision."""


class UnsupportedSource(NeedsReview):
    """No verified automatic converter is registered for this source."""


ALIASES = {
    "atıf": "atif", "atif_turkish_attribution": "atif",
    "furkanbekmezci/atif-turkish-attribution-data": "atif",
    "vitamin_c": "vitaminc", "tals/vitaminc": "vitaminc",
    "health_ver": "healthver", "sarrouti/healthver": "healthver",
    "allenai/scifact": "scifact", "sci_fact": "scifact",
    "fever/fever": "fever", "feverous/feverous": "feverous",
    "ragtruth-tr": "ragtruth_tr", "newmindai/ragtruth-tr": "ragtruth_tr",
    "tr-factbench": "tr_factbench", "x-fact": "x_fact",
    "climate-fever": "climate_fever", "averitec": "averitec",
    "ragbench": "ragbench", "halluverse-m3": "halluverse_m3",
    "regulation_retrieval": "regulation_retrieval",
}
DATASET_URLS = {
    "atif": "https://huggingface.co/datasets/furkanbekmezci/atif-turkish-attribution-data",
    "vitaminc": "https://huggingface.co/datasets/tals/vitaminc",
    "healthver": "https://github.com/sarrouti/HealthVer",
    "fever": "https://fever.ai/dataset/fever.html",
    "scifact": "https://github.com/allenai/scifact",
}
LABELS = {
    "supported": "support", "supports": "support", "support": "support",
    "contradicted": "contradiction", "contradict": "contradiction",
    "contradiction": "contradiction", "refutes": "contradiction", "refute": "contradiction",
    "neutral": "unknown", "not enough info": "unknown", "not_enough_info": "unknown",
    "unknown": "unknown", "unsupported": "unknown",
}
HELDOUT_MARKERS = ("test", "dev", "valid", "challenge", "gold")


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise NeedsReview(f"Missing nonempty {name}")
    return value


def _hash(value):
    value = re.sub(r"\s+", " ", str(value)).strip()
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _label(value):
    if not isinstance(value, str) or value.lower().strip() not in LABELS:
        raise NeedsReview(f"Unmapped evidence-relative label: {value!r}")
    return LABELS[value.lower().strip()]


def _split(raw):
    return str(raw.get("_split", raw.get("split", "train")))


def _snapshot_url(source, raw, identity):
    """Return a real source-file/viewer locator, explicitly marked as provenance.

    The optional record_id query disambiguates source rows for grouping; it is
    a dataset locator and is never represented as a fetched original web page.
    """
    split = _split(raw)
    if source in ("atif", "vitaminc") and type(raw.get("_row_index")) is int:
        return (DATASET_URLS[source] + "/viewer/default/" + quote(split, safe="")
                + "?" + urlencode({"row": raw["_row_index"]}))
    base = raw.get("_source_file_url") or DATASET_URLS[source]
    parsed = urlsplit(base)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise NeedsReview("Invalid dataset provenance URL")
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query["record_id"] = str(identity)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(query), ""))


def _metadata(source, raw, identity, revision, **values):
    original_split = _split(raw)
    metadata = {
        "source_dataset": source,
        "source_revision": revision,
        "original_id": str(identity),
        "original_claim_id": f"{source}:{identity}",
        "original_split": original_split,
        "training_eligible": not any(marker in original_split.lower() for marker in HELDOUT_MARKERS),
        "requires_review": False,
        "label_scope": "provided_evidence",
        "retrieval_annotation": "published_evidence_not_live_retrieval",
        "source_url": DATASET_URLS.get(source),
    }
    metadata.update(values)
    return metadata


def _evidence(source, raw, identity, text, *, retrieved_at, title=None,
              source_id=None, url=None, url_kind="dataset_snapshot_locator", published_at=None):
    text = _text(text, "evidence text")
    return {"id": f"e-{_hash(text)[:20]}", "text": text,
            "title": title or f"{source} published evidence",
            "url": url or _snapshot_url(source, raw, identity),
            "url_kind": url_kind, "published_at": published_at, "retrieved_at": retrieved_at,
            "source_id": source_id or "snapshot-sha256:" + _hash(text)}


def _record(source, identity, claim, label, evidence, metadata, group_id, *, question="", language="en"):
    claim = _text(claim, "claim")
    claim_row = {"id": "c1", "text": claim, "start": 0, "end": len(claim),
                 "label": label, "evidence_ids": [entry["id"] for entry in evidence]}
    row = {"schema_version": "halludet-rag-1", "id": f"{source}:{identity}",
           "group_id": group_id, "split": "train", "language": language,
           "question": question if isinstance(question, str) else "", "answer": claim,
           "claims": [claim_row], "evidence": evidence, "annotation_scope": "claims_only",
           "metadata": metadata}
    try:
        return validate_record(row)
    except ValueError as error:
        raise NeedsReview(f"Converted row failed validation: {error}") from error


def _atif(raw, retrieved_at, revision):
    identity = str(raw.get("id", ""))
    if not identity:
        raise NeedsReview("ATIF id missing")
    try:
        meta = json.loads(raw.get("meta") or "{}") if isinstance(raw.get("meta", ""), str) else raw.get("meta", {})
    except (ValueError, TypeError) as error:
        raise NeedsReview("ATIF meta is invalid JSON") from error
    if not isinstance(meta, dict):
        raise NeedsReview("ATIF meta must be an object")
    atoms = raw.get("atoms") or []
    atom_index = raw.get("_atom_index")
    if atom_index is None and len(atoms) > 1:
        raise NeedsReview("ATIF compound claim requires convert_many atom expansion")
    atom = atoms[0] if len(atoms) == 1 and atom_index is None else None
    if atom_index is not None:
        if type(atom_index) is not int or not 0 <= atom_index < len(atoms):
            raise NeedsReview("Invalid ATIF atom index")
        atom = atoms[atom_index]
    parent_id = identity
    if atom is not None:
        if not isinstance(atom, dict):
            raise NeedsReview("ATIF atom must be an object")
        claim, published_label = atom.get("text"), atom.get("label")
        identity += f":atom{0 if atom_index is None else atom_index}"
    else:
        claim, published_label = raw.get("claim"), raw.get("label")
    label = _label(published_label)
    source = str(raw.get("source", ""))
    group = meta.get("article_id") or meta.get("document_id") or meta.get("doc_id") or meta.get("passage_key")
    # Explicit article families keep originals and counterfactual edits together.
    group_id = f"atif:document:{group}" if group is not None else f"atif:claim:{parent_id}"
    entry = _evidence("atif", raw, parent_id, raw.get("evidence"), retrieved_at=retrieved_at,
                      title=meta.get("title"), source_id=None)
    metadata = _metadata("atif", raw, parent_id, revision, original_claim=raw.get("claim"),
                         label_quality="synthetic_silver", synthetic=True, domain=raw.get("domain"),
                         source_kind=source, license=raw.get("license"),
                         edited_evidence=bool(meta.get("edited_evidence")) or "+edit" in source,
                         world_fact_eligible=False, original_label=published_label,
                         atom_index=atom_index, source_metadata=meta)
    return _record("atif", identity, claim, label, [entry], metadata, group_id, language="tr")


def _vitaminc(raw, retrieved_at, revision):
    identity = _text(raw.get("unique_id"), "VitaminC unique_id")
    case = _text(raw.get("case_id"), "VitaminC case_id")
    label = _label(raw.get("label"))
    page, oldid = raw.get("page"), raw.get("wiki_revision_id")
    real = str(raw.get("revision_type", "")).lower() == "real"
    url = None
    if real and page and str(oldid).isdigit():
        url = "https://en.wikipedia.org/w/index.php?" + urlencode({"title": page, "oldid": oldid})
    entry = _evidence("vitaminc", raw, identity, raw.get("evidence"), retrieved_at=retrieved_at,
                      title=page, url=url, url_kind="wikipedia_revision" if url else "dataset_snapshot_locator",
                      source_id=f"wikipedia:en:{page}" if page else None)
    metadata = _metadata("vitaminc", raw, identity, revision, original_label=raw.get("label"),
                         label_quality="published_contrastive", synthetic=not real,
                         source_case_id=case, wiki_revision_id=oldid, revision_type=raw.get("revision_type"),
                         license="Wikipedia terms / CC-BY-SA-3.0")
    if raw.get("FEVER_id") not in (None, "", -1, "-1"):
        metadata["translation_group_id"] = "fever:" + str(raw["FEVER_id"])
    return _record("vitaminc", identity, raw.get("claim"), label, [entry], metadata, "vitaminc:case:" + case)


def _healthver(raw, retrieved_at, revision):
    identity = str(raw.get("id", ""))
    if not identity:
        raise NeedsReview("HealthVer id missing")
    entry = _evidence("healthver", raw, identity, raw.get("evidence"), retrieved_at=retrieved_at)
    claim = _text(raw.get("claim"), "HealthVer claim")
    metadata = _metadata("healthver", raw, identity, revision, original_label=raw.get("label"),
                         label_quality="human", synthetic=False, domain="health", license="CC-BY-4.0",
                         topic_id=str(raw.get("topic_ip", "")))
    return _record("healthver", identity, claim, _label(raw.get("label")), [entry], metadata,
                   "healthver:claim:" + _hash(claim), question=raw.get("question", ""))


def _fever(raw, retrieved_at, revision):
    identity = str(raw.get("id", ""))
    if not identity:
        raise NeedsReview("FEVER id missing")
    if "label" not in raw:
        raise NeedsReview("FEVER blind test has no public label")
    label = _label(raw["label"])
    resolved = raw.get("_resolved_evidence", raw.get("resolved_evidence", []))
    if label != "unknown" and not resolved:
        raise NeedsReview("FEVER evidence ids must be resolved against the matching Wikipedia dump")
    evidence = []
    for item in resolved:
        if not isinstance(item, dict):
            raise NeedsReview("Resolved FEVER evidence must contain text and source identity")
        page = item.get("page", item.get("title"))
        url = item.get("url")
        if not page or not url:
            raise NeedsReview("Resolved FEVER evidence requires actual page/title and provenance URL")
        entry = _evidence("fever", raw, identity, item.get("text"), retrieved_at=retrieved_at,
                          title=page, url=url, source_id=item.get("source_id") or f"wikipedia:en:{page}",
                          url_kind="wikipedia_dump_snapshot", published_at=item.get("published_at"))
        if item.get("id") is not None:
            entry["original_evidence_id"] = item["id"]
        evidence.append(entry)
    metadata = _metadata("fever", raw, identity, revision, original_label=raw["label"],
                         translation_group_id="fever:" + identity, label_quality="human",
                         synthetic=True, domain="general", license="Wikipedia terms / CC-BY-SA-3.0",
                         evidence_ids_resolved=bool(evidence), wikipedia_snapshot="2017-06")
    return _record("fever", identity, raw.get("claim"), label, evidence, metadata, "fever:claim:" + identity)


def _scifact(raw, retrieved_at, revision):
    identity = str(raw.get("id", ""))
    if not identity:
        raise NeedsReview("SciFact id missing")
    if "evidence" not in raw:
        raise NeedsReview("SciFact blind test has no public evidence labels")
    rationales = raw["evidence"]
    if not isinstance(rationales, dict):
        raise NeedsReview("SciFact evidence must be the official document-to-rationales mapping")
    corpus = raw.get("_corpus", {})
    if not isinstance(corpus, dict):
        raise NeedsReview("SciFact corpus enrichment must be a document map")
    labels, evidence = set(), []
    # Preserve full abstracts, not only label-selected rationales.
    doc_ids = set(map(str, raw.get("cited_doc_ids", []))) | set(map(str, rationales))
    for doc_id in sorted(doc_ids):
        doc = corpus.get(doc_id)
        if doc is None:
            try:
                doc = corpus.get(int(doc_id))
            except ValueError:
                pass
        if doc is None:
            raise NeedsReview(f"SciFact corpus document {doc_id} is not resolved")
        sentences = doc.get("abstract")
        if not isinstance(sentences, list) or not sentences or not all(isinstance(s, str) for s in sentences):
            raise NeedsReview("SciFact abstract must be a list of original sentences")
        for rationale in rationales.get(doc_id, []):
            labels.add(_label(rationale.get("label")))
            if any(type(index) is not int or not 0 <= index < len(sentences) for index in rationale.get("sentences", [])):
                raise NeedsReview("SciFact rationale sentence is outside the abstract")
        archive = raw.get("_corpus_source_url", "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz")
        parsed = urlsplit(archive)
        locator = urlunsplit((parsed.scheme, parsed.netloc, parsed.path,
                              urlencode({"document_id": doc_id}), ""))
        entry = _evidence("scifact", raw, identity + ":" + doc_id, " ".join(sentences), retrieved_at=retrieved_at,
                          title=doc.get("title"), url=locator,
                          source_id="s2orc:" + doc_id, url_kind="dataset_archive_document_locator")
        entry["original_document_id"] = doc_id
        evidence.append(entry)
    label = next(iter(labels)) if len(labels) == 1 else "unknown"
    metadata = _metadata("scifact", raw, identity, revision, label_quality="human", synthetic=False,
                         domain="science", license="CC-BY-4.0 annotations; ODC-By-1.0 abstracts",
                         original_rationales=deepcopy(rationales),
                         evidence_conflict=len(labels) > 1)
    return _record("scifact", identity, raw.get("claim"), label, evidence, metadata, "scifact:claim:" + identity)


CONVERTERS = {"atif": _atif, "vitaminc": _vitaminc, "healthver": _healthver,
              "fever": _fever, "scifact": _scifact}
TURKISH_SOURCES = {"ragtruth_tr", "fctr", "facturk", "tr_factbench", "x_fact", "halluverse_m3"}
GLOBAL_SOURCES = {"fever", "feverous", "scifact", "ragbench", "averitec", "climate_fever", "regulation_retrieval"}


def _extended(source, raw, retrieved_at, revision):
    if source in TURKISH_SOURCES:
        from .adapters_turkish import convert_many as convert_extended
    else:
        from .adapters_global import convert_many as convert_extended
    return convert_extended(source, raw, retrieved_at=retrieved_at, source_revision=revision)


for _source in TURKISH_SOURCES | GLOBAL_SOURCES:
    CONVERTERS.setdefault(_source, None)  # Capability registry; dispatch is lazy.
REVIEW_REASONS = {
    "ragtruth_tr": "Unsupported-span labels require explicit contradiction versus insufficient-evidence annotation",
    "ragtruth": "Unsupported-span labels require explicit contradiction versus insufficient-evidence annotation",
    "fctr": "Fact-check verdicts and editorial articles require clean evidence selection and relation annotation",
    "facturk": "Report-level verdicts require deduplication, accessible source evidence and relation annotation",
    "x_fact": "Seven world-veracity labels are not evidence-relative three-class labels",
    "tr_factbench": "Four-label partial semantics require atom-level review and source context rights",
    "ragbench": "Binary adherence does not distinguish contradiction from insufficient evidence",
    "feverous": "Table/cell evidence must be resolved with headers and joint-evidence context",
    "averitec": "QA evidence sets and conflict/cherrypicking labels require explicit evidence-set conversion",
    "climate_fever": "Resolve official string labels and evidence-level versus claim-level disputed labels first",
    "halluverse_m3": "Hallucination type labels are not three-class evidence relations",
    "regulation_retrieval": "Retrieval relevance labels do not provide evidence-relative truth labels",
}


def convert(source_name, raw_row, *, retrieved_at, source_revision=None):
    """Convert one published claim, or raise NeedsReview; never mutate the input.

    Importers may supply ``_split``, ``_row_index``, ``_source_file_url`` and,
    for FEVER/SciFact, ``_resolved_evidence`` / ``_corpus``. Those are enrichment
    inputs, not automatically inferred labels. ``split`` remains temporary
    train until the separate leakage-safe final partitioning step.
    """
    source = ALIASES.get(str(source_name).lower(), str(source_name).lower())
    if not isinstance(raw_row, dict):
        raise NeedsReview("Raw row must be an object")
    if source in TURKISH_SOURCES | GLOBAL_SOURCES:
        rows = _extended(source, raw_row, retrieved_at, source_revision)
        if len(rows) != 1:
            raise NeedsReview("Source expands to several claims; use convert_many")
        return rows[0]
    if source in REVIEW_REASONS:
        raise NeedsReview(REVIEW_REASONS[source])
    if source not in CONVERTERS:
        raise UnsupportedSource(f"No verified converter for {source_name}")
    return CONVERTERS[source](raw_row, retrieved_at, source_revision)


def convert_many(source_name, raw_row, *, retrieved_at, source_revision=None):
    """Expand ATIF's already annotated atoms; all children keep one parent group."""
    source = ALIASES.get(str(source_name).lower(), str(source_name).lower())
    if source in TURKISH_SOURCES | GLOBAL_SOURCES:
        return _extended(source, raw_row, retrieved_at, source_revision)
    if source == "atif" and isinstance(raw_row.get("atoms"), list) and len(raw_row["atoms"]) > 1:
        return [convert(source, dict(raw_row, _atom_index=index), retrieved_at=retrieved_at,
                        source_revision=source_revision) for index in range(len(raw_row["atoms"]))]
    return [convert(source, raw_row, retrieved_at=retrieved_at, source_revision=source_revision)]
