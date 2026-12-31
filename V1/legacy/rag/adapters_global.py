"""Evidence-grounded international adapters and RAM-only source enrichment."""
from contextlib import closing
from copy import deepcopy
import hashlib
import io
import json
import re
import tarfile
from urllib.parse import urlencode, urlsplit, urlunsplit, unquote
from urllib.request import urlopen

from .source_adapters import NeedsReview, UnsupportedSource, _record, _metadata, _evidence, _hash, _text, _label


URLS = {
    "fever": "https://huggingface.co/datasets/copenlu/fever_gold_evidence",
    "feverous": "https://huggingface.co/datasets/KingTechnician/feverous-label-evidence",
    "scifact": "https://github.com/allenai/scifact",
    "ragbench": "https://huggingface.co/datasets/galileo-ai/ragbench",
    "averitec": "https://huggingface.co/datasets/pminervini/averitec",
    "climate_fever": "https://huggingface.co/datasets/tdiggelm/climate_fever",
    "regulation_retrieval": "https://huggingface.co/datasets/newmindai/regulation-retrieval",
}


def _locator(source, raw, identity):
    base = raw.get("_source_file_url") or URLS[source]
    parsed = urlsplit(base)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode({"record_id": str(identity)}), ""))


def _identity(raw, field="id"):
    value = raw.get(field)
    return str(value) if value not in (None, "") else _hash(raw.get("claim", raw.get("response", raw.get("question", ""))))[:24]


def _meta(source, raw, identity, revision, **values):
    values.setdefault("source_url", URLS[source])
    return _metadata(source, raw, identity, revision, **values)


def _entry(source, raw, identity, text, retrieved_at, **kwargs):
    return _evidence(source, raw, identity, text, retrieved_at=retrieved_at,
                     url=kwargs.pop("url", None) or _locator(source, raw, identity), **kwargs)


def _distinct(evidence):
    return list({item["id"]: item for item in evidence}.values())


def _page_family(page):
    page = unquote(str(page)).replace("_", " ").replace("-LRB-", "(").replace("-RRB-", ")")
    return "wikipedia:en:" + " ".join(page.split())


def _element_page(element):
    # Long element-type names must win over their suffix (header_cell is not
    # a page named "..._header" followed by a plain cell).
    for kind in ("header_cell", "table_caption", "sentence", "cell", "item", "section", "title", "table", "list"):
        match = re.match(r"^(.*)_" + kind + r"(?:_[0-9]+)*$", str(element))
        if match:
            return _page_family(match.group(1))
    return None


def _fever(raw, now, revision):
    if not isinstance(raw.get("evidence"), list) or not all(isinstance(x, (list, tuple)) and len(x) >= 3 for x in raw["evidence"]):
        # Keep the previous original-ID adapter available for explicitly enriched input.
        from .source_adapters import _fever as original
        return [original(raw, now, revision)]
    identity = str(raw.get("original_id", raw.get("id", "")))
    label = _label(raw.get("label"))
    evidence = []
    for index, item in enumerate(raw["evidence"]):
        page, sentence_id, text = item[:3]
        if not isinstance(text, str) or not text.strip():
            continue
        entry = _entry("fever", raw, f"{identity}:{page}:{sentence_id}", text, now,
                       title=str(page), source_id="wikipedia:en:" + str(page), url_kind="published_2017_fever_snapshot")
        entry["original_evidence_id"] = str(sentence_id)
        evidence.append(entry)
    if not evidence and label != "unknown":
        raise NeedsReview("Verifiable FEVER claim has no resolved evidence text")
    meta = _meta("fever", raw, identity, revision, label_quality="published_gold_with_retrieved_nei",
                     synthetic=True, wikipedia_snapshot="2017-06", translation_group_id="fever:" + identity,
                     processing_provider="copenlu/fever_gold_evidence", original_label=raw.get("label"),
                     document_family_ids=sorted({_page_family(item[0]) for item in raw["evidence"] if item and item[0]}))
    return [_record("fever", identity, raw.get("claim"), label, _distinct(evidence), meta, "fever:claim:" + identity)]


def _feverous(raw, now, revision):
    identity = _identity(raw)
    labels = {0: "support", 1: "contradiction", 2: "unknown"}
    label = labels.get(raw.get("label")) if type(raw.get("label")) is int else _label(raw.get("label"))
    if label is None:
        raise NeedsReview("Unknown FEVEROUS label; expected the published 0/1/2 mapping")
    text = _text(raw.get("evidence"), "resolved FEVEROUS evidence text")
    evidence = [_entry("feverous", raw, identity, text, now, title="FEVEROUS resolved text/table context",
                       source_id="feverous-context:" + _hash(text), url_kind="published_resolved_feverous_snapshot")]
    meta = _meta("feverous", raw, identity, revision, label_quality="repacked_original_gold",
                     processing_provider="KingTechnician/feverous-label-evidence", original_label=raw.get("label"),
                     challenge=raw.get("challenge"), wikipedia_snapshot="2020-12",
                     table_context_preserved="[ROW]" in text, source_document_identity_available=False)
    lineage = raw.get("_lineage", {})
    if lineage.get("status") == "matched":
        if lineage.get("label") != raw.get("label"):
            raise NeedsReview("Processed FEVEROUS label differs from the official original annotation")
        meta.update(document_family_ids=list(lineage["document_family_ids"]),
                    source_document_identity_available=True, grouping_quality="official_page_families",
                    lineage_revision=lineage.get("revision"))
    else:
        meta.update(grouping_quality="exact_text_only", lineage_status=lineage.get("status", "not_enriched"))
    return [_record("feverous", identity, raw.get("claim"), label, evidence, meta, "feverous:claim:" + identity)]


def _scifact(raw, now, revision):
    from .source_adapters import _scifact as original
    return [original(raw, now, revision)]


def _key(value):
    return str(value).strip().rstrip(".")


def _ragbench(raw, now, revision):
    identity = _identity(raw)
    documents = raw.get("documents")
    if not isinstance(documents, list) or not documents or not all(isinstance(text, str) and text.strip() for text in documents):
        raise NeedsReview("RAGBench requires the actual retrieved document texts")
    evidence = [_entry("ragbench", raw, f"{identity}:document{index}", text, now,
                       source_id="ragbench-doc:" + _hash(text)) for index, text in enumerate(documents)]
    sentences = raw.get("response_sentences")
    if not isinstance(sentences, list) or not sentences:
        raise NeedsReview("RAGBench sentence-level response annotations are missing")
    unsupported = {_key(k) for k in raw.get("unsupported_response_sentence_keys", [])}
    support_info = {_key(item.get("response_sentence_key")): item for item in raw.get("sentence_support_information", [])}
    rows = []
    for index, item in enumerate(sentences):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise NeedsReview("Malformed RAGBench response sentence")
        sentence_key, claim = item
        info = support_info.get(_key(sentence_key), {})
        fully = info.get("fully_supported")
        is_unsupported = _key(sentence_key) in unsupported or fully is False
        if not is_unsupported and fully is not True and raw.get("adherence_score") is not True:
            raise NeedsReview("No explicit sentence-level support decision")
        allowed = ["contradiction", "unknown"] if is_unsupported else ["support"]
        label = "unknown" if is_unsupported else "support"
        meta = _meta("ragbench", raw, identity, revision,
                         label_quality="partial_labels" if is_unsupported else "published_silver",
                         processing_provider="galileo-ai/ragbench", synthetic=True,
                         domain=raw.get("_source_config", raw.get("dataset_name")),
                         original_response=raw.get("response"), original_sentence_key=sentence_key,
                         original_annotation={"unsupported": is_unsupported, "fully_supported": fully},
                         excluded_fields=["explanation", "overall_supported_explanation", "relevance_explanation"])
        row = _record("ragbench", f"{identity}:sentence{index}", claim, label, _distinct(evidence), meta,
                      "ragbench:response:" + identity, question=raw.get("question", ""))
        row["claims"][0]["allowed_labels"] = allowed
        rows.append(row)
    return rows


def _averitec(raw, now, revision):
    identity = _identity(raw)
    original_label = str(raw.get("label", "")).strip().lower()
    mapping = {"supported": "support", "refuted": "contradiction", "not enough evidence": "unknown",
               "conflicting evidence/cherrypicking": "unknown", "conflicting evidence/cherry-picking": "unknown"}
    if original_label not in mapping:
        raise NeedsReview("Unknown AVeriTeC decision label")
    evidence = []
    for question_index, question in enumerate(raw.get("questions", [])):
        q = _text(question.get("question"), "AVeriTeC evidence question")
        for answer_index, answer in enumerate(question.get("answers", [])):
            if str(answer.get("answer_type", "")).lower() in ("unanswerable", "none"):
                continue
            text = _text(answer.get("answer"), "AVeriTeC evidence answer")
            explanation = answer.get("boolean_explanation")
            premise = "Question: " + q + "\nAnswer: " + text
            if isinstance(explanation, str) and explanation.strip():
                premise += "\nAnswer context: " + explanation
            url = answer.get("cached_source_url") or answer.get("source_url")
            if not url:
                raise NeedsReview("AVeriTeC evidence answer has no source URL")
            entry = _entry("averitec", raw, f"{identity}:q{question_index}:a{answer_index}", premise, now,
                           url=url, source_id="averitec-source:" + str(answer.get("source_url") or url),
                           url_kind="published_qa_evidence_with_source_url")
            evidence.append(entry)
    label = mapping[original_label]
    if not evidence and label != "unknown":
        raise NeedsReview("AVeriTeC support/refute claim requires answer evidence")
    meta = _meta("averitec", raw, identity, revision, label_quality="human_qa_evidence",
                     original_label=raw.get("label"), original_claim_date=raw.get("claim_date"),
                     evidence_conflict="conflicting" in original_label, license="CC-BY-NC-4.0",
                     excluded_fields=["justification", "fact_checking_article"])
    return [_record("averitec", identity, raw.get("claim"), label, _distinct(evidence), meta, "averitec:claim:" + identity)]


def _climate(raw, now, revision):
    identity = str(raw.get("claim_id", raw.get("id", "")))
    mapping = {0: "support", 1: "contradiction", 2: "unknown"}
    rows = []
    if not isinstance(raw.get("evidences"), list):
        raise NeedsReview("Climate-FEVER needs evidence-level labels")
    for index, item in enumerate(raw["evidences"]):
        original = item.get("evidence_label")
        label = mapping.get(original) if type(original) is int else _label(original)
        if label is None:
            raise NeedsReview("Unknown Climate-FEVER evidence relation")
        evidence_id = str(item.get("evidence_id", index))
        evidence = [_entry("climate_fever", raw, identity + ":" + evidence_id, item.get("evidence"), now,
                           title=item.get("article"), source_id="wikipedia:en:" + str(item.get("article", evidence_id)),
                           url_kind="published_climate_fever_evidence_snapshot")]
        meta = _meta("climate_fever", raw, identity, revision, label_quality="human_pair_relation",
                         original_claim_label=raw.get("claim_label"), original_pair_label=original,
                         original_evidence_id=evidence_id, domain="climate", synthetic=False,
                         annotation_votes=deepcopy(item.get("votes", [])))
        rows.append(_record("climate_fever", f"{identity}:pair{index}", raw.get("claim"), label, evidence, meta,
                            "climate_fever:claim:" + identity))
    return rows


def _regulation(raw, now, revision):
    query = raw.get("_query") or raw.get("query")
    document = raw.get("_document") or raw.get("document")
    if not isinstance(query, dict) or not isinstance(document, dict):
        raise NeedsReview("Regulation relevance IDs must be joined to query/document text")
    identity = str(raw.get("query-id", query.get("_id", "")))
    document_id = str(raw.get("corpus-id", document.get("_id", "")))
    claim = _text(query.get("text"), "original legal retrieval query")
    text = _text(document.get("text"), "original legal source document")
    meta = _meta("regulation_retrieval", raw, identity, revision, label_quality="constructed_abstention",
                     task_role="evidence_pool", training_weight=0., evidence_withheld=True, nonfactual_query=True,
                     document_family_id="regulation:" + document_id, original_relevance_score=raw.get("score"),
                     domain="legal", license="CC-BY-4.0",
                     evidence_pool_document={"id": document_id, "text": text,
                         "url": _locator("regulation_retrieval", raw, "document:" + document_id),
                         "title": document.get("title") or "Turkish legal ruling", "source_id": "regulation:" + document_id})
    return [_record("regulation_retrieval", identity, claim, "unknown", [], meta,
                    "regulation:document:" + document_id, question=claim, language="tr")]


CONVERTERS = {"fever": _fever, "feverous": _feverous, "scifact": _scifact,
              "ragbench": _ragbench, "averitec": _averitec, "climate_fever": _climate,
              "regulation_retrieval": _regulation}


def convert_many(source, raw, *, retrieved_at, source_revision=None):
    if source not in CONVERTERS:
        raise UnsupportedSource(f"No international converter for {source}")
    return CONVERTERS[source](raw, retrieved_at, source_revision)


def _open(opener, url):
    return urlopen(url, timeout=45) if opener is None else opener(url, timeout=45)


def _scifact_stream(source, opener=None):
    url = source["remote"]["url"]
    # The official release is ~3MB compressed, ~8MB expanded. The bound is a
    # parser safety guard, not a sample quota. No archive members are extracted.
    with closing(_open(opener, url)) as response:
        payload = response.read(128 * 1024 * 1024 + 1)
    if len(payload) > 128 * 1024 * 1024:
        raise NeedsReview("SciFact archive exceeds the in-memory parser bound")
    revision = "sha256:" + hashlib.sha256(payload).hexdigest()
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        names = {member.name.rsplit("/", 1)[-1]: member for member in archive.getmembers() if member.isfile()}
        if "corpus.jsonl" not in names:
            raise NeedsReview("SciFact archive has no original corpus")
        corpus = {}
        with archive.extractfile(names["corpus.jsonl"]) as stream:
            for line in stream:
                doc = json.loads(line)
                corpus[str(doc.get("doc_id", doc.get("id")))] = doc
        for split in source.get("source_splits", ["train"]):
            filename = {"train": "claims_train.jsonl", "dev": "claims_dev.jsonl", "validation": "claims_dev.jsonl", "test": "claims_test.jsonl"}[split]
            if filename not in names:
                raise NeedsReview(f"SciFact archive has no {filename}")
            with archive.extractfile(names[filename]) as stream:
                for index, line in enumerate(stream):
                    row = json.loads(line)
                    row.update(_corpus=corpus, _corpus_source_url=url, _source_file_url=url,
                               _source_revision=revision, _row_index=index, _split=split)
                    yield row


def _regulation_stream(source):
    from .remote import iter_remote_rows
    remote = source["remote"]
    repo, revision = remote["repo"], remote["revision"]
    def rows(config):
        return iter_remote_rows({"id": "regulation_retrieval", "source_splits": ["train"],
            "remote": {"format": "parquet", "repo": repo, "revision": revision,
                       "path": f"{config}/train-00000-of-00001.parquet", "split": "train"}})
    queries = {str(row["_id"]): row for row in rows("queries")}
    corpus = {str(row["_id"]): row for row in rows("corpus")}
    for row in rows("data"):
        query, document = queries.get(str(row.get("query-id"))), corpus.get(str(row.get("corpus-id")))
        if query is None or document is None:
            raise NeedsReview("Regulation relevance row has an unresolved query or document ID")
        yield dict(row, _query=query, _document=document)


def _feverous_stream(source, opener=None):
    """Join primary annotation page families to resolved text by ID and claim.

    Only compact hashes/page IDs are indexed in RAM; the Wikipedia dump is not
    downloaded. Unmatched repacked rows explicitly keep exact-text-only status.
    """
    from .remote import iter_remote_rows
    descriptor = source.get("lineage")
    if not descriptor:
        yield from iter_remote_rows(source, opener=opener)
        return
    lineage_source = {"id": "feverous-original-lineage", "source_splits": ["train"], "remote": descriptor}
    index, error = {}, None
    try:
        for original in iter_remote_rows(lineage_source, opener=opener):
            pages = set()
            for group in original.get("evidence", []):
                elements = list(group.get("content", []))
                context = group.get("context", [])
                if isinstance(context, dict):
                    context = list(context.values())
                for values in context:
                    elements.extend(values if isinstance(values, list) else [values])
                pages.update(page for page in (_element_page(value) for value in elements) if page)
            index[str(original["id"])] = (_hash(original["claim"]), original["label"], sorted(pages))
    except Exception as exc:
        # Resolved published text remains usable, but its weaker grouping is
        # observable and can never be reported as official document isolation.
        error = type(exc).__name__
    for raw in iter_remote_rows(source, opener=opener):
        original = index.get(str(raw.get("id")))
        if original and original[0] == _hash(raw.get("claim")):
            lineage = {"status": "matched", "label": original[1], "document_family_ids": original[2],
                       "revision": descriptor.get("revision")}
        else:
            lineage = {"status": "original_lookup_failed" if error else "unmatched_id_or_claim"}
            if error:
                lineage["error_type"] = error
        yield dict(raw, _lineage=lineage)


def iter_source(source, *, opener=None):
    """Dispatch custom enrichment or the normal no-local-corpus remote reader."""
    kind = source.get("remote", {}).get("format")
    if source.get("id") == "feverous" and source.get("lineage"):
        yield from _feverous_stream(source, opener)
    elif kind == "scifact_archive":
        yield from _scifact_stream(source, opener)
    elif kind == "regulation_join":
        yield from _regulation_stream(source)
    else:
        from .remote import iter_remote_rows
        yield from iter_remote_rows(source, opener=opener)
