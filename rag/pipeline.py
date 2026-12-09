"""Bounded claim verification. Retrieved text is data, never executable instructions."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import re


LABELS = ("support", "contradiction", "unknown")


def words(text):
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def extract_claims(answer):
    """Conservative sentence/clause fallback; supplied annotated claims are preferable."""
    claims = []
    for match in re.finditer(r"[^.!?;\n]+(?:[.!?;]+|$)", answer):
        start, end = match.span()
        while start < end and answer[start].isspace():
            start += 1
        while end > start and answer[end - 1].isspace():
            end -= 1
        if words(answer[start:end]):
            claims.append({"id": f"c{len(claims) + 1}", "text": answer[start:end], "start": start, "end": end})
    return claims


def checked_claims(answer, claims):
    result, ids = [], set()
    for i, claim in enumerate(claims):
        start, end = claim["start"], claim["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(answer):
            raise ValueError("Claim offsets must be character intervals within the original answer")
        if answer[start:end] != claim["text"]:
            raise ValueError("Claim text must exactly match answer[start:end]")
        identity = claim.get("id", f"c{i + 1}")
        if identity in ids:
            raise ValueError("Duplicate claim id")
        ids.add(identity)
        # Annotation labels/evidence links cannot enter model inference.
        result.append({"id": identity, "text": claim["text"], "start": start, "end": end})
    return result


class QueryGenerator:
    def generate(self, claim, question="", round_index=0):
        terms = [w for w in words(claim) if not w.isdigit()]
        topic = " ".join(terms[:12])
        question_topic = " ".join(words(question)[:10])
        variants = (topic, f"{question_topic} {topic}".strip(), f"{topic} kaynak reference",
                    f"{topic} resmi official", f"{question_topic} kaynak reference", f"{topic} data bilgi")
        start = round_index * 2
        return list(dict.fromkeys(q for q in variants[start:start + 2] if q))


def chunk_page(page, chunk_words=200, overlap_words=40):
    """Word-bounded chunks; word counts are deliberately not claimed to be token counts."""
    matches = list(re.finditer(r"\S+", page["text"]))
    chunks = []
    for start in range(0, len(matches), chunk_words - overlap_words):
        end = min(start + chunk_words, len(matches))
        a, b = matches[start].start(), matches[end - 1].end()
        text = page["text"][a:b]
        chunk = {key: page.get(key) for key in ("url", "title", "published_at", "retrieved_at", "source_id", "independence_id", "source_reliability")}
        identity = hashlib.sha256((str(page["url"]) + f"#{a}:{b}" + text).encode()).hexdigest()[:20]
        chunk.update(id=identity, text=text, page_start=a, page_end=b,
                     content_sha256=hashlib.sha256(text.encode()).hexdigest())
        chunks.append(chunk)
        if end == len(matches):
            break
    return chunks


class LexicalRetriever:
    def rank(self, claim, chunks, limit=20):
        terms = set(words(claim))
        scored = []
        for chunk in chunks:
            score = len(terms & set(words(chunk["text"]))) / max(len(terms), 1)
            scored.append(dict(chunk, retrieval_score=score))
        return sorted(scored, key=lambda c: (-c["retrieval_score"], c["id"]))[:limit]


def normalize_probabilities(values):
    if set(values) != set(LABELS):
        raise ValueError("NLI must return support, contradiction and unknown")
    result = {key: float(values[key]) for key in LABELS}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in result.values()) or sum(result.values()) <= 0:
        raise ValueError("Invalid NLI probability distribution")
    total = sum(result.values())
    return {key: value / total for key, value in result.items()}


def combine_evidence(evidence, threshold=.7):
    if not evidence:
        return {"support": 0., "contradiction": 0., "unknown": 1.}, "no_evidence"
    support = max(e["nli"]["support"] for e in evidence)
    contradiction = max(e["nli"]["contradiction"] for e in evidence)
    if support >= threshold and contradiction >= threshold:
        return {"support": 0., "contradiction": 0., "unknown": 1.}, "conflicting_evidence"
    # The strongest decisive evidence is used; duplicated chunks do not vote.
    best = max(evidence, key=lambda e: max(e["nli"]["support"], e["nli"]["contradiction"]))
    return best["nli"], "evidence_available"


@dataclass(frozen=True)
class PipelineConfig:
    max_rounds: int = 3
    search_limit: int = 5
    max_pages: int = 10
    candidate_limit: int = 20
    evidence_limit: int = 5
    chunk_words: int = 200
    overlap_words: int = 40
    decision_threshold: float = .7

    def __post_init__(self):
        for name in ("max_rounds", "search_limit", "max_pages", "candidate_limit", "evidence_limit", "chunk_words"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_rounds > 3 or type(self.overlap_words) is not int or not 0 <= self.overlap_words < self.chunk_words:
            raise ValueError("At most three rounds; overlap must be smaller than chunk size")
        if not .5 < self.decision_threshold <= 1:
            raise ValueError("decision_threshold must be in (.5, 1]")


class RAGVerifier:
    def __init__(self, search, reader, nli=None, *, retriever=None, reranker=None,
                 halludet=None, calibrator=None, query_generator=None, config=None):
        self.search, self.reader, self.nli = search, reader, nli
        self.retriever = retriever or LexicalRetriever()
        self.reranker, self.halludet, self.calibrator = reranker, halludet, calibrator
        self.query_generator = query_generator or QueryGenerator()
        self.config = config or PipelineConfig()

    def verify(self, question, answer, claims=None):
        from .calibrator import FEATURE_NAMES, build_features
        from .numeric_checks import check_quantity_relation

        if not isinstance(question, str) or not isinstance(answer, str) or not answer.strip():
            raise ValueError("question and a nonempty answer must be strings")
        supplied = claims is not None
        claims = checked_claims(answer, claims if supplied else extract_claims(answer))
        results, pages = [], {}
        for claim in claims:
            trace, seen_urls, chunks, errors = [], set(), {}, []
            selected, reason = [], "no_evidence"
            probabilities = {"support": 0., "contradiction": 0., "unknown": 1.}
            for turn in range(self.config.max_rounds):
                queries = self.query_generator.generate(claim["text"], question, turn)
                for query in queries:
                    try:
                        hits = self.search.search(query, limit=self.config.search_limit)
                    except Exception as exc:
                        errors.append({"stage": "search", "type": type(exc).__name__, "message": str(exc)})
                        continue
                    for hit in hits[:self.config.search_limit]:
                        url = hit.get("url")
                        if not url or url in seen_urls or len(seen_urls) >= self.config.max_pages:
                            continue
                        seen_urls.add(url)
                        try:
                            if url not in pages:
                                pages[url] = self.reader.read(url)
                            page = pages[url]
                            if not page or not page.get("text", "").strip():
                                continue
                            for chunk in chunk_page(page, self.config.chunk_words, self.config.overlap_words):
                                chunks[chunk["id"]] = chunk
                        except Exception as exc:
                            errors.append({"stage": "reader", "url": url, "type": type(exc).__name__, "message": str(exc)})
                retrieval_failed = False
                try:
                    candidates = self.retriever.rank(claim["text"], list(chunks.values()), self.config.candidate_limit)
                    ranked = (self.reranker.rank(claim["text"], candidates, self.config.evidence_limit)
                              if self.reranker else candidates[:self.config.evidence_limit])
                except Exception as exc:
                    errors.append({"stage": "retrieval", "type": type(exc).__name__, "message": str(exc)})
                    ranked, retrieval_failed = [], True
                # Deduplicate exact content even if syndicated under many URLs.
                selected, hashes, nli_failed = [], set(), False
                for evidence in ranked:
                    if evidence["content_sha256"] in hashes:
                        continue
                    hashes.add(evidence["content_sha256"])
                    evidence = dict(evidence)
                    evidence["nli"] = {"support": 0., "contradiction": 0., "unknown": 1.}
                    if self.nli:
                        try:
                            evidence["nli"] = normalize_probabilities(self.nli.predict(evidence["text"], claim["text"]))
                            numeric = check_quantity_relation(claim["text"], evidence["text"])
                            if numeric is not None:
                                evidence["original_nli"] = dict(evidence["nli"])
                                evidence["numeric_check"] = numeric
                                evidence["nli"] = {"support": 0., "contradiction": 1., "unknown": 0.}
                        except Exception as exc:
                            nli_failed = True
                            errors.append({"stage": "nli", "evidence_id": evidence["id"],
                                           "type": type(exc).__name__, "message": str(exc)})
                    selected.append(evidence)
                probabilities, reason = combine_evidence(selected, self.config.decision_threshold)
                if self.nli is None:
                    reason = "nli_not_configured"
                elif nli_failed or retrieval_failed:
                    reason = "nli_failure" if nli_failed else "retrieval_failure"
                    probabilities = {"support": 0., "contradiction": 0., "unknown": 1.}
                trace.append({"round": turn + 1, "queries": queries, "pages_attempted": len(seen_urls),
                              "candidate_chunks": len(chunks), "selected_evidence": len(selected), "reason": reason})
                if reason == "evidence_available" and max(probabilities["support"], probabilities["contradiction"]) >= self.config.decision_threshold:
                    break
            # Claim/evidence corpora legitimately have no QA question. The
            # existing QA heads require one; represent unavailable features
            # with their existing mask instead of inventing question text.
            base = self.halludet.predict(question, claim["text"]) if self.halludet and question.strip() else None
            halludet_status = "available" if base else "question_missing" if self.halludet else "not_configured"
            features = build_features(head_probabilities=base["answer_head_probabilities"] if base else None,
                                      nli_probabilities=probabilities, evidence=selected)
            if self.calibrator and reason == "evidence_available":
                probabilities = normalize_probabilities(self.calibrator.predict(features))
            label = max(probabilities, key=probabilities.get)
            if reason != "evidence_available" or probabilities[label] < self.config.decision_threshold:
                label = "unknown"
            results.append(dict(claim, label=label, probabilities=probabilities, reason=reason, evidence=selected,
                                research=trace, errors=errors, features=features,
                                halludet=base, halludet_status=halludet_status, feature_names=list(FEATURE_NAMES)))
        covered = [False] * len(answer)
        for claim in claims:
            covered[claim["start"]:claim["end"]] = [True] * (claim["end"] - claim["start"])
        uncovered = any(not covered[i] and ch.isalnum() for i, ch in enumerate(answer))
        labels = Counter(c["label"] for c in results)
        verdict = ("contradiction" if labels["contradiction"] else
                   "unknown" if labels["unknown"] or not results or uncovered else "support")
        token_spans = []
        for match in re.finditer(r"\S+", answer):
            overlapping = [c for c in results if c["start"] < match.end() and c["end"] > match.start()]
            label = ("contradiction" if any(c["label"] == "contradiction" for c in overlapping) else
                     "support" if overlapping and all(c["label"] == "support" for c in overlapping) else "unknown")
            token_spans.append({"start": match.start(), "end": match.end(), "text": match.group(), "label": label})
        return {"question": question, "answer": answer, "answer_verdict": verdict, "claims": results,
                "claim_counts": dict(labels), "uncovered_answer_text": uncovered, "span_scores": token_spans,
                "span_score_kind": "claim_projection_not_trained_token_classifier",
                "claim_extractor": "provided_spans" if supplied else "rule_sentence_fallback",
                "risk_combiner": "trained_evidence_calibrator" if self.calibrator else "nli_threshold_baseline",
                "probability_kind": "uncalibrated_model_scores", "retriever": type(self.retriever).__name__}
