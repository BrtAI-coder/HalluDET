"""Bounded web-only verification. No legacy detector, feature MLP or training."""
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import math
import re

from .numeric_checks import check_quantity_relation


LABELS = ("support", "contradiction", "unknown")


def unknown():
    return {"support": 0., "contradiction": 0., "unknown": 1.}


def normalize_probabilities(values):
    if not isinstance(values, dict) or set(values) != set(LABELS):
        raise ValueError("NLI must return support, contradiction and unknown")
    result = {key: float(values[key]) for key in LABELS}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in result.values()) or sum(result.values()) <= 0:
        raise ValueError("Invalid NLI probability distribution")
    total = sum(result.values())
    return {key: value / total for key, value in result.items()}


def words(text):
    return re.findall(r"[^\W_]+", text.casefold().replace("\u0307", ""), flags=re.UNICODE)


def chunk_page(page, chunk_words=200, overlap_words=40):
    matches = list(re.finditer(r"\S+", page["text"]))
    chunks = []
    for start in range(0, len(matches), chunk_words - overlap_words):
        end = min(start + chunk_words, len(matches))
        a, b = matches[start].start(), matches[end - 1].end()
        text = page["text"][a:b]
        chunk = {key: page.get(key) for key in ("url", "title", "published_at", "retrieved_at", "source_id", "independence_id")}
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
        scored = [dict(chunk, retrieval_score=len(terms & set(words(chunk["text"]))) / max(len(terms), 1))
                  for chunk in chunks]
        return sorted(scored, key=lambda c: (-c["retrieval_score"], c["id"]))[:limit]


def combine_evidence(evidence, threshold=.7):
    if not evidence:
        return unknown(), "no_evidence"
    support = max(e["nli"]["support"] for e in evidence)
    contradiction = max(e["nli"]["contradiction"] for e in evidence)
    if support >= threshold and contradiction >= threshold:
        return unknown(), "conflicting_evidence"
    best = max(evidence, key=lambda e: max(e["nli"]["support"], e["nli"]["contradiction"]))
    return dict(best["nli"]), "evidence_available"


def assess_evidence(evidence, config, field="nli"):
    if field != "nli":
        evidence = [{"nli": item[field]["context"]["scores"]} for item in evidence if field in item]
    scores, reason = combine_evidence(evidence, config.decision_threshold)
    label = max(scores, key=scores.get)
    label_reason = reason
    if reason != "evidence_available" or label == "unknown" or scores[label] < config.decision_threshold:
        label = "unknown"
        if reason == "evidence_available":
            label_reason = "below_decision_threshold"
    return {"label": label, "scores": scores, "reason": reason, "label_reason": label_reason}


def hybrid_rank(lexical, dense, limit):
    """Fuse rankings without comparing incompatible lexical and dense scores."""
    candidates, scores = {}, Counter()
    for ranking in (lexical, dense):
        for position, item in enumerate(ranking, start=1):
            identity = item["id"]
            candidates.setdefault(identity, {}).update(item)
            scores[identity] += 1 / (60 + position)
    ids = sorted(scores, key=lambda identity: (-scores[identity], identity))[:limit]
    return [dict(candidates[identity], retrieval_score=scores[identity]) for identity in ids]


def diversify(ranked, limit):
    selected, seen = [], set()
    for item in ranked:
        key = item["content_sha256"]
        if key not in seen:
            selected.append(item)
            seen.add(key)
        if len(selected) >= limit:
            break
    return selected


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
    numeric_checks: bool = True

    def __post_init__(self):
        for name in ("max_rounds", "search_limit", "max_pages", "candidate_limit", "evidence_limit", "chunk_words"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_rounds > 3 or type(self.overlap_words) is not int or not 0 <= self.overlap_words < self.chunk_words:
            raise ValueError("At most three rounds; overlap must be smaller than chunk size")
        if not math.isfinite(self.decision_threshold) or not .5 < self.decision_threshold <= 1:
            raise ValueError("decision_threshold must be in (.5, 1]")
        if type(self.numeric_checks) is not bool:
            raise ValueError("numeric_checks must be boolean")


def _error(stage, exc, **details):
    # Exception text is bounded; providers redact credentials and request URLs.
    return {"stage": stage, "type": type(exc).__name__, "message": str(exc)[:1000], **details}


def _check_spans(answer, spans):
    if not isinstance(spans, list):
        raise ValueError("Source spans must be a list")
    for span in spans:
        start, end = span["start"], span["end"]
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(answer)
                or span["text"] != answer[start:end]):
            raise ValueError("Source spans must exactly match the original answer")


class WebVerifier:
    def __init__(self, search, reader, nli, planner, *, retriever=None, reranker=None, config=None, judge=None):
        if planner is None or nli is None:
            raise ValueError("A generative planner and a pretrained NLI provider are required")
        self.search, self.reader, self.nli, self.planner = search, reader, nli, planner
        self.retriever, self.reranker = retriever or LexicalRetriever(), reranker
        self.config = config or PipelineConfig()
        self.judge = judge

    def verify(self, question, answer):
        if not isinstance(question, str) or not isinstance(answer, str) or not answer.strip():
            raise ValueError("question and a nonempty answer must be strings")
        extraction_errors, non_factual, claims = [], [], []
        try:
            plan = self.planner.extract(question, answer)
            claims, non_factual = plan["claims"], plan.get("non_factual_spans", [])
            ids = set()
            for claim in claims:
                if (not isinstance(claim.get("text"), str) or not claim["text"].strip()
                        or not claim.get("source_spans") or claim["id"] in ids):
                    raise ValueError("Invalid or duplicate claim")
                ids.add(claim["id"])
                _check_spans(answer, claim["source_spans"])
            _check_spans(answer, non_factual)
        except Exception as exc:
            extraction_errors.append(_error("claim_extraction", exc))
            claims, non_factual = [], []
        pages = {}
        results = [self._verify_claim(claim, question, pages) for claim in claims]
        covered = [False] * len(answer)
        for span in [s for c in claims for s in c["source_spans"]] + non_factual:
            covered[span["start"]:span["end"]] = [True] * (span["end"] - span["start"])
        uncovered = any(not covered[i] and ch.isalnum() for i, ch in enumerate(answer))
        labels = Counter(c["label"] for c in results)
        verdict = ("contradiction" if labels["contradiction"] else
                   "unknown" if labels["unknown"] or not results or uncovered else "support")
        spans = []
        for match in re.finditer(r"\S+", answer):
            overlapping = [c for c in results if any(s["start"] < match.end() and s["end"] > match.start() for s in c["source_spans"])]
            label = ("contradiction" if any(c["label"] == "contradiction" for c in overlapping) else
                     "support" if overlapping and all(c["label"] == "support" for c in overlapping) else "unknown")
            spans.append({"start": match.start(), "end": match.end(), "text": match.group(), "label": label})
        return {"format": "web-verifier-v2", "question": question, "answer": answer, "answer_verdict": verdict,
                "claims": results, "claim_counts": dict(labels), "non_factual_spans": non_factual,
                "uncovered_answer_text": uncovered, "span_scores": spans, "errors": extraction_errors,
                "span_score_kind": "claim_projection_not_trained_token_classifier",
                "claim_extractor": "qwen_atomic_claims", "query_generator": "qwen_evidence_aware_queries",
                "risk_combiner": "nli_threshold_baseline", "probability_kind": "uncalibrated_nli_scores",
                "retriever": type(self.retriever).__name__, "config": asdict(self.config)}


    def _queries(self, claim, question, turn, selected, previous):
        queries = self.planner.queries(claim, question, turn, evidence=selected, previous_queries=previous)
        if (not isinstance(queries, list) or not 1 <= len(queries) <= 2 or
                any(not isinstance(q, str) or not q.strip() or len(q) > 500 for q in queries)):
            raise ValueError("Planner must return one or two bounded queries")
        old = {" ".join(query.casefold().split()) for query in previous}
        fresh = []
        for query in queries:
            key = " ".join(query.casefold().split())
            if key not in old:
                fresh.append(query.strip())
                old.add(key)
        if not fresh:
            raise ValueError("Planner repeated all previous queries")
        previous.extend(fresh)
        return fresh

    def _discover(self, queries, errors, discovered):
        hit_lists = []
        for query in queries:
            try:
                hits = self.search.search(query, limit=self.config.search_limit)
                if not isinstance(hits, list) or any(not isinstance(hit, dict) or
                        not isinstance(hit.get("url"), str) or not hit["url"] for hit in hits):
                    raise ValueError("Search provider must return hits with URLs")
                urls = [hit["url"] for hit in hits[:self.config.search_limit]]
                for url in urls:
                    if query not in discovered.setdefault(url, []):
                        discovered[url].append(query)
                hit_lists.append(urls)
            except Exception as exc:
                errors.append(_error("search", exc, query=query))
        # Allocate read slots across queries instead of exhausting them on the first.
        return list(dict.fromkeys(urls[i] for i in range(self.config.search_limit)
                                  for urls in hit_lists if i < len(urls)))

    def _rank(self, claim, passages):
        limit = self.config.candidate_limit
        if isinstance(self.retriever, LexicalRetriever):
            candidates = self.retriever.rank(claim, passages, limit)
        else:
            lexical = LexicalRetriever().rank(claim, passages, limit)
            candidates = hybrid_rank(lexical, self.retriever.rank(claim, passages, limit), limit)
        return self.reranker.rank(claim, candidates, limit) if self.reranker else candidates

    def _score(self, item, claim, errors):
        item = dict(item, nli=unknown())
        for stage, field, model in (("nli", "nli_views", self.nli), ("judge", "judge_views", self.judge)):
            if model is None:
                continue
            try:
                scores = normalize_probabilities(model.predict(item["text"], claim))
                item[field] = {"context": {"scores": scores}}
            except Exception as exc:
                errors.append(_error(stage, exc, evidence_id=item["id"]))
        if "nli_views" in item:
            item["nli"] = item["nli_views"]["context"]["scores"]
            if self.config.numeric_checks:
                numeric = check_quantity_relation(claim, item["text"])
                if numeric:
                    item["numeric_check"] = numeric
                    item["original_nli"] = dict(item["nli"])
                    item["nli"] = {"support": 0., "contradiction": 1., "unknown": 0.}
        return item

    def _verify_claim(self, claim, question, page_cache):
        trace, selected, errors, previous = [], [], [], []
        attempts, discovered, reader_failed, passages = set(), {}, set(), {}
        scored = {}
        read_attempts = 0
        query_failed, retrieval_failed = False, False
        config, text = self.config, claim["text"]
        decision = assess_evidence([], config)
        judge = None
        for turn in range(config.max_rounds):
            try:
                queries = self._queries(text, question, turn, selected, previous)
                query_failed = False
            except Exception as exc:
                errors.append(_error("query_generation", exc))
                query_failed = True
                trace.append({"round": turn + 1, "queries": [], "reason": "query_generation_failure"})
                continue
            urls = self._discover(queries, errors, discovered)
            # Keep capacity for new counter-evidence queries in later rounds.
            budget = math.ceil((config.max_pages - read_attempts) / (config.max_rounds - turn))
            fresh = [url for url in urls if url not in attempts]
            pending = [url for url in urls if url in reader_failed]
            for url in (fresh + pending)[:budget]:
                attempts.add(url)
                read_attempts += 1
                try:
                    if url not in page_cache:
                        page = page_cache[url] = self.reader.read(url)
                    else:
                        page = page_cache[url]
                    if not page or not isinstance(page.get("text"), str) or not page["text"].strip():
                        page_cache.pop(url, None)
                        raise ValueError("Page contains no readable evidence text")
                    for item in chunk_page(page, config.chunk_words, config.overlap_words):
                        passages.setdefault(item["id"], dict(item, requested_url=url))
                    reader_failed.discard(url)
                except Exception as exc:
                    reader_failed.add(url)
                    page_cache.pop(url, None)
                    errors.append(_error("reader", exc, url=url))
            try:
                ranked = self._rank(text, list(passages.values()))
                candidates = diversify(ranked, config.evidence_limit)
                retrieval_failed = False
            except Exception as exc:
                errors.append(_error("retrieval", exc))
                retrieval_failed, candidates = True, []
            selected = []
            for item in candidates:
                identity = item["id"]
                if identity not in scored:
                    result = self._score(item, text, errors)
                    if "nli_views" in result and (self.judge is None or "judge_views" in result):
                        scored[identity] = result
                else:
                    result = dict(scored[identity], **item)
                selected.append(result)
            decision = assess_evidence(selected, config)
            judge = assess_evidence(selected, config, field="judge_views") if self.judge is not None else None
            model_failed = any("nli_views" not in item or (self.judge is not None and "judge_views" not in item)
                               for item in selected)
            trace.append({"round": turn + 1, "queries": queries, "pages_attempted": read_attempts,
                          "candidate_chunks": len(passages), "selected_evidence": len(selected),
                          "reason": "retrieval_failure" if retrieval_failed else decision["reason"]})
            if (not retrieval_failed and not model_failed and decision["label"] != "unknown"
                    and (judge is None or judge["label"] == decision["label"])):
                break

        for item in selected:
            item["found_by_queries"] = discovered[item["requested_url"]]
        label, reason, label_reason = decision["label"], decision["reason"], decision["label_reason"]
        if judge is not None and judge["label"] != label:
            label, reason, label_reason = "unknown", "model_disagreement", "model_disagreement"
        if passages and not selected and reason == "no_evidence":
            reason = label_reason = "no_relevant_evidence"
        stages = {error["stage"] for error in errors}
        failures = [stage for stage, failed in (("query_generation", query_failed), ("search", "search" in stages),
                    ("reader", bool(reader_failed)), ("retrieval", retrieval_failed),
                    ("nli", any("nli_views" not in item for item in selected)),
                    ("judge", self.judge is not None and any("judge_views" not in item for item in selected))) if failed]
        blocking = [stage for stage in failures if stage not in ("search", "reader") or not selected]
        probabilities = decision["scores"]
        if blocking:
            label, reason = "unknown", f"{blocking[0]}_failure"
            label_reason, probabilities = reason, unknown()
        if trace:
            trace[-1]["reason"] = reason
        return {"id": claim["id"], "text": text, "source_spans": claim["source_spans"],
                "label": label, "probabilities": probabilities, "reason": reason, "label_reason": label_reason,
                "decision": {"primary": decision, "judge": judge, "incomplete_stages": failures},
                "evidence": selected, "research": trace, "errors": errors}
