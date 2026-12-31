"""Bounded external providers and reproducible, network-free evidence snapshots.

Pages are data: no scripts, commands, or page instructions are executed. Model
dependencies are imported only when a model provider is constructed.
"""
import ipaddress
import json
import math
import os
from queue import Empty, Queue
import re
import socket
from threading import BoundedSemaphore, Thread
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPSConnection
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPHandler, HTTPSHandler, HTTPRedirectHandler, ProxyHandler, Request, build_opener


class ProviderError(RuntimeError):
    """A provider failed without supplying trustworthy evidence."""


_DNS_SLOTS = BoundedSemaphore(4)


def _resolve_host(host, port, *, timeout=5):
    """Bound DNS waiting too: socket's HTTP timeout does not cover getaddrinfo.

    Daemon workers let a stuck OS resolver finish without blocking CLI exit.
    The semaphore bounds background work; results are never cached or reused.
    """
    if not _DNS_SLOTS.acquire(blocking=False):
        raise ProviderError("Evidence DNS resolver is busy")
    slots, resolve, result = _DNS_SLOTS, socket.getaddrinfo, Queue(maxsize=1)

    def worker():
        try:
            result.put((True, resolve(host, port, type=socket.SOCK_STREAM)))
        except Exception as exc:
            result.put((False, exc))
        finally:
            slots.release()

    try:
        Thread(target=worker, daemon=True, name="web-evidence-dns").start()
    except RuntimeError as exc:
        slots.release()
        raise ProviderError("Evidence DNS resolver could not start") from exc
    try:
        success, value = result.get(timeout=timeout)
    except Empty as exc:
        raise ProviderError("Evidence DNS resolution exceeded its time limit") from exc
    if not success:
        raise value
    return value


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _terms(text):
    # Unicode casefold leaves a combining dot after Turkish capital dotted I.
    return set(re.findall(r"[^\W_]+", str(text).casefold().replace("\u0307", ""), re.UNICODE))


def _public_url(url):
    """Validate every resolved address, including before each redirect."""
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.password is not None):
        raise ProviderError("Only HTTP(S) URLs without credentials are allowed")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        answers = _resolve_host(parsed.hostname, port)
    except (ValueError, OSError) as exc:
        raise ProviderError("Evidence host could not be resolved") from exc
    if not answers:
        raise ProviderError("Evidence host has no public address")
    for answer in answers:
        address = ipaddress.ip_address(answer[4][0].split("%", 1)[0])
        # IPv4-mapped IPv6 must be checked as its actual IPv4 destination.
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_global:
            raise ProviderError("Private, local, and reserved evidence addresses are blocked")
    return url


def _public_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
    """Connect to the exact validated DNS answer, preventing DNS rebinding."""
    host, port = address
    answers = _resolve_host(host, port)
    for answer in answers:
        ip = ipaddress.ip_address(answer[4][0].split("%", 1)[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global:
            raise ProviderError("Private, local, and reserved evidence addresses are blocked")
    last_error = None
    for family, kind, protocol, _, destination in answers:
        connection = socket.socket(family, kind, protocol)
        try:
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                connection.settimeout(timeout)
            if source_address:
                connection.bind(source_address)
            connection.connect(destination)
            return connection
        except OSError as exc:
            last_error = exc
            connection.close()
    raise last_error or ProviderError("Evidence host has no public address")


class _PublicHTTPConnection(HTTPConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _public_connection


class _PublicHTTPSConnection(HTTPSConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _public_connection


class _PublicHTTPHandler(HTTPHandler):
    def http_open(self, request):
        return self.do_open(_PublicHTTPConnection, request)


class _PublicHTTPSHandler(HTTPSHandler):
    def https_open(self, request):
        # HTTPSConnection still verifies the original hostname and TLS SNI.
        return self.do_open(_PublicHTTPSConnection, request, context=self._context)


class _SafeRedirect(HTTPRedirectHandler):
    def __init__(self, public_only):
        super().__init__()
        self.public_only = public_only

    def redirect_request(self, request, fp, code, msg, headers, newurl):
        old_target, new_target = urlsplit(request.full_url), urlsplit(newurl)
        if (request.has_header("X-subscription-token")
                and (new_target.scheme != "https" or (old_target.scheme, old_target.netloc)
                     != (new_target.scheme, new_target.netloc))):
            raise ProviderError("Credentialed search requests cannot redirect to another origin")
        if self.public_only:
            _public_url(newurl)
        elif urlsplit(newurl).scheme not in ("http", "https"):
            raise ProviderError("Search redirect must use HTTP(S)")
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def _fetch(url, *, timeout=15, max_bytes=2_000_000, headers=None, public_only=True):
    if timeout <= 0 or max_bytes < 1:
        raise ValueError("timeout and max_bytes must be positive")
    if public_only:
        _public_url(url)
    elif urlsplit(url).scheme not in ("http", "https"):
        raise ProviderError("Search endpoint must use HTTP(S)")
    request_headers = {"User-Agent": "WebVerifier/2.0", "Accept-Encoding": "identity"}
    request_headers.update(headers or {})
    try:
        # Avoid implicit proxy routing for evidence URLs and API credentials.
        handlers = [ProxyHandler({}), _SafeRedirect(public_only)]
        if public_only:
            handlers.extend([_PublicHTTPHandler(), _PublicHTTPSHandler()])
        opener = build_opener(*handlers)
        request = Request(url, headers=request_headers)
        with opener.open(request, timeout=timeout) as response:
            if public_only:
                _public_url(response.geturl())
            if response.headers.get("Content-Encoding", "identity").lower() not in ("identity", ""):
                raise ProviderError("Compressed evidence responses are not accepted")
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise ProviderError("Response exceeds the configured byte limit")
            return body, response.headers, response.geturl()
    except ProviderError:
        raise
    except (HTTPError, URLError, OSError) as exc:
        # Do not include API URLs, response bodies, or credentials in errors.
        raise ProviderError("HTTP provider request failed") from exc


def _json_request(url, *, timeout=15, headers=None):
    body, _, _ = _fetch(url, timeout=timeout, headers=headers, public_only=False)
    try:
        return json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ProviderError("Search endpoint returned invalid JSON") from exc


class SearXNGSearch:
    def __init__(self, endpoint, timeout=15):
        parsed = urlsplit(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("SearXNG endpoint must be an HTTP(S) URL")
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    def search(self, query, limit=5):
        if limit < 1:
            return []
        parsed = urlsplit(self.endpoint)
        path = parsed.path.rstrip("/")
        if not path.endswith("/search"):
            path += "/search"
        params = urlencode({"q": query, "format": "json"})
        url = urlunsplit((parsed.scheme, parsed.netloc, path, params, ""))
        payload = _json_request(url, timeout=self.timeout)
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise ProviderError("SearXNG response has no results list")
        return [{"url": row["url"], "title": str(row.get("title", "")),
                 "text": str(row.get("content", ""))}
                for row in payload["results"] if isinstance(row, dict)
                and isinstance(row.get("url"), str)][:limit]


class BraveSearch:
    def __init__(self, api_key=None, timeout=15):
        self.api_key = api_key or os.environ.get("BRAVE_SEARCH_API_KEY")
        if not self.api_key:
            raise ValueError("Set BRAVE_SEARCH_API_KEY or pass api_key")
        self.timeout = timeout

    def search(self, query, limit=5):
        if limit < 1:
            return []
        url = "https://api.search.brave.com/res/v1/web/search?" + urlencode(
            {"q": query, "count": min(limit, 20)})
        payload = _json_request(url, timeout=self.timeout,
                                headers={"X-Subscription-Token": self.api_key})
        if not isinstance(payload, dict):
            raise ProviderError("Brave response must be an object")
        results = payload.get("web", {}).get("results", [])
        if not isinstance(results, list):
            raise ProviderError("Brave response has no results list")
        return [{"url": row["url"], "title": str(row.get("title", "")),
                 "text": str(row.get("description", ""))}
                for row in results if isinstance(row, dict)
                and isinstance(row.get("url"), str)][:limit]


class _DuckDuckGoLiteResults(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results, self.active, self.capture = [], None, None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        classes = values.get("class", "").split()
        if tag == "a" and "result-link" in classes:
            href = urljoin("https://duckduckgo.com/", values.get("href", ""))
            parsed = urlsplit(href)
            if parsed.hostname in ("duckduckgo.com", "www.duckduckgo.com"):
                href = parse_qs(parsed.query).get("uddg", [""])[0]
                parsed = urlsplit(href)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
                self.active, self.capture = None, None
                return
            self.active = {"url": href, "title": "", "text": ""}
            self.results.append(self.active)
            self.capture = "title"
        elif tag == "td" and "result-snippet" in classes and self.active is not None:
            self.capture = "text"

    def handle_endtag(self, tag):
        if (tag == "a" and self.capture == "title") or (tag == "td" and self.capture == "text"):
            self.capture = None

    def handle_data(self, data):
        if self.active is not None and self.capture:
            self.active[self.capture] += data


class DuckDuckGoSearch:
    """Public HTML search without an API key; availability can vary by network.

    Captcha/rate-limit responses are failures, never fake empty evidence. The
    provider does not solve challenges or retry through alternative identities.
    Brave/SearXNG remain suitable choices for a stable managed deployment.
    """
    def __init__(self, timeout=15):
        self.timeout = timeout

    def search(self, query, limit=5):
        if limit < 1:
            return []
        url = "https://lite.duckduckgo.com/lite/?" + urlencode({"q": query})
        body, _, _ = _fetch(url, timeout=self.timeout, max_bytes=1_000_000)
        document = body.decode("utf-8", errors="replace")
        if any(marker in document.lower() for marker in ("challenge-form", "anomaly.js", "bots use duckduckgo")):
            raise ProviderError("Public search requires a challenge; configure Brave or SearXNG instead")
        parser = _DuckDuckGoLiteResults()
        parser.feed(document)
        result, seen = [], set()
        for item in parser.results:
            if item["url"] in seen:
                continue
            seen.add(item["url"])
            result.append({key: " ".join(value.split()) for key, value in item.items()})
            if len(result) >= limit:
                break
        if not result and "no more results" not in document.lower() and "no results" not in document.lower():
            raise ProviderError("Public search returned an unrecognized page instead of results")
        return result


class _PageText(HTMLParser):
    _SKIP = {"script", "style", "noscript", "template", "svg"}
    _BLOCKS = {"p", "div", "li", "br", "section", "article", "h1", "h2", "h3", "tr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.in_title = False
        self.title = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self.skip += 1
        if tag == "title":
            self.in_title = True
        if not self.skip and tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP:
            self.skip = max(0, self.skip - 1)
        if tag == "title":
            self.in_title = False
        if not self.skip and tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title.append(data)
        elif not self.skip:
            self.parts.append(data)


class WebReader:
    def __init__(self, timeout=15, max_bytes=2_000_000):
        self.timeout, self.max_bytes = timeout, max_bytes

    def read(self, url):
        body, headers, final_url = _fetch(url, timeout=self.timeout, max_bytes=self.max_bytes)
        final_url = urlunsplit(urlsplit(final_url)._replace(fragment=""))
        media_type = headers.get_content_type()
        if media_type not in ("text/html", "application/xhtml+xml", "text/plain"):
            raise ProviderError("Evidence reader supports HTML and plain text only")
        charset = headers.get_content_charset() or "utf-8"
        try:
            html = body.decode(charset, errors="replace")
        except LookupError:
            html = body.decode("utf-8", errors="replace")
        title, published_at = "", None
        if media_type == "text/plain":
            text = html
        else:
            parser = _PageText()
            parser.feed(html)
            title = " ".join("".join(parser.title).split())
            text = "\n".join(" ".join(line.split()) for line in "".join(parser.parts).splitlines() if line.strip())
            try:
                import trafilatura
            except ImportError:
                pass
            else:
                extracted = trafilatura.extract(html, output_format="json", with_metadata=True,
                                                url=final_url)
                if extracted:
                    parsed = json.loads(extracted)
                    text = parsed.get("text") or text
                    title = parsed.get("title") or title
                    published_at = parsed.get("date") or None
        if not text.strip():
            raise ProviderError("Page contains no readable evidence text")
        return {"url": final_url, "title": title, "text": text.strip(),
                "published_at": published_at, "retrieved_at": _utc_now(),
                "source_id": final_url, "independence_id": urlsplit(final_url).hostname}


class SnapshotSearch:
    """Search only the supplied snapshots; never contact their URLs."""
    def __init__(self, evidence):
        self.evidence = [dict(row) for row in evidence]

    def search(self, query, limit=5):
        query_terms = _terms(query)
        ranked = []
        for index, row in enumerate(self.evidence):
            terms = _terms(row.get("title", "") + " " + row.get("text", ""))
            overlap = len(query_terms & terms)
            if overlap:
                ranked.append((overlap / math.sqrt(max(len(terms), 1)), -index, row))
        ranked.sort(key=lambda item: item[:2], reverse=True)
        seen, result = set(), []
        for _, _, row in ranked:
            if row["url"] not in seen:
                result.append(dict(row))
                seen.add(row["url"])
            if len(result) >= max(0, limit):
                break
        return result if limit > 0 else []


class SnapshotReader:
    def __init__(self, evidence):
        self.evidence = {}
        for row in evidence:
            url = row["url"]
            if url not in self.evidence:
                self.evidence[url] = dict(row)
            elif row["text"] not in self.evidence[url]["text"]:
                self.evidence[url]["text"] += "\n" + row["text"]

    def read(self, url):
        if url not in self.evidence:
            raise ProviderError("URL is absent from the evidence snapshot")
        result = dict(self.evidence[url])
        result.setdefault("source_id", url)
        result.setdefault("independence_id", urlsplit(url).hostname)
        result.setdefault("title", "")
        result.setdefault("published_at", None)
        result.setdefault("retrieved_at", None)
        return result


def _nli_label_map(config, explicit=None):
    count = int(config.num_labels)
    aliases = {"entailment": "support", "support": "support", "supported": "support",
               "contradiction": "contradiction", "contradicted": "contradiction",
               "neutral": "unknown", "unknown": "unknown"}
    labels = explicit if explicit is not None else config.id2label
    result = {}
    for index in range(count):
        value = labels.get(index, labels.get(str(index), ""))
        canonical = aliases.get(str(value).lower().strip())
        if canonical is None:
            raise ValueError("NLI label mapping is ambiguous; pass label_map={index: canonical_label}")
        result[index] = canonical
    if count != 3 or set(result.values()) != {"support", "contradiction", "unknown"}:
        raise ValueError("NLI model must have three distinct support/contradiction/unknown labels")
    return result


class TransformersNLI:
    def __init__(self, model_name="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", device="cpu",
                 label_map=None, cache_dir=None, max_length=512, revision=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device, self.max_length = device, max_length
        self.model_name, self.revision = model_name, revision
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, cache_dir=cache_dir, revision=revision).to(device).eval()
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.label_map = _nli_label_map(self.model.config, label_map)

    def predict(self, premise, hypothesis):
        # Evidence is premise, claim is hypothesis. Preserve the hypothesis
        # when evidence must be truncated to the NLI model's input window.
        batch = self.tokenizer(premise, hypothesis, truncation="only_first",
                               max_length=self.max_length, return_tensors="pt")
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with self.torch.inference_mode():
            probs = self.model(**batch).logits.float().softmax(-1)[0].cpu().tolist()
        if len(probs) != 3 or not all(math.isfinite(value) for value in probs):
            raise ProviderError("NLI model returned invalid probabilities")
        return {self.label_map[index]: float(value) for index, value in enumerate(probs)}


class BGERetriever:
    def __init__(self, model_name="BAAI/bge-m3", device="cpu", cache_dir=None, revision=None):
        from sentence_transformers import SentenceTransformer
        self.model_name, self.revision = model_name, revision
        self.model = SentenceTransformer(model_name, device=device, cache_folder=cache_dir, revision=revision)
        transformer = self.model._first_module()
        config = getattr(getattr(transformer, "auto_model", None), "config", None)
        self.resolved_revision = getattr(config, "_commit_hash", None) or revision

    def rank(self, claim, chunks, limit=20):
        if not chunks or limit < 1:
            return []
        vectors = self.model.encode([claim] + [row["text"] for row in chunks],
                                    normalize_embeddings=True, convert_to_numpy=True)
        scores = vectors[1:] @ vectors[0]
        ranked = []
        for row, score in zip(chunks, scores):
            item = dict(row)
            item["retrieval_score"] = max(0., min(1., (float(score) + 1.) / 2.))
            ranked.append(item)
        return sorted(ranked, key=lambda row: row["retrieval_score"], reverse=True)[:limit]


class BGEReranker:
    def __init__(self, model_name="BAAI/bge-reranker-v2-m3", device="cpu", cache_dir=None,
                 max_length=1024, batch_size=8, revision=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device = torch, device
        self.max_length, self.batch_size = max_length, batch_size
        self.model_name, self.revision = model_name, revision
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, cache_dir=cache_dir, revision=revision).to(device).eval()
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None) or revision
        if self.model.config.num_labels != 1:
            raise ValueError("BGE reranker must return one relevance logit per pair")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

    def rank(self, claim, chunks, limit=5):
        if not chunks or limit < 1:
            return []
        ranked = []
        for start in range(0, len(chunks), self.batch_size):
            rows = chunks[start:start + self.batch_size]
            pairs = [[claim, row["text"]] for row in rows]
            batch = self.tokenizer(pairs, padding=True, truncation=True,
                                   max_length=self.max_length, return_tensors="pt")
            batch = {key: value.to(self.device) for key, value in batch.items()}
            with self.torch.inference_mode():
                scores = self.model(**batch).logits.float().reshape(-1).sigmoid().cpu().tolist()
            for row, score in zip(rows, scores):
                item = dict(row)
                if "retrieval_score" in item:
                    item.setdefault("embedding_score", item["retrieval_score"])
                item["reranker_score"] = float(score)
                item["retrieval_score"] = float(score)
                ranked.append(item)
        return sorted(ranked, key=lambda row: row["reranker_score"], reverse=True)[:limit]
