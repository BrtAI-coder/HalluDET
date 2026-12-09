"""Explicit live-search readiness and trained-model compatibility reports."""
import argparse
import json
import os
from urllib.parse import urlsplit


def web_readiness(search="duckduckgo", *, searxng_url=None, environ=None):
    """Inspect configuration only; never fetch data or reveal credentials."""
    environ = os.environ if environ is None else environ
    result = {"search": search, "configured": False, "network_checked": False,
              "credential_required": False, "requirements": [],
              "model_quality_validated": False}
    if search == "snapshot":
        result.update(configured=True, live_web=False)
    elif search == "duckduckgo":
        result.update(configured=True, live_web=True,
                      availability="public_html_may_rate_limit_or_require_challenge")
    elif search == "brave":
        result.update(configured=bool(environ.get("BRAVE_SEARCH_API_KEY")), live_web=True, credential_required=True)
        if not result["configured"]:
            result["requirements"].append("BRAVE_SEARCH_API_KEY")
    elif search == "searxng":
        endpoint = searxng_url or environ.get("SEARXNG_URL")
        parsed = urlsplit(endpoint or "")
        result.update(configured=parsed.scheme in ("http", "https") and bool(parsed.hostname), live_web=True)
        if not result["configured"]:
            result["requirements"].append("SearXNG HTTP(S) endpoint with JSON search enabled")
    else:
        raise ValueError("Unknown search provider")
    return result


def probe_web(search="duckduckgo", *, query="Jupiter orbital period NASA", limit=2,
              searxng_url=None, search_provider=None, reader=None):
    """Bounded real search/read probe; returns metrics/URLs, never page bodies.

    This checks transport and extraction, not truth-label accuracy. Dependencies
    may be injected for deterministic tests or an organization's own provider.
    """
    from .providers import BraveSearch, DuckDuckGoSearch, SearXNGSearch, WebReader
    report = web_readiness(search, searxng_url=searxng_url)
    if search_provider is None:
        if not report["configured"]:
            return dict(report, status="configuration_missing", search_results=0, pages_read=0)
        if search == "snapshot":
            raise ValueError("A live probe requires a web search provider")
        search_provider = (DuckDuckGoSearch() if search == "duckduckgo" else
                           BraveSearch() if search == "brave" else
                           SearXNGSearch(searxng_url or os.environ.get("SEARXNG_URL")))
    reader = reader or WebReader()
    report.update(network_checked=True, search_results=0, pages_read=0, pages=[], errors=[])
    try:
        hits = search_provider.search(query, limit=limit)
        report["search_results"] = len(hits)
    except Exception as exc:
        report.update(status="search_failed", error_type=type(exc).__name__, message=str(exc))
        return report
    for hit in hits[:limit]:
        try:
            page = reader.read(hit["url"])
            report["pages"].append({"url": page["url"], "characters": len(page["text"]),
                                    "readable": bool(page["text"].strip())})
            report["pages_read"] += int(bool(page["text"].strip()))
        except Exception as exc:
            report["errors"].append({"url": hit["url"], "error_type": type(exc).__name__, "message": str(exc)})
    report["status"] = "transport_verified" if report["pages_read"] else "no_readable_evidence"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", choices=("duckduckgo", "brave", "searxng"), default="duckduckgo")
    parser.add_argument("--searxng-url")
    parser.add_argument("--probe", action="store_true", help="Actually contact the configured search and up to two pages")
    args = parser.parse_args(argv)
    result = (probe_web(args.search, searxng_url=args.searxng_url) if args.probe else
              web_readiness(args.search, searxng_url=args.searxng_url))
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return result


if __name__ == "__main__":
    outcome = main()
    if not outcome.get("configured") or (outcome.get("network_checked") and outcome.get("status") != "transport_verified"):
        raise SystemExit(2)
