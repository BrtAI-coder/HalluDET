"""Source-specific RAM enrichment and verified translation lineage."""
from itertools import zip_longest


def iter_source(source, *, opener=None):
    if source.get("id") == "ragtruth_tr" and source.get("alignment"):
        from .remote import iter_remote_rows, RemoteSourceError
        translated = iter_remote_rows(source, opener=opener)
        original = iter_remote_rows({"id": "ragtruth-original-lineage", "source_splits": ["train"],
                                     "remote": source["alignment"]}, opener=opener)
        missing = object()
        try:
            for index, (tr, en) in enumerate(zip_longest(translated, original, fillvalue=missing)):
                if tr is missing or en is missing:
                    raise RemoteSourceError("Pinned RAGTruth translations and original IDs have different lengths")
                if (tr.get("split") != en.get("split") or not en.get("source_id")
                        or not .6 <= len(tr.get("answer", "")) / max(1, len(en.get("response", ""))) <= 1.8):
                    raise RemoteSourceError(f"RAGTruth translation alignment failed at row {index}")
                yield dict(tr, _source_group_id=str(en["source_id"]), _original_response_id=en.get("id"))
        finally:
            translated.close()
            original.close()
        return
    from .adapters_global import iter_source as global_source
    yield from global_source(source, opener=opener)
