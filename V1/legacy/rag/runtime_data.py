"""Lazy remote input, RAM-only preparation, optional first-N; no corpus cache."""
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path

from .dataset import validate_dataset

LOGGER = logging.getLogger(__name__)


def load_config(path, first_n=None):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    obsolete = {"target_records", "final_min", "final_max"} & config.keys()
    obsolete |= {key for source in config["sources"] for key in ("target_records", "target_turkish_records") if key in source}
    if obsolete:
        raise ValueError("Remove obsolete quotas: " + ", ".join(sorted(obsolete)) + "; use optional first_n")
    config["first_n"] = config.get("first_n") if first_n is None else first_n
    if config["first_n"] is not None and (type(config["first_n"]) is not int or config["first_n"] < 1):
        raise ValueError("first_n must be a positive integer or null (unlimited)")
    if config.get("test_fraction", .05) != .05:
        raise ValueError("Requested test fraction must remain 5%")
    return config


def check_config(path, first_n=None):
    """No remote requests, dataset files, or model downloads."""
    from .source_adapters import CONVERTERS
    config = load_config(path, first_n)
    selected = [s for s in config["sources"] if s.get("requested", True)]
    pending = {s["id"]: s.get("conversion_notice", "Missing remote entry or conversion") for s in selected
               if not s.get("remote") or (not s.get("remote", {}).get("canonical") and
                   (s.get("readiness") != "direct" or s["id"] not in CONVERTERS))}
    return {"status": "configuration_only", "requested_sources": len(selected), "first_n": config["first_n"],
            "streaming": True, "persist_dataset": False, "test_fraction": .05,
            "validation_fraction": config.get("validation_fraction", .05), "pending_sources": pending,
            "blockers": ["Source conversion or remote entry pending: " + ", ".join(pending)] if pending else [],
            "selected_records": 0, "final_ready": False}


def prepare_runtime(config_path, inputs=None, output_dir=None, *, finalize=False, retrieved_at=None,
                    input_splits=None, first_n=None, export_dataset=False, source_factories=None,
                    return_records=False):
    """Read at execution time. Text stays in RAM for exact grouped splitting.

    first_n is global across valid distinct canonical claims, before the 5%
    test split. Source iterators alternate so a large first source cannot use
    the entire limit. No JSONL/CSV/Parquet/feature cache is written by default.
    """
    from .prepare import _canonical, read_rows
    from .source_adapters import NeedsReview
    from .splitting import _record_identities
    config = load_config(config_path, first_n)
    inputs, splits, factories = inputs or {}, input_splits or {}, source_factories or {}
    sources = {s["id"]: s for s in config["sources"] if s.get("requested", True)}
    if (set(inputs) | set(factories)) - sources.keys():
        raise ValueError("Excluded or unknown source input")
    if not inputs and not factories:
        report = check_config(config_path, first_n)
        if report["blockers"]:
            report["status"] = "blocked_source_readiness"
            return ([], report) if return_records else report
    target = Path(output_dir) if output_dir else None
    if export_dataset and target is None:
        raise ValueError("--export-dataset requires --output-dir")
    if export_dataset and any((target / name).exists() for name in ("final.jsonl", "train.jsonl", "validation.jsonl", "test.jsonl")):
        raise FileExistsError("A final corpus export already exists; choose a new directory")
    handles = {}
    if export_dataset:
        target.mkdir(parents=True, exist_ok=True)
        handles = {name: (target / name).open("w", encoding="utf-8", newline="\n")
                   for name in ("review.jsonl", "external_benchmark.jsonl")}

    def write(name, row):
        if name in handles:
            handles[name].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    now = retrieved_at or datetime.now(timezone.utc).isoformat()
    stats = {name: {"input_rows": 0, "converted": 0, "review": 0, "duplicates": 0,
                    "selected": 0, "external_benchmark": 0, "final_test_only": 0, "status": "missing_input",
                    "review_reasons": {}} for name in sources}
    queue, identities, conflicts, forced, errors, local_metadata = deque(), {}, set(), set(), [], {}
    official_holdout_identities = set()
    for name, source in sources.items():
        if name in factories:
            iterator = iter(factories[name]())
        elif name in inputs:
            iterator = iter(read_rows(inputs[name]))
            sidecar = Path(str(inputs[name]) + ".source.json")
            if sidecar.exists():
                local_metadata[name] = json.loads(sidecar.read_text(encoding="utf-8"))
        elif not inputs and not factories:
            from .source_streams import iter_source
            iterator = iter(iter_source(source))
        else:
            continue
        queue.append((name, source, iterator))
        stats[name]["status"] = "reading"
    limited = False
    try:
        while queue and not limited:
            name, source, iterator = queue.popleft()
            try:
                if not stats[name]["input_rows"]:
                    LOGGER.info("Reading remote source: %s", name)
                raw = dict(next(iterator))
            except StopIteration:
                stats[name]["status"] = "exhausted"
                LOGGER.info("Source complete: %s (%d input rows)", name, stats[name]["input_rows"])
                continue
            except Exception as exc:
                stats[name]["status"] = "read_error"
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
                close = getattr(iterator, "close", None)
                if close:
                    close()
                continue
            queue.append((name, source, iterator))
            stats[name]["input_rows"] += 1
            raw.setdefault("_row_index", stats[name]["input_rows"] - 1)
            try:
                original = (raw.get("_split") or raw.get("metadata", {}).get("original_split")
                            or raw.get("split") or splits.get(name) or source.get("input_split"))
                if not original:
                    raise NeedsReview("Original source split is missing; provide --source-split ID=train/test")
                raw.setdefault("_split", original)
                for row in _canonical(name, raw, {"retrieved_at": now, "revision": raw.get("_source_revision")}):
                    meta = row["metadata"]
                    original = meta.get("original_split", original)
                    heldout = str(original).lower() not in ("train", "training") or meta.get("training_eligible") is False
                    test_only = heldout and source.get("source_splits") == ["test"]
                    if heldout:
                        meta["training_eligible"] = False
                        stats[name]["external_benchmark"] += 1
                        write("external_benchmark.jsonl", row)
                        if not test_only:
                            # Even excluded official test/validation records
                            # must reserve their known families against train.
                            official_holdout_identities.update(_record_identities(row))
                            continue
                    if meta.get("requires_review") is True:
                        raise NeedsReview("Evidence-relative labels still require review")
                    key = json.dumps([" ".join(row["answer"].casefold().split()),
                        sorted(" ".join(e["text"].casefold().split()) for e in row["evidence"])], ensure_ascii=False)
                    digest = hashlib.sha256(key.encode()).hexdigest()
                    if digest in conflicts:
                        stats[name]["review"] += 1
                        continue
                    if digest in identities:
                        previous = identities[digest]
                        if [set(c.get("allowed_labels", [c["label"]])) for c in row["claims"]] != [set(c.get("allowed_labels", [c["label"]])) for c in previous["claims"]]:
                            conflicts.add(digest)
                            del identities[digest]
                            old_source = previous["metadata"]["source_dataset"]
                            stats[old_source]["selected"] -= 1
                            stats[old_source]["review"] += 1
                            stats[name]["review"] += 1
                            forced.discard(previous["id"])
                            for item in (previous, row):
                                write("review.jsonl", {"source": item["metadata"]["source_dataset"],
                                    "reason": "Conflicting labels for identical claim/evidence", "canonical": item})
                        else:
                            stats[name]["duplicates"] += 1
                            previous["metadata"].setdefault("duplicate_sources", []).append(name)
                            # A discarded duplicate may connect another claim,
                            # translation or document family. Retain its links
                            # so deduplication cannot introduce split leakage.
                            links = previous["metadata"].setdefault("deduplicated_identities", [])
                            known_links = {tuple(link) for link in links}
                            for link in _record_identities(row):
                                if link not in known_links:
                                    links.append(list(link))
                                    known_links.add(link)
                            if test_only:
                                previous["metadata"]["training_eligible"] = False
                                if previous["id"] not in forced:
                                    stats[previous["metadata"]["source_dataset"]]["final_test_only"] += 1
                                forced.add(previous["id"])
                        continue
                    identities[digest] = row
                    stats[name]["selected"] += 1
                    stats[name]["converted"] += 1
                    if len(identities) % 1000 == 0:
                        LOGGER.info("Prepared %d distinct claims in RAM", len(identities))
                    if test_only:
                        forced.add(row["id"])
                        stats[name]["final_test_only"] += 1
                    if config["first_n"] is not None and len(identities) >= config["first_n"]:
                        limited = True
                        break
            except (ValueError, TypeError, KeyError) as exc:
                stats[name]["review"] += 1
                message = str(exc)[:240]
                stats[name]["review_reasons"][message] = stats[name]["review_reasons"].get(message, 0) + 1
                write("review.jsonl", {"source": name, "reason": str(exc), "raw": raw})
    finally:
        for _, _, iterator in queue:
            close = getattr(iterator, "close", None)
            if close:
                close()
        for handle in handles.values():
            handle.close()
    rows = list(identities.values())
    holdout_related = 0
    for row in rows:
        if any(link in official_holdout_identities for link in _record_identities(row)):
            holdout_related += 1
            row["metadata"]["training_eligible"] = False
            row["metadata"]["official_holdout_related"] = True
            if row["id"] not in forced:
                stats[row["metadata"]["source_dataset"]]["final_test_only"] += 1
            forced.add(row["id"])
    blockers = list(errors)
    if any(meta.get("sample_only") for meta in local_metadata.values()):
        blockers.append("Schema-check source samples cannot be a final corpus")
    missing = [name for name, value in stats.items() if not (value["selected"] or value["duplicates"] or value["external_benchmark"])]
    if missing:
        blockers.append("No eligible records for: " + ", ".join(missing))
    if not rows:
        blockers.append("No eligible records")
    report = {"status": "staged_in_memory", "selected_records": len(rows), "final_ready": False,
              "requested_sources": len(sources), "sources": stats, "first_n": config["first_n"],
              "limit_reached": limited, "streaming": True, "persist_dataset": export_dataset,
              "test_fraction": .05, "validation_fraction": config.get("validation_fraction", .05),
              "official_holdout_related_records": holdout_related,
              "blockers": blockers, "language_counts": dict(Counter(row["language"] for row in rows)),
              "label_counts": dict(Counter(c["label"] for row in rows for c in row["claims"]))}
    report["supervision_counts"] = dict(Counter(row["metadata"].get("label_quality", "original") for row in rows))
    report["task_roles"] = dict(Counter(row["metadata"].get("task_role", "relation_supervision") for row in rows))
    report["partial_label_records"] = sum(len(c.get("allowed_labels", [c["label"]])) > 1 for row in rows for c in row["claims"])
    if finalize and not blockers:
        from .splitting import finalize_runtime_split
        try:
            LOGGER.info("Splitting %d claims by connected families", len(rows))
            rows, extra_external, split_report = finalize_runtime_split(rows, forced_test_ids=forced,
                validation_fraction=config.get("validation_fraction", .05), seed=config.get("seed", 2026))
            checked = validate_dataset(rows)
            if not checked["valid"]:
                raise ValueError("Final split failed leakage checks: " + "; ".join(checked["errors"][:3]))
            supervised_counts = Counter(row["split"] for row in rows if row["metadata"].get("training_weight", 1.) > 0)
            empty = [split for split in ("train", "validation", "test") if not supervised_counts[split]]
            if empty:
                raise ValueError("No positive-weight relation examples in " + ", ".join(empty)
                                 + "; increase first_n or use the unlimited dataset")
            if {label for row in rows if row["split"] == "train" and row["metadata"].get("training_weight", 1.) > 0
                for c in row["claims"] for label in c.get("allowed_labels", [c["label"]])} != {"support", "contradiction", "unknown"}:
                raise ValueError("Training split needs all three relation classes")
            report.update(status="finalized_in_memory", final_ready=True, split=split_report,
                          input_selected_records=report["selected_records"], selected_records=len(rows),
                          cohort_external_records=len(extra_external))
            report["supervised_split_counts"] = dict(supervised_counts)
            # Top-level distributions describe the final cohort. Keep input
            # distributions separately so group exclusions remain auditable.
            for field in ("language_counts", "label_counts", "supervision_counts", "task_roles", "partial_label_records"):
                report["input_" + field] = report[field]
            report["language_counts"] = dict(Counter(row["language"] for row in rows))
            report["label_counts"] = dict(Counter(c["label"] for row in rows for c in row["claims"]))
            report["supervision_counts"] = dict(Counter(row["metadata"].get("label_quality", "original") for row in rows))
            report["task_roles"] = dict(Counter(row["metadata"].get("task_role", "relation_supervision") for row in rows))
            report["partial_label_records"] = sum(len(c.get("allowed_labels", [c["label"]])) > 1 for row in rows for c in row["claims"])
            final_sources = Counter(row["metadata"]["source_dataset"] for row in rows)
            external_sources = Counter(row["metadata"]["source_dataset"] for row in extra_external)
            for name, value in stats.items():
                value["final_selected"] = final_sources[name]
                value["cohort_external"] = external_sources[name]
            if export_dataset and extra_external:
                with (target / "external_benchmark.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
                    for row in extra_external:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        except ValueError as exc:
            blockers.append(str(exc))
    if finalize and not report["final_ready"]:
        report["status"] = "blocked_finalization"
    if export_dataset:
        from .prepare import _json
        _json(target / "prepare_report.json", report)
        for partition in (["candidates", "final", "train", "validation", "test"] if report["final_ready"] else ["candidates"]):
            with (target / f"{partition}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    if partition in ("candidates", "final") or row["split"] == partition:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return (rows, report) if return_records else report
