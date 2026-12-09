"""Local snapshots, live research, and reproducible calibrator feature export."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path


def _write(path, value, jsonl=False):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        if jsonl:
            for row in value:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")


def make_verifier(args, evidence, *, halludet=None, calibrator=None, nli=None, retriever=None, reranker=None):
    from .pipeline import PipelineConfig, RAGVerifier
    from .providers import BraveSearch, DuckDuckGoSearch, SearXNGSearch, SnapshotReader, SnapshotSearch, WebReader

    if args.search == "snapshot":
        search, reader = SnapshotSearch(evidence), SnapshotReader(evidence)
    else:
        if args.search == "searxng" and not args.searxng_url:
            raise ValueError("--searxng-url is required for SearXNG")
        search = (SearXNGSearch(args.searxng_url) if args.search == "searxng" else
                  DuckDuckGoSearch() if args.search == "duckduckgo" else BraveSearch())
        reader = WebReader()
    return RAGVerifier(search, reader, nli, halludet=halludet, calibrator=calibrator,
                       retriever=retriever, reranker=reranker, config=PipelineConfig(max_rounds=args.max_rounds))


def upstream_provenance(args, verifier):
    from .numeric_checks import RULE_VERSION
    from .calibrator import FEATURE_CONTRACT
    base = verifier.halludet
    manifest = (Path(base.loaded["path"]) / "manifest.json") if base else None
    return {"feature_contract": FEATURE_CONTRACT, "numeric_rule_version": RULE_VERSION,
            "nli_model": None if args.no_nli else args.nli_model,
            "nli_revision": args.nli_revision,
            "nli_resolved_revision": getattr(verifier.nli, "resolved_revision", None),
            "search": args.search, "retriever": type(verifier.retriever).__name__,
            "retriever_model": getattr(verifier.retriever, "model_name", None),
            "retriever_revision": getattr(verifier.retriever, "resolved_revision", None),
            "reranker": type(verifier.reranker).__name__ if verifier.reranker else None,
            "reranker_model": getattr(verifier.reranker, "model_name", None),
            "reranker_revision": getattr(verifier.reranker, "resolved_revision", None),
            "halludet_signature": hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest else None,
            "pipeline_config": asdict(verifier.config), "query_generator": type(verifier.query_generator).__name__}


def main(argv=None):
    parser = argparse.ArgumentParser(description="HalluDET-RAG: mevcut cevabı kanıtlarla denetle")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "features"):
        command = sub.add_parser(name)
        command.add_argument("--input", help="Validated halludet-rag-1 JSONL records")
        command.add_argument("--output", required=True)
        command.add_argument("--search", choices=("snapshot", "searxng", "brave", "duckduckgo"), default="snapshot")
        command.add_argument("--searxng-url")
        command.add_argument("--no-nli", action="store_true", help="Smoke check only: all decisions remain unknown")
        command.add_argument("--nli-model", default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
        command.add_argument("--nli-revision", help="Optional immutable Hugging Face revision")
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        command.add_argument("--halludet-checkpoint")
        command.add_argument("--base-revision", help="Optional immutable HalluDET Hub revision")
        command.add_argument("--model-cache-dir", help="Cache for model weights; never a corpus cache")
        command.add_argument("--calibrator")
        command.add_argument("--dense", action="store_true", help="Use BGE-M3 instead of lexical ranking")
        command.add_argument("--rerank", action="store_true", help="Use BGE reranker v2 M3")
        command.add_argument("--max-rounds", type=int, default=3)
        if name == "verify":
            command.add_argument("--id", help="Record id; otherwise first input record")
            command.add_argument("--question", default="")
            command.add_argument("--answer")
        else:
            command.add_argument("--split", choices=("train", "validation", "calibration", "test"), required=True)
    args = parser.parse_args(argv)
    if args.command == "features" and not args.input:
        parser.error("features requires --input")
    if args.command == "verify" and not args.input and not args.answer:
        parser.error("verify requires --input or --answer")
    if args.command == "verify" and not args.input and args.search == "snapshot":
        parser.error("snapshot verification requires --input with evidence snapshots")
    from .dataset import load_jsonl, validate_dataset
    records = list(load_jsonl(args.input)) if args.input else []
    if records:
        validation = validate_dataset(records)
        if not validation["valid"]:
            parser.error("Invalid dataset: " + "; ".join(validation["errors"]))
    if args.command == "verify":
        if args.input:
            selected = [row for row in records if args.id is None or row["id"] == args.id]
            if not selected:
                parser.error("No record matches --id")
            records = selected[:1]
        else:
            records = [{"question": args.question, "answer": args.answer, "evidence": []}]
    else:
        records = [row for row in records if row["split"] == args.split]
        if not records:
            parser.error("No records in requested split")
    halludet = calibrator = nli = retriever = reranker = None
    if args.halludet_checkpoint:
        from .halludet_bridge import HalluDETBridge
        halludet = HalluDETBridge(args.halludet_checkpoint, device=args.device,
                                 revision=args.base_revision, cache_dir=args.model_cache_dir)
    if args.calibrator:
        from .calibrator import load_calibrator
        calibrator = load_calibrator(args.calibrator)
    if not args.no_nli:
        from .providers import TransformersNLI
        kwargs = {"device": args.device, "cache_dir": args.model_cache_dir}
        if args.nli_revision:
            kwargs["revision"] = args.nli_revision
        nli = TransformersNLI(args.nli_model, **kwargs)
    if args.dense:
        from .providers import BGERetriever
        retriever = BGERetriever(device=args.device, cache_dir=args.model_cache_dir)
    if args.rerank:
        from .providers import BGEReranker
        reranker = BGEReranker(device=args.device, cache_dir=args.model_cache_dir)
    features, reports = [], []
    for row in records:
        verifier = make_verifier(args, row.get("evidence", []), halludet=halludet, calibrator=calibrator,
                                 nli=nli, retriever=retriever, reranker=reranker)
        provenance = upstream_provenance(args, verifier)
        compatibility = None
        compatibility_report = None
        if calibrator:
            from .calibrator import validate_calibrator_provenance, calibrator_compatibility
            compatibility = validate_calibrator_provenance(calibrator, provenance)
            compatibility_report = calibrator_compatibility(calibrator, provenance)
        result = verifier.verify(row["question"], row["answer"], row.get("claims"))
        result["id"] = row.get("id")
        result["upstream_provenance"] = provenance
        result["calibrator_provenance_verified"] = compatibility
        result["calibrator_compatibility"] = compatibility_report
        reports.append(result)
        if args.command == "features":
            gold = {claim["id"]: claim for claim in row["claims"]}
            for claim in result["claims"]:
                features.append({"id": f"{row['id']}:{claim['id']}", "group_id": row["group_id"],
                                 "split": row["split"], "features": claim["features"], "label": gold[claim["id"]]["label"],
                                 "allowed_labels": gold[claim["id"]].get("allowed_labels", [gold[claim["id"]]["label"]]),
                                 "weight": row.get("metadata", {}).get("training_weight", .2 if row.get("metadata", {}).get("label_quality") == "constructed_abstention" else 1.),
                                 "feature_names": claim["feature_names"],
                                 "provenance": {**provenance,
                                                "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
                                                "answer_sha256": hashlib.sha256(row["answer"].encode()).hexdigest(),
                                                "evidence_hashes": [e["content_sha256"] for e in claim["evidence"]]}})
    _write(args.output, features if args.command == "features" else reports[0], jsonl=args.command == "features")
    if args.command == "features":
        _write(str(args.output) + ".trace.json", reports)
    print(f"{len(features) if args.command == 'features' else len(reports)} kayıt yazıldı: {args.output}")


if __name__ == "__main__":
    main()
