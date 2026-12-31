"""Runtime remote data -> RAM features -> evidence MLP; no corpus/feature files."""
import argparse
from collections import Counter
import hashlib
import json
import logging
from pathlib import Path

LOGGER = logging.getLogger(__name__)


def train_remote(config_path, output, *, first_n=None, halludet_checkpoint=None, device="cpu",
                 base_revision=None, model_cache_dir=None,
                 nli_model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", nli_revision=None,
                 dense=False, rerank=False, epochs=50, learning_rate=.001, batch_size=64,
                 seed=2026, source_factories=None, feature_builder=None):
    from .prepare import prepare
    from .train_calibrator import train_calibrator_rows, _validate_training_options

    _validate_training_options(epochs=epochs, learning_rate=learning_rate, batch_size=batch_size, seed=seed)
    records, preparation = prepare(config_path, first_n=first_n, finalize=True,
                                   source_factories=source_factories, return_records=True)
    if not preparation["final_ready"]:
        raise ValueError("Remote dataset is not ready: " + "; ".join(preparation["blockers"]))
    if feature_builder is None:
        from .__main__ import make_verifier, upstream_provenance
        from .halludet_bridge import HalluDETBridge
        from .providers import TransformersNLI, BGERetriever, BGEReranker
        if not halludet_checkpoint:
            raise ValueError("Provide --halludet-checkpoint to compute all five existing head features")
        args = argparse.Namespace(search="snapshot", searxng_url=None, max_rounds=3,
                                  no_nli=False, nli_model=nli_model, nli_revision=nli_revision)
        base = HalluDETBridge(halludet_checkpoint, device=device, revision=base_revision, cache_dir=model_cache_dir)
        nli = TransformersNLI(nli_model, device=device, revision=nli_revision, cache_dir=model_cache_dir)
        retriever = BGERetriever(device=device, cache_dir=model_cache_dir) if dense else None
        reranker = BGEReranker(device=device, cache_dir=model_cache_dir) if rerank else None

        def feature_builder(row):
            verifier = make_verifier(args, row["evidence"], halludet=base, nli=nli,
                                     retriever=retriever, reranker=reranker)
            prediction = verifier.verify(row["question"], row["answer"], row["claims"])
            claim = prediction["claims"][0]
            return {"id": row["id"], "group_id": row["group_id"], "split": row["split"],
                    "features": claim["features"], "feature_names": claim["feature_names"],
                    "label": row["claims"][0]["label"],
                    "allowed_labels": row["claims"][0].get("allowed_labels", [row["claims"][0]["label"]]),
                    "weight": row["metadata"].get("training_weight", .2 if row["metadata"].get("label_quality") == "constructed_abstention" else 1.),
                    "provenance": {**upstream_provenance(args, verifier),
                                   "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest() if row["question"] else None,
                                   "answer_sha256": hashlib.sha256(row["answer"].encode()).hexdigest()}}

    def features(split):
        total = sum(row["split"] == split and row["metadata"].get("training_weight", 1.) > 0 for row in records)
        completed = 0
        LOGGER.info("Computing frozen-model features: %s (%d claims)", split, total)
        for row in records:
            if row["split"] == split and row["metadata"].get("training_weight", 1.) > 0:
                feature = feature_builder(row)
                feature.setdefault("allowed_labels", row["claims"][0].get("allowed_labels", [row["claims"][0]["label"]]))
                feature.setdefault("weight", row["metadata"].get("training_weight", .2 if row["metadata"].get("label_quality") == "constructed_abstention" else 1.))
                completed += 1
                if completed % 100 == 0 or completed == total:
                    LOGGER.info("Features %s: %d/%d", split, completed, total)
                yield feature

    result = train_calibrator_rows(features("train"), features("validation"), output,
        epochs=epochs, learning_rate=learning_rate, batch_size=batch_size, seed=seed)
    from .calibrator import load_calibrator
    from .train_calibrator import evaluate_calibrator_rows
    test_result = evaluate_calibrator_rows(load_calibrator(output), features("test"), split="test")
    result["test"] = test_result
    result["data_preparation"] = preparation
    # Only numerical metrics, source/group counts and provenance are persisted.
    Path(str(output) + ".report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    # The saved model report contains numeric metrics/provenance only. Raw
    # text, evidence, first-N examples and test rows are never persisted here.
    return {"training": result, "preparation": preparation,
            "partition_counts": dict(Counter(row["split"] for row in records)),
            "persist_dataset": False, "first_n": preparation["first_n"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rag_sources.json")
    parser.add_argument("--first-n", type=int, default=None)
    parser.add_argument("--halludet-checkpoint", required=True)
    parser.add_argument("--base-revision", help="Optional immutable Hub revision of the existing HalluDET model")
    parser.add_argument("--model-cache-dir", help="Model-weights cache; corpus data is never cached here")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--nli-model", default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    parser.add_argument("--nli-revision")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = train_remote(args.config, args.output, first_n=args.first_n,
        halludet_checkpoint=args.halludet_checkpoint, device=args.device,
        base_revision=args.base_revision, model_cache_dir=args.model_cache_dir,
        nli_model=args.nli_model, nli_revision=args.nli_revision, dense=args.dense, rerank=args.rerank,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed)
    print(json.dumps({"partition_counts": report["partition_counts"], "first_n": report["first_n"],
                      "persist_dataset": False, "model": args.output}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
