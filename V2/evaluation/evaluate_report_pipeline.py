"""Exploratory full-pipeline check against supplied RAGTruth source snapshots."""

import argparse
import json
import re
import time
from pathlib import Path

from evaluate_report import CACHE, CHECKPOINTS, ragtruth_rows
from web_verifier.pipeline import PipelineConfig, WebVerifier
from web_verifier.planner import QwenPlanner, TransformersGenerator
from web_verifier.providers import SnapshotReader, SnapshotSearch, TransformersNLI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ragtruth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = ragtruth_rows(args.ragtruth)
    quotas = {"support": 10, "contradiction": 4, "unknown": 6}
    sample = []
    for row in rows:
        if quotas[row["gold"]]:
            sample.append(row)
            quotas[row["gold"]] -= 1
    revision = "2fc06364715b967f1860aea9cf38778875588b17"
    started = time.perf_counter()
    planner = QwenPlanner(TransformersGenerator("qwen3.5-0.8b", device="cuda",
                                                revision=revision, cache_dir=str(CACHE)))
    name, path = CHECKPOINTS["deberta-large"]
    nli = TransformersNLI(str(path), device="cuda")
    config = PipelineConfig(numeric_checks=False)
    report = {
        "dataset": "RAGTruth-QA-test-100", "subset": "first 20 stratified from fixed sample",
        "planner": planner.generator.model_name, "planner_revision": revision,
        "nli": name, "nli_revision": path.name, "config": config.__dict__,
        "search": "snapshot", "model_load_seconds": time.perf_counter() - started,
        "planned_cases": len(sample), "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for row in sample:
        pieces = re.split(r"(?m)\bpassage\s+\d+:\s*", row["evidence"][0])
        pages = [
            {"url": f"https://example.org/ragtruth/{row['source_id']}/{index}",
             "text": text.strip()}
            for index, text in enumerate(pieces, 1) if text.strip()
        ]
        if not pages:
            raise ValueError(f"No source passages: {row['source_id']}")
        verifier = WebVerifier(SnapshotSearch(pages), SnapshotReader(pages), nli, planner,
                               config=config)
        case_started = time.perf_counter()
        result = verifier.verify(row["question"], row["claims"][0])
        report["cases"].append({
            "id": row["id"], "source_id": row["source_id"], "gold": row["gold"],
            "prediction": result["answer_verdict"], "seconds": time.perf_counter() - case_started,
            "claims": len(result["claims"]), "uncovered_answer_text": result["uncovered_answer_text"],
            "extraction_errors": result["errors"], "claim_counts": result["claim_counts"],
            "claim_errors": sum(len(claim["errors"]) for claim in result["claims"]),
            "evidence_counts": [len(claim["evidence"]) for claim in result["claims"]],
        })
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(report['cases'])}/{len(sample)} {row['id']}: "
              f"{result['answer_verdict']} / {row['gold']}", flush=True)


if __name__ == "__main__":
    main()
