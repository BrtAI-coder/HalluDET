"""Reproduce the additional December 2026 report evaluation.

The independent FCTR test split is distributed by its authors:
https://github.com/firatcekinel/FCTR/tree/e9a02240d2ece121f9fafede7968c4f219504aca
Use the unmodified data/fctr/fctr1000_test.csv file as --fctr.
The output contains case IDs, model metadata, scores and timings, without
redistributing the source passages.
"""

import argparse
import csv
import gc
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

V2 = Path(__file__).resolve().parents[1]
ROOT = V2.parent
sys.path.insert(0, str(V2))

from web_verifier.onnx_nli import ONNXNLI
from web_verifier.providers import _nli_label_map
from web_verifier.pipeline import PipelineConfig, assess_evidence
from run_difficulty_suite import JUDGE_PROMPT, load_dataset

LABELS = ("support", "contradiction", "unknown")
CACHE = V2 / ".cache" / "models"
FCTR_HASH = "8d55b977742a1c9f1043112002d03541c65a486ff73403ea3c1414df2c032faa"
RAGTRUTH_HASHES = {
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
}
CHECKPOINTS = {
    "mdeberta-base": (
        "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        ROOT / "V1/legacy/halludet_v4_cache/huggingface/models/mdeberta-nli-8adb042d524e",
    ),
    "deberta-large": (
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        CACHE / "models--MoritzLaurer--DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
        / "snapshots/b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7",
    ),
    "2mil7": (
        "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        CACHE / "models--MoritzLaurer--mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
        / "snapshots/b5113eb38ab63efdd7f280f8c144ea8b13f978ce",
    ),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fctr_rows(path):
    if sha256(path) != FCTR_HASH:
        raise ValueError("Unexpected FCTR file revision")
    mapping = {"doğru": "support", "yanlış": "contradiction"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            {"id": row[""], "claims": [row["claim"]], "evidence": [row["evidence"]],
             "gold": mapping[row["label"]]}
            for row in csv.DictReader(stream, delimiter="\t")
        ]
    assert len(rows) == len({row["id"] for row in rows}) == 100
    return rows


def synthetic_rows():
    rows = []
    for path in sorted((V2 / "evaluation/difficulty-suite").glob("*.json")):
        for row in load_dataset(path):
            row["dataset"] = path.stem
            rows.append(row)
    assert len(rows) == len({row["id"] for row in rows}) == 400
    return rows


def ragtruth_rows(directory):
    """Fixed, source-disjoint stratified sample of original RAGTruth QA test."""
    for name, digest in RAGTRUTH_HASHES.items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Unexpected RAGTruth revision: {name}")
    with (directory / "source_info.jsonl").open(encoding="utf-8") as stream:
        sources = {row["source_id"]: row for row in map(json.loads, stream)
                   if row["task_type"] == "QA"}
    groups = {label: [] for label in LABELS}
    with (directory / "response.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["source_id"] not in sources or row["split"] != "test" or row["quality"] != "good":
                continue
            if row["response"].strip().lower().startswith("unable to answer based on given passages"):
                continue
            labels = row["labels"]
            if any("conflict" in label["label_type"].lower() for label in labels):
                gold = "contradiction"
            elif labels:
                gold = "unknown"
            else:
                gold = "support"
            source = sources[row["source_id"]]["source_info"]
            groups[gold].append({
                "id": row["id"], "source_id": row["source_id"], "gold": gold,
                "question": source["question"], "claims": [row["response"]],
                "evidence": [source["passages"]],
            })
    rng = random.Random(2026)
    sample, used_sources = [], set()
    for label, count in (("contradiction", 20), ("unknown", 30), ("support", 50)):
        candidates = sorted(groups[label], key=lambda row: row["id"])
        rng.shuffle(candidates)
        selected = []
        for row in candidates:
            if row["source_id"] not in used_sources:
                selected.append(row)
                used_sources.add(row["source_id"])
                if len(selected) == count:
                    break
        if len(selected) != count:
            raise ValueError(f"Insufficient source-disjoint cases for {label}")
        sample.extend(selected)
    rng.shuffle(sample)
    return sample


class TransformerJudge:
    def __init__(self, alias):
        name, self.path = CHECKPOINTS[alias]
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.path, local_files_only=True, dtype=torch.float16
        ).to("cuda").eval()
        self.label_map = _nli_label_map(self.model.config)
        self.metadata = {
            "model": name,
            "revision": self.path.name if self.path.parent.name == "snapshots" else None,
            "weights_sha256": sha256(self.path / "model.safetensors"),
            "parameters": sum(parameter.numel() for parameter in self.model.parameters()),
            "weights_bytes": (self.path / "model.safetensors").stat().st_size,
            "device": torch.cuda.get_device_name(),
            "dtype": str(self.model.dtype),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "threshold": 0.7,
            "max_length": 512,
            "label_map": self.label_map,
        }

    def predict(self, premise, hypothesis):
        raw_length = len(self.tokenizer(premise, hypothesis, truncation=False)["input_ids"])
        batch = self.tokenizer(premise, hypothesis, truncation="only_first",
                               max_length=512, return_tensors="pt").to("cuda")
        started = time.perf_counter()
        with torch.inference_mode():
            probs = self.model(**batch).logits.float().softmax(-1)[0].cpu().tolist()
        elapsed = time.perf_counter() - started
        scores = {self.label_map[index]: float(value) for index, value in enumerate(probs)}
        return scores, raw_length, elapsed

    def close(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class ErnieJudge:
    def __init__(self):
        path = CACHE / "xenova-ernie-m-large-mnli-xnli-int8"
        self.provider = ONNXNLI(path)
        self.metadata = {
            "model": self.provider.model_name,
            "revision": self.provider.resolved_revision,
            "weights_sha256": sha256(path / "onnx/model_int8.onnx"),
            "weights_bytes": (path / "onnx/model_int8.onnx").stat().st_size,
            "dtype": "INT8", "device": "CPU", "threshold": 0.7, "max_length": 512,
            "label_map": self.provider.label_map,
        }

    def predict(self, premise, hypothesis):
        length = len(self.provider.tokenizer(premise, hypothesis, truncation=False)["input_ids"])
        started = time.perf_counter()
        scores = self.provider.predict(premise, hypothesis)
        return scores, length, time.perf_counter() - started

    def close(self):
        del self.provider
        gc.collect()


def ollama(route, payload=None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request("http://127.0.0.1:11434" + route, data=data,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def qwen_metadata():
    tags = ollama("/api/tags")["models"]
    tag = next(item for item in tags if item["name"] == "qwen3.5:4b")
    return {
        "model": "qwen3.5:4b", "digest": tag["digest"], "weights_bytes": tag["size"],
        "details": tag["details"], "ollama_version": ollama("/api/version")["version"],
        "temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 64,
        "threshold": None, "system_prompt": JUDGE_PROMPT, "think": False,
    }


def qwen_predict(row):
    payload = {
        "model": "qwen3.5:4b", "stream": False, "think": False,
        "format": {
            "type": "object",
            "properties": {"label": {"type": "string", "enum": list(LABELS)}},
            "required": ["label"], "additionalProperties": False,
        },
        "options": {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 64},
        "messages": [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": json.dumps(
                {"claim": " ".join(row["claims"]), "evidence": row["evidence"]},
                ensure_ascii=False)},
        ],
    }
    response = ollama("/api/chat", payload)
    label = json.loads(response["message"]["content"])["label"]
    if label not in LABELS:
        raise ValueError(f"Unknown label: {label}")
    return {"prediction": label, "prompt_tokens": response.get("prompt_eval_count")}


def evaluate(rows, alias, output, dataset):
    print(f"Loading {alias} for {dataset} ({len(rows)} cases)", flush=True)
    started = time.perf_counter()
    judge = None
    if alias == "qwen4b":
        metadata = qwen_metadata()
    else:
        judge = ErnieJudge() if alias == "ernie" else TransformerJudge(alias)
        metadata = judge.metadata
    metadata["loading_seconds"] = time.perf_counter() - started
    results = []
    config = PipelineConfig(decision_threshold=0.7, numeric_checks=False)
    overall_started = time.perf_counter()
    try:
        for row in rows:
            case = {"id": row["id"], "gold": row["gold"]}
            if "dataset" in row:
                case["dataset"] = row["dataset"]
                case["category"] = row["category"]
                case["difficulty"] = row["difficulty"]
            if "source_id" in row:
                case["source_id"] = row["source_id"]
            case_started = time.perf_counter()
            try:
                if judge is None:
                    case.update(qwen_predict(row))
                else:
                    score, length, inference_seconds = judge.predict(
                        "\n\n".join(row["evidence"]), " ".join(row["claims"]))
                    prediction = assess_evidence([{"nli": score}], config)["label"]
                    case.update(prediction=prediction, probabilities=score,
                                argmax=max(score, key=score.get), input_tokens=length,
                                truncated=length > 512, model_forward_seconds=inference_seconds)
            except Exception as error:
                case.update(prediction=None, error=f"{type(error).__name__}: {error}")
            case["seconds"] = time.perf_counter() - case_started
            results.append(case)
            if len(results) % 25 == 0:
                print(f"{alias}: {len(results)}/{len(rows)}", flush=True)
    finally:
        if judge is not None:
            judge.close()
    metadata["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report = {"dataset": dataset, "metadata": metadata, "cases": results,
              "inference_seconds": sum(row["seconds"] for row in results),
              "wall_seconds": time.perf_counter() - overall_started}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {output}; correct {sum(row['prediction'] == row['gold'] for row in results)}"
          f"/{len(results)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fctr", type=Path)
    parser.add_argument("--ragtruth", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--models", nargs="+", required=True,
                        choices=[*CHECKPOINTS, "ernie", "qwen4b"])
    parser.add_argument("--output-dir", type=Path, default=V2 / "results/report-2027")
    args = parser.parse_args()
    if not (args.fctr or args.synthetic or args.ragtruth):
        parser.error("Choose --fctr, --synthetic or --ragtruth")
    for alias in args.models:
        if args.synthetic:
            evaluate(synthetic_rows(), alias, args.output_dir / f"synthetic-{alias}.json",
                     "difficulty-suite-400")
        if args.fctr:
            evaluate(fctr_rows(args.fctr), alias, args.output_dir / f"fctr-{alias}.json",
                     "FCTR1000-test")
        if args.ragtruth:
            evaluate(ragtruth_rows(args.ragtruth), alias,
                     args.output_dir / f"ragtruth-{alias}.json", "RAGTruth-QA-test-100")


if __name__ == "__main__":
    main()
