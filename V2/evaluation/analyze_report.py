"""Recompute the results reported for the 2027 research competition."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from scipy.stats import binomtest

V2 = Path(__file__).resolve().parents[1]
LABELS = ("support", "contradiction", "unknown")
MODELS = ("mdeberta-base", "ernie", "deberta-large", "2mil7", "qwen4b")
LEGACY_NAMES = {
    "mdeberta-base": "mdeberta-base",
    "ernie": "ernie-m-large-int8",
    "deberta-large": "deberta-large",
    "qwen4b": "qwen3.5-4b",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def wilson(success, total):
    if not total:
        return (None, None)
    z = 1.959963984540054
    ratio = success / total
    center = (ratio + z * z / (2 * total)) / (1 + z * z / total)
    width = z * math.sqrt(ratio * (1 - ratio) / total + z * z / (4 * total * total))
    width /= 1 + z * z / total
    return (center - width, center + width)


def metrics(rows, labels=LABELS):
    n = len(rows)
    counts = Counter((row["gold"], row["prediction"]) for row in rows)
    correct = sum(counts[label, label] for label in labels)
    confusion = {g: {p: counts[g, p] for p in (*LABELS, None)} for g in labels}
    classes = {}
    for label in labels:
        tp = counts[label, label]
        gold_n = sum(value for (g, _), value in counts.items() if g == label)
        pred_n = sum(value for (_, p), value in counts.items() if p == label)
        classes[label] = {"n": gold_n, "predicted": pred_n, "tp": tp,
                          "recall": tp / gold_n if gold_n else 0,
                          "precision": tp / pred_n if pred_n else 0,
                          "f1": 2 * tp / (gold_n + pred_n) if gold_n + pred_n else 0}
    decided = sum(count for (_, p), count in counts.items() if p in LABELS[:2])
    wrong = sum(count for (g, p), count in counts.items() if p in LABELS[:2] and p != g)
    return {
        "n": n, "correct": correct, "accuracy": correct / n,
        "accuracy_ci": wilson(correct, n),
        "macro_f1": sum(row["f1"] for row in classes.values()) / len(labels),
        "macro_recall": sum(row["recall"] for row in classes.values()) / len(labels),
        "confusion": confusion, "classes": classes, "decided": decided, "wrong_decisive": wrong,
        "coverage": decided / n, "risk": wrong / decided if decided else None,
        "risk_ci": wilson(wrong, decided),
        "errors": sum(row["prediction"] is None for row in rows),
        "contradiction_as_support": counts["contradiction", "support"],
        "unknown_predictions": sum(count for (_, p), count in counts.items() if p == "unknown"),
        "binary": None,
    }


def binary_hallucination(rows):
    counts = Counter(
        (row["gold"] != "support", None if row["prediction"] is None else row["prediction"] != "support")
        for row in rows
    )
    tp, tn, fp, fn = counts[True, True], counts[False, False], counts[False, True], counts[True, False]
    target_n = sum(value for (g, _), value in counts.items() if g)
    pred_n = tp + fp
    return {"correct": tp + tn, "accuracy": (tp + tn) / len(rows),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "f1": 2 * tp / (target_n + pred_n) if target_n + pred_n else 0,
            "recall": tp / target_n if target_n else 0}


def align(rows_a, rows_b):
    a = {row["id"]: row for row in rows_a}
    b = {row["id"]: row for row in rows_b}
    if a.keys() != b.keys() or any(a[cid]["gold"] != b[cid]["gold"] for cid in a):
        raise ValueError("Case IDs or gold labels disagree")
    return a, b


def mcnemar(rows_a, rows_b):
    a, b = align(rows_a, rows_b)
    only_a = sum(a[i]["prediction"] == a[i]["gold"] and b[i]["prediction"] != b[i]["gold"] for i in a)
    only_b = sum(a[i]["prediction"] != a[i]["gold"] and b[i]["prediction"] == b[i]["gold"] for i in a)
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only_a": only_a, "only_b": only_b, "p": p}


def at_threshold(rows, threshold=None):
    adjusted = []
    for row in rows:
        probs = row["probabilities"]
        pick = max(probs, key=probs.get)
        if threshold is not None and probs[pick] < threshold:
            pick = "unknown"
        adjusted.append(dict(row, prediction=pick))
    return adjusted


def check_hashes(report):
    for file in report["files"]:
        dataset = V2.parent / file["dataset"]
        if hashlib.sha256(dataset.read_bytes()).hexdigest() != file["dataset_sha256"]:
            raise ValueError(f"Dataset content changed: {dataset}")


def original_models():
    cases, times = {}, {}
    for alias, file in LEGACY_NAMES.items():
        report = load(V2 / "results" / f"difficulty-suite-{file}-400.json")
        check_hashes(report)
        cases[alias] = [row for part in report["files"] for row in part["cases"]]
        times[alias] = report["inference_seconds"]
    new = load(V2 / "results/report-2027/synthetic-2mil7.json")
    cases["2mil7"] = new["cases"]
    times["2mil7"] = new["inference_seconds"]
    baseline = {row["id"]: row for row in cases["mdeberta-base"]}
    for alias, rows in cases.items():
        align(cases["mdeberta-base"], rows)
        for row in rows:
            for key in ("group", "category", "difficulty", "subset"):
                row[key] = baseline[row["id"]][key]
    return cases, times


def small_test():
    path = V2 / "results"
    first = load(path / "nli-comparison-30.json")["models"]
    cases = {alias: next(row["cases"] for row in first if row["model"] == label)
             for alias, label in (("mdeberta-base", "current"), ("2mil7", "2mil7"),
                                  ("qwen4b", "qwen3.5:4b"), ("qwen9b", "qwen3.5:9b"))}
    cases["deberta-large"] = load(path / "nli-comparison-30-deberta-large.json")["models"][0]["cases"]
    cases["ernie"] = load(path / "nli-comparison-30-ernie.json")["models"][0]["cases"]
    return {"metrics": {name: metrics(rows) for name, rows in cases.items()},
            "paired_base_large": mcnemar(cases["mdeberta-base"], cases["deberta-large"])}


def subgroup_metrics(rows, key):
    return {value: metrics([row for row in rows if row[key] == value])
            for value in dict.fromkeys(row[key] for row in rows)}


def synthetic_test():
    cases, times = original_models()
    result = {}
    for alias, rows in cases.items():
        profile = {"metrics": metrics(rows), "seconds": times[alias],
                   "groups": subgroup_metrics(rows, "group"),
                   "difficulty": subgroup_metrics(rows, "difficulty"),
                   "categories": subgroup_metrics(rows, "category"),
                   "subsets": subgroup_metrics(rows, "subset")}
        if alias != "qwen4b":
            profile["argmax"] = metrics(at_threshold(rows))
            profile["thresholds"] = [
                {"threshold": threshold, **metrics(at_threshold(rows, threshold))}
                for threshold in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
            ]
        result[alias] = profile
    return {"models": result, "paired_base_large": mcnemar(cases["mdeberta-base"], cases["deberta-large"]),
            "paired_large_qwen": mcnemar(cases["deberta-large"], cases["qwen4b"]),
            "paired_crosslanguage_base_large": mcnemar(
                [row for row in cases["mdeberta-base"] if row["group"] == "tr-claim-en-evidence"],
                [row for row in cases["deberta-large"] if row["group"] == "tr-claim-en-evidence"]),
            "majority": metrics([dict(row, prediction="support") for row in cases["mdeberta-base"]])}


def external_test(name, labels):
    result = {}
    first = None
    for alias in MODELS:
        path = V2 / "results/report-2027" / f"{name}-{alias}.json"
        report = load(path)
        rows = report["cases"]
        if first is None:
            first = rows
        else:
            align(first, rows)
        profile = metrics(rows, labels)
        if name == "ragtruth":
            profile["binary"] = binary_hallucination(rows)
        profile["seconds"] = report["inference_seconds"]
        profile["truncated"] = sum(row.get("truncated", False) for row in rows)
        profile["max_tokens"] = max((row.get("input_tokens", row.get("prompt_tokens") or 0) for row in rows))
        if alias != "qwen4b":
            profile["argmax"] = metrics(at_threshold(rows), labels)
        result[alias] = profile
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"small": small_test(), "synthetic": synthetic_test(),
              "fctr": external_test("fctr", LABELS[:2]), "ragtruth": external_test("ragtruth", LABELS)}
    pipeline = V2 / "results/report-2027/ragtruth-pipeline.json"
    if pipeline.exists():
        data = load(pipeline)
        if len(data["cases"]) == data["planned_cases"]:
            rows = data["cases"]
            report["pipeline"] = dict(metrics(rows), binary=binary_hallucination(rows),
                                      seconds=sum(row["seconds"] for row in rows),
                                      claims=sum(row["claims"] for row in rows),
                                      coverage_errors=sum(row["uncovered_answer_text"] for row in rows),
                                      extraction_errors=sum(bool(row["extraction_errors"]) for row in rows))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
