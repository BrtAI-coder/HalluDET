"""Run every difficulty-suite JSON file with one model and aggregate the results."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

EVALUATION_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVALUATION_DIR.parent
SUITE_DIR = EVALUATION_DIR / "difficulty-suite"
RESULTS_DIR = PROJECT_DIR / "results"
RUNNER = EVALUATION_DIR / "run_difficulty_suite.py"

FILES = (
    "tr-easy", "tr-medium", "tr-hard",
    "en-easy", "en-medium", "en-hard",
    "tr-claim-en-evidence-easy", "tr-claim-en-evidence-medium", "tr-claim-en-evidence-hard",
    "coding-easy", "coding-medium", "coding-hard",
)


def aggregate(reports):
    total = sum(r["summary"]["total"] for r in reports)
    correct = sum(r["summary"]["correct"] for r in reports)
    confusion = {g: {p: 0 for p in ("support", "contradiction", "unknown")}
                 for g in ("support", "contradiction", "unknown")}
    for r in reports:
        for g, row in r["summary"]["confusion"].items():
            for p, count in row.items():
                confusion[g][p] += count
    f1 = []
    for label in confusion:
        tp = confusion[label][label]
        fp = sum(confusion[g][label] for g in confusion if g != label)
        fn = sum(confusion[label][p] for p in confusion[label] if p != label)
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"total": total, "correct": correct,
            "accuracy": correct / total if total else 0.0,
            "macro_f1": sum(f1) / len(f1), "confusion": confusion,
            "files": [{"dataset": r["dataset"], "model": r["model"], "seconds": r["seconds"],
                       "summary": r["summary"]} for r in reports]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="deberta-large")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    reports = []
    for name in FILES:
        dataset = SUITE_DIR / (name + ".json")
        out = RESULTS_DIR / f"difficulty-{name}-{args.model}.json"
        if out.exists():
            reports.append(json.loads(out.read_text(encoding="utf-8")))
            print(f"{name}: mevcut sonuç okundu ({reports[-1]['summary']['correct']}/{reports[-1]['summary']['total']})", flush=True)
            continue
        print(f"== {name}", flush=True)
        subprocess.run([sys.executable, str(RUNNER), str(dataset), "--model", args.model,
                        "--device", args.device, "--output", str(out)],
                       check=False, stdout=subprocess.DEVNULL)
        if out.exists():
            reports.append(json.loads(out.read_text(encoding="utf-8")))
        else:
            print(f"{name}: sonuç üretilemedi", flush=True)
    summary = aggregate(reports)
    summary["model"] = args.model
    summary["seconds"] = round(time.perf_counter() - started, 1)
    target = args.output or (RESULTS_DIR / f"difficulty-suite-{args.model}-summary.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"TOPLAM: {summary['correct']}/{summary['total']} acc={summary['accuracy']:.3f} "
          f"macro_f1={summary['macro_f1']:.3f} sure={summary['seconds']}s -> {target}")


if __name__ == "__main__":
    main()
