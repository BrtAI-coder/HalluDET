"""Optional real-model smoke run; downloads only the selected Qwen checkpoint.

This checks execution and a few controlled cases, not detection accuracy.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from web_verifier.planner import MODELS, QwenPlanner, TransformersGenerator
from web_verifier.pipeline import PipelineConfig, WebVerifier
from web_verifier.providers import DuckDuckGoSearch, SnapshotReader, SnapshotSearch, TransformersNLI, WebReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner-model", choices=MODELS, default="qwen3.5-0.8b")
    parser.add_argument("--nli-model", default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "results/runtime-smoke.json"))
    args = parser.parse_args()
    started = time.monotonic()
    generator = TransformersGenerator(args.planner_model, device=args.device,
                                      cache_dir=str(Path(__file__).resolve().parent / ".cache/models"))
    planner_load_seconds = round(time.monotonic() - started, 2)
    planner = QwenPlanner(generator)
    print("Qwen loaded:", generator.model_name, flush=True)
    nli_started = time.monotonic()
    nli = TransformersNLI(args.nli_model, device=args.device)
    nli_load_seconds = round(time.monotonic() - nli_started, 2)
    print("NLI loaded", flush=True)
    pages = [{"url": "https://example.org/controlled-jupiter", "text":
              "Jüpiter bir gaz devidir. Jüpiter Güneş etrafındaki bir turunu yaklaşık 12 Dünya yılında tamamlar."}]
    verifier = WebVerifier(SnapshotSearch(pages), SnapshotReader(pages), nli, planner,
                           config=PipelineConfig(numeric_checks=False))
    results = []
    for answer in ("Jüpiter bir gaz devidir ve Güneş etrafındaki bir turunu yaklaşık 12 Dünya yılında tamamlar.",
                   "Jüpiter Güneş etrafındaki bir turunu 12 Dünya gününde tamamlar."):
        case_started = time.monotonic()
        result = verifier.verify("Jüpiter nasıl bir gezegendir ve yörünge süresi nedir?", answer)
        result["elapsed_seconds"] = round(time.monotonic() - case_started, 2)
        results.append(result)
        print("Controlled:", result["answer_verdict"], "claims:", len(result["claims"]), flush=True)
    if args.live:
        verifier = WebVerifier(DuckDuckGoSearch(), WebReader(), nli, planner)
        case_started = time.monotonic()
        result = verifier.verify("Jüpiter'in yörünge süresi nedir?",
                                  "Jüpiter Güneş etrafındaki bir turunu yaklaşık 12 Dünya yılında tamamlar.")
        result["elapsed_seconds"] = round(time.monotonic() - case_started, 2)
        results.append(result)
        print("Live:", result["answer_verdict"], flush=True)
    report = {"planner": generator.model_name, "planner_revision": generator.resolved_revision,
              "nli": nli.model_name, "nli_revision": nli.resolved_revision, "device": args.device,
              "seconds": round(time.monotonic() - started, 2), "planner_load_seconds": planner_load_seconds,
              "nli_load_seconds": nli_load_seconds, "benchmark": False, "cases": results}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Report:", output, flush=True)


if __name__ == "__main__":
    main()
