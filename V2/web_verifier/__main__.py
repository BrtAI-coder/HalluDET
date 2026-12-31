"""Inference-only CLI: python -m web_verifier verify --help."""
import argparse
import json
from pathlib import Path

from .planner import MODELS, EndpointGenerator, QwenPlanner, TransformersGenerator
from .pipeline import PipelineConfig, WebVerifier


def make_parser():
    parser = argparse.ArgumentParser(description="V2: Qwen ile iddia/sorgu, web kanıtı ve hazır NLI. Eğitim gerekmez.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="Seçilebilir Qwen modellerini listele; model indirmez")
    verify = sub.add_parser("verify", help="Mevcut cevabı web kanıtıyla denetle")
    verify.add_argument("--question", default="")
    verify.add_argument("--answer")
    verify.add_argument("--input", help="question/answer içeren tek JSON dosyası; snapshot için evidence listesi")
    verify.add_argument("--output", required=True)
    verify.add_argument("--planner-model", choices=MODELS, default="qwen3.5-2b")
    verify.add_argument("--planner-endpoint", help="İsteğe bağlı yerel Qwen sunucusu, örn. http://localhost:8000/v1")
    verify.add_argument("--planner-revision")
    verify.add_argument("--max-input-tokens", type=int, default=16384)
    verify.add_argument("--max-new-tokens", type=int, default=2048)
    verify.add_argument("--planner-attempts", type=int, choices=(1, 2, 3), default=2)
    verify.add_argument("--max-claims", type=int, default=64)
    verify.add_argument("--search", choices=("duckduckgo", "brave", "searxng", "snapshot"), default="duckduckgo")
    verify.add_argument("--searxng-url")
    verify.add_argument("--nli-model", default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    verify.add_argument("--nli-revision")
    verify.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Qwen/retriever aygıtı")
    verify.add_argument("--nli-device", choices=("auto", "cpu", "cuda"), default="cpu", help="NLI aygıtı; GPU belleğini Qwen'e bırakmak için varsayılan cpu")
    verify.add_argument("--model-cache-dir", default=str(Path(__file__).resolve().parents[1] / ".cache" / "models"))
    verify.add_argument("--dense", action="store_true")
    verify.add_argument("--rerank", action="store_true")
    verify.add_argument("--max-rounds", type=int, default=3)
    verify.add_argument("--threshold", type=float, default=.7)
    verify.add_argument("--no-numeric-checks", action="store_true", help="Dar kapsamlı astronomik birim kuralını kapat")
    return parser


def make_verifier(args, evidence):
    from .providers import (BGEReranker, BGERetriever, BraveSearch, DuckDuckGoSearch, SearXNGSearch,
                            SnapshotReader, SnapshotSearch, TransformersNLI, WebReader)

    if args.search == "snapshot":
        search, reader = SnapshotSearch(evidence), SnapshotReader(evidence)
    else:
        search = (DuckDuckGoSearch() if args.search == "duckduckgo" else BraveSearch() if args.search == "brave"
                  else SearXNGSearch(args.searxng_url))
        reader = WebReader()
    config = PipelineConfig(max_rounds=args.max_rounds, decision_threshold=args.threshold,
                            numeric_checks=not args.no_numeric_checks)
    if args.planner_endpoint:
        generator = EndpointGenerator(args.planner_model, args.planner_endpoint, max_new_tokens=args.max_new_tokens)
    else:
        generator = TransformersGenerator(args.planner_model, device=args.device, revision=args.planner_revision,
                                          cache_dir=args.model_cache_dir, max_input_tokens=args.max_input_tokens,
                                          max_new_tokens=args.max_new_tokens)
    import torch
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    nli_device = "cuda" if args.nli_device == "auto" and torch.cuda.is_available() else "cpu" if args.nli_device == "auto" else args.nli_device
    if nli_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("NLI için CUDA istendi ancak kullanılamıyor")
    nli = TransformersNLI(args.nli_model, device=nli_device, revision=args.nli_revision, cache_dir=args.model_cache_dir)
    retriever = BGERetriever(device=device, cache_dir=args.model_cache_dir) if args.dense else None
    reranker = BGEReranker(device=device, cache_dir=args.model_cache_dir) if args.rerank else None
    return WebVerifier(search, reader, nli, QwenPlanner(generator, attempts=args.planner_attempts, max_claims=args.max_claims),
                       retriever=retriever, reranker=reranker, config=config)


def _input(args, parser):
    if args.input and args.answer is not None:
        parser.error("--input ve --answer birlikte kullanılamaz")
    row = json.loads(Path(args.input).read_text(encoding="utf-8-sig")) if args.input else {"question": args.question, "answer": args.answer}
    if not isinstance(row, dict) or not isinstance(row.get("question", ""), str) or not isinstance(row.get("answer"), str) or not row["answer"].strip():
        parser.error("Girdi question metni ve boş olmayan answer metni içermeli")
    row.setdefault("question", "")
    evidence = row.get("evidence", [])
    if not isinstance(evidence, list) or any(not isinstance(e, dict) or not isinstance(e.get("url"), str)
                                            or not e["url"] or not isinstance(e.get("text"), str) for e in evidence):
        parser.error("evidence, url ve text metinleri içeren bir liste olmalı")
    if args.search == "snapshot" and (not args.input or "evidence" not in row):
        parser.error("snapshot için evidence içeren --input JSON dosyası gerekli")
    if args.search == "searxng" and not args.searxng_url:
        parser.error("searxng için --searxng-url gerekli")
    PipelineConfig(max_rounds=args.max_rounds, decision_threshold=args.threshold)
    if min(args.max_claims, args.max_input_tokens, args.max_new_tokens) < 1:
        parser.error("Model sınırları pozitif olmalı")
    if args.planner_endpoint and args.planner_revision:
        parser.error("Sunucu revision seçimini kendisi yönetir; --planner-revision yalnız yerel yükleme içindir")
    return row


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.command == "models":
        print(json.dumps(MODELS, indent=2))
        return dict(MODELS)
    try:
        row = _input(args, parser)
        verifier = make_verifier(args, row.get("evidence", []))
        result = verifier.verify(row["question"], row["answer"])
        generator = verifier.planner.generator
        result["models"] = {"planner": generator.model_name,
                            "planner_revision": generator.resolved_revision,
                            "planner_backend": "endpoint" if args.planner_endpoint else "transformers",
                            "nli": verifier.nli.model_name, "nli_revision": verifier.nli.resolved_revision}
        result["search"] = args.search
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"V2 doğrulama başlatılamadı: {exc}\n")
    print(f"Karar: {result['answer_verdict']} | İddia: {len(result['claims'])} | Rapor: {output}")
    return result


if __name__ == "__main__":
    main()
