"""Evaluate a saved local V4 checkpoint on 21,000 streamed examples.

The checkpoint path can be a run directory, model_checkpoints directory,
latest.json pointer, or an individual checkpoint directory. The held-out test
split is the default; --split train is available for an explicit training-set
diagnostic and must not be reported as generalization performance.
"""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from halludet.runtime import prepare_environment, configure_runtime

prepare_environment()
configure_runtime()

from halludet.checkpoints import checkpoint_directory, load_training_checkpoint, resolve_checkpoint
from halludet.data import stream_fingerprint
from halludet.evaluation import evaluate_live
from halludet.metrics import format_classification_metrics
from halludet.trainer import runtime
from halludet.utils import write_json


def resolve_local_path(value):
    """Find the committed checkpoint without changing the saved run."""
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Model/checkpoint yolu bulunamadı: {path}")
    if path.is_dir() and not (path / "manifest.json").is_file() and not (path / "latest.json").is_file():
        path = checkpoint_directory(path)
    return resolve_checkpoint(path, allow_missing_training_state=True)


def _metric_lines(title, result):
    matrix = result["confusion_matrix"]
    yield f"[{title}] etiket={result['samples']} | {format_classification_metrics(result)}"
    yield (f"[{title}] TN={matrix['tn']} FP={matrix['fp']} FN={matrix['fn']} TP={matrix['tp']}"
           f" | Macro-F1={_format(result.get('macro_f1'))}"
           f" | Balanced accuracy={_format(result.get('balanced_accuracy'))}"
           f" | AUC={_format(result.get('auc'))}")
    yield (f"[{title}] Brier={_format(result.get('brier_against_soft_targets'))}"
           f" | Log-loss={_format(result.get('log_loss_against_soft_targets'))}"
           f" | ortalama güven={_format(result.get('mean_confidence'))}"
           f" | güven-doğruluk farkı={_format(result.get('confidence_correctness_gap'))}")


def _format(value):
    return "N/A" if value is None else f"{value:.4f}"


def main(argv=None, *, source_factories=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_path", help="Yerel çalışma/model_checkpoints/checkpoint klasörü veya latest.json")
    parser.add_argument("--max-samples", type=int, default=21000, help="İstenen örnek sayısı; varsayılan 21000")
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--threshold", type=float, help="Risk sınıflandırma eşiği; varsayılan checkpoint değeri")
    parser.add_argument("--windows-per-forward", type=int, help="Tek ileri geçişteki pencere sayısı")
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--output-json", help="Rapor yolu; varsayılan model_checkpoints yanında")
    args = parser.parse_args(argv)
    if args.max_samples < 1 or args.progress_every < 1:
        parser.error("--max-samples ve --progress-every pozitif olmalı")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold 0 ile 1 arasında olmalı")
    if args.windows_per_forward is not None and args.windows_per_forward < 1:
        parser.error("--windows-per-forward pozitif olmalı")

    checkpoint = resolve_local_path(args.checkpoint_path)
    device = runtime({"device": args.device, "precision": "auto"})[0]
    print(f"[MODEL] {checkpoint} | aygıt={device}", flush=True)
    loaded = load_training_checkpoint(checkpoint, device=device, inference_only=True)
    saved = loaded["settings"]
    fingerprint = stream_fingerprint("train", seed=saved["seed"], test_fraction=saved["test_fraction"],
        shuffle_buffer=saved["shuffle_buffer"], max_samples=saved["max_train_samples"])
    if fingerprint != saved["data_fingerprint"]:
        raise ValueError("Checkpoint veri protokolü bu V4 kaynaklarıyla uyuşmuyor")
    settings = dict(saved)
    if args.threshold is not None:
        settings["threshold"] = args.threshold
    if args.windows_per_forward is not None:
        settings["windows_per_forward"] = args.windows_per_forward
    loaded["model"].eval()
    print(f"[TEST] bölüm={args.split} | istenen={args.max_samples} | eşik={settings['threshold']}", flush=True)
    if args.split == "train":
        print("[UYARI] Eğitim kümesi sonucu genelleme başarımı olarak yorumlanmamalı.", flush=True)
    report = evaluate_live(loaded["model"], loaded["tokenizer"], settings, device=device,
        training_question_hashes=loaded["progress"].get("question_hashes", []),
        source_factories=source_factories, max_samples=args.max_samples, split=args.split,
        checkpoint=checkpoint, verbose=True, progress_every=args.progress_every)
    if report["documents"] == 0:
        raise ValueError("Seçilen bölümde değerlendirilebilir örnek bulunamadı")
    report["model_path"] = str(checkpoint)
    output = Path(args.output_json).expanduser().resolve() if args.output_json else (
        checkpoint.parent / f"evaluation_{args.split}_{args.max_samples}.json")
    write_json(output, report)
    print(f"[SONUÇ] {report['documents']}/{args.max_samples} örnek | durum={report['status']}", flush=True)
    for line in _metric_lines("CEVAP", report["answer"]):
        print(line, flush=True)
    for line in _metric_lines("TOKEN", report["token"]):
        print(line, flush=True)
    for name, values in sorted(report["per_dataset"].items()):
        for level in ("answer", "token"):
            for line in _metric_lines(f"{name}/{level}", values[level]):
                print(line, flush=True)
    print(f"[KAPSAM] kısalan soru={report['question_truncated_documents']}"
          f" | eğitim sorusu çakışması={report['excluded_training_question_duplicates']}"
          f" | yinelenen kayıt={report['excluded_repeated_examples']}", flush=True)
    print(f"[RAPOR] {output}", flush=True)
    return report


if __name__ == "__main__":
    main()
