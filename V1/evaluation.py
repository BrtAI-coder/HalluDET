"""Read held-out source groups online and preserve the four-score inference API."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch

from .checkpoints import capture_rng_state, load_training_checkpoint, restore_rng_state, checkpoint_directory
from .data import get_dataset_iterator, group_partition, StreamStats, stream_fingerprint
from .metrics import Metrics, format_classification_metrics
from .model import predict_record, encode_record
from .trainer import runtime, _question_key
from .utils import write_json


def load_for_inference(settings, checkpoint=None):
    device = runtime(settings)[0]
    path = checkpoint if checkpoint is not None else checkpoint_directory(settings["output_dir"])
    loaded = load_training_checkpoint(path, device=device, inference_only=True)
    loaded["model"].eval()
    return loaded, device


def evaluate_live(model, tokenizer, settings, *, device=None, training_question_hashes=(),
                  source_factories=None, max_samples=100, examples=None,
                  stop_requested=None, checkpoint=None, verbose=False, split="test", progress_every=10):
    """Evaluate the existing model without reloading weights or optimizer.

    Primary accuracy is mean answer correctness over the actual evaluated
    documents. Token accuracy is a separate micro average over known token
    labels (soft TokenHD targets are thresholded by Metrics at 0.5).
    Callers may supply a bounded cached cohort via ``examples``; every row is
    still checked against the test source-group split and training questions.
    """
    if type(max_samples) is not int or max_samples < 1:
        raise ValueError("max_samples must be a positive integer")
    if split not in ("test", "train"):
        raise ValueError("split must be test or train")
    if type(progress_every) is not int or progress_every < 1:
        raise ValueError("progress_every must be a positive integer")
    if source_factories is not None and examples is not None:
        raise ValueError("Supply either examples or source_factories, not both")
    if device is None:
        device = next(model.parameters()).device
    training_questions = set(training_question_hashes)
    token_metrics, answer_metrics = Metrics(settings["threshold"]), Metrics(settings["threshold"])
    by_source = defaultdict(lambda: {"token": Metrics(settings["threshold"]), "answer": Metrics(settings["threshold"])})
    stats = StreamStats()
    rng = capture_rng_state()
    modes = [(module, module.training) for module in model.modules()]
    buffers = [(module, dict(module._buffers),
                {name: value.detach().clone() for name, value in module._buffers.items() if value is not None})
               for module in model.modules()]
    stream = None
    documents = skipped = truncated = duplicates = 0
    samples, seen = [], set()
    cancelled = False
    try:
        model.eval()
        stream = iter(examples) if examples is not None else get_dataset_iterator(split, seed=settings["seed"],
            test_fraction=settings["test_fraction"], shuffle_buffer=settings["shuffle_buffer"],
            max_samples=settings["max_train_samples"] if split == "train" else None,
            source_factories=source_factories, stats=stats)
        while documents < max_samples:
            if stop_requested is not None and stop_requested():
                cancelled = True
                break
            try:
                row = next(stream)
            except StopIteration:
                break
            partition, _ = group_partition(row, settings["seed"], settings["test_fraction"])
            if partition != split:
                label = "held-out" if split == "test" else "training"
                raise ValueError(f"Checkpoint evaluation received a row outside the {label} source-group split")
            if split == "test" and _question_key(row) in training_questions:
                skipped += 1
                continue
            identity = hashlib.sha256(json.dumps([row["dataset"], row.get("id"), row["question"], row["answer"]],
                                                 ensure_ascii=False).encode()).hexdigest()
            if identity in seen:
                duplicates += 1
                continue
            seen.add(identity)
            result = predict_record(model, tokenizer, row["question"], row["answer"], max_length=settings["max_length"],
                stride=settings["stride"], max_question_tokens=settings["max_question_tokens"],
                batch_size=settings["windows_per_forward"], device=device, threshold=settings["threshold"])
            gold = {}
            for window in encode_record(tokenizer, row, settings["max_length"], settings["stride"], settings["max_question_tokens"]):
                gold.update((key, label) for key, label in zip(window["token_keys"], window["token_labels"])
                            if key is not None and label != -100)
            probabilities, targets, confidences, ordinal = [], [], [], Counter()
            for token in result["token_scores"]:
                key = token["start"], token["end"], token["token_id"]
                lookup = (*key, ordinal[key])
                ordinal[key] += 1
                if lookup in gold:
                    probabilities.append(token["hallucination_score"])
                    targets.append(gold[lookup])
                    confidences.append(token["confidence"])
            token_metrics.update(probabilities, targets, confidences)
            source = by_source[row["dataset"]]
            source["token"].update(probabilities, targets, confidences)
            args = [result["answer_hallucination_score"]], [row["answer_label"]], [result["answer_confidence"]]
            answer_metrics.update(*args)
            source["answer"].update(*args)
            documents += 1
            samples.append({"dataset": row["dataset"], "id": str(row.get("id", identity))})
            truncated += int(result["question_truncated"])
            if verbose and documents % progress_every == 0:
                print(f"[TEST] {documents}/{max_samples}", flush=True)
    finally:
        try:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        finally:
            with torch.no_grad():
                for module, original, values in buffers:
                    module._buffers.clear()
                    module._buffers.update(original)
                    for name, value in values.items():
                        original[name].copy_(value)
            for module, mode in modes:
                module.training = mode
            restore_rng_state(rng)
    token_result, answer_result = token_metrics.result(), answer_metrics.result()
    answer_accuracy, token_accuracy = answer_result.get("accuracy"), token_result.get("accuracy")
    report = {"documents": documents, "token": token_metrics.result(), "answer": answer_metrics.result(),
        "requested_documents": max_samples, "shortfall": max_samples - documents,
        "status": "cancelled" if cancelled else ("complete" if documents == max_samples else
                                                  ("insufficient_samples" if documents else "empty")),
        "answer_accuracy": answer_accuracy,
        "answer_accuracy_percent": None if answer_accuracy is None else round(100 * answer_accuracy, 4),
        "token_accuracy": token_accuracy,
        "token_accuracy_percent": None if token_accuracy is None else round(100 * token_accuracy, 4),
        "primary_accuracy_kind": "mean_answer_correctness",
        "per_dataset": {name: {key: value.result() for key, value in group.items()} for name, group in by_source.items()},
        "question_truncated_documents": truncated, "excluded_training_question_duplicates": skipped,
        "excluded_repeated_examples": duplicates, "sample_ids": samples,
        "source_hash_split": True, "split": split,
        "data_fingerprint": settings.get("data_fingerprint"), "stream": stats.snapshot(),
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "risk_combiner": "mlp_calibrator" if getattr(model, "calibrators", None) is not None else "mean_heads",
        "confidence_kind": "uncalibrated_entropy_and_head_agreement"}
    return report


def evaluate(settings, *, checkpoint=None, source_factories=None):
    loaded, device = load_for_inference(settings, checkpoint)
    saved = loaded["settings"]
    fingerprint = stream_fingerprint("train", seed=saved["seed"], test_fraction=saved["test_fraction"],
        shuffle_buffer=saved["shuffle_buffer"], max_samples=saved["max_train_samples"])
    if fingerprint != saved["data_fingerprint"]:
        raise ValueError("Veri kaynakları veya akış protokolü checkpoint ile uyuşmuyor; aynı veri protokolünü içeren paketi kullanın.")
    evaluation_settings = dict(saved, threshold=settings["threshold"], windows_per_forward=settings["windows_per_forward"])
    report = evaluate_live(loaded["model"], loaded["tokenizer"], evaluation_settings, device=device,
        training_question_hashes=loaded["progress"].get("question_hashes", []), source_factories=source_factories,
        max_samples=settings["max_test_samples"], checkpoint=loaded["path"], verbose=True)
    if not report["documents"]:
        raise ValueError("Bağımsız test örneği bulunamadı.")
    write_json(Path(settings["output_dir"]) / "evaluation.json", report)
    print(f"[TEST] {report['documents']} örnek | pozitif sınıf: halüsinasyon (1)", flush=True)
    print("[CEVAP] " + format_classification_metrics(report["answer"]), flush=True)
    print("[TOKEN] " + format_classification_metrics(report["token"]), flush=True)
    return report


def score(settings, question, answer, *, checkpoint=None):
    loaded, device = load_for_inference(settings, checkpoint)
    saved = loaded["settings"]
    return predict_record(loaded["model"], loaded["tokenizer"], question, answer, max_length=saved["max_length"],
        stride=saved["stride"], max_question_tokens=saved["max_question_tokens"], batch_size=settings["windows_per_forward"],
        device=device, threshold=settings["threshold"])
