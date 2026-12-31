"""Read held-out source groups online and preserve the four-score inference API."""
from collections import Counter, defaultdict
from pathlib import Path

from .checkpoints import load_training_checkpoint
from .data import get_dataset_iterator, StreamStats, stream_fingerprint
from .metrics import Metrics
from .model import predict_record, encode_record
from .trainer import runtime, _question_key
from .utils import write_json


def load_for_inference(settings, checkpoint=None):
    device = runtime(settings)[0]
    path = checkpoint if checkpoint is not None else Path(settings["output_dir"]) / "checkpoints"
    loaded = load_training_checkpoint(path, device=device)
    loaded["training_state"].pop("optimizer", None)
    loaded["model"].eval()
    return loaded, device


def evaluate(settings, *, checkpoint=None, source_factories=None):
    loaded, device = load_for_inference(settings, checkpoint)
    model, tokenizer, saved = loaded["model"], loaded["tokenizer"], loaded["settings"]
    fingerprint = stream_fingerprint("train", seed=saved["seed"], test_fraction=saved["test_fraction"],
        shuffle_buffer=saved["shuffle_buffer"], max_samples=saved["max_train_samples"])
    if fingerprint != saved["data_fingerprint"]:
        raise ValueError("Veri kaynakları veya akış protokolü checkpoint ile uyuşmuyor; aynı veri protokolünü içeren paketi kullanın.")
    training_questions = set(loaded["progress"].get("question_hashes", []))
    token_metrics, answer_metrics = Metrics(settings["threshold"]), Metrics(settings["threshold"])
    by_source = defaultdict(lambda: {"token": Metrics(settings["threshold"]), "answer": Metrics(settings["threshold"])})
    stats = StreamStats()
    stream = get_dataset_iterator("test", seed=saved["seed"], test_fraction=saved["test_fraction"],
        shuffle_buffer=saved["shuffle_buffer"], source_factories=source_factories, stats=stats)
    documents = skipped = truncated = 0
    try:
        for row in stream:
            if _question_key(row) in training_questions:
                skipped += 1
                continue
            result = predict_record(model, tokenizer, row["question"], row["answer"], max_length=saved["max_length"],
                stride=saved["stride"], max_question_tokens=saved["max_question_tokens"],
                batch_size=settings["windows_per_forward"], device=device, threshold=settings["threshold"])
            gold = {}
            for window in encode_record(tokenizer, row, saved["max_length"], saved["stride"], saved["max_question_tokens"]):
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
            truncated += int(result["question_truncated"])
            if documents % 10 == 0:
                print(f"[TEST] {documents}/{settings['max_test_samples']}", flush=True)
            if documents >= settings["max_test_samples"]:
                break
    finally:
        stream.close()
    if not documents:
        raise ValueError("Bağımsız test örneği bulunamadı.")
    report = {"documents": documents, "token": token_metrics.result(), "answer": answer_metrics.result(),
        "per_dataset": {name: {key: value.result() for key, value in group.items()} for name, group in by_source.items()},
        "question_truncated_documents": truncated, "excluded_training_question_duplicates": skipped,
        "source_hash_split": True, "data_fingerprint": saved["data_fingerprint"], "stream": stats.snapshot(),
        "checkpoint": str(loaded["path"]), "confidence_kind": "uncalibrated_entropy_and_head_agreement"}
    write_json(Path(settings["output_dir"]) / "evaluation.json", report)
    print(f"[TEST] token={report['token'].get('overall_score')} | cevap={report['answer'].get('overall_score')}")
    return report


def score(settings, question, answer, *, checkpoint=None):
    loaded, device = load_for_inference(settings, checkpoint)
    saved = loaded["settings"]
    return predict_record(loaded["model"], loaded["tokenizer"], question, answer, max_length=saved["max_length"],
        stride=saved["stride"], max_question_tokens=saved["max_question_tokens"], batch_size=settings["windows_per_forward"],
        device=device, threshold=settings["threshold"])
