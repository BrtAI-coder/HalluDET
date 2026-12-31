"""Per-step loss records and bounded held-out evaluation for each checkpoint."""
import copy
import hashlib
import json
from pathlib import Path

from .checkpoints import capture_rng_state, restore_rng_state
from .data import get_dataset_iterator, group_partition, StreamStats, stream_fingerprint
from .utils import write_json
from .metrics import format_classification_metrics


def append_record(path, record):
    """Append a small JSON line; a checkpoint remains usable if a log fails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def question_key(row):
    return hashlib.sha256(" ".join(row["question"].casefold().split()).encode()).hexdigest()


def record_key(row):
    return hashlib.sha256(json.dumps([row["dataset"], row["id"], row["question"], row["answer"]],
                                    ensure_ascii=False).encode()).hexdigest()


class CheckpointMonitor:
    """Keep only a bounded test cohort, refilling when train duplicates arise."""
    def __init__(self, settings, *, source_factories=None):
        self.settings = settings
        self.output = Path(settings["output_dir"])
        self.requested = settings["checkpoint_test_samples"]
        self.factories = source_factories
        self.path = self.output / "checkpoint_test_examples.json"
        self.fingerprint = stream_fingerprint("test", seed=settings["seed"],
            test_fraction=settings["test_fraction"], shuffle_buffer=settings["shuffle_buffer"])
        self.examples, self.exhausted = [], False
        self.previous_key, self.previous_report = None, None
        if self.path.is_file():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                rows = saved["examples"]
                if (saved["fingerprint"] != self.fingerprint or saved["requested"] != self.requested
                        or not isinstance(rows, list) or len(rows) > self.requested):
                    raise ValueError("Test cohort definition changed")
                for row in rows:
                    record_key(row)
                    if group_partition(row, settings["seed"], settings["test_fraction"])[0] != "test":
                        raise ValueError("A cached row is not held out")
                self.examples, self.exhausted = rows, bool(saved.get("exhausted"))
            except (OSError, ValueError, KeyError, TypeError):
                print("[TEST] Eski/geçersiz küçük test önbelleği yeniden oluşturulacak.", flush=True)

    def _cohort(self, training_questions, stop_requested):
        self.examples = [row for row in self.examples if question_key(row) not in training_questions]
        known = {record_key(row) for row in self.examples}
        stats = StreamStats()
        if len(self.examples) < self.requested and not self.exhausted and not stop_requested():
            print(f"[CHECKPOINT TEST] Test kümesinden {self.requested} örnek hazırlanıyor.", flush=True)
            stream = get_dataset_iterator("test", seed=self.settings["seed"],
                test_fraction=self.settings["test_fraction"], shuffle_buffer=self.settings["shuffle_buffer"],
                source_factories=self.factories, stats=stats)
            ended = True
            try:
                for row in stream:
                    if stop_requested():
                        ended = False
                        break
                    key = record_key(row)
                    if key in known or question_key(row) in training_questions:
                        continue
                    self.examples.append(row)
                    known.add(key)
                    if len(self.examples) >= self.requested:
                        ended = False
                        break
                self.exhausted = ended
            finally:
                stream.close()
        write_json(self.path, {"fingerprint": self.fingerprint, "requested": self.requested,
                              "examples": self.examples, "exhausted": self.exhausted})
        return stats.snapshot()

    def evaluate(self, model, tokenizer, progress, training_questions, checkpoint, *, stop_requested=lambda: False,
                 skip_reason=None):
        """Save the report next to the already committed model, never replace it."""
        from .evaluation import evaluate_live
        checkpoint = Path(checkpoint)
        state = capture_rng_state()
        key = (progress["total_optimizer_steps"], progress.get("skipped_optimizer_steps", 0), progress["total_examples"])
        try:
            if skip_reason is not None or stop_requested():
                report = {"status": "skipped" if skip_reason is not None else "cancelled",
                          "reason_code": "training_error" if skip_reason is not None else "user_interrupt",
                          "documents": 0, "requested_documents": self.requested,
                          "shortfall": self.requested,
                          "answer_accuracy": None, "answer_accuracy_percent": None,
                          "reason": skip_reason or "Training interruption requested"}
            elif key == self.previous_key and self.previous_report is not None:
                report = copy.deepcopy(self.previous_report)
                report["reused_identical_model_result"] = True
            else:
                stats = self._cohort(training_questions, stop_requested)
                report = evaluate_live(model, tokenizer, self.settings,
                    training_question_hashes=training_questions, examples=self.examples,
                    max_samples=self.requested, stop_requested=stop_requested, checkpoint=checkpoint, verbose=True)
                report["cohort_fetch_stats"] = stats
                if report["status"] not in ("cancelled", "error"):
                    self.previous_key, self.previous_report = key, copy.deepcopy(report)
        except Exception as exc:
            report = {"status": "error", "documents": 0, "requested_documents": self.requested,
                      "shortfall": self.requested,
                      "answer_accuracy": None, "answer_accuracy_percent": None,
                      "error": f"{type(exc).__name__}: {exc}"}
        finally:
            restore_rng_state(state)
        report.update(checkpoint=str(checkpoint), optimizer_steps=progress["total_optimizer_steps"],
                      total_examples=progress["total_examples"])
        write_json(checkpoint / "evaluation.json", report)
        append_record(self.output / "checkpoint_history.jsonl", report)
        accuracy = report.get("answer_accuracy_percent")
        if accuracy is not None:
            print(f"[CHECKPOINT TEST] {report['documents']}/{self.requested} örnek | "
                  f"durum={report['status']} | pozitif sınıf: halüsinasyon (1)", flush=True)
            print("[CEVAP] " + format_classification_metrics(report.get("answer", {})), flush=True)
            print("[TOKEN] " + format_classification_metrics(report.get("token", {})), flush=True)
        else:
            print(f"[CHECKPOINT TEST] skor yok | durum={report['status']} | "
                  f"{report.get('error', report.get('reason', 'Bağımsız test örneği bulunamadı'))}", flush=True)
        return report
