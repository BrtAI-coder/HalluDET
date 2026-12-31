"""Streaming, bounded-memory binary score metrics."""
import math
import numpy as np


CLASSIFICATION_METRICS = (("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                          ("Specificity", "specificity"), ("F1 Score", "f1"))


def format_classification_metrics(metrics):
    """Render the five binary metrics on 0–1; undefined ratios are explicit."""
    undefined = set(metrics.get("undefined_metrics", []))
    return " | ".join(f"{label}=" + ("N/A" if key in undefined or metrics.get(key) is None
                                    else f"{metrics[key]:.4f}")
                      for label, key in CLASSIFICATION_METRICS)


class Metrics:
    """Bounded-memory probability metrics, with explicitly histogram-approximated AUC."""
    def __init__(self, threshold=.5, bins=4096):
        self.threshold, self.bins = threshold, bins
        self.confusion = np.zeros(4, dtype=np.int64)  # tn,fp,fn,tp
        self.hist_positive = np.zeros(bins, dtype=np.int64)
        self.hist_negative = np.zeros(bins, dtype=np.int64)
        self.count = 0
        self.brier = self.log_loss = self.confidence_sum = 0.
        self.confidence_bins = np.zeros((20, 3), dtype=np.float64)

    def update(self, probabilities, targets, confidence):
        p, y, c = (np.asarray(value, dtype=np.float64) for value in (probabilities, targets, confidence))
        if not len(p):
            return
        if p.shape != y.shape or p.shape != c.shape or any(not np.isfinite(v).all() for v in (p, y, c)):
            raise ValueError("Metrik girdileri sonlu ve aynı boyutta olmalı.")
        if any(((v < 0) | (v > 1)).any() for v in (p, y, c)):
            raise ValueError("Skorlar/etiketler 0–1 aralığında olmalı.")
        hard, predicted = y >= .5, p >= self.threshold
        self.confusion += np.bincount(2 * hard.astype(int) + predicted.astype(int), minlength=4)
        bucket = np.minimum((p * self.bins).astype(int), self.bins - 1)
        self.hist_positive += np.bincount(bucket[hard], minlength=self.bins)
        self.hist_negative += np.bincount(bucket[~hard], minlength=self.bins)
        self.count += len(p)
        self.brier += np.square(p - y).sum()
        clipped = p.clip(1e-7, 1 - 1e-7)
        self.log_loss += (-y * np.log(clipped) - (1 - y) * np.log1p(-clipped)).sum()
        self.confidence_sum += c.sum()
        cb = np.minimum((c * 20).astype(int), 19)
        for i in range(20):
            selected = cb == i
            self.confidence_bins[i] += [selected.sum(), c[selected].sum(), (hard[selected] == predicted[selected]).sum()]

    def result(self):
        if not self.count:
            return {"samples": 0, **{key: None for _, key in CLASSIFICATION_METRICS},
                    "undefined_metrics": [key for _, key in CLASSIFICATION_METRICS],
                    "confusion_matrix": dict(tn=0, fp=0, fn=0, tp=0)}
        tn, fp, fn, tp = self.confusion.tolist()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        specificity = tn / (tn + fp) if tn + fp else None
        undefined = [name for name, denominator in (("precision", tp + fp), ("recall", tp + fn),
                     ("specificity", tn + fp), ("f1", 2 * tp + fp + fn)) if denominator == 0]
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        negative_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
        positive_count, negative_count = int(self.hist_positive.sum()), int(self.hist_negative.sum())
        auc = None
        if positive_count and negative_count:
            below = self.hist_negative.cumsum() - self.hist_negative
            auc = float(np.dot(self.hist_positive, below + .5 * self.hist_negative) / (positive_count * negative_count))
        recalls = ([recall] if tp + fn else []) + ([tn / (tn + fp)] if tn + fp else [])
        return {"samples": self.count, "accuracy": (tn + tp) / self.count, "precision": precision,
                "recall": recall, "f1": f1, "macro_f1": (f1 + negative_f1) / 2,
                "specificity": specificity, "undefined_metrics": undefined,
                "positive_class": "hallucination_risk_1", "negative_class": "no_hallucination_risk_0",
                "balanced_accuracy": sum(recalls) / len(recalls),
                "overall_score": round(50 * (f1 + negative_f1), 2), "auc": auc,
                "auc_histogram_bins": self.bins, "brier_against_soft_targets": float(self.brier / self.count),
                "log_loss_against_soft_targets": float(self.log_loss / self.count),
                "mean_confidence": float(self.confidence_sum / self.count),
                "confidence_correctness_gap": float(sum(abs(row[1] - row[2]) for row in self.confidence_bins) / self.count),
                "confusion_matrix": dict(tn=tn, fp=fp, fn=fn, tp=tp)}

