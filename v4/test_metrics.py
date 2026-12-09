"""Requested detailed metrics have independent denominators and clear output."""
import pytest

from halludet.metrics import Metrics, format_classification_metrics


def test_five_metrics_match_a_known_confusion_matrix():
    metrics = Metrics()
    # TN=40, FP=10, FN=20, TP=30
    metrics.update([.1] * 40 + [.9] * 10 + [.1] * 20 + [.9] * 30,
                   [0] * 50 + [1] * 50, [.8] * 100)
    result = metrics.result()
    assert result["accuracy"] == .7
    assert result["precision"] == .75
    assert result["recall"] == .6
    assert result["specificity"] == .8
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["confusion_matrix"] == {"tn": 40, "fp": 10, "fn": 20, "tp": 30}
    assert format_classification_metrics(result) == (
        "Accuracy=0.7000 | Precision=0.7500 | Recall=0.6000 | Specificity=0.8000 | F1 Score=0.6667")


@pytest.mark.parametrize("labels,predictions,undefined", [
    ([1, 1], [.9, .9], {"specificity"}),
    ([0, 0], [.1, .1], {"precision", "recall", "f1"}),
    ([0, 1], [.1, .1], {"precision"}),
])
def test_missing_class_denominators_are_reported_as_not_available(labels, predictions, undefined):
    metrics = Metrics()
    metrics.update(predictions, labels, [.5] * len(labels))
    result = metrics.result()
    assert set(result["undefined_metrics"]) == undefined
    assert format_classification_metrics(result).count("N/A") == len(undefined)


def test_empty_metrics_do_not_produce_fabricated_scores():
    result = Metrics().result()
    assert result["samples"] == 0
    assert format_classification_metrics(result).count("N/A") == 5


def test_custom_threshold_and_short_cohort_use_actual_sample_counts():
    metrics = Metrics(threshold=.7)
    metrics.update([.6, .8, .2], [0, 1, 1], [.5] * 3)
    result = metrics.result()
    assert result["samples"] == 3
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["precision"] == 1
    assert result["recall"] == .5
    assert result["specificity"] == 1
    assert result["f1"] == pytest.approx(2 / 3)
