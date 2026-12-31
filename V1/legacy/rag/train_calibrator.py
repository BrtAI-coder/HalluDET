"""Fit the RAG MLP from frozen inference features, without updating HalluDET/NLI.

Feature rows: id, group_id, features (FEATURE_NAMES order), label. Runtime
iterables are kept in memory and never written as local corpus files. Explicit
JSONL inputs remain supported. Use genuinely held-out validation groups;
test/calibration data must not enter this command.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .calibrator import (EvidenceCalibrator, FEATURE_NAMES, LABELS, save_calibrator, validate_features,
                         upstream_provenance)


def _validated_row(row, *, split, identities):
    if not isinstance(row, dict):
        raise ValueError("Row must be an object")
    for name in ("id", "group_id"):
        if not isinstance(row.get(name), str) or not row[name].strip():
            raise ValueError(f"{name} must be a nonempty string")
    if row["id"] in identities:
        raise ValueError("Duplicate feature row id")
    if row.get("split", split) != split:
        raise ValueError(f"Expected split {split}")
    if row.get("feature_names", list(FEATURE_NAMES)) != list(FEATURE_NAMES):
        raise ValueError("Feature order differs from FEATURE_NAMES")
    if row.get("label") not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    # Retain feature and split metadata only, never upstream question/evidence text.
    result = {name: row[name] for name in ("id", "group_id", "label")}
    result["features"] = validate_features(row.get("features"))
    allowed = row.get("allowed_labels", [row["label"]])
    if (not isinstance(allowed, list) or not allowed or any(label not in LABELS for label in allowed)
            or len(set(allowed)) != len(allowed) or row["label"] not in allowed):
        raise ValueError("allowed_labels must be a unique nonempty label subset containing label")
    result["allowed_labels"] = list(allowed)
    weight = row.get("weight", 1.)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("weight must be finite and in [0,1]")
    result["weight"] = float(weight)
    if "provenance" in row:
        upstream_provenance(row["provenance"])
        for name in ("question_sha256", "answer_sha256"):
            digest = row["provenance"].get(name)
            if digest is not None and (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError(f"{name} must be a lowercase SHA256 digest")
        result["provenance"] = row["provenance"]
    identities.add(row["id"])
    return result


def _collect_feature_rows(iterable, *, split):
    rows, identities = [], set()
    for index, row in enumerate(iterable, 1):
        try:
            rows.append(_validated_row(row, split=split, identities=identities))
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"{split} feature stream row {index}: {error}") from error
    if not rows:
        raise ValueError(f"{split} feature stream: No feature rows")
    return rows


def read_feature_rows(path, *, split):
    rows, identities = [], set()
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(_validated_row(json.loads(line), split=split, identities=identities))
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error
    if not rows:
        raise ValueError(f"{path}: No feature rows")
    return rows


def validate_partitions(train, validation):
    for field in ("id", "group_id"):
        overlap = {row[field] for row in train} & {row[field] for row in validation}
        if overlap:
            raise ValueError(f"Training/validation {field} overlap: {sorted(overlap)[:3]}")
    for field in ("question_sha256", "answer_sha256"):
        training = {row.get("provenance", {}).get(field) for row in train} - {None}
        held_out = {row.get("provenance", {}).get(field) for row in validation} - {None}
        if training & held_out:
            raise ValueError(f"Training/validation {field} overlap")
    if {label for row in train if row.get("weight", 1.) > 0 for label in row.get("allowed_labels", [row["label"]])} != set(LABELS):
        raise ValueError("Training data must contain support, contradiction and unknown")


def validate_upstream_rows(rows):
    configurations = [upstream_provenance(row.get("provenance", {})) for row in rows]
    if not any(configurations):
        return None
    expected = next(config for config in configurations if config)
    if any(config != expected for config in configurations):
        raise ValueError("Train/validation rows use mismatched upstream feature provenance")
    return expected


def _tensors(rows):
    return torch.tensor([row["features"] for row in rows], dtype=torch.float32), torch.tensor(
        [LABELS.index(row["label"]) for row in rows], dtype=torch.long)


def supervision_tensors(rows):
    return (torch.tensor([[label in row.get("allowed_labels", [row["label"]]) for label in LABELS] for row in rows], dtype=torch.bool),
            torch.tensor([row.get("weight", 1.) for row in rows], dtype=torch.float32))


def partial_label_loss(logits, allowed, weights=None):
    """Marginal likelihood: an unsupported annotation does not invent its subtype."""
    losses = -torch.logsumexp(F.log_softmax(logits, -1).masked_fill(~allowed, -torch.inf), -1)
    if weights is None:
        return losses.mean()
    return (losses * weights).sum() / weights.sum().clamp_min(1e-12)


@torch.inference_mode()
def _evaluate(model, features, targets, *, allowed=None, weights=None):
    model.eval()
    logits = model(features)
    predictions = logits.argmax(-1)
    if allowed is None:
        allowed = F.one_hot(targets, len(LABELS)).bool()
    if weights is None:
        weights = torch.ones(len(targets))
    known = (allowed.sum(-1) == 1) & (weights > 0)
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for target, prediction in zip(targets[known].tolist(), predictions[known].tolist()):
        matrix[target][prediction] += 1
    f1s = []
    for index in range(len(LABELS)):
        tp = matrix[index][index]
        fp = sum(row[index] for row in matrix) - tp
        fn = sum(matrix[index]) - tp
        denominator = 2 * tp + fp + fn
        f1s.append(2 * tp / denominator if denominator else 0.)
    return {"cross_entropy": partial_label_loss(logits, allowed, weights).item(),
            "loss_kind": "partial_label_marginal_nll",
            "accuracy": (predictions[known] == targets[known]).float().mean().item() if known.any() else None,
            "macro_f1": sum(f1s) / len(LABELS) if known.any() else None, "confusion_matrix": matrix,
            "labels": list(LABELS), "samples": len(targets), "fully_labeled_samples": int(known.sum()),
            "partial_labeled_samples": int(((allowed.sum(-1) > 1) & (weights > 0)).sum()),
            "allowed_set_accuracy": allowed[torch.arange(len(targets)), predictions][weights > 0].float().mean().item()
                if (weights > 0).any() else None}


def _validate_training_options(*, epochs, learning_rate, batch_size, seed):
    for name, value in (("epochs", epochs), ("batch_size", batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("learning_rate must be finite and positive")


def _train_rows(train, validation, output, *, epochs, learning_rate, batch_size, seed, input_metadata):
    validate_partitions(train, validation)
    provenance = validate_upstream_rows(train + validation)
    x_train, y_train = _tensors(train)
    x_validation, y_validation = _tensors(validation)
    allowed_train, weights_train = supervision_tensors(train)
    allowed_validation, weights_validation = supervision_tensors(validation)
    if weights_train.sum() <= 0 or weights_validation.sum() <= 0:
        raise ValueError("Training and validation need positive supervised weight")
    # Only the small MLP is allocated; no encoder/NLI models are imported here.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = EvidenceCalibrator()
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        best_loss, best_state, best_epoch = math.inf, None, None
        history = []
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(train))
            loss_sum = 0.
            for start in range(0, len(order), batch_size):
                selected = order[start:start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = partial_label_loss(model(x_train[selected]), allowed_train[selected], weights_train[selected])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite calibrator training loss")
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(selected)
            metrics = _evaluate(model, x_validation, y_validation, allowed=allowed_validation, weights=weights_validation)
            history.append({"epoch": epoch + 1, "train_loss": loss_sum / len(train),
                            "validation_loss": metrics["cross_entropy"]})
            if metrics["cross_entropy"] < best_loss:
                best_loss, best_epoch = metrics["cross_entropy"], epoch + 1
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        model.trained = True
        report = {"format": "halludet-rag-mlp-training-v1", "feature_names": list(FEATURE_NAMES),
                  "labels": list(LABELS), "epochs": epochs, "best_epoch": best_epoch,
                  "seed": seed, "learning_rate": learning_rate, "batch_size": batch_size,
                  "train_samples": len(train), "validation": _evaluate(model, x_validation, y_validation, allowed=allowed_validation, weights=weights_validation),
                  "supervision": {"partial_train": int((allowed_train.sum(-1) > 1).sum()),
                                  "positive_weight_train": int((weights_train > 0).sum()),
                                  "loss": "negative_log_probability_of_allowed_label_set"},
                  "history": history, "frozen_upstream": True,
                  "upstream_provenance": provenance,
                  **input_metadata,
                  "probability_kind": "softmax_not_independently_probability_calibrated"}
        model.metadata = {key: value for key, value in report.items() if key != "history"}
        save_calibrator(model, output)
    report_path = Path(str(output) + ".report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return report


def _feature_digest(rows):
    digest = hashlib.sha256()
    for row in rows:
        # Hash features and class targets only; never persist the input rows.
        digest.update(json.dumps([row["features"], row["label"], row.get("allowed_labels"), row.get("weight", 1.)], separators=(",", ":"),
                                 allow_nan=False).encode("utf-8") + b"\n")
    return digest.hexdigest()


def train_calibrator_rows(train_rows, validation_rows, output, *, epochs=50, learning_rate=.001,
                          batch_size=64, seed=2026):
    """Consume runtime row iterables once; save only trained model and report.

    There is no implicit sample cap. The caller controls selection (including
    optional first-N selection) before supplying the iterables. Features remain
    in RAM for randomized epochs and leakage validation; no corpus cache or
    temporary JSONL is created.
    """
    _validate_training_options(epochs=epochs, learning_rate=learning_rate, batch_size=batch_size, seed=seed)
    train = _collect_feature_rows(train_rows, split="train")
    validation = _collect_feature_rows(validation_rows, split="validation")
    return _train_rows(train, validation, output, epochs=epochs, learning_rate=learning_rate,
        batch_size=batch_size, seed=seed, input_metadata={"input_kind": "in_memory_stream",
            "train_feature_sha256": _feature_digest(train),
            "validation_feature_sha256": _feature_digest(validation)})


def evaluate_calibrator_rows(model, iterable, *, split="test"):
    """Evaluate a sealed partition without updating any model weights."""
    if split not in ("test", "validation"):
        raise ValueError("Evaluation split must be test or validation")
    rows = _collect_feature_rows(iterable, split=split)
    features, targets = _tensors(rows)
    allowed, weights = supervision_tensors(rows)
    metrics = _evaluate(model, features, targets, allowed=allowed, weights=weights)
    metrics["split"] = split
    metrics["feature_sha256"] = _feature_digest(rows)
    return metrics


def train_calibrator(train_path, validation_path, output, *, epochs=50, learning_rate=.001,
                     batch_size=64, seed=2026):
    """Backward-compatible explicit file input using the shared in-memory trainer."""
    _validate_training_options(epochs=epochs, learning_rate=learning_rate, batch_size=batch_size, seed=seed)
    train = read_feature_rows(train_path, split="train")
    validation = read_feature_rows(validation_path, split="validation")
    return _train_rows(train, validation, output, epochs=epochs, learning_rate=learning_rate,
        batch_size=batch_size, seed=seed, input_metadata={"input_kind": "feature_files",
            "train_sha256": hashlib.sha256(Path(train_path).read_bytes()).hexdigest(),
            "validation_sha256": hashlib.sha256(Path(validation_path).read_bytes()).hexdigest()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True, help="Trained model .pt path")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    report = train_calibrator(args.train, args.validation, args.output, epochs=args.epochs,
        learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed)
    print(json.dumps({"model": str(Path(args.output).resolve()), "validation": report["validation"]},
                     indent=2, ensure_ascii=True))
    return report


if __name__ == "__main__":
    main()
