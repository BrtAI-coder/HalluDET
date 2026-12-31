"""Versioned evidence feature vector and trainable three-class combiner.

Retrieval similarity is a relevance feature, never a truth label. Missing
HalluDET/reliability values are zero-filled and carry explicit masks. Counts
are capped at ten and divided by ten. No model is used before fitting/loading.
"""
from collections import Counter
import math
from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn


LABELS = ("support", "contradiction", "unknown")
FEATURE_NAMES = tuple(f"head_{i}" for i in range(5)) + (
    "nli_support", "nli_contradiction", "nli_unknown", "retrieval_score",
    "evidence_count", "independent_sources", "source_reliability",
    "evidence_agreement", "halludet_present", "reliability_present", "evidence_present",
)
FORMAT = "halludet-rag-calibrator-v1"
FEATURE_CONTRACT = "evidence-relative-v2"
UPSTREAM_FIELDS = ("feature_contract", "numeric_rule_version", "nli_model", "nli_revision", "nli_resolved_revision", "search", "retriever",
                   "retriever_model", "retriever_revision", "reranker", "reranker_model", "reranker_revision",
                   "halludet_signature", "pipeline_config", "query_generator", "upstream_signature")


def _probability(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite probability")
    return float(value)


def validate_features(values):
    if not isinstance(values, (list, tuple)) or len(values) != len(FEATURE_NAMES):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} features in FEATURE_NAMES order")
    return [_probability(value, name) for name, value in zip(FEATURE_NAMES, values)]


def build_features(head_probabilities=None, nli_probabilities=None, evidence=()):
    """Return 16 bounded features; evidence entries are retrieved text chunks.

    Per-source votes count once for agreement, to limit duplicated page/chunk
    influence. Source identity is a supplied independence_id or URL host;
    URL hosts are only an approximation to editorial independence.
    """
    heads = [0.] * 5 if head_probabilities is None else list(head_probabilities)
    if len(heads) != 5:
        raise ValueError("HalluDET must supply exactly five head probabilities")
    heads = [_probability(value, "head") for value in heads]
    nli = nli_probabilities if nli_probabilities is not None else dict(zip(LABELS, (0., 0., 1.)))
    scores = [_probability(nli[label], "nli_" + label) for label in LABELS]
    if not math.isclose(sum(scores), 1., abs_tol=1e-4):
        raise ValueError("NLI probabilities must sum to one")
    evidence = list(evidence)
    retrieval, reliability, sources, source_votes = [], [], set(), {}
    for item in evidence:
        retrieval.append(_probability(item.get("retrieval_score", 0.), "retrieval_score"))
        if item.get("source_reliability") is not None:
            reliability.append(_probability(item["source_reliability"], "source_reliability"))
        source = item.get("independence_id") or urlparse(item.get("url", "")).hostname
        if source:
            sources.add(source)
        if item.get("nli") is not None:
            pair = {label: _probability(item["nli"][label], "evidence_nli") for label in LABELS}
            if not math.isclose(sum(pair.values()), 1., abs_tol=1e-4):
                raise ValueError("Evidence NLI probabilities must sum to one")
            key = source or "unattributed"
            if key not in source_votes or max(pair.values()) > source_votes[key][1]:
                source_votes[key] = max(pair, key=pair.get), max(pair.values())
    votes = Counter(label for label, _ in source_votes.values())
    agreement = max(votes.values(), default=0) / max(len(source_votes), 1)
    values = heads + scores + [
        max(retrieval, default=0.), min(len(evidence), 10) / 10., min(len(sources), 10) / 10.,
        sum(reliability) / len(reliability) if reliability else 0., agreement,
        float(head_probabilities is not None), float(bool(reliability)), float(bool(evidence)),
    ]
    return validate_features(values)


class EvidenceCalibrator(nn.Module):
    """The PDF's 16 -> 128 -> 64 -> 3 network (10,627 parameters)."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(16, 128), nn.GELU(), nn.Dropout(.1),
                                     nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 3))
        self.trained = False
        self.metadata = {}

    def forward(self, features):
        return self.network(features)

    @torch.inference_mode()
    def predict(self, features):
        if not self.trained:
            raise ValueError("Calibrator is untrained; fit or load a trained checkpoint first")
        values = validate_features(features)
        device = next(self.parameters()).device
        self.eval()
        probabilities = self(torch.tensor(values, dtype=torch.float32, device=device)).softmax(-1).cpu().tolist()
        return dict(zip(LABELS, probabilities))


def save_calibrator(model, path, *, metadata=None):
    if not model.trained:
        raise ValueError("Cannot save an untrained calibrator")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": FORMAT, "feature_names": list(FEATURE_NAMES), "labels": list(LABELS),
                "trained": True, "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                "metadata": metadata or model.metadata}, path)


def load_calibrator(path, *, device="cpu"):
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    if (not isinstance(data, dict) or data.get("format") != FORMAT
            or data.get("feature_names") != list(FEATURE_NAMES) or data.get("labels") != list(LABELS)
            or data.get("trained") is not True):
        raise ValueError("Calibrator checkpoint format, feature order or label order is incompatible")
    model = EvidenceCalibrator()
    model.load_state_dict(data["state_dict"], strict=True)
    model.trained, model.metadata = True, data.get("metadata", {})
    return model.to(device).eval()


def upstream_provenance(provenance):
    """Select feature-producing configuration, excluding row and evidence IDs."""
    if not isinstance(provenance, dict):
        raise ValueError("Feature provenance must be an object")
    return {name: provenance[name] for name in UPSTREAM_FIELDS if name in provenance}


def calibrator_compatibility(model, provenance):
    """Compare tensor semantics separately from evidence collection provenance.

    V2 permits a snapshot-trained combiner to consume live evidence features
    from the same scoring stack. This is software compatibility, not evidence
    that the model is calibrated or accurate under the new search distribution.
    Older checkpoints retain the original strict comparison.
    """
    expected = model.metadata.get("upstream_provenance")
    if expected is None:
        return {"compatible": None, "verified": False, "feature_contract": None,
                "distribution_shift": None, "empirical_validation_required": True,
                "reason": "checkpoint_has_no_upstream_provenance", "mismatches": []}
    actual = upstream_provenance(provenance)
    expected = dict(expected)
    contract = expected.get("feature_contract")
    collection_fields = set()
    if contract is None and actual.get("feature_contract") == FEATURE_CONTRACT:
        # New callers can still use an old checkpoint under its old strict
        # collection contract; adding the version marker alone changes no
        # tensors and does not grant the old model a live-search exemption.
        actual.pop("feature_contract")
    if contract == FEATURE_CONTRACT:
        collection_fields.add("search")
        # A branch/tag spelling is not a weight change when both resolve to
        # the same immutable model commit.
        resolved = expected.get("nli_resolved_revision")
        if resolved and resolved == actual.get("nli_resolved_revision"):
            collection_fields.add("nli_revision")
    names = set(expected) | set(actual)
    changed = sorted(name for name in names - collection_fields
                     if name not in expected or name not in actual or expected[name] != actual[name])
    if contract not in (None, FEATURE_CONTRACT):
        changed = sorted(set(changed) | {"feature_contract"})
    search_changed = expected.get("search") != actual.get("search")
    return {"compatible": not changed, "verified": not changed,
            "feature_contract": contract, "distribution_shift": search_changed,
            "empirical_validation_required": bool(search_changed), "mismatches": changed,
            "training_search": expected.get("search"), "inference_search": actual.get("search"),
            "reason": "scoring_stack_mismatch" if changed else
                      "same_features_new_evidence_collection" if search_changed else "same_scoring_stack"}


def validate_calibrator_provenance(model, provenance):
    """Return whether provenance is verified; reject incompatible feature stacks."""
    report = calibrator_compatibility(model, provenance)
    if report["compatible"] is False:
        raise ValueError("Calibrator upstream provenance mismatch: " + ", ".join(report["mismatches"]))
    return report["verified"]
