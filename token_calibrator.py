"""Token-level linear probes with optional entity span loss.

Independent implementation inspired by Obeso et al., arXiv:2509.03531v2.
The language model stays frozen. Unannotated tokens are not negative labels.
"""
import csv
import hashlib
import json
import math
import random
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from detector_support import GENERATION_FIELDS, atomic_write_json, probability_metrics, read_training_csv, split_validation, training_partition, source_group_key, pooled_hidden_space

# Built-in defaults, not a limit on learned scalar features.
TOKEN_FEATURES = ("nll", "entropy", "entropy_normalized", "selected_probability",
                  "top1_probability", "margin", "gini", "surprise_excess")


RESERVED_FEATURE_NAMES = frozenset({
    "label", "labels", "target", "ground_truth", "is_hallucination", "hallucinated",
    "correct", "is_correct", "prediction", "predicted_label", "probability",
    "hallucination_score", "hallucination_percent", "token_id", "index", "row_id",
    "sample_id", "model", "model_revision", "token_hidden_layer", "annotations_complete",
    "tokenizer_id", "tokenizer_revision", "model_id", "context", "char_spans", "__dataset_format", "source_split", "target_kind",
    "answer_hallucination_score", "hallucination_probability", "dataset", "split", "source_id", "source_ds", "group_id", "language", "task_type",
})


def valid_feature_name(name):
    return (isinstance(name, str) and bool(name) and name == name.strip()
            and name.rsplit(":", 1)[-1].lower() not in RESERVED_FEATURE_NAMES
            and not name.startswith("hidden_state"))


def validate_features(features):
    if not isinstance(features, dict):
        raise ValueError("Token features bir nesne olmalı.")
    for name, value in features.items():
        if not valid_feature_name(name):
            raise ValueError(f"Geçersiz/etiket veya metadata içeren sinyal adı: {name!r}")
        if value is not None and not finite_number(value):
            raise ValueError(f"Token sinyali {name!r} sonlu sayı veya null olmalı.")


def enrich_token_records(records, context_features=None, extra_features=None):
    """Keep local signals and share answer signals under an explicit context: namespace.

    Extra per-token signals must be index-aligned. Inputs are not modified and
    existing features cannot silently be replaced by another producer.
    """
    validate_records(records)
    context_features = {} if context_features is None else context_features
    validate_features(context_features)
    if extra_features is not None and (not isinstance(extra_features, list) or len(extra_features) != len(records)):
        raise ValueError("Ek token sinyalleri token sayısıyla hizalı bir liste olmalı.")
    result = []
    for index, record in enumerate(records):
        features = dict(record.get("features", {}))
        additions = {"context:" + name: value for name, value in context_features.items()}
        if extra_features is not None:
            validate_features(extra_features[index])
            if additions.keys() & extra_features[index].keys():
                raise ValueError("Ek sinyaller context sinyallerini ezemez.")
            additions.update(extra_features[index])
        for name, value in additions.items():
            if name in features and features[name] != value:
                raise ValueError(f"Mevcut token sinyali farklı değerle ezilemez: {name}")
            features[name] = value
        result.append({**record, "features": features})
    validate_records(result)
    return result


@dataclass(frozen=True)
class TokenTrainingConfig:
    epochs: int = 250
    learning_rate: float = .03
    l2: float = .001
    feature_mode: str = "hybrid"  # signals / hidden / hybrid
    loss: str = "bce_span"       # bce / bce_span
    span_weight_end: float = .8
    entity_weight: float = 10.
    masking_probability: float = .1
    batch_sequences: int = 16
    validation_fraction: float = .15
    calibration_fraction: float = .15  # fraction of the non-validation partition
    seed: int = 42
    clip: float = 5.

    def validate(self):
        if type(self.epochs) is not int or self.epochs < 1 or type(self.batch_sequences) is not int or self.batch_sequences < 1:
            raise ValueError("Token epoch/batch boyutu pozitif tamsayı olmalı.")
        for value in (self.learning_rate, self.l2, self.span_weight_end, self.entity_weight,
                      self.masking_probability, self.validation_fraction, self.calibration_fraction, self.clip):
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Token eğitim ayarları sonlu sayılar olmalı.")
        if self.learning_rate <= 0 or self.l2 < 0 or self.entity_weight <= 0 or self.clip <= 0:
            raise ValueError("Token LR/L2/entity_weight/clip ayarları geçersiz.")
        if not 0 <= self.span_weight_end <= 1 or not 0 <= self.masking_probability < 1:
            raise ValueError("Token loss/maskeleme oranı geçersiz.")
        if not 0 <= self.validation_fraction < 1 or not 0 <= self.calibration_fraction < 1:
            raise ValueError("Token doğrulama/kalibrasyon oranı [0,1) aralığında olmalı.")
        if self.feature_mode not in ("signals", "hidden", "hybrid") or self.loss not in ("bce", "bce_span"):
            raise ValueError("Token özellik/loss seçimi geçersiz.")


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def token_label(value):
    if value is None or value == "" or value == -100:
        return None
    if type(value) is int and value in (0, 1):
        return value
    raise ValueError("Token/span etiketi 0, 1 veya null/-100 olmalı.")


def parse_json_field(value, default):
    if value is None or value == "":
        return default
    return json.loads(value) if isinstance(value, str) else value


def validate_records(records):
    if not isinstance(records, list) or not records:
        raise ValueError("token_records boş olmayan liste olmalı.")
    for index, record in enumerate(records):
        if not isinstance(record, dict) or record.get("index") != index or type(record.get("index")) is not int:
            raise ValueError("Token index değerleri 0'dan başlayan kesintisiz tamsayılar olmalı.")
        if type(record.get("token_id")) is not int or record["token_id"] < 0:
            raise ValueError("Her token için negatif olmayan token_id gerekli.")
        validate_features(record.get("features", {}))
        hidden = record.get("hidden_state")
        if hidden is not None and (not isinstance(hidden, list) or not hidden or not all(map(finite_number, hidden))):
            raise ValueError(f"Token {index}: hidden_state sonlu sayılardan oluşmalı.")


def prepare_sequence(source):
    if not isinstance(source, dict):
        raise ValueError("Token eğitim kaydı nesne olmalı.")
    records = parse_json_field(source.get("token_records"), [])
    validate_records(records)
    context = parse_json_field(source.get("context_features"), {})
    validate_features(context)
    if context:
        records = enrich_token_records(records, context)
    labels = [token_label(record.get("label")) for record in records]
    spans = parse_json_field(source.get("entity_spans"), [])
    if not isinstance(spans, list):
        raise ValueError("entity_spans liste olmalı.")
    entity = [False] * len(records)
    normalized_spans = []
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError("Span nesne olmalı.")
        start, end, label = span.get("start"), span.get("end"), token_label(span.get("label"))
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(records) or label is None:
            raise ValueError("Span [start,end) token aralığı ve 0/1 etiketi gerekli.")
        for index in range(start, end):
            if entity[index] or labels[index] not in (None, label):
                raise ValueError("Çakışan span veya token/span etiket uyuşmazlığı.")
            labels[index], entity[index] = label, True
        normalized_spans.append({"start": start, "end": end, "label": label})
    complete = parse_json_field(source.get("annotations_complete"), False)
    if type(complete) is not bool:
        raise ValueError("annotations_complete boolean olmalı.")
    if complete:
        labels = [0 if label is None else label for label in labels]
    # Answer label is intentionally NEVER propagated to tokens.
    question = str(source.get("question") or source.get("prompt") or "").strip()
    if question:
        group = "question:" + " ".join(question.split())
    else:
        # Do not let user-provided row IDs put identical answers in different partitions.
        identity = {"model": source.get("model"), "ids": [record["token_id"] for record in records],
                    "answer": source.get("answer", "")}
        group = "answer:" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    group = source_group_key(source) or group
    layer = parse_json_field(source.get("token_hidden_layer"), None)
    return {"records": records, "labels": labels, "entity": entity, "spans": normalized_spans,
            "group": group, "model": source.get("model"), "revision": source.get("model_revision"),
            "hidden_layer": layer}


def read_token_data(path, delimiter=None, *, pooled_target=None):
    path = Path(path)
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        sources = []
        with path.open(encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        sources.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Token JSONL satır {line_number}: geçersiz JSON.") from exc
    else:
        csv.field_size_limit(100_000_000)
        if delimiter is None:
            import re
            with path.open(encoding="utf-8-sig") as handle:
                header = re.sub(r'"(?:[^"]|"")*"', '', handle.readline())
            delimiter = max([",", ";", "\t"], key=header.count)
        _, sources = read_training_csv(path, delimiter)
    if any(not isinstance(source, dict) for source in sources):
        raise ValueError("Token veri kayıtları JSON nesneleri olmalı.")
    sources = training_partition(sources)
    sequences = []
    for index, source in enumerate(sources, 1):
        if source.get("__dataset_format") and not source.get("token_records"):
            continue
        try:
            sequence = prepare_sequence(source)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Token kayıt {index}: {exc}") from exc
        if any(label is not None for label in sequence["labels"]):
            sequences.append(sequence)
    if not sequences:
        raise ValueError("Token etiketi bulunamadı. Cevap etiketi token etiketi yerine kullanılamaz.")
    if sources[0].get("__dataset_format") and pooled_target is not None:
        def identity(seq):
            return seq["model"], seq["revision"], seq["hidden_layer"]
        spaces = {identity(seq) for seq in sequences if any(r.get("hidden_state") is not None
                  and y is not None for r, y in zip(seq["records"], seq["labels"]))}
        chosen = pooled_hidden_space(spaces, *pooled_target)
        for seq in sequences:
            if identity(seq) != chosen:
                for r in seq["records"]:
                    r["hidden_state"] = None
    return sequences


def probe_loss(logits, labels, spans=(), entity_mask=None, omega=0., entity_weight=10.):
    """Masked BCE plus mean span-max BCE; spans use local token index lists."""
    observed = labels >= 0
    if not bool(observed.any()):
        raise ValueError("Loss için etiketli token gerekli.")
    weights = torch.ones_like(logits)
    if entity_mask is not None:
        weights = torch.where(entity_mask, entity_weight, 1.).to(logits)
    token_losses = F.binary_cross_entropy_with_logits(logits[observed], labels[observed], reduction="none")
    token_loss = (token_losses * weights[observed]).sum() / weights[observed].sum()
    if not spans or omega == 0:
        return token_loss
    span_logits = torch.stack([logits[indices].max() for indices, _ in spans])
    span_labels = logits.new_tensor([label for _, label in spans])
    span_loss = F.binary_cross_entropy_with_logits(span_logits, span_labels)
    return (1 - omega) * token_loss + omega * span_loss


def _flatten(sequences):
    records, labels, groups, entities, spans, documents = [], [], [], [], [], []
    for document, seq in enumerate(sequences):
        remap = {}
        for index, label in enumerate(seq["labels"]):
            if label is None:
                continue
            remap[index] = len(records)
            records.append(seq["records"][index])
            labels.append(label)
            groups.append(seq["group"])
            entities.append(seq["entity"][index])
            documents.append(document)
        for span in seq["spans"]:
            spans.append(([remap[i] for i in range(span["start"], span["end"])], span["label"]))
    if set(labels) != {0, 1}:
        raise ValueError("Token eğitimi hem 0 hem 1 etiketleri gerektirir.")
    return records, labels, groups, entities, spans, documents


def _schema(records, sequences, config):
    observed = {name for record in records for name, value in record.get("features", {}).items()
                if value is not None and name.rsplit(":", 1)[-1].lower() not in GENERATION_FIELDS}
    scalar = [] if config.feature_mode == "hidden" else (
        [name for name in TOKEN_FEATURES if name in observed]
        + sorted(observed.difference(TOKEN_FEATURES))
    )
    hidden = [record["hidden_state"] for record in records if record.get("hidden_state") is not None]
    dimension = len(hidden[0]) if hidden and config.feature_mode != "signals" else 0
    if config.feature_mode == "hidden" and not dimension:
        raise ValueError("Hidden probe için token hidden-state verisi gerekli.")
    metadata = {"model": None, "model_revision": None, "hidden_layer": None}
    if dimension:
        if any(len(vector) != dimension for vector in hidden):
            raise ValueError("Token hidden-state boyutları uyuşmuyor.")
        identities = set()
        for seq in sequences:
            if any(record.get("hidden_state") is not None and label is not None
                   for record, label in zip(seq["records"], seq["labels"])):
                if (not isinstance(seq["model"], str) or not seq["model"].strip()
                        or not isinstance(seq["revision"], str) or not seq["revision"].strip()
                        or type(seq["hidden_layer"]) is not int or seq["hidden_layer"] < 0):
                    raise ValueError("Hidden token verisinde model, model_revision ve çözülmüş token_hidden_layer gerekli.")
                identities.add((seq["model"], seq["revision"], seq["hidden_layer"]))
        if len(identities) != 1:
            raise ValueError("Farklı model/revision/layer hidden koordinatları birleştirilemez.")
        metadata = dict(zip(metadata, next(iter(identities))))
        if metadata["model_revision"] == "unknown":
            warnings.warn("Token probe checkpoint revision bilinmiyor; kaynak özdeşliği doğrulanamaz.")
    if not scalar and not dimension:
        raise ValueError("Token eğitimi için kullanılabilir özellik yok.")
    return {"scalar_features": scalar, "hidden_dim": dimension, **metadata}


def _raw_matrix(records, schema):
    scalars, dim = schema["scalar_features"], schema["hidden_dim"]
    x = torch.zeros(len(records), len(scalars) + dim, dtype=torch.float64)
    mask = torch.zeros(len(records), len(scalars) + bool(dim), dtype=torch.float64)
    for row, record in enumerate(records):
        for col, name in enumerate(scalars):
            value = record.get("features", {}).get(name)
            if value is not None:
                x[row, col], mask[row, col] = value, 1.
        hidden = record.get("hidden_state")
        if dim and hidden is not None:
            if len(hidden) != dim:
                raise ValueError("Token hidden-state boyutu calibrator ile uyuşmuyor.")
            x[row, len(scalars):] = torch.tensor(hidden, dtype=x.dtype)
            mask[row, -1] = 1.
    return x, mask


def _expand_mask(mask, schema):
    if not schema["hidden_dim"]:
        return mask
    return torch.cat([mask[:, :-1], mask[:, -1:].expand(-1, schema["hidden_dim"])], dim=1)


def _auc(scores, labels):
    if len(set(labels)) < 2:
        return None
    pairs = sorted(zip(scores, labels))
    rank_sum, index = 0., 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        rank_sum += (index + 1 + end) / 2 * sum(label for _, label in pairs[index:end])
        index = end
    positive = sum(labels)
    return (rank_sum - positive * (positive + 1) / 2) / (positive * (len(labels) - positive))


def _metrics(logits, labels, indices, spans, scale=1., bias=0.):
    probabilities = torch.sigmoid(logits * scale + bias).tolist()
    selected = set(indices)
    result = probability_metrics([probabilities[i] for i in indices], [labels[i] for i in indices])
    result["auc"] = _auc([probabilities[i] for i in indices], [labels[i] for i in indices])
    span_pairs = [(max(probabilities[i] for i in members), label) for members, label in spans
                  if all(i in selected for i in members)]
    result["span_auc"] = _auc(*zip(*span_pairs)) if span_pairs else None
    result["annotated_spans"] = len(span_pairs)
    result["tokens"] = len(indices)
    return result


def train_token_calibrator(sequences, config=None):
    config = config or TokenTrainingConfig()
    config.validate()
    records, labels, groups, entities, spans, documents = _flatten(sequences)
    all_indices = list(range(len(labels)))
    split = split_validation(labels, groups, config.validation_fraction, config.seed)
    development, validation = split if split else (all_indices, [])
    calibration_split = split_validation([labels[i] for i in development], [groups[i] for i in development],
                                        config.calibration_fraction, config.seed + 1)
    if calibration_split:
        training = [development[i] for i in calibration_split[0]]
        calibration = [development[i] for i in calibration_split[1]]
    else:
        training, calibration = development, []
    # Schema, means and stds are learned only from the training partition.
    schema = _schema([records[i] for i in training], sequences, config)
    raw, availability = _raw_matrix(records, schema)
    if not bool(availability[training].any(dim=1).all()):
        raise ValueError("Bazı eğitim tokenlarında seçilen özellik türü mevcut değil.")
    expanded = _expand_mask(availability, schema)
    counts = expanded[training].sum(0)
    means = (raw[training] * expanded[training]).sum(0) / counts.clamp_min(1)
    variance = (((raw[training] - means)**2) * expanded[training]).sum(0) / counts.clamp_min(1)
    stds = variance.sqrt().clamp_min(1e-6)
    if not torch.isfinite(means).all() or not torch.isfinite(stds).all():
        raise ValueError("Token standardizasyonunda sayısal taşma.")
    x = ((raw - means) / stds).clamp(-config.clip, config.clip) * expanded
    weights = torch.zeros(x.shape[1], dtype=x.dtype, requires_grad=True)
    mask_weights = torch.zeros(availability.shape[1], dtype=x.dtype, requires_grad=True)
    bias = torch.zeros((), dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.Adam([weights, mask_weights, bias], lr=config.learning_rate)
    generator = torch.Generator().manual_seed(config.seed)
    rng = random.Random(config.seed)
    y, entity_mask = torch.tensor(labels, dtype=x.dtype), torch.tensor(entities)
    train_set = set(training)
    doc_ids = sorted({documents[i] for i in training})
    by_document = {doc: [] for doc in doc_ids}
    for index in training:
        by_document[documents[index]].append(index)
    training_spans = [(members, label) for members, label in spans if all(i in train_set for i in members)]
    spans_by_document = {doc: [] for doc in doc_ids}
    for members, label in training_spans:
        spans_by_document[documents[members[0]]].append((members, label))
    for epoch in range(config.epochs):
        rng.shuffle(doc_ids)
        omega = (config.span_weight_end * epoch / max(1, config.epochs - 1)
                 if config.loss == "bce_span" else 0.)
        for start in range(0, len(doc_ids), config.batch_sequences):
            batch_documents = doc_ids[start:start+config.batch_sequences]
            indices = [i for doc in batch_documents for i in by_document[doc]]
            remap = {index: local for local, index in enumerate(indices)}
            batch_spans = [([remap[i] for i in members], label) for doc in batch_documents
                           for members, label in spans_by_document[doc]]
            base = availability[indices]
            mask = base * (torch.rand(base.shape, generator=generator) >= config.masking_probability)
            empty = ~mask.any(dim=1)
            mask[empty] = base[empty]  # never train on an artificially empty token
            logits = (x[indices] * _expand_mask(mask, schema)) @ weights + mask @ mask_weights + bias
            loss = probe_loss(logits, y[indices], batch_spans, entity_mask[indices], omega, config.entity_weight)
            loss = loss + config.l2 * (weights.square().sum() + mask_weights.square().sum())
            if not torch.isfinite(loss):
                raise ValueError("Token probe loss sonlu değil.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        logits = x @ weights + availability @ mask_weights + bias
    if not torch.isfinite(logits).all():
        raise ValueError("Token probe sonlu olmayan logit üretti.")
    probability_calibration = {"method": "none", "scale": 1., "bias": 0., "tokens": 0}
    if calibration:
        log_scale = torch.zeros((), dtype=x.dtype, requires_grad=True)
        intercept = torch.zeros((), dtype=x.dtype, requires_grad=True)
        calibrator_optimizer = torch.optim.Adam([log_scale, intercept], lr=.03)
        for _ in range(200):
            calibrated_logits = logits[calibration] * log_scale.exp() + intercept
            loss = F.binary_cross_entropy_with_logits(calibrated_logits, y[calibration])
            calibrator_optimizer.zero_grad()
            loss.backward()
            calibrator_optimizer.step()
            with torch.no_grad():
                log_scale.clamp_(-4.6, 4.6)
                intercept.clamp_(-30, 30)
        probability_calibration = {"method": "platt", "scale": log_scale.exp().item(),
                                   "bias": intercept.item(), "tokens": len(calibration)}
    scale, offset = probability_calibration["scale"], probability_calibration["bias"]
    result = {
        "type": "token_linear_probe", "version": 1, "feature_schema_version": 2,
        **schema, "weights": weights.detach().tolist(), "mask_weights": mask_weights.detach().tolist(),
        "bias": bias.item(), "means": means.tolist(), "stds": stds.tolist(), "clip": config.clip,
        "config": asdict(config), "probability_calibration": probability_calibration,
        "training_tokens": len(training), "label_distribution": {str(c): sum(labels[i] == c for i in training) for c in (0, 1)},
        "split_groups": {name: len({groups[i] for i in indices}) for name, indices in
                         (("training", training), ("calibration", calibration), ("validation", validation))},
        "validation": _metrics(logits, labels, validation, spans, scale, offset) if validation else None,
        "validation_before_calibration": _metrics(logits, labels, validation, spans) if validation else None,
        "validation_missing_features": sum(not bool(availability[i].any()) for i in validation),
        "base_model_frozen": True, "reference": "https://arxiv.org/abs/2509.03531",
    }
    validate_token_calibrator(result)
    return result


def validate_token_calibrator(value):
    if not isinstance(value, dict) or value.get("type") != "token_linear_probe" or value.get("version") != 1 or value.get("feature_schema_version") not in (1, 2):
        raise ValueError("Uyumsuz token calibrator biçimi.")
    names, dim = value.get("scalar_features"), value.get("hidden_dim")
    if (not isinstance(names, list) or any(not valid_feature_name(name) for name in names)
            or len(set(names)) != len(names) or type(dim) is not int or dim < 0 or not (names or dim)):
        raise ValueError("Token calibrator özellik şeması geçersiz.")
    for field, count in (("weights", len(names)+dim), ("means", len(names)+dim),
                         ("stds", len(names)+dim), ("mask_weights", len(names)+bool(dim))):
        numbers = value.get(field)
        if not isinstance(numbers, list) or len(numbers) != count or not all(map(finite_number, numbers)):
            raise ValueError(f"Token calibrator {field} boyutu/sayıları geçersiz.")
    if any(number <= 0 for number in value["stds"]) or not finite_number(value.get("bias")):
        raise ValueError("Token calibrator std/bias geçersiz.")
    if not finite_number(value.get("clip")) or value["clip"] <= 0:
        raise ValueError("Token clip pozitif olmalı.")
    if dim and (not isinstance(value.get("model"), str) or not value["model"]
                or not isinstance(value.get("model_revision"), str) or not value["model_revision"]
                or type(value.get("hidden_layer")) is not int or value["hidden_layer"] < 0):
        raise ValueError("Token hidden-state model/revision/layer bilgisi eksik.")
    calibration = value.get("probability_calibration")
    if (not isinstance(calibration, dict) or calibration.get("method") not in ("none", "platt")
            or not finite_number(calibration.get("scale")) or calibration["scale"] <= 0
            or not finite_number(calibration.get("bias"))):
        raise ValueError("Token olasılık kalibrasyonu geçersiz.")


def load_token_calibrator(path):
    with open(path, encoding="utf-8-sig") as handle:
        value = json.load(handle)
    validate_token_calibrator(value)
    return value


def heuristic_token_score(record):
    features = record.get("features", {})
    evidence = []
    if features.get("entropy_normalized") is not None:
        evidence.append(features["entropy_normalized"])
    if features.get("selected_probability") is not None:
        evidence.append(1 - features["selected_probability"])
    if features.get("margin") is not None:
        evidence.append(1 - features["margin"])
    if not evidence:
        raise ValueError("Heuristik token skoru için belirsizlik sinyalleri gerekli.")
    return min(1., max(0., sum(evidence) / len(evidence)))


def score_tokens(records, calibrator=None, *, source_model=None, source_revision=None, hidden_layer=None):
    validate_records(records)
    if calibrator is None:
        probabilities = [heuristic_token_score(record) for record in records]
        method, kind = "token_uncertainty_heuristic", "uncalibrated_suspicion"
        coverages = [None] * len(records)
    else:
        validate_token_calibrator(calibrator)
        if calibrator["hidden_dim"] and any(record.get("hidden_state") is not None for record in records):
            if source_model != calibrator["model"] or hidden_layer != calibrator["hidden_layer"]:
                raise ValueError("Token probe model/layer kimliği uyuşmuyor.")
            if calibrator["model_revision"] != "unknown" and source_revision != calibrator["model_revision"]:
                raise ValueError("Token probe revision uyuşmuyor.")
        raw, mask = _raw_matrix(records, calibrator)
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Bazı tokenlar için calibrator'ın beklediği hiçbir özellik mevcut değil.")
        means, stds = raw.new_tensor(calibrator["means"]), raw.new_tensor(calibrator["stds"])
        x = ((raw - means) / stds).clamp(-calibrator["clip"], calibrator["clip"]) * _expand_mask(mask, calibrator)
        logits = x @ raw.new_tensor(calibrator["weights"]) + mask @ raw.new_tensor(calibrator["mask_weights"]) + calibrator["bias"]
        calibration = calibrator["probability_calibration"]
        logits = logits * calibration["scale"] + calibration["bias"]
        if not torch.isfinite(logits).all():
            raise ValueError("Token probe sonlu olmayan skor üretti.")
        probabilities = logits.sigmoid().tolist()
        coverages = (mask.sum(dim=1) / mask.shape[1]).tolist()
        method = "token_linear_probe"
        kind = "heldout_calibrated_estimate" if calibration["method"] == "platt" else "uncalibrated_learned_estimate"
    return [{"index": record["index"], "token_id": record["token_id"], "token": record.get("token"),
             "text": record.get("text"), "hallucination_score": probability, "score_kind": kind,
             "method": method, "feature_group_coverage": coverage}
            for record, probability, coverage in zip(records, probabilities, coverages)]


def train_token_file(source, destination, config=None, delimiter=None):
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Token girdi ve çıktı yolları aynı olamaz.")
    result = train_token_calibrator(read_token_data(source, delimiter), config)
    atomic_write_json(destination, result)
    return result


def log_token_result(path, question, analysis, source_model, source_revision):
    if not path:
        return
    record = {"schema_version": 1, "question": question, "answer": analysis["answer"],
              "model": source_model, "model_revision": source_revision or "unknown",
              "token_hidden_layer": analysis.get("token_hidden_layer"), "annotations_complete": False,
              "entity_spans": [], "token_records": analysis["token_records"],
              "token_scores": analysis.get("token_scores", [])}
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(payload + "\n")
