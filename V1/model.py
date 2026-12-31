"""Question/answer encoder with five independently initialized prediction heads.

The shared encoder is trainable. Each head has separate token and pooled-answer
branches. Confidence is an uncalibrated entropy/agreement heuristic, not a
guarantee that an answer is factually correct.
"""
from collections import Counter, OrderedDict
from bisect import bisect_left, bisect_right
import inspect
import math

import torch
from torch import nn
from torch.nn import functional as F


class PredictionHead(nn.Module):
    def __init__(self, hidden_size, dropout):
        super().__init__()
        width = max(16, min(256, hidden_size // 2))

        def branch():
            return nn.Sequential(nn.LayerNorm(hidden_size), nn.Dropout(dropout),
                                 nn.Linear(hidden_size, width), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(width, 1))

        self.token = branch()
        self.answer = branch()

    def forward(self, hidden, pooled):
        return self.token(hidden).squeeze(-1), self.answer(pooled).squeeze(-1)


class SharedEncoderDetector(nn.Module):
    def __init__(self, encoder, hidden_size=None, num_heads=5, dropout=.15):
        super().__init__()
        if num_heads != 5:
            raise ValueError("Bu mimari tam olarak beş tahmin başlığı kullanır.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout [0, 1) aralığında olmalı.")
        self.encoder = encoder
        self.hidden_size = hidden_size or getattr(encoder.config, "hidden_size", None) or getattr(encoder.config, "dim", None)
        if not self.hidden_size:
            raise ValueError("Encoder hidden boyutu belirlenemedi.")
        self.num_heads = num_heads
        self.dropout_rate = dropout
        self.heads = nn.ModuleList(PredictionHead(self.hidden_size, dropout) for _ in range(num_heads))
        parameters = inspect.signature(encoder.forward).parameters
        self._accepts_token_types = "token_type_ids" in parameters or any(p.kind == p.VAR_KEYWORD for p in parameters.values())

    def forward(self, input_ids, attention_mask, answer_mask, token_type_ids=None):
        kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        if token_type_ids is not None and self._accepts_token_types:
            kwargs["token_type_ids"] = token_type_ids
        output = self.encoder(**kwargs)
        hidden = output.last_hidden_state
        active = answer_mask.bool() & attention_mask.bool()
        if not active.any(dim=1).all():
            raise ValueError("Her encoder penceresinde en az bir cevap tokenı gerekli.")
        weights = active.to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        logits = [head(hidden, pooled) for head in self.heads]
        return {"token_logits": torch.stack([value[0] for value in logits], dim=1),
                "answer_logits": torch.stack([value[1] for value in logits], dim=1)}


def aggregate_document(outputs, window_to_doc, num_documents=None):
    """Max over a document's windows per head; heads remain separate until scoring."""
    mapping = torch.as_tensor(window_to_doc, device=outputs["answer_logits"].device, dtype=torch.long)
    if mapping.ndim != 1 or len(mapping) != len(outputs["answer_logits"]):
        raise ValueError("window_to_doc boyutu pencere sayısıyla eşleşmeli.")
    count = int(mapping.max().item()) + 1 if num_documents is None else num_documents
    probabilities = outputs["answer_logits"].sigmoid()
    result = []
    for index in range(count):
        selected = probabilities[mapping == index]
        if not len(selected):
            raise ValueError("Her belge için en az bir pencere gerekli.")
        result.append(selected.amax(dim=0))
    return torch.stack(result)


def ensemble_loss(outputs, token_labels, answer_labels, window_to_doc=None,
                  head_sample_mask=None, token_weights=None, token_loss_weight=1., answer_loss_weight=1.):
    """Soft token BCE and document-level BCE; unknown labels have zero loss.

    head_sample_mask is [documents, 5], normally sampled independently for each
    head during training. Overlap weights keep a token from counting repeatedly.
    """
    token_logits = outputs["token_logits"]
    device = token_logits.device
    labels = torch.as_tensor(token_labels, device=device, dtype=token_logits.dtype)
    if labels.shape != (token_logits.shape[0], token_logits.shape[2]):
        raise ValueError("Token etiketleri [pencere, token] boyutunda olmalı.")
    if window_to_doc is None:
        window_to_doc = torch.arange(len(token_logits), device=device)
    mapping = torch.as_tensor(window_to_doc, dtype=torch.long, device=device)
    answer_labels = torch.as_tensor(answer_labels, dtype=token_logits.dtype, device=device)
    if answer_labels.ndim != 1 or not torch.isfinite(answer_labels).all() or ((answer_labels < 0) | (answer_labels > 1)).any():
        raise ValueError("Cevap etiketleri 0–1 aralığında olmalı.")
    if head_sample_mask is None:
        head_mask = torch.ones(len(answer_labels), token_logits.shape[1], device=device)
    else:
        head_mask = torch.as_tensor(head_sample_mask, dtype=token_logits.dtype, device=device)
        if head_mask.shape != (len(answer_labels), token_logits.shape[1]):
            raise ValueError("Başlık örnekleme maskesi [belge, 5] boyutunda olmalı.")
    known = labels != -100
    if not torch.isfinite(labels[known]).all() or ((labels[known] < 0) | (labels[known] > 1)).any():
        raise ValueError("Token etiketleri 0–1 veya -100 olmalı.")
    targets = labels.masked_fill(~known, 0).unsqueeze(1).expand_as(token_logits)
    token_mask = known.to(token_logits.dtype).unsqueeze(1) * head_mask[mapping].unsqueeze(-1)
    if token_weights is not None:
        weights = torch.as_tensor(token_weights, device=device, dtype=token_logits.dtype)
        if weights.shape != labels.shape or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Token ağırlıkları sonlu, negatif olmayan [pencere, token] matrisi olmalı.")
        token_mask = token_mask * weights.unsqueeze(1)
    token_bce = F.binary_cross_entropy_with_logits(token_logits, targets, reduction="none")
    token_loss = (token_bce * token_mask).sum() / token_mask.sum().clamp_min(1)
    answer_probabilities = aggregate_document(outputs, mapping, len(answer_labels))
    answer_targets = answer_labels[:, None].expand_as(answer_probabilities)
    answer_bce = F.binary_cross_entropy(answer_probabilities.clamp(1e-7, 1 - 1e-7), answer_targets, reduction="none")
    answer_loss = (answer_bce * head_mask).sum() / head_mask.sum().clamp_min(1)
    return {"loss": token_loss_weight * token_loss + answer_loss_weight * answer_loss,
            "token_loss": token_loss, "answer_loss": answer_loss}


def _merged_intervals(values):
    result = []
    for a, b in sorted(values):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


class _RangeLookup:
    def __init__(self, values, soft):
        self.values = values
        if soft:
            self.starts = [a for a, _, _ in values]
            self.ends = [b for _, b, _ in values]
        else:
            self.binary = {}
            for label in (0., 1.):
                intervals = _merged_intervals([(a, b) for a, b, y in values if y == label])
                self.binary[label] = ([a for a, _ in intervals], [b for _, b in intervals])

    def soft_overlaps(self, start, end):
        first = bisect_right(self.ends, start)
        last = bisect_left(self.starts, end)
        return self.values[first:last]

    def any_binary(self, start, end, label):
        starts, ends = self.binary[label]
        first = bisect_right(ends, start)
        return first < len(starts) and starts[first] < end


def _ranges(record, answer):
    soft = "token_char_labels" in record and record["token_char_labels"] is not None
    values = record.get("token_char_labels") if soft else record.get("char_spans", [])
    result = []
    for item in values or []:
        start, end, label = item["start"], item["end"], float(item.get("label", 1.))
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(answer) or not math.isfinite(label) or not 0 <= label <= 1:
            raise ValueError("Karakter etiketleri geçerli [start,end) ve 0–1 etiketi içermeli.")
        if not soft and label not in (0., 1.):
            raise ValueError("char_spans ikili etiket bekler; soft etiketler için token_char_labels kullanın.")
        result.append((start, end, label))
    result.sort()
    if soft and any(b > c for (_, b, _), (c, _, _) in zip(result, result[1:])):
        raise ValueError("Soft token karakter etiketleri çakışamaz.")
    return soft, _RangeLookup(result, soft)


def _token_label(start, end, ranges, soft, complete):
    if soft:
        overlapping = [(min(end, b) - max(start, a), value) for a, b, value in ranges.soft_overlaps(start, end)]
        length = sum(length for length, _ in overlapping)
        return sum(length * value for length, value in overlapping) / length if length else -100.
    if ranges.any_binary(start, end, 1.):
        return 1.
    if ranges.any_binary(start, end, 0.) or complete:
        return 0.
    return -100.


def encode_record(tokenizer, record, max_length=1024, stride=96, max_question_tokens=None):
    """Map answer character labels to paired tokenizer offsets with overflow windows.

    Only the second sequence (the answer) gets token labels. Long answers are
    completely covered. The default budget keeps the whole question/source when
    it fits, reserving up to a quarter-window for answer tokens. An explicit
    max_question_tokens cap also supports legacy checkpoint tokenization.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Offset mapping için fast tokenizer gerekli.")
    if type(max_length) is not int or max_length < 8 or type(stride) is not int or stride < 0:
        raise ValueError("max_length en az 8, stride negatif olmayan tamsayı olmalı.")
    question, answer = record.get("question", ""), record.get("answer", "")
    if not isinstance(question, str) or not isinstance(answer, str) or not question.strip() or not answer.strip():
        raise ValueError("Soru ve cevap boş olmayan metin olmalı.")
    soft, ranges = _ranges(record, answer)
    model_limit = getattr(tokenizer, "model_max_length", None)
    if (isinstance(model_limit, (int, float)) and math.isfinite(model_limit)
            and 0 < model_limit < 1_000_000_000 and max_length > model_limit):
        raise ValueError(f"max_length={max_length}, tokenizer sınırı {model_limit}; daha uzun bağlam destekleyen encoder gerekli.")
    special_tokens = tokenizer.num_special_tokens_to_add(pair=True)
    available = max_length - special_tokens
    if available < 2:
        raise ValueError("Soru ve cevap tokenlarına ayrılacak pencere alanı yetersiz.")
    question_info = tokenizer(question, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    if not question_info["input_ids"]:
        raise ValueError("Tokenizer soru tokenı üretmedi.")
    if max_question_tokens is None:
        # Only the count up to this reserve is needed; avoid retaining another
        # unbounded token list for very long TokenHD answers. This tokenization
        # is for budgeting, not a model input, so no overlength warning applies.
        answer_reserve = min(available - 1, max(1, max_length // 4))
        answer_info = tokenizer(answer, add_special_tokens=False, truncation=True,
                                max_length=answer_reserve, verbose=False)
        if not answer_info["input_ids"]:
            raise ValueError("Tokenizer cevap tokenı üretmedi.")
        budget = available - len(answer_info["input_ids"])
    else:
        budget = max_question_tokens
    if type(budget) is not int or budget < 1:
        raise ValueError("Soru token bütçesi pozitif tamsayı olmalı.")
    budget = min(budget, available - 1)
    truncated = len(question_info["input_ids"]) > budget
    while len(question_info["input_ids"]) > budget:
        cutoff = question_info["offset_mapping"][-budget][0]
        # A new substring can tokenize differently at its left boundary. Make
        # forward progress even when several byte/subword tokens share offset 0.
        if cutoff == 0:
            cutoff = next((end for _, end in question_info["offset_mapping"] if end > 0), 0)
        if cutoff <= 0:
            raise ValueError("Soru token bütçesine güvenli biçimde kırpılamadı.")
        question = question[cutoff:]
        question_info = tokenizer(question, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        if not question_info["input_ids"]:
            raise ValueError("Soru token bütçesine güvenli biçimde kırpılamadı.")
    question_length = len(question_info["input_ids"])
    capacity = max_length - question_length - special_tokens
    if capacity < 1:
        raise ValueError("Soruya ayrılan bütçeden sonra cevap tokenına yer kalmadı.")
    actual_stride = min(stride, capacity - 1)
    encoded = tokenizer(question, answer, truncation="only_second", max_length=max_length,
                        stride=actual_stride, return_offsets_mapping=True, return_overflowing_tokens=True,
                        padding=False)
    windows, label_cache = [], {}
    for index, ids in enumerate(encoded["input_ids"]):
        if len(ids) > max_length:
            raise ValueError("Tokenizer penceresi max_length sınırını aştı.")
        sequence_ids = encoded.sequence_ids(index)
        offsets = [tuple(value) for value in encoded["offset_mapping"][index]]
        answer_mask = [sequence == 1 and a < b for sequence, (a, b) in zip(sequence_ids, offsets)]
        if not any(answer_mask):
            raise ValueError("Tokenizer cevap tokenı üretmedi.")
        labels = []
        for active, (a, b) in zip(answer_mask, offsets):
            if active and (a, b) not in label_cache:
                label_cache[a, b] = _token_label(a, b, ranges, soft, bool(record.get("annotations_complete", False)))
            labels.append(label_cache[a, b] if active else -100.)
        ordinals, keys = Counter(), []
        for active, token_id, (a, b) in zip(answer_mask, ids, offsets):
            base = (a, b, token_id)
            keys.append((*base, ordinals[base]) if active else None)
            if active:
                ordinals[base] += 1
        window = {"input_ids": ids, "attention_mask": encoded["attention_mask"][index],
                  "answer_mask": answer_mask, "offsets": offsets, "token_labels": labels,
                  "token_keys": keys, "answer_label": record.get("answer_label", record.get("label")),
                  "question_truncated": truncated, "record_id": record.get("id", record.get("record_id"))}
        if "token_type_ids" in encoded:
            window["token_type_ids"] = encoded["token_type_ids"][index]
        windows.append(window)
    occurrences = Counter(key for window in windows for key in window["token_keys"] if key is not None)
    for window in windows:
        window["token_weights"] = [1. / occurrences[key] if key is not None else 0. for key in window["token_keys"]]
    return windows


def collate_windows(tokenizer, windows, device=None):
    inputs = [{key: window[key] for key in ("input_ids", "attention_mask", "token_type_ids") if key in window}
              for window in windows]
    padded = tokenizer.pad(inputs, padding=True, return_tensors="pt")
    length = padded["input_ids"].shape[1]
    for key, fill, dtype in (("answer_mask", False, torch.bool), ("token_labels", -100., torch.float32),
                             ("token_weights", 0., torch.float32)):
        values = []
        for window in windows:
            extra = [fill] * (length - len(window[key]))
            values.append(extra + window[key] if tokenizer.padding_side == "left" else window[key] + extra)
        padded[key] = torch.tensor(values, dtype=dtype)
    if device is not None:
        padded = {key: value.to(device) for key, value in padded.items()}
    return padded


def ensemble_summary(probabilities):
    """Return mean risk plus conservative, explicitly uncalibrated confidence."""
    probabilities = torch.as_tensor(probabilities, dtype=torch.float32)
    if probabilities.ndim == 0 or probabilities.shape[-1] != 5 or not torch.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Son boyut beş başlığın 0–1 skorlarını içermeli.")
    mean = probabilities.mean(dim=-1)
    clipped = mean.clamp(1e-7, 1 - 1e-7)
    entropy = -(clipped * clipped.log() + (1 - clipped) * (1 - clipped).log()) / math.log(2)
    entropy = torch.where((mean == 0) | (mean == 1), torch.zeros_like(entropy), entropy)
    variance = probabilities.var(dim=-1, unbiased=False)
    confidence = ((1 - entropy) * (1 - 4 * variance).clamp(0, 1)).clamp(0, 1)
    return {"score": mean, "confidence": confidence, "head_std": variance.sqrt(),
            "normalized_predictive_entropy": entropy}


def collect_head_features(model, tokenizer, record, *, max_length=1024, stride=96,
                          batch_size=2, max_question_tokens=None, device=None):
    """Collect the same five probabilities for training and prediction."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Çıkarım batch boyutu pozitif tamsayı olmalı.")
    if device is None:
        device = next(model.parameters()).device
    windows = encode_record(tokenizer, record, max_length, stride, max_question_tokens)
    token_probabilities, answer_probabilities = OrderedDict(), []
    token_targets = {}
    for start in range(0, len(windows), batch_size):
        selected = windows[start:start + batch_size]
        batch = collate_windows(tokenizer, selected, device)
        output = model(**{key: value for key, value in batch.items() if key not in ("token_labels", "token_weights")})
        token_scores = output["token_logits"].float().sigmoid().cpu()
        answer_probabilities.extend(output["answer_logits"].float().sigmoid().cpu())
        padded_length = batch["input_ids"].shape[1]
        for row, window in enumerate(selected):
            shift = padded_length - len(window["input_ids"]) if tokenizer.padding_side == "left" else 0
            for i, key in enumerate(window["token_keys"]):
                if key is not None:
                    token_probabilities.setdefault(key, []).append(token_scores[row, :, i + shift])
                    token_targets[key] = window["token_labels"][i]
    token_heads = torch.stack([torch.stack(values).mean(dim=0) for values in token_probabilities.values()])
    return {"token_heads": token_heads, "token_keys": list(token_probabilities),
            "token_targets": torch.tensor([token_targets[key] for key in token_probabilities], dtype=torch.float32),
            "answer_heads": torch.stack(answer_probabilities).amax(dim=0), "num_windows": len(windows),
            "question_truncated": any(window["question_truncated"] for window in windows)}


@torch.inference_mode()
def predict_record(model, tokenizer, question, answer, *, max_length=1024, stride=96,
                   batch_size=2, max_question_tokens=None, device=None, threshold=.5):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Karar eşiği 0–1 aralığında olmalı.")
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        features = collect_head_features(model, tokenizer, {"question": question, "answer": answer},
            max_length=max_length, stride=stride, max_question_tokens=max_question_tokens,
            batch_size=batch_size, device=device)
        answer_heads, token_heads = features["answer_heads"], features["token_heads"]
        answer_summary, token_summary = ensemble_summary(answer_heads), ensemble_summary(token_heads)
        calibrators = getattr(model, "calibrators", None)
        if calibrators is not None:
            calibrator_device = next(calibrators.parameters()).device
            answer_risk = calibrators.answer(answer_heads.to(calibrator_device)).sigmoid().item()
            token_risks = calibrators.token(token_heads.to(calibrator_device)).sigmoid().flatten().tolist()
        else:
            answer_risk = answer_summary["score"].item()
            token_risks = token_summary["score"].tolist()
    finally:
        for module, mode in modes:
            module.training = mode
    tokens = []
    confidences, deviations = token_summary["confidence"].tolist(), token_summary["head_std"].tolist()
    for index, key in enumerate(features["token_keys"]):
        a, b, token_id, _ = key
        risk = token_risks[index]
        tokens.append({"index": index, "token_id": token_id, "token": tokenizer.convert_ids_to_tokens(token_id),
                       "text": answer[a:b], "start": a, "end": b,
                       "hallucination_score": risk, "confidence": confidences[index],
                       "predicted_label": int(risk >= threshold),
                       "head_std": deviations[index], "head_probabilities": token_heads[index].tolist()})
    return {"question": question, "answer": answer, "answer_hallucination_score": answer_risk,
            "answer_predicted_label": int(answer_risk >= threshold), "threshold": threshold,
            "answer_confidence": answer_summary["confidence"].item(), "answer_head_std": answer_summary["head_std"].item(),
            "answer_head_probabilities": answer_heads.tolist(), "token_scores": tokens,
            "num_heads": 5, "num_windows": features["num_windows"], "question_truncated": features["question_truncated"],
            "confidence_kind": "uncalibrated_entropy_and_head_agreement",
            "risk_combiner": "mlp_calibrator" if calibrators is not None else "mean_heads",
            "answer_window_aggregation": "max_per_head_then_calibrator" if calibrators is not None else "max_per_head_then_mean_heads"}
