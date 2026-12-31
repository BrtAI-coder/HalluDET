"""Memory-bounded document training with single-forward and small-batch paths.

Every document retains its own token normalization, head mask and scale. Long
documents replay dropout RNG states, so max-window answer supervision does not
require retaining the activation graph for every window at once.
"""
from contextlib import nullcontext
import math

import torch
from torch.nn import functional as F

from encoder_detector import collate_windows


def _inputs(batch):
    return {key: value for key, value in batch.items() if key not in ("token_labels", "token_weights")}


def _autocast(device, dtype):
    return torch.autocast(device_type=torch.device(device).type, dtype=dtype) if dtype is not None else nullcontext()


def _rng_state(device):
    return (torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None)


def _restore_rng(state, device):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def _count(stats, key, value=1):
    if stats is not None:
        stats[key] = stats.get(key, 0) + value


def _forward(model, batch, device, dtype, stats):
    _count(stats, "forward_calls")
    with _autocast(device, dtype):
        return model(**_inputs(batch))


def _parameters(windows, head_mask, device):
    active = torch.as_tensor(head_mask, device=device, dtype=torch.float32)
    if active.ndim != 1:
        raise ValueError("Head mask must be a one-dimensional mask")
    known_weight = sum(weight for window in windows
                       for label, weight in zip(window["token_labels"], window["token_weights"])
                       if label != -100)
    active_count = active.sum().clamp_min(1)
    return active, active_count, max(known_weight, 1.) * active_count


def _token_loss(logits, batch, active, denominator, pos_weight):
    # Keep BCE/reductions in FP32 even when the encoder/heads use autocast.
    logits = logits.float()
    known = batch["token_labels"] != -100
    targets = batch["token_labels"].masked_fill(~known, 0.)[:, None, :].expand_as(logits)
    mask = (known * batch["token_weights"])[:, None, :] * active[None, :, None]
    return (F.binary_cross_entropy_with_logits(logits, targets, reduction="none",
             pos_weight=logits.new_tensor(pos_weight)) * mask).sum() / denominator


def _answer_loss(logits, answer_label, active, active_count, pos_weight, winners=None, start=0):
    logits = logits.float()
    if winners is None:
        # torch.max returns one argmax per head, matching the replay path when
        # several windows tie. torch.amax would distribute gradients at ties.
        selected_logits = logits.max(dim=0).values
        targets = torch.full_like(selected_logits, float(answer_label))
        return (F.binary_cross_entropy_with_logits(selected_logits, targets, reduction="none",
                 pos_weight=logits.new_tensor(pos_weight)) * active).sum() / active_count
    selected = (torch.arange(len(logits), device=logits.device)[:, None] + start == winners[None, :])
    targets = torch.full_like(logits, float(answer_label))
    return (F.binary_cross_entropy_with_logits(logits, targets, reduction="none",
             pos_weight=logits.new_tensor(pos_weight)) * selected * active[None, :]).sum() / active_count


def _finite(loss):
    # One check per complete document or combined batch, rather than a host
    # synchronization for each small window chunk.
    if not torch.isfinite(loss.detach()):
        raise ValueError("Eğitim kaybı sonlu değil; veri ve model sayısal değerlerini kontrol edin.")


def _backward(loss, scaler):
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()


def _result(token, answer, tensors):
    token, answer = token.detach(), answer.detach()
    return (token, answer) if tensors else (float(token), float(answer))


def document_backward(model, tokenizer, windows, answer_label, head_mask, *, device, windows_per_forward=2,
                      token_pos_weight=1., answer_pos_weight=1., token_loss_weight=1., answer_loss_weight=1.,
                      scale=1., autocast_dtype=None, grad_scaler=None, return_tensors=False, fast_path=True,
                      stats=None, check_finite=True):
    """Backpropagate one document; return unscaled token/answer loss values.

    The optional GradScaler scales backward calls only. The caller unscales,
    clips and steps its optimizer once per effective accumulation batch.
    """
    if type(windows_per_forward) is not int or windows_per_forward < 1:
        raise ValueError("windows_per_forward must be a positive integer")
    if not windows:
        raise ValueError("A document needs at least one token window")
    if not math.isfinite(scale):
        raise ValueError("Document scale must be finite")
    if fast_path and len(windows) <= windows_per_forward:
        _count(stats, "fast_documents")
        batch = collate_windows(tokenizer, windows, device)
        output = _forward(model, batch, device, autocast_dtype, stats)
        active, count, denominator = _parameters(windows, head_mask, device)
        token = _token_loss(output["token_logits"], batch, active, denominator, token_pos_weight)
        answer = _answer_loss(output["answer_logits"], answer_label, active, count, answer_pos_weight)
        loss = (token_loss_weight * token + answer_loss_weight * answer) * scale
        if check_finite:
            _finite(loss)
        _backward(loss, grad_scaler)
        return _result(token, answer, return_tensors)

    _count(stats, "replay_documents")
    states, answer_logits = [], []
    with torch.no_grad():
        for start in range(0, len(windows), windows_per_forward):
            states.append(_rng_state(device))
            batch = collate_windows(tokenizer, windows[start:start + windows_per_forward], device)
            answer_logits.append(_forward(model, batch, device, autocast_dtype, stats)["answer_logits"].detach())
    winners = torch.cat(answer_logits).argmax(dim=0)
    active, count, denominator = _parameters(windows, head_mask, device)
    total_token = total_answer = None
    for chunk, start in enumerate(range(0, len(windows), windows_per_forward)):
        _restore_rng(states[chunk], device)
        batch = collate_windows(tokenizer, windows[start:start + windows_per_forward], device)
        output = _forward(model, batch, device, autocast_dtype, stats)
        token = _token_loss(output["token_logits"], batch, active, denominator, token_pos_weight)
        answer = _answer_loss(output["answer_logits"], answer_label, active, count, answer_pos_weight, winners, start)
        _backward((token_loss_weight * token + answer_loss_weight * answer) * scale, grad_scaler)
        total_token = token.detach() if total_token is None else total_token + token.detach()
        total_answer = answer.detach() if total_answer is None else total_answer + answer.detach()
    if check_finite:
        _finite(total_token + total_answer)
    return _result(total_token, total_answer, return_tensors)


def documents_backward(model, tokenizer, documents, *, device, windows_per_forward=2,
                       token_pos_weight=1., answer_pos_weight=1., token_loss_weight=1., answer_loss_weight=1.,
                       autocast_dtype=None, grad_scaler=None, return_tensors=False, fast_path=True, stats=None,
                       check_finite=True):
    """Train a bounded small document batch, retaining each document's weighting.

    ``documents`` contains ``windows``, ``answer_label``, ``head_mask`` and an
    optional ``scale`` (normally 1 / effective accumulation-batch size). Return
    loss pairs in the same order. Oversized batches fall back without retaining
    more than ``windows_per_forward`` windows' activation graphs at once.
    """
    if type(windows_per_forward) is not int or windows_per_forward < 1:
        raise ValueError("windows_per_forward must be a positive integer")
    if not documents:
        return []
    if any(not document["windows"] for document in documents):
        raise ValueError("A document needs at least one token window")
    total_windows = sum(len(document["windows"]) for document in documents)
    if not fast_path or total_windows > windows_per_forward or len(documents) == 1:
        return [document_backward(model, tokenizer, document["windows"], document["answer_label"],
                    document["head_mask"], device=device, windows_per_forward=windows_per_forward,
                    token_pos_weight=token_pos_weight, answer_pos_weight=answer_pos_weight,
                    token_loss_weight=token_loss_weight, answer_loss_weight=answer_loss_weight,
                    scale=document.get("scale", 1.), autocast_dtype=autocast_dtype,
                    grad_scaler=grad_scaler, return_tensors=return_tensors, fast_path=fast_path, stats=stats,
                    check_finite=check_finite)
                for document in documents]
    _count(stats, "batched_documents", len(documents))
    _count(stats, "fast_documents", len(documents))
    windows = [window for document in documents for window in document["windows"]]
    batch = collate_windows(tokenizer, windows, device)
    output = _forward(model, batch, device, autocast_dtype, stats)
    results, combined, start = [], None, 0
    for document in documents:
        end = start + len(document["windows"])
        selected = {key: value[start:end] for key, value in batch.items()}
        active, count, denominator = _parameters(document["windows"], document["head_mask"], device)
        token = _token_loss(output["token_logits"][start:end], selected, active, denominator, token_pos_weight)
        answer = _answer_loss(output["answer_logits"][start:end], document["answer_label"], active, count,
                              answer_pos_weight)
        scale = document.get("scale", 1.)
        if not math.isfinite(scale):
            raise ValueError("Document scale must be finite")
        loss = (token_loss_weight * token + answer_loss_weight * answer) * scale
        combined = loss if combined is None else combined + loss
        results.append((token, answer))
        start = end
    if check_finite:
        _finite(combined)
    _backward(combined, grad_scaler)
    return [_result(token, answer, return_tensors) for token, answer in results]
