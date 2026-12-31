"""Precision policy and bounded CPU preparation for the encoder trainer."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import copy
import random
import time

import torch

from encoder_detector import encode_record
from encoder_training import documents_backward


def training_precision(device, requested="auto"):
    if requested not in ("auto", "fp32", "bf16", "fp16"):
        raise ValueError("precision auto/fp32/bf16/fp16 olmalı.")
    if torch.device(device).type != "cuda":
        if requested not in ("auto", "fp32"):
            raise ValueError("Karma hassasiyetli eğitim CUDA gerektiriyor; CPU için precision=fp32 kullanın.")
        return "fp32", None
    selected = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if requested == "auto" else requested
    if selected == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("Bu GPU BF16 desteklemiyor; precision=fp16 veya fp32 kullanın.")
    return selected, {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[selected]


def prepared_training_groups(dataset, tokenizer, order, settings, cache):
    """Prepare at most one optimizer group ahead; preserve the selected row order."""
    size = settings["gradient_accumulation"]

    def prepare(indices):
        result = []
        for index in indices:
            row = dataset[index]
            windows = cache.get(row) if cache is not None else encode_record(
                tokenizer, row, settings["max_length"], settings["stride"], settings.get("max_question_tokens"))
            result.append((row, windows))
        return result

    groups = (order[start:start + size] for start in range(0, len(order), size))
    if not settings.get("prefetch", True):
        for indices in groups:
            yield prepare(indices)
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="encoder-input") as executor:
        first = next(groups, None)
        future = executor.submit(prepare, first) if first is not None else None
        while future is not None:
            current = future.result()
            following = next(groups, None)
            future = executor.submit(prepare, following) if following is not None else None
            yield current


def packed_documents(documents, max_windows, max_documents):
    """Bucket only inside an unchanged optimizer group, preserving per-doc loss."""
    pending, count = [], 0
    for document in sorted(documents, key=lambda d: (len(d["windows"]), len(d["windows"][0]["input_ids"]))):
        size = len(document["windows"])
        if pending and (count + size > max_windows or len(pending) >= max_documents):
            yield pending
            pending, count = [], 0
        pending.append(document)
        count += size
        if size > max_windows:
            yield pending
            pending, count = [], 0
    if pending:
        yield pending


def execute_epochs(model, tokenizer, dataset, indices, settings, optimizer,
                   token_pos_weight, answer_pos_weight):
    """Keep the old effective document batch and objective while accelerating execution."""
    from encoder_cache import WindowCache
    device = settings["device"]
    cuda = torch.device(device).type == "cuda"
    precision, dtype = training_precision(device, settings.get("precision", "auto"))
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None
    # Fast tokenizer backends mutate temporary truncation settings. Give input
    # prefetch its own backend while the GPU thread calls tokenizer.pad().
    input_tokenizer = copy.deepcopy(tokenizer) if settings.get("prefetch", True) else tokenizer
    cache = WindowCache(settings["cache_dir"], input_tokenizer, max_length=settings["max_length"],
                        stride=settings["stride"], max_question_tokens=settings.get("max_question_tokens")) \
        if settings.get("token_cache", True) else None
    name = torch.cuda.get_device_name(device) if cuda else "CPU"
    print(f"[AYGIT] {name} | device={device} | precision={precision} | "
          f"pencere/batch={settings['windows_per_forward']} | etkin belge batch={settings['gradient_accumulation']}", flush=True)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    rng = random.Random(settings["seed"])
    epochs, steps, skipped = [], 0, 0
    truncated = Counter()
    warning = False
    execution = {}
    try:
        for epoch in range(settings["epochs"]):
            model.train()
            order = list(indices)
            rng.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            token_total = torch.zeros((), device=device)
            answer_total = torch.zeros((), device=device)
            processed = windows_seen = last_log = 0
            epoch_started = time.monotonic()
            prepared = prepared_training_groups(dataset, input_tokenizer, order, settings, cache)
            try:
                for group in prepared:
                    documents = []
                    for row, windows in group:
                        if epoch == 0 and any(w["question_truncated"] for w in windows):
                            truncated[row.get("dataset", "unknown")] += 1
                            if not warning:
                                print("[BAĞLAM] Uzun soru/kaynak metni token bütçesine göre kırpılıyor. "
                                      "Kaynağın tamamı encoder'a ulaşmayabilir; sayılar eğitim raporuna yazılacak.", flush=True)
                                warning = True
                        head_mask = torch.tensor([rng.random() < settings["bootstrap_probability"] for _ in range(5)])
                        if not head_mask.any():
                            head_mask[rng.randrange(5)] = True
                        documents.append(dict(windows=windows, answer_label=row["answer_label"],
                                              head_mask=head_mask, scale=1. / len(group)))
                        windows_seen += len(windows)
                    group_loss = torch.zeros((), device=device)
                    for pack in packed_documents(documents, settings["windows_per_forward"],
                                                 settings.get("document_batch_size", 4)):
                        losses = documents_backward(model, tokenizer, pack, device=device,
                            windows_per_forward=settings["windows_per_forward"],
                            token_pos_weight=token_pos_weight, answer_pos_weight=answer_pos_weight,
                            token_loss_weight=settings["token_loss_weight"], answer_loss_weight=settings["answer_loss_weight"],
                            autocast_dtype=dtype, grad_scaler=scaler, return_tensors=True,
                            fast_path=settings.get("fast_path", True), stats=execution, check_finite=False)
                        for token_loss, answer_loss in losses:
                            token_total += token_loss
                            answer_total += answer_loss
                            group_loss += token_loss + answer_loss
                    if not torch.isfinite(group_loss):
                        raise ValueError("Eğitim kaybı sonlu değil; optimizer adımı uygulanmadı.")
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    if scaler is not None:
                        previous_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() < previous_scale:
                            skipped += 1
                        else:
                            steps += 1
                    else:
                        if not torch.isfinite(norm):
                            raise ValueError("Gradyanlar sonlu değil; optimizer adımı uygulanmadı.")
                        optimizer.step()
                        steps += 1
                    optimizer.zero_grad(set_to_none=True)
                    processed += len(group)
                    if processed - last_log >= 10 or processed == len(order):
                        elapsed = time.monotonic() - epoch_started
                        rate = processed / max(elapsed, 1e-9)
                        print(f"[EĞİTİM] epoch={epoch + 1}/{settings['epochs']} örnek={processed}/{len(order)} "
                              f"token_loss={float(token_total) / processed:.4f} answer_loss={float(answer_total) / processed:.4f} "
                              f"örnek/sn={rate:.2f} kalan={(len(order)-processed) / max(rate,1e-9) / 60:.1f} dk "
                              f"süre={elapsed / 60:.1f} dk", flush=True)
                        last_log = processed
            finally:
                prepared.close()  # Join prefetch before the SQLite cache can close.
            if cuda:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - epoch_started
            epochs.append(dict(epoch=epoch + 1, token_loss=float(token_total) / len(order),
                               answer_loss=float(answer_total) / len(order), seconds=elapsed,
                               documents_per_second=len(order) / max(elapsed, 1e-9), windows=windows_seen))
            if cache is not None:
                cache.flush()
        cache_stats = dict(cache.stats) if cache is not None else {"enabled": False}
        peak = torch.cuda.max_memory_allocated(device) if cuda else 0
        return {"epochs": epochs, "optimizer_steps": steps, "skipped_optimizer_steps": skipped,
                "question_truncated_documents": sum(truncated.values()),
                "question_truncated_by_dataset": dict(truncated), "execution": execution,
                "token_cache": cache_stats, "training_seconds": time.monotonic() - started,
                "runtime": {"device": device, "device_name": name, "precision": precision,
                            "fused_optimizer": bool(optimizer.defaults.get("fused")),
                            "peak_cuda_allocated_bytes": peak}}
    finally:
        if cache is not None:
            cache.close()
