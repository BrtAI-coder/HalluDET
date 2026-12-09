"""Portable online training with checkpoints at committed optimizer boundaries."""
from collections import Counter
import hashlib
from itertools import chain, islice
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from .cache import WindowCache
from .backbone import load_encoder
from .checkpoints import (capture_rng_state, load_training_checkpoint, resolve_checkpoint, checkpoint_directory,
                          migrate_legacy_checkpoint_directory,
                          restore_rng_state, restore_training_state, save_training_checkpoint)
from .data import get_dataset_iterator, StreamStats, stream_fingerprint, SOURCE_MANIFEST
from .engine import documents_backward
from .model import SharedEncoderDetector, encode_record
from .utils import nested_tuple, write_json
from .preflight import check_model
from .checkpoint_monitor import CheckpointMonitor, append_record
from .transport import TRANSPORT_VERSION


class StopRequest:
    """First SIGINT requests a boundary save; a second interrupt forces exit."""
    def __init__(self):
        self.requested = False
        self.previous = None

    def request(self, *_):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print("[DURDURMA] Geçerli optimizer adımı tamamlanınca ara kayıt alınacak. Lütfen bekleyin.", flush=True)

    def __enter__(self):
        if hasattr(signal, "SIGINT"):
            try:
                self.previous = signal.signal(signal.SIGINT, self.request)
            except ValueError:  # A non-main worker thread cannot own signal handlers.
                pass
        return self

    def __exit__(self, *_):
        if self.previous is not None:
            signal.signal(signal.SIGINT, self.previous)


def runtime(settings):
    device = settings["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA yok. GPU çalışma zamanı seçin veya --device cpu kullanın.")
    requested = settings["precision"]
    if device == "cpu":
        if requested not in ("auto", "fp32"):
            raise ValueError("CPU eğitimi precision=fp32 kullanır.")
        return device, "fp32", None
    selected = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if requested == "auto" else requested
    if selected == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("Bu GPU BF16 desteklemiyor; auto/fp16 kullanın.")
    return device, selected, {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[selected]


def _model(settings, device):
    from transformers import AutoConfig, AutoTokenizer
    options = {"revision": settings["encoder_revision"], "cache_dir": settings["hf_cache_dir"]}
    config = AutoConfig.from_pretrained(settings["encoder"], **options)
    tokenizer_options = {"fix_mistral_regex": False} if config.model_type in ("bert", "distilbert") else {}
    tokenizer = AutoTokenizer.from_pretrained(settings["encoder"], use_fast=True, **options, **tokenizer_options)
    encoder = load_encoder(settings["encoder"], config=config, **options)
    limit = getattr(config, "max_position_embeddings", 0)
    if limit and settings["max_length"] > limit:
        raise ValueError(f"Requested {settings['max_length']} tokens exceeds encoder limit {limit}")
    return SharedEncoderDetector(encoder, dropout=settings["dropout"]).to(device), tokenizer


def _question_key(row):
    return hashlib.sha256(" ".join(row["question"].casefold().split()).encode()).hexdigest()


def _class_weights(rows):
    labels = Counter()
    positive = negative = 0.
    for row in rows:
        labels[row["answer_label"]] += 1
        if row.get("token_char_labels") is not None:
            for span in row["token_char_labels"]:
                length = span["end"] - span["start"]
                positive += length * span["label"]
                negative += length * (1 - span["label"])
        else:
            amount = sum(s["end"] - s["start"] for s in row.get("char_spans", []) if s.get("label", 1) == 1)
            positive += amount
            if row.get("annotations_complete"):
                negative += max(0, len(row["answer"]) - amount)
    return {"token": min(20., max(.05, negative / max(positive, 1.))),
            "answer": min(20., max(.05, labels[0] / max(labels[1], 1))),
            "warmup_rows": len(rows), "label_counts": dict(labels),
            "policy": "Frozen estimate from the first bounded training warmup; no test labels or full-corpus prepass."}


def _packs(documents, settings):
    pending, count = [], 0
    for document in sorted(documents, key=lambda d: (len(d["windows"]), len(d["windows"][0]["input_ids"]))):
        size = len(document["windows"])
        if pending and (count + size > settings["windows_per_forward"] or len(pending) >= settings["document_batch_size"]):
            yield pending
            pending, count = [], 0
        pending.append(document)
        count += size
        if size > settings["windows_per_forward"]:
            yield pending
            pending, count = [], 0
    if pending:
        yield pending


def _initial_progress(seed):
    return {"epoch": 0, "examples_in_epoch": 0, "total_examples": 0, "total_optimizer_steps": 0,
            "skipped_optimizer_steps": 0, "completed_epochs": [], "class_weights": None,
            "epoch_token_loss_sum": 0., "epoch_answer_loss_sum": 0., "question_hashes": [],
            "source_counts": {}, "label_counts": {}, "mask_rng_state": random.Random(seed).getstate()}


def train(settings, *, resume="auto", source_factories=None, stop_controller=None, on_step=None):
    """Stream examples; resume skips committed rows before performing any backward."""
    from .runtime import configure_runtime, smoke_check
    runtime_policy = configure_runtime()
    settings = dict(settings)
    settings["data_fingerprint"] = stream_fingerprint("train", seed=settings["seed"],
        test_fraction=settings["test_fraction"], shuffle_buffer=settings["shuffle_buffer"],
        max_samples=settings["max_train_samples"])
    output = Path(settings["output_dir"])
    checkpoint_dir = checkpoint_directory(output, for_write=True)
    output.mkdir(parents=True, exist_ok=True)
    if resume == "auto":
        migration = migrate_legacy_checkpoint_directory(output)
        if migration["status"] == "migrated":
            print(f"[KAYIT KLASÖRÜ] Eski kayıtlar model_checkpoints adına geçirildi: {migration['new_directory']}", flush=True)
    if checkpoint_dir.exists() and not checkpoint_dir.is_dir():
        raise ValueError(f"Checkpoint hedefi bir klasör olmalı: {checkpoint_dir}")
    device, precision, dtype = runtime(settings)
    torch.set_num_threads(settings["cpu_threads"])
    hardware_preflight = smoke_check(device=device, precision=precision, torch_module=torch)
    print(f"[ÇALIŞMA ZAMANI] {device}/{precision}: bmm ve SDPA ileri/geri geçiş kontrolü başarılı.", flush=True)
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    os.environ.setdefault("HF_HOME", settings["hf_cache_dir"])
    resume_dir = checkpoint_directory(output)
    latest = resume_dir / "latest.json"
    if resume in (None, "none") and latest.exists():
        raise ValueError("Bu çıktı klasöründe checkpoint var; --resume auto veya yeni --output-dir kullanın.")
    path = resume_dir if resume == "auto" and latest.exists() else None
    if resume not in (None, "none", "auto"):
        path = Path(resume)
    loaded = None
    if path is not None:
        loaded = load_training_checkpoint(path, device=device, expected_settings=settings)
        model, tokenizer, progress = loaded["model"], loaded["tokenizer"], loaded["progress"]
    else:
        model, tokenizer = _model(settings, device)
        progress = _initial_progress(settings["seed"])
    if settings["freeze_encoder"]:
        model.encoder.requires_grad_(False)
    print("[MODEL KONTROLÜ] Gerçek encoder ve beş başlık için ileri/geri geçiş deneniyor.", flush=True)
    model_preflight = check_model(model, tokenizer, device=device, dtype=dtype, max_length=settings["max_length"])
    print("[MODEL KONTROLÜ] Başarılı; veri akışı başlatılabilir.", flush=True)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": settings["learning_rate"]},
        {"params": model.heads.parameters(), "lr": settings["head_learning_rate"]}],
        weight_decay=settings["weight_decay"], fused=bool(settings["fused_optimizer"] and device == "cuda"))
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None
    pending_rng = None
    if loaded is not None:
        restore_training_state(loaded, optimizer, scaler, restore_rng=False)
        pending_rng = loaded["training_state"]["rng"]
        loaded["training_state"].pop("optimizer", None)
    cache = WindowCache(settings["cache_dir"], tokenizer, max_length=settings["max_length"],
                        stride=settings["stride"], max_question_tokens=settings["max_question_tokens"]) if settings["token_cache"] else None
    stop = stop_controller if stop_controller is not None else StopRequest()
    question_hashes = set(progress["question_hashes"])
    source_counts = Counter(progress["source_counts"])
    label_counts = Counter({int(k): v for k, v in progress["label_counts"].items()})
    mask_rng = random.Random()
    mask_rng.setstate(nested_tuple(progress["mask_rng_state"]))
    stats, execution = StreamStats(), {}
    monitor = CheckpointMonitor(settings, source_factories=source_factories)
    last_checkpoint_test = None
    checkpoint_path = str(loaded["path"]) if loaded is not None else None
    status, in_optimizer_step, committed = "running", False, True
    committed_rng = pending_rng if pending_rng is not None else capture_rng_state()
    started = time.monotonic()

    def save(status_value):
        nonlocal checkpoint_path, pending_rng, last_checkpoint_test
        # I/O can touch global RNG even between committed training steps.
        # Checkpoints must capture the training sequence, not library setup.
        restore_rng_state(pending_rng if pending_rng is not None else committed_rng)
        pending_rng = None
        progress.update(status=status_value, question_hashes=sorted(question_hashes),
                        source_counts=dict(source_counts), label_counts=dict(label_counts),
                        mask_rng_state=mask_rng.getstate())
        checkpoint_path = str(save_training_checkpoint(checkpoint_dir, model, tokenizer, optimizer, scaler,
            progress, settings, {"fingerprint": settings["data_fingerprint"], "stats": stats.snapshot()},
            keep_last=settings["keep_checkpoints"]))
        print(f"[KAYIT] adım={progress['total_optimizer_steps']} epoch={progress['epoch']} "
              f"işlenmiş={progress['examples_in_epoch']} -> {checkpoint_path}", flush=True)
        try:
            write_json(Path(checkpoint_path) / "training_metrics.json", {
                "checkpoint_status": status_value, "optimizer_steps": progress["total_optimizer_steps"],
                "skipped_optimizer_steps": progress["skipped_optimizer_steps"],
                "epoch": progress["epoch"], "examples_in_epoch": progress["examples_in_epoch"],
                "total_examples": progress["total_examples"], "last_step": progress.get("last_step_metrics"),
                "completed_epochs": progress["completed_epochs"]})
            last_checkpoint_test = monitor.evaluate(model, tokenizer, progress, question_hashes, checkpoint_path,
                stop_requested=lambda: stop.requested,
                skip_reason="Eğitim hatası nedeniyle test atlandı; model kaydı korundu." if status_value == "error" else None)
        except Exception as exc:
            print(f"[CHECKPOINT TEST] Rapor yazılamadı; model kaydı korundu: {type(exc).__name__}: {exc}", flush=True)

    name = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    print(f"[AYGIT] {name} | {device} | {precision} | toplam pencere={settings['max_length']}", flush=True)
    try:
        with stop:
            while progress["epoch"] < settings["epochs"] and not stop.requested:
                model.train()
                stream = get_dataset_iterator("train", epoch=progress["epoch"], seed=settings["seed"],
                    test_fraction=settings["test_fraction"], shuffle_buffer=settings["shuffle_buffer"],
                    max_samples=settings["max_train_samples"], source_factories=source_factories, stats=stats)
                active = stream
                epoch_started = time.monotonic()
                try:
                    cursor = progress["examples_in_epoch"]
                    if cursor:
                        print(f"[DEVAM] {cursor} tamamlanmış örnek yeniden okunup eğitilmeden atlanıyor.", flush=True)
                    for _ in range(cursor):
                        if stop.requested:
                            break
                        try:
                            next(stream)
                        except StopIteration as exc:
                            raise ValueError("Kaydedilmiş akış konumu veri uzunluğunu aşıyor.") from exc
                    if stop.requested:
                        break
                    if progress["class_weights"] is None:
                        warmup = []
                        for row in islice(stream, settings["weight_warmup_samples"]):
                            warmup.append(row)
                            if stop.requested:
                                break
                        if stop.requested:
                            break
                        if not warmup:
                            raise ValueError("Eğitim akışı boş.")
                        progress["class_weights"] = _class_weights(warmup)
                        active = chain(warmup, stream)
                        print(f"[VERİ] Sınıf ağırlıkları ilk {len(warmup)} eğitim örneğinden kestirildi; tam veri ön taraması yok.", flush=True)
                    if pending_rng is not None:
                        restore_rng_state(pending_rng)
                        pending_rng = None
                    committed_rng = capture_rng_state()
                    if checkpoint_path is None:
                        save("running")
                    while not stop.requested:
                        rows = list(islice(active, settings["gradient_accumulation"]))
                        if stop.requested or not rows:
                            break
                        committed = False
                        optimizer.zero_grad(set_to_none=True)
                        documents = []
                        for row in rows:
                            windows = cache.get(row) if cache is not None else encode_record(tokenizer, row,
                                settings["max_length"], settings["stride"], settings["max_question_tokens"])
                            mask = torch.tensor([mask_rng.random() < settings["bootstrap_probability"] for _ in range(5)])
                            if not mask.any():
                                mask[mask_rng.randrange(5)] = True
                            documents.append(dict(windows=windows, answer_label=row["answer_label"], head_mask=mask, scale=1 / len(rows)))
                        # Network/tokenizer/library setup must not change the
                        # model's random sequence when a stream is replayed.
                        restore_rng_state(committed_rng)
                        totals = torch.zeros(2, device=device)
                        for pack in _packs(documents, settings):
                            losses = documents_backward(model, tokenizer, pack, device=device,
                                windows_per_forward=settings["windows_per_forward"],
                                token_pos_weight=progress["class_weights"]["token"],
                                answer_pos_weight=progress["class_weights"]["answer"],
                                token_loss_weight=settings["token_loss_weight"], answer_loss_weight=settings["answer_loss_weight"],
                                autocast_dtype=dtype, grad_scaler=scaler, return_tensors=True,
                                fast_path=settings["fast_path"], stats=execution, check_finite=False)
                            for token_loss, answer_loss in losses:
                                totals += torch.stack((token_loss, answer_loss))
                        token_sum, answer_sum = totals.detach().cpu().tolist()
                        if not math.isfinite(token_sum + answer_sum):
                            raise ValueError("Non-finite training loss; optimizer step was not committed")
                        if scaler is not None:
                            scaler.unscale_(optimizer)
                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        if scaler is None and not torch.isfinite(norm):
                            raise ValueError("Non-finite gradients; optimizer step was not committed")
                        in_optimizer_step = True
                        if scaler is not None:
                            previous_scale = scaler.get_scale()
                            scaler.step(optimizer)
                            scaler.update()
                            skipped = scaler.get_scale() < previous_scale
                        else:
                            optimizer.step()
                            skipped = False
                        progress["total_optimizer_steps"] += int(not skipped)
                        progress["skipped_optimizer_steps"] += int(skipped)
                        progress["examples_in_epoch"] += len(rows)
                        progress["total_examples"] += len(rows)
                        progress["epoch_token_loss_sum"] += token_sum
                        progress["epoch_answer_loss_sum"] += answer_sum
                        token_mean, answer_mean = token_sum / len(rows), answer_sum / len(rows)
                        step_metrics = {
                            "epoch": progress["epoch"] + 1,
                            "step": progress["total_optimizer_steps"],
                            "attempt": progress["total_optimizer_steps"] + progress["skipped_optimizer_steps"],
                            "examples": len(rows), "examples_in_epoch": progress["examples_in_epoch"],
                            "total_examples": progress["total_examples"],
                            "token_loss": token_mean, "answer_loss": answer_mean,
                            "loss": settings["token_loss_weight"] * token_mean + settings["answer_loss_weight"] * answer_mean,
                            "optimizer_step_skipped": bool(skipped)}
                        progress["last_step_metrics"] = step_metrics
                        for row in rows:
                            question_hashes.add(_question_key(row))
                            if progress["epoch"] == 0:
                                source_counts[row["dataset"]] += 1
                                label_counts[row["answer_label"]] += 1
                        progress["mask_rng_state"] = mask_rng.getstate()
                        committed_rng = capture_rng_state()
                        committed, in_optimizer_step = True, False
                        optimizer.zero_grad(set_to_none=True)
                        elapsed = time.monotonic() - epoch_started
                        print(f"[EĞİTİM] epoch={progress['epoch']+1}/{settings['epochs']} "
                              f"örnek={progress['examples_in_epoch']} adım={step_metrics['step']} "
                              f"deneme={step_metrics['attempt']} loss={step_metrics['loss']:.6f} "
                              f"token_loss={token_mean:.6f} cevap_loss={answer_mean:.6f} "
                              f"optimizer={'atlandı' if skipped else 'güncellendi'} süre={elapsed/60:.1f} dk", flush=True)
                        append_record(output / "loss_history.jsonl", step_metrics)
                        if on_step is not None:
                            on_step(progress)
                        steps = progress["total_optimizer_steps"]
                        if not stop.requested and steps and not skipped and steps % settings["checkpoint_every_steps"] == 0:
                            save("running")
                    if stop.requested:
                        break
                    count = progress["examples_in_epoch"]
                    if not count:
                        raise ValueError("Eğitim akışı boş.")
                    progress["completed_epochs"].append(dict(epoch=progress["epoch"] + 1, examples=count,
                        token_loss=progress["epoch_token_loss_sum"] / count,
                        answer_loss=progress["epoch_answer_loss_sum"] / count,
                        loss=(settings["token_loss_weight"] * progress["epoch_token_loss_sum"]
                              + settings["answer_loss_weight"] * progress["epoch_answer_loss_sum"]) / count))
                    progress.update(epoch=progress["epoch"] + 1, examples_in_epoch=0,
                                    epoch_token_loss_sum=0., epoch_answer_loss_sum=0.)
                    save("complete" if progress["epoch"] == settings["epochs"] else "running")
                finally:
                    stream.close()
            status = "interrupted" if stop.requested and progress["epoch"] < settings["epochs"] else "complete"
            if status == "interrupted":
                save(status)
    except KeyboardInterrupt:
        status = "interrupted"
        if not in_optimizer_step:
            optimizer.zero_grad(set_to_none=True)
            if not committed:
                restore_rng_state(committed_rng)
                mask_rng.setstate(nested_tuple(progress["mask_rng_state"]))
            save(status)
        else:
            print("[DURDURMA] Optimizer sırasında zorla kesildi; son tamamlanmış disk kaydı korunuyor.", flush=True)
    except Exception:
        if not in_optimizer_step:
            optimizer.zero_grad(set_to_none=True)
            if not committed:
                restore_rng_state(committed_rng)
                mask_rng.setstate(nested_tuple(progress["mask_rng_state"]))
            save("error")
        raise
    finally:
        if cache is not None:
            cache.close()
    report = {"status": status, "training_samples": progress["examples_in_epoch"] if progress["epoch"] == 0 else progress["completed_epochs"][0]["examples"],
        "total_examples": progress["total_examples"], "optimizer_steps": progress["total_optimizer_steps"],
        "progress": progress, "checkpoint": checkpoint_path, "seconds_this_session": time.monotonic() - started,
        "runtime": {"device": device, "device_name": name, "precision": precision, "policy": runtime_policy},
        "hardware_preflight": hardware_preflight,
        "model_preflight": model_preflight,
        "last_checkpoint_test": last_checkpoint_test,
        "stream_transport_version": TRANSPORT_VERSION,
        "stream": stats.snapshot(), "source_manifest": SOURCE_MANIFEST,
        "execution": execution, "cache": dict(cache.stats) if cache is not None else None}
    write_json(output / "training_report.json", report)
    print(f"[{'TAMAMLANDI' if status == 'complete' else 'DURAKLATILDI'}] {output}", flush=True)
    return report
