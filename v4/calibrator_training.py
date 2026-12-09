"""Fit two MLPs on the five scores of a frozen detector."""
from collections import Counter
import hashlib
from itertools import islice
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .calibrators import Calibrators, extract_features
from .checkpoint_monitor import CheckpointMonitor, append_record, question_key
from .checkpoints import (capture_rng_state, checkpoint_directory, load_training_checkpoint, restore_rng_state,
                          restore_training_state, save_training_checkpoint)
from .data import StreamStats, get_dataset_iterator, stream_fingerprint
from .trainer import StopRequest, runtime
from .utils import write_json


def _document_losses(model, features, answer_label, device):
    # Features may have been created under inference_mode. Autograd needs
    # ordinary tensors to compute gradients of the calibrators' first layers.
    token_targets = features["token_targets"].to(device=device, dtype=torch.float32)
    known = token_targets != -100
    token_loss = torch.zeros((), device=device)
    if bool(known.any()):
        token_heads = features["token_heads"].to(device=device, dtype=torch.float32)[known]
        token_logits = model.calibrators.token(token_heads).reshape(-1)
        token_loss = F.binary_cross_entropy_with_logits(token_logits, token_targets[known])

    answer_heads = features["answer_heads"].to(device=device, dtype=torch.float32).reshape(1, 5)
    if torch.is_inference(answer_heads):
        answer_heads = answer_heads.clone()
    answer_logits = model.calibrators.answer(answer_heads).reshape(-1)
    answer_target = torch.tensor([answer_label], device=device, dtype=torch.float32)
    answer_loss = F.binary_cross_entropy_with_logits(answer_logits, answer_target)
    return token_loss, answer_loss


def train_calibrators(settings, *, base, resume="auto", source_factories=None,
                      stop_controller=None, on_step=None):
    """Train on the original training partition and save standalone checkpoints."""
    settings = dict(settings)
    output = Path(settings["output_dir"]).resolve()
    checkpoint_dir = checkpoint_directory(output, for_write=True).resolve()
    base_path = Path(base["path"]).resolve()
    if (output.is_relative_to(base_path) or base_path.is_relative_to(checkpoint_dir)
            or (base_path.parent.name in {"model_checkpoints", "checkpoints"}
                and output == base_path.parent.parent)):
        raise ValueError("Calibrator eğitimini ayrı bir çıktı klasörüne kaydedin.")

    # A changed split could place examples already seen by the frozen model
    # in its test set. Keep the original split and tokenization contract.
    saved = base["settings"]
    base_fingerprint = stream_fingerprint("train", seed=saved["seed"], test_fraction=saved["test_fraction"],
        shuffle_buffer=saved["shuffle_buffer"], max_samples=saved["max_train_samples"])
    if saved.get("data_fingerprint") != base_fingerprint:
        raise ValueError("Temel checkpoint'in veri protokolü bu V4 sürümüyle uyuşmuyor.")
    for key in ("seed", "test_fraction", "max_length", "stride", "max_question_tokens"):
        settings[key] = saved[key]
    base_id = base.get("base_id")
    if base_id is None:
        with (base_path / "manifest.json").open("rb") as handle:
            base_id = hashlib.file_digest(handle, "sha256").hexdigest()
    settings.update(training_kind="calibrator", calibrator_base_id=base_id)
    settings["data_fingerprint"] = stream_fingerprint("train", seed=settings["seed"],
        test_fraction=settings["test_fraction"], shuffle_buffer=settings["shuffle_buffer"],
        max_samples=settings["max_train_samples"])

    resume_dir = checkpoint_directory(output)
    latest = resume_dir / "latest.json"
    if resume in (None, "none") and latest.exists():
        raise ValueError("Bu çıktı klasöründe checkpoint var. --resume auto veya ayrı bir --output-dir kullanın.")
    if resume == "auto":
        resume_path = resume_dir if latest.is_file() else None
    else:
        resume_path = None if resume in (None, "none") else Path(resume)

    device, precision, dtype = runtime(settings)
    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(settings["seed"])
    model, tokenizer = base["model"], base["tokenizer"]
    if getattr(model, "calibrators", None) is not None:
        raise ValueError("Calibrator eğitimi için beş başlıklı temel checkpoint'i kullanın.")

    model.requires_grad_(False).to(device).eval()
    loaded = None
    if resume_path is None:
        model.calibrators = Calibrators().to(device)
    else:
        loaded = load_training_checkpoint(resume_path, model=model, tokenizer=tokenizer,
            device=device, expected_settings=settings)
    model.calibrators.requires_grad_(True).train()
    parameters = list(model.calibrators.parameters())
    optimizer = torch.optim.AdamW(parameters,
        lr=settings.get("calibrator_learning_rate", settings["head_learning_rate"]),
        weight_decay=settings["weight_decay"], fused=bool(settings["fused_optimizer"] and device == "cuda"))
    progress = {"epoch": 0, "examples_in_epoch": 0, "total_examples": 0,
                "total_optimizer_steps": 0, "completed_epochs": [], "question_hashes": []}
    checkpoint_path = None
    if loaded is not None:
        restore_training_state(loaded, optimizer, restore_rng=False)
        restore_rng_state(loaded["training_state"]["rng"])
        progress, checkpoint_path = loaded["progress"], str(loaded["path"])
        del loaded
    question_hashes = set(base["progress"].get("question_hashes", ()))
    question_hashes.update(progress.get("question_hashes", ()))
    source_counts = Counter(progress.get("source_counts", {}))
    monitor = CheckpointMonitor(settings, source_factories=source_factories)
    stop = stop_controller if stop_controller is not None else StopRequest()
    stats = StreamStats()
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    last_test = None
    updating = False
    committed_rng = capture_rng_state()

    def save(status):
        nonlocal checkpoint_path, last_test
        restore_rng_state(committed_rng)
        progress.update(status=status, question_hashes=sorted(question_hashes), source_counts=dict(source_counts))
        checkpoint_path = str(save_training_checkpoint(checkpoint_dir, model, tokenizer, optimizer, None,
            progress, settings, {"fingerprint": settings["data_fingerprint"], "stats": stats.snapshot()},
            keep_last=settings["keep_checkpoints"]))
        print(f"[KAYIT] Calibrator adım={progress['total_optimizer_steps']} -> {checkpoint_path}", flush=True)
        try:
            write_json(Path(checkpoint_path) / "training_metrics.json", {
                "checkpoint_status": status, "total_examples": progress["total_examples"],
                "optimizer_steps": progress["total_optimizer_steps"], "last_step": progress.get("last_step_metrics"),
                "completed_epochs": progress["completed_epochs"]})
            last_test = monitor.evaluate(model, tokenizer, progress, question_hashes, checkpoint_path,
                stop_requested=lambda: stop.requested,
                skip_reason="Eğitim hatası nedeniyle ara test atlandı." if status == "error" else None)
        except (OSError, ValueError) as exc:
            print(f"[CHECKPOINT TEST] Rapor yazılamadı: {exc}", flush=True)

    print(f"[CALIBRATOR] {device}/{precision} | token ve cevap MLP | ara test={settings['checkpoint_test_samples']}",
          flush=True)
    status = "complete"
    try:
        with stop:
            while progress["epoch"] < settings["epochs"] and not stop.requested:
                stream = get_dataset_iterator("train", epoch=progress["epoch"], seed=settings["seed"],
                    test_fraction=settings["test_fraction"], shuffle_buffer=settings["shuffle_buffer"],
                    max_samples=settings["max_train_samples"], source_factories=source_factories, stats=stats)
                try:
                    cursor = progress["examples_in_epoch"]
                    if cursor:
                        print(f"[DEVAM] {cursor} tamamlanmış örnek eğitim yapılmadan geçiliyor.", flush=True)
                    for _ in range(cursor):
                        if stop.requested:
                            break
                        if next(stream, None) is None:
                            raise ValueError("Kaydedilmiş akış konumu veri uzunluğunu aşıyor.")
                    while not stop.requested:
                        rows = list(islice(stream, settings["gradient_accumulation"]))
                        if not rows or stop.requested:
                            break
                        restore_rng_state(committed_rng)
                        optimizer.zero_grad(set_to_none=True)
                        totals = torch.zeros(2, device=device)
                        for row in rows:
                            with torch.no_grad(), torch.autocast(device, dtype=dtype, enabled=dtype is not None):
                                features = extract_features(model, tokenizer, row, device=device,
                                    max_length=settings["max_length"], stride=settings["stride"],
                                    max_question_tokens=settings["max_question_tokens"],
                                    batch_size=settings["windows_per_forward"])
                            token_loss, answer_loss = _document_losses(model, features, row["answer_label"], device)
                            loss = settings["token_loss_weight"] * token_loss + settings["answer_loss_weight"] * answer_loss
                            (loss / len(rows)).backward()
                            totals += torch.stack((token_loss.detach(), answer_loss.detach()))
                        token_mean, answer_mean = (totals / len(rows)).tolist()
                        if not math.isfinite(token_mean + answer_mean):
                            raise ValueError("Calibrator loss sonlu değil.")
                        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)

                        updating = True
                        optimizer.step()
                        progress["examples_in_epoch"] += len(rows)
                        progress["total_examples"] += len(rows)
                        progress["total_optimizer_steps"] += 1
                        step = progress["total_optimizer_steps"]
                        metrics = {"epoch": progress["epoch"] + 1, "step": step, "examples": len(rows),
                            "examples_in_epoch": progress["examples_in_epoch"], "total_examples": progress["total_examples"],
                            "token_loss": token_mean, "answer_loss": answer_mean,
                            "loss": settings["token_loss_weight"] * token_mean + settings["answer_loss_weight"] * answer_mean}
                        progress["last_step_metrics"] = metrics
                        for row in rows:
                            question_hashes.add(question_key(row))
                            if progress["epoch"] == 0:
                                source_counts[row["dataset"]] += 1
                        committed_rng = capture_rng_state()
                        updating = False

                        append_record(output / "loss_history.jsonl", metrics)
                        if step == 1 or step % settings["log_every"] == 0:
                            print(f"[CALIBRATOR] epoch={metrics['epoch']}/{settings['epochs']} adım={step} "
                                  f"örnek={metrics['total_examples']} loss={metrics['loss']:.6f} "
                                  f"token={token_mean:.6f} cevap={answer_mean:.6f}", flush=True)
                        if on_step is not None:
                            on_step(progress)
                        if not stop.requested and step % settings["checkpoint_every_steps"] == 0:
                            save("running")
                    if stop.requested:
                        break
                    if not progress["examples_in_epoch"]:
                        raise ValueError("Calibrator eğitim akışı boş.")
                    progress["completed_epochs"].append({"epoch": progress["epoch"] + 1,
                                                         "examples": progress["examples_in_epoch"]})
                    progress.update(epoch=progress["epoch"] + 1, examples_in_epoch=0)
                    save("complete" if progress["epoch"] == settings["epochs"] else "running")
                finally:
                    stream.close()
            if stop.requested and progress["epoch"] < settings["epochs"]:
                status = "interrupted"
                if progress["total_optimizer_steps"]:
                    save(status)
    except KeyboardInterrupt:
        status = "interrupted"
        if not updating and progress["total_optimizer_steps"]:
            optimizer.zero_grad(set_to_none=True)
            save(status)
    except Exception:
        if not updating and progress["total_optimizer_steps"]:
            optimizer.zero_grad(set_to_none=True)
            save("error")
        raise

    report = {"status": status, "training_kind": "calibrator", "base_id": base_id,
        "base_source": base.get("base_source", str(base_path)), "base_revision": base.get("base_revision"),
        "trainable_parameters": {name: sum(p.numel() for p in layer.parameters())
                                  for name, layer in (("token", model.calibrators.token), ("answer", model.calibrators.answer))},
        "checkpoint": checkpoint_path, "optimizer_steps": progress["total_optimizer_steps"],
        "total_examples": progress["total_examples"], "progress": progress, "last_checkpoint_test": last_test,
        "stream": stats.snapshot(), "runtime": {"device": device, "precision": precision},
        "seconds_this_session": time.monotonic() - started}
    write_json(output / "training_report.json", report)
    return report
