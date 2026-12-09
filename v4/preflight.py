"""Exercise the actual detector before any streaming or new checkpoint save."""
from contextlib import nullcontext
import time

import torch

from .checkpoints import capture_rng_state, restore_rng_state
from .model import collate_windows, encode_record


def check_model(model, tokenizer, *, device, dtype=None, max_length=1024):
    """Test real encoder + heads forward/backward without training an example.

    autograd.grad leaves parameter .grad fields intact. Dropout/global RNG and
    each module's training flag are restored, including on runtime failure.
    No optimizer is created or stepped and no data is fetched.
    """
    rng = capture_rng_state()
    modes = [(module, module.training) for module in model.modules()]
    buffers = [(module, dict(module._buffers),
                {name: value.detach().clone() for name, value in module._buffers.items() if value is not None})
               for module in model.modules()]
    started = time.monotonic()
    try:
        model.train()
        windows = encode_record(tokenizer, {"question": "What is two plus two?",
            "answer": "Two plus two is four."}, max_length=min(64, max_length), stride=0)
        batch = collate_windows(tokenizer, windows[:1], device=device)
        inputs = {key: value for key, value in batch.items() if key not in ("token_labels", "token_weights")}
        context = torch.autocast(device_type=torch.device(device).type, dtype=dtype) if dtype is not None else nullcontext()
        with torch.enable_grad(), context:
            output = model(**inputs)
            loss = output["token_logits"].float().square().mean() + output["answer_logits"].float().square().mean()
        if not torch.isfinite(loss).item():
            raise ValueError("Model kontrolünde sonlu olmayan çıktı üretildi.")
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("Modelde eğitilebilir parametre yok.")
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        used = [gradient for gradient in gradients if gradient is not None]
        if not used or any(not torch.isfinite(gradient).all().item() for gradient in used):
            raise ValueError("Model kontrolünde geçersiz gradient üretildi.")
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        return {"status": "passed", "device": str(device), "input_tokens": int(batch["input_ids"].shape[1]),
                "heads": model.num_heads, "forward_backward": True,
                "seconds": round(time.monotonic() - started, 3)}
    except Exception as exc:
        raise RuntimeError("Modelin ileri/geri geçiş kontrolü başarısız. Veri akışı ve yeni checkpoint kaydı "
                           "başlatılmadı. Çalışma zamanı kontrolünü inceleyin ve güncel v4 ile kernel'ı "
                           "yeniden başlatın. Ayrıntı: " + str(exc)) from exc
    finally:
        with torch.no_grad():
            for module, original, values in buffers:
                module._buffers.clear()
                module._buffers.update(original)
                for name, value in values.items():
                    original[name].copy_(value)
        for module, mode in modes:
            module.training = mode
        restore_rng_state(rng)
