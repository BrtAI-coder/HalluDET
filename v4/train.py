"""Standalone Jupyter/Colab entry point: online data, safe checkpointing and resume."""
import argparse
import json
import math
import sys
from pathlib import Path

# Keep the upload folder flat after importing the CLI in a notebook.
sys.dont_write_bytecode = True

if __package__:
    from .halludet.runtime import prepare_environment, configure_runtime
else:
    from halludet.runtime import prepare_environment, configure_runtime
prepare_environment()
configure_runtime()

if __package__:
    from .halludet.config import load_config
    from .halludet.trainer import train
    from .halludet.evaluation import evaluate, score
else:
    from halludet.config import load_config
    from halludet.trainer import train
    from halludet.evaluation import evaluate, score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "train.json"))
    parser.add_argument("--mode", choices=("T", "C", "calibrator", "E", "U"), default="T")
    parser.add_argument("--resume", default="auto", help="auto, none, calibrator or a compatible checkpoint path")
    parser.add_argument("--checkpoint")
    parser.add_argument("--base-model", default="bertug1911/HalluDET", help="Calibrator için Hub deposu veya yerel checkpoint")
    parser.add_argument("--base-revision", help="Temel modelin Hub dalı, etiketi veya commit kimliği")
    parser.add_argument("--calibrator-learning-rate", type=float, default=0.001)
    parser.add_argument("--calibrator-resume", default="auto", help="auto, none veya calibrator checkpoint yolu")
    for key in ("output_dir", "cache_dir", "hf_cache_dir", "encoder", "encoder_revision"):
        parser.add_argument("--" + key.replace("_", "-"))
    for key in ("max_train_samples", "max_test_samples", "epochs", "max_length", "windows_per_forward",
                "gradient_accumulation", "shuffle_buffer", "weight_warmup_samples", "checkpoint_every_steps",
                "checkpoint_test_samples", "keep_checkpoints", "log_every", "cpu_threads"):
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"))
    parser.add_argument("--question")
    parser.add_argument("--answer")
    parser.add_argument("--input-json")
    parser.add_argument("--output-json")
    arguments = vars(parser.parse_args(argv))
    config, mode, resume, checkpoint = (arguments.pop(name) for name in ("config", "mode", "resume", "checkpoint"))
    question, answer, input_json, output_json = (arguments.pop(name) for name in ("question", "answer", "input_json", "output_json"))
    base_model, base_revision, calibrator_lr, calibrator_resume = (arguments.pop(name) for name in
        ("base_model", "base_revision", "calibrator_learning_rate", "calibrator_resume"))
    settings = load_config(config, arguments)
    if mode in ("C", "calibrator") or (mode == "T" and resume == "calibrator"):
        if not math.isfinite(calibrator_lr) or calibrator_lr <= 0:
            parser.error("--calibrator-learning-rate sonlu ve pozitif olmalı")
        if __package__:
            from .halludet.calibrator_base import load_base_checkpoint
            from .halludet.calibrator_training import train_calibrators
            from .halludet.trainer import runtime
        else:
            from halludet.calibrator_base import load_base_checkpoint
            from halludet.calibrator_training import train_calibrators
            from halludet.trainer import runtime
        if not arguments["output_dir"]:
            output = Path(settings["output_dir"])
            settings["output_dir"] = str(output.with_name(output.name + "_calibrator"))
        settings["calibrator_learning_rate"] = calibrator_lr
        device, _, _ = runtime(settings)
        base = load_base_checkpoint(base_model, revision=base_revision, cache_dir=settings["hf_cache_dir"], device=device)
        return train_calibrators(settings, base=base, resume=calibrator_resume)
    if mode == "T":
        return train(settings, resume=resume)
    if mode == "E":
        return evaluate(settings, checkpoint=checkpoint)
    if input_json:
        row = json.loads(Path(input_json).read_text(encoding="utf-8-sig"))
        question, answer = row["question"], row["answer"]
    if not isinstance(question, str) or not isinstance(answer, str) or not question.strip() or not answer.strip():
        parser.error("U mode requires --question and --answer, or --input-json")
    result = score(settings, question, answer, checkpoint=checkpoint)
    if output_json:
        if __package__:
            from .halludet.utils import write_json
        else:
            from halludet.utils import write_json
        write_json(output_json, result)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    try:
        payload.encode(getattr(sys.stdout, "encoding", None) or "utf-8")
    except UnicodeEncodeError:
        payload = json.dumps(result, ensure_ascii=True, indent=2)
    print(payload)
    return result


if __name__ == "__main__":
    main()
