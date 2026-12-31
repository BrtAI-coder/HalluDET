"""A refreshed notebook must not replace a long run's saved N with its demo N."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from halludet.config import load_config
from halludet.notebook_resume import prepare_resume_settings


def write_metadata_checkpoint(output, saved, *, legacy=False, epoch=0):
    root = output / ("checkpoints" if legacy else "model_checkpoints")
    checkpoint = root / "checkpoint-000000015069-aaaaaaaaaaaa"
    files = {}
    for name in ("heads.safetensors", "training_state.pt", "encoder/config.json",
                 "encoder/model.safetensors", "tokenizer/tokenizer_config.json"):
        path = checkpoint / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"metadata test fixture; not model tensors")
        files[name] = {"bytes": path.stat().st_size, "sha256": "0" * 64}
    manifest = {"format": "halludet-checkpoint-v1", "complete": True, "files": files,
                "settings": saved, "progress": {"epoch": epoch, "examples_in_epoch": 60276,
                "total_examples": 60276, "total_optimizer_steps": 15069,
                "skipped_optimizer_steps": 0, "status": "error", "completed_epochs": []}}
    data = json.dumps(manifest).encode()
    (checkpoint / "manifest.json").write_bytes(data)
    (root / "latest.json").write_text(json.dumps({"checkpoint": checkpoint.name,
        "manifest_sha256": hashlib.sha256(data).hexdigest()}), encoding="utf-8")
    return checkpoint


@pytest.mark.parametrize("legacy", [False, True])
def test_restore_original_training_config_and_progress_keep_current_runtime(tmp_path, legacy, monkeypatch):
    output = tmp_path / "run"
    saved = load_config(overrides={"output_dir": str(output), "max_train_samples": 200000, "epochs": 4,
        "learning_rate": 8e-6, "head_learning_rate": 9e-5, "gradient_accumulation": 8,
        "seed": 94, "shuffle_buffer": 73, "device": "cuda", "precision": "bf16",
        "checkpoint_every_steps": 100, "checkpoint_test_samples": 20, "keep_checkpoints": 0,
        "cache_dir": str(tmp_path / "old_cache")})
    saved["data_fingerprint"] = "saved-fingerprint-is-not-a-config-field"
    saved["old_internal_metadata"] = "must not leak into generated config"
    before = copy.deepcopy(saved)
    checkpoint = write_metadata_checkpoint(output, saved, legacy=legacy)
    current = load_config(overrides={"max_train_samples": 1000, "epochs": 3, "device": "cpu",
        "precision": "fp32", "checkpoint_every_steps": 250, "checkpoint_test_samples": 100,
        "keep_checkpoints": 2, "cache_dir": str(tmp_path / "current_cache"), "log_every": 1})
    # The settings helper must inspect only metadata, never hash the dummy
    # model weights or deserialize the optimizer/scaler payload.
    import halludet.checkpoints as checkpoints
    original_sha = checkpoints._sha256

    def metadata_hash_only(path):
        assert Path(path).name == "manifest.json"
        return original_sha(path)

    monkeypatch.setattr(checkpoints, "_sha256", metadata_hash_only)
    result = prepare_resume_settings(output, current)
    merged = result["settings"]
    assert result["restored"] and result["checkpoint"] == str(checkpoint)
    for name in ("max_train_samples", "epochs", "learning_rate", "head_learning_rate",
                 "gradient_accumulation", "seed", "shuffle_buffer"):
        assert merged[name] == saved[name]
    for name in ("device", "precision", "checkpoint_every_steps", "checkpoint_test_samples", "keep_checkpoints",
                 "cache_dir", "hf_cache_dir", "log_every"):
        assert merged[name] == current[name]
    assert merged["output_dir"] == str(output.resolve())
    assert "data_fingerprint" not in merged and "old_internal_metadata" not in merged
    assert result["progress"]["total_examples"] == 60276
    assert result["progress"]["total_optimizer_steps"] == 15069
    assert not result["already_complete"] and saved == before
    # The returned dictionary is accepted as a normal generated train config.
    load_config(overrides=merged)


def test_fresh_auto_run_keeps_demo_settings_without_creating_output(tmp_path):
    output = tmp_path / "new_run"
    current = load_config(overrides={"max_train_samples": 1000, "epochs": 3})
    result = prepare_resume_settings(output, current)
    assert not result["restored"] and result["checkpoint"] is None and result["progress"] is None
    assert result["settings"]["max_train_samples"] == 1000
    assert result["settings"]["epochs"] == 3
    assert not output.exists()


@pytest.mark.parametrize("resume", ["none", None, "/explicit/checkpoint"])
def test_non_auto_mode_does_not_load_saved_metadata(tmp_path, monkeypatch, resume):
    import halludet.notebook_resume as helper
    output = tmp_path / "run"
    saved = load_config(overrides={"max_train_samples": 200000})
    write_metadata_checkpoint(output, saved)
    monkeypatch.setattr(helper, "resolve_checkpoint", lambda *args, **kwargs:
                        pytest.fail("Non-auto helper must leave explicit/none behavior to trainer"))
    current = load_config(overrides={"max_train_samples": 1000})
    result = prepare_resume_settings(output, current, resume=resume)
    assert not result["restored"] and result["settings"]["max_train_samples"] == 1000


def test_completed_checkpoint_is_restored_and_explicitly_marked_complete(tmp_path):
    output = tmp_path / "run"
    saved = load_config(overrides={"epochs": 2, "max_train_samples": None})
    write_metadata_checkpoint(output, saved, epoch=2)
    result = prepare_resume_settings(output, load_config(overrides={"epochs": 9, "max_train_samples": 1000}))
    assert result["already_complete"]
    assert result["settings"]["epochs"] == 2 and result["settings"]["max_train_samples"] is None


def test_config_path_and_base_settings_are_mutually_exclusive(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        prepare_resume_settings(tmp_path, load_config(), config_path="train.json")


@pytest.mark.parametrize("limit", [200000, None])
def test_notebook_settings_cell_uses_saved_training_config_and_current_runtime(tmp_path, limit, capsys):
    import shutil
    source_root = Path(__file__).resolve().parent
    project = tmp_path / "v4"
    project.mkdir()
    shutil.copy2(source_root / "train.json", project / "train.json")
    output = project / "outputs" / "ilk_deneme"
    saved = load_config(overrides={"output_dir": str(output), "epochs": 4,
                                  "max_train_samples": limit, "learning_rate": 8e-6,
                                  "device": "cuda", "checkpoint_test_samples": 7})
    write_metadata_checkpoint(output, saved)
    notebook = json.loads((source_root / "Train.ipynb").read_text(encoding="utf-8"))
    code = next("".join(cell["source"]) for cell in notebook["cells"]
                if cell["cell_type"] == "code" and "RESUME_OUTPUT_DIR =" in "".join(cell["source"]))
    namespace = {"Path": Path, "PROJECT_ROOT": project, "IN_COLAB": False,
                 "USE_GOOGLE_DRIVE": False, "DRIVE_READY": False, "DEVICE": "cpu",
                 "TRAINING_WORKFLOW": "encoder", "FIRST_N": None}
    exec(compile(code, "Train.ipynb:settings", "exec"), namespace)
    generated = output / "notebook_resume_config.json"
    config = json.loads(generated.read_text(encoding="utf-8"))
    assert namespace["USE_SAVED_TRAINING_SETTINGS"]
    assert namespace["MAX_TRAIN_SAMPLES"] == config["max_train_samples"] == limit
    assert namespace["EPOCHS"] == config["epochs"] == 4
    assert config["learning_rate"] == 8e-6
    assert config["device"] == "cpu" and config["checkpoint_test_samples"] == 100
    assert "data_fingerprint" not in config
    assert namespace["BASE_ARGS"][1] == str(generated)
    assert ("--max-train-samples" in namespace["BASE_ARGS"]) == (limit is not None)
    console = capsys.readouterr().out
    assert "60276" in console and "15069" in console
    assert {p.name for p in project.iterdir()} == {"train.json", "outputs", ".cache"}
    assert (project / "train.json").read_bytes() == (source_root / "train.json").read_bytes()
