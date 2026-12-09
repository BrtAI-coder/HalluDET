"""Pinned model downloads must verify cached bytes and protect other encoders."""
import hashlib
import io
import json

import pytest

import prepare_encoder_model as preparation


@pytest.fixture
def release(monkeypatch):
    payloads = {"config.json": json.dumps({"model_type": "modernbert", "max_position_embeddings": 8192}).encode(),
                "tokenizer.json": b'{"tokenizer":"fixture"}', "pytorch_model.bin": b"model fixture bytes"}
    files = {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in payloads.items()}
    monkeypatch.setattr(preparation, "FILES", files)
    calls = []

    def urlopen(url, timeout):
        assert preparation.REVISION in url and preparation.MODEL_ID in url
        calls.append(url)
        return io.BytesIO(payloads[url.rsplit("/", 1)[-1]])

    monkeypatch.setattr(preparation.urllib.request, "urlopen", urlopen)
    return payloads, calls


def test_pinned_download_and_verified_offline_cache(tmp_path, release):
    payloads, calls = release
    folder = preparation.prepare(tmp_path / "encoder")
    assert len(calls) == len(payloads)
    report = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    assert report["model_id"] == "jhu-clsp/mmBERT-small"
    assert report["native_max_position_embeddings"] == 8192 and report["license"] == "MIT"
    assert set(report["files"]) == set(payloads)
    calls.clear()
    preparation.prepare(folder)
    assert calls == []


def test_corrupt_cached_weights_are_repaired_after_hash_check(tmp_path, release):
    payloads, calls = release
    folder = preparation.prepare(tmp_path / "encoder")
    original = payloads["pytorch_model.bin"]
    (folder / "pytorch_model.bin").write_bytes(b"!" * len(original))
    calls.clear()
    preparation.prepare(folder)
    assert len(calls) == 1 and calls[0].endswith("/pytorch_model.bin")
    assert (folder / "pytorch_model.bin").read_bytes() == original


@pytest.mark.parametrize("provenance", [False, True])
def test_other_encoder_folder_is_not_overwritten(tmp_path, release, provenance):
    _, calls = release
    folder = tmp_path / "previous"
    folder.mkdir()
    original = b'{"model_type":"distilbert","max_position_embeddings":512}'
    (folder / "config.json").write_bytes(original)
    if provenance:
        (folder / "source.json").write_text(json.dumps({"model_id": "old-model", "revision": "old"}), encoding="utf-8")
    with pytest.raises(ValueError, match="different encoder"):
        preparation.prepare(folder)
    assert calls == [] and (folder / "config.json").read_bytes() == original


def test_bad_download_cannot_replace_existing_file(tmp_path, monkeypatch):
    target = tmp_path / "weights.bin"
    target.write_bytes(b"old weights")
    expected = b"expected bytes"
    monkeypatch.setattr(preparation.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"damaged bytes!"))
    with pytest.raises(ValueError, match="SHA256 verification"):
        preparation._download("pytorch_model.bin", target, len(expected), hashlib.sha256(expected).hexdigest())
    assert target.read_bytes() == b"old weights"


def test_unexpected_short_context_config_has_no_success_manifest(tmp_path, release, monkeypatch):
    payloads, _ = release
    payloads["config.json"] = json.dumps({"model_type": "modernbert", "max_position_embeddings": 512}).encode()
    monkeypatch.setattr(preparation, "FILES", {name: (len(data), hashlib.sha256(data).hexdigest())
                                               for name, data in payloads.items()})
    folder = tmp_path / "encoder"
    with pytest.raises(ValueError, match="required native 1024-token context"):
        preparation.prepare(folder)
    assert not (folder / "source.json").exists()
