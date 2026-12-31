import json
from pathlib import Path

import pytest

from rag.prepare import prepare
from rag.runtime_data import check_config, load_config


def row(index, source="atif"):
    text = f"Runtime claim {source} {index}."
    label = ("support", "contradiction", "unknown")[index % 3]
    return {"schema_version": "halludet-rag-1", "id": f"{source}:{index}", "group_id": f"{source}-group-{index}",
            "split": "train", "language": "tr", "question": f"Question {source} {index}", "answer": text,
            "claims": [{"id": "c1", "text": text, "start": 0, "end": len(text), "label": label, "evidence_ids": ["e1"]}],
            "evidence": [{"id": "e1", "url": f"https://fixture.example/{source}/{index}", "title": "Fixture",
                          "text": f"Evidence {source} {index}", "source_id": f"{source}-doc-{index}",
                          "published_at": None, "retrieved_at": "2026-12-06T19:00:00Z"}],
            "metadata": {"source_dataset": source, "label_reviewed": True, "original_split": "train"}}


def settings(tmp_path, names=("atif",), first_n=None):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"sources": [{"id": name, "requested": True} for name in names],
                               "first_n": first_n, "streaming": True, "persist_dataset": False,
                               "test_fraction": .05, "validation_fraction": .05, "seed": 2026}), encoding="utf-8")
    return path


def test_unlimited_default_consumes_every_row_without_writing_dataset(tmp_path):
    config = settings(tmp_path)
    report = prepare(config, output_dir=tmp_path / "no-corpus", source_factories={"atif": lambda: (row(i) for i in range(240))})
    assert report["first_n"] is None and report["selected_records"] == 240
    assert not report["persist_dataset"] and not report["limit_reached"]
    assert not (tmp_path / "no-corpus").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]


def test_first_n_limits_merged_valid_records_and_closes_both_streams(tmp_path):
    config = settings(tmp_path, ("atif", "vitaminc"))
    counts, closed = {"atif": 0, "vitaminc": 0}, set()
    def factory(source):
        def iterator():
            try:
                for index in range(1000):
                    counts[source] += 1
                    yield row(index, source)
            finally:
                closed.add(source)
        return iterator
    rows, report = prepare(config, first_n=40, finalize=True, return_records=True,
        source_factories={name: factory(name) for name in counts})
    assert report["final_ready"] and report["selected_records"] == 40
    assert counts == {"atif": 20, "vitaminc": 20} and closed == set(counts)
    assert report["split"]["split_counts"] == {"train": 36, "validation": 2, "test": 2}
    assert len(rows) == 40 and sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]


def test_rejects_obsolete_quotas_and_bad_first_n(tmp_path):
    path = settings(tmp_path)
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="first_n"):
            load_config(path, invalid)
    config = json.loads(path.read_text(encoding="utf-8"))
    config["final_max"] = 200000
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="obsolete quotas"):
        load_config(path)


def test_check_config_is_network_free_and_does_not_create_files(tmp_path, monkeypatch):
    import rag.remote
    monkeypatch.setattr(rag.remote, "iter_remote_rows", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    config = Path(__file__).resolve().parents[1] / "configs/rag_sources.json"
    report = check_config(config)
    assert report["requested_sources"] == 16 and report["first_n"] is None
    assert report["persist_dataset"] is False and report["test_fraction"] == .05
    assert report["blockers"] == [] and list(tmp_path.iterdir()) == []


def test_runtime_training_uses_only_ram_data_and_saves_model_report(tmp_path):
    import torch
    from rag.calibrator import LABELS, build_features
    from rag.train_remote import train_remote
    path = settings(tmp_path)
    called = []
    def features(record):
        called.append(record["split"])
        label = record["claims"][0]["label"]
        scores = dict.fromkeys(LABELS, .05)
        scores[label] = .9
        return {"id": record["id"], "group_id": record["group_id"], "split": record["split"],
                "label": label, "features": build_features(nli_probabilities=scores)}
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = train_remote(path, tmp_path / "mlp.pt", first_n=40,
            source_factories={"atif": lambda: (row(i) for i in range(100))}, feature_builder=features, epochs=2)
    finally:
        torch.set_num_threads(threads)
    assert report["partition_counts"] == {"train": 36, "validation": 2, "test": 2}
    assert called.count("test") == 2 and len(called) == 40
    assert report["training"]["test"]["split"] == "test"
    assert report["persist_dataset"] is False
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "mlp.pt", "mlp.pt.report.json"]


def test_bad_training_options_do_not_open_sources(tmp_path):
    from rag.train_remote import train_remote
    config = settings(tmp_path)
    def should_not_read():
        raise AssertionError("Should validate epochs before opening sources")
    with pytest.raises(ValueError, match="epochs"):
        train_remote(config, tmp_path / "mlp.pt", epochs=0, source_factories={"atif": should_not_read})


def test_remote_data_readiness_fails_before_hub_or_nli_loading(tmp_path, monkeypatch):
    from rag.train_remote import train_remote
    import rag.halludet_bridge
    import rag.providers
    config = settings(tmp_path)
    monkeypatch.setattr(rag.halludet_bridge, "HalluDETBridge", lambda *a, **k: pytest.fail("Hub load before dataset readiness"))
    monkeypatch.setattr(rag.providers, "TransformersNLI", lambda *a, **k: pytest.fail("NLI load before dataset readiness"))
    with pytest.raises(ValueError, match="Remote dataset is not ready"):
        train_remote(config, tmp_path / "mlp.pt", halludet_checkpoint="bertug1911/HalluDET",
                     base_revision="a" * 40, model_cache_dir=str(tmp_path / "weights"))
    assert not (tmp_path / "weights").exists()


def test_remote_training_cli_forwards_base_revision_and_model_cache(monkeypatch):
    import rag.train_remote as remote_training
    received = {}
    def train(config, output, **kwargs):
        received.update(config=config, output=output, **kwargs)
        return {"partition_counts": {}, "first_n": kwargs["first_n"]}
    monkeypatch.setattr(remote_training, "train_remote", train)
    remote_training.main(["--config", "rag_sources.json", "--halludet-checkpoint", "bertug1911/HalluDET",
                          "--base-revision", "a" * 40, "--model-cache-dir", "weights-only",
                          "--first-n", "1000", "--output", "evidence.pt"])
    assert received["base_revision"] == "a" * 40
    assert received["model_cache_dir"] == "weights-only"
    assert received["halludet_checkpoint"] == "bertug1911/HalluDET"
    assert received["first_n"] == 1000


def test_zero_supervision_test_partition_fails_before_model_load(tmp_path, monkeypatch):
    from rag.train_remote import train_remote
    import rag.halludet_bridge
    config = settings(tmp_path)
    original = [row(i) for i in range(40)]
    partitioned, report = prepare(config, finalize=True, return_records=True,
                                 source_factories={"atif": lambda: iter(original)})
    assert report["final_ready"]
    test_ids = {item["id"] for item in partitioned if item["split"] == "test"}
    for item in original:
        if item["id"] in test_ids:
            item["metadata"]["training_weight"] = 0
    monkeypatch.setattr(rag.halludet_bridge, "HalluDETBridge", lambda *a, **k: pytest.fail("model loaded before supervision check"))
    with pytest.raises(ValueError, match="No positive-weight relation examples in test"):
        train_remote(config, tmp_path / "never.pt", halludet_checkpoint="bertug1911/HalluDET",
                     source_factories={"atif": lambda: iter(original)})
    assert not (tmp_path / "never.pt").exists()


def test_dedup_preserves_family_connections(tmp_path):
    import copy
    from rag.splitting import _components
    config = settings(tmp_path, ("atif", "vitaminc"))
    first = row(0)
    duplicate = copy.deepcopy(first)
    duplicate.update(id="vitaminc:duplicate", group_id="translated-family")
    duplicate["metadata"].update(source_dataset="vitaminc", translation_group_id="translated-family")
    relative = row(1, "vitaminc")
    relative["metadata"]["translation_group_id"] = "translated-family"
    rows, report = prepare(config, return_records=True,
                          source_factories={"atif": lambda: iter([first]), "vitaminc": lambda: iter([duplicate, relative])})
    assert report["selected_records"] == 2 and report["sources"]["vitaminc"]["duplicates"] == 1
    assert len(_components(rows, 2026)) == 1


def test_partial_and_singleton_unknown_duplicates_are_not_silently_collapsed(tmp_path):
    import copy
    config = settings(tmp_path, ("atif", "vitaminc"))
    first = row(2)
    partial = copy.deepcopy(first)
    partial.update(id="vitaminc:partial", group_id="partial-family")
    partial["metadata"]["source_dataset"] = "vitaminc"
    partial["claims"][0]["allowed_labels"] = ["contradiction", "unknown"]
    report = prepare(config, source_factories={"atif": lambda: iter([first]), "vitaminc": lambda: iter([partial])})
    assert report["selected_records"] == 0
    assert report["sources"]["atif"]["review"] == report["sources"]["vitaminc"]["review"] == 1


def test_final_report_distributions_match_retained_cohort(tmp_path):
    config = settings(tmp_path)
    rows, report = prepare(config, finalize=True, return_records=True,
                          source_factories={"atif": lambda: (row(i) for i in range(41))})
    assert report["final_ready"] and len(rows) == report["selected_records"] == 40
    for field in ("language_counts", "label_counts", "supervision_counts", "task_roles"):
        assert sum(report[field].values()) == 40
        assert sum(report["input_" + field].values()) == 41
    assert report["sources"]["atif"]["final_selected"] == 40
    assert report["sources"]["atif"]["cohort_external"] == 1


@pytest.mark.parametrize("official_first", [False, True])
def test_official_holdout_reserves_duplicate_and_connected_family(tmp_path, official_first):
    import copy
    config = settings(tmp_path)
    training = [row(i) for i in range(60)]
    training[0]["group_id"] = training[1]["group_id"] = "connected-family"
    heldout = copy.deepcopy(training[0])
    heldout.update(id="atif:official-test-copy", group_id="different-official-id", split="test")
    heldout["metadata"]["original_split"] = "test"
    source = ([heldout] + training) if official_first else (training + [heldout])
    final, report = prepare(config, finalize=True, return_records=True,
                            source_factories={"atif": lambda: iter(source)})
    assert report["final_ready"] and report["official_holdout_related_records"] == 1
    assert report["sources"]["atif"]["external_benchmark"] == 1
    assert all(item["split"] == "test" for item in final if item["id"] in ("atif:0", "atif:1"))
    assert not any(item["id"] == heldout["id"] for item in final)
    assert report["split"]["test_fraction_exact"]
