import json
from pathlib import Path

import pytest

from rag.__main__ import main


EXAMPLES = Path(__file__).resolve().parents[1] / "data/rag/examples.jsonl"


def test_snapshot_cli_and_feature_export_do_not_use_gold_labels(tmp_path):
    output = tmp_path / "verification.json"
    main(["verify", "--input", str(EXAMPLES), "--no-nli", "--output", str(output)])
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["answer_verdict"] == "unknown"
    assert result["claims"][0]["label"] == "unknown"  # Gold label is support.
    assert result["upstream_provenance"]["nli_model"] is None
    features = tmp_path / "features.jsonl"
    main(["features", "--input", str(EXAMPLES), "--split", "train", "--no-nli", "--output", str(features)])
    rows = [json.loads(line) for line in features.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert {row["label"] for row in rows} == {"support", "contradiction", "unknown"}
    assert all(row["features"][5:8] == [0., 0., 1.] for row in rows)
    assert all(row["provenance"]["pipeline_config"]["max_rounds"] == 3 for row in rows)
    assert Path(str(features) + ".trace.json").exists()


def test_cli_rejects_split_leakage_before_models_are_loaded(tmp_path):
    rows = [json.loads(line) for line in EXAMPLES.read_text(encoding="utf-8").splitlines()]
    rows[1]["group_id"] = rows[0]["group_id"]
    rows[1]["split"] = "test"
    bad = tmp_path / "leak.jsonl"
    bad.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["verify", "--input", str(bad), "--output", str(tmp_path / "never.json")])
    assert not (tmp_path / "never.json").exists()


def test_feature_export_retains_partial_supervision_and_training_weight(tmp_path):
    rows = [json.loads(line) for line in EXAMPLES.read_text(encoding="utf-8").splitlines()]
    partial = next(row for row in rows if row["claims"][0]["label"] == "support")
    partial["claims"][0]["label"] = "unknown"
    partial["claims"][0]["allowed_labels"] = ["contradiction", "unknown"]
    partial["metadata"]["training_weight"] = .2
    source = tmp_path / "partial.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    target = tmp_path / "features.jsonl"
    main(["features", "--input", str(source), "--split", "train", "--no-nli", "--output", str(target)])
    features = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    item = next(item for item in features if item["id"].startswith(partial["id"] + ":"))
    assert item["allowed_labels"] == ["contradiction", "unknown"] and item["weight"] == .2
