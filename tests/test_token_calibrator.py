import copy
import json
import math
from dataclasses import replace

import pytest
import torch

import llm_hall_v1 as app
from detector_support import atomic_write_json
import token_calibrator as tokens


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def record(index, label=None, value=.2, hidden=True):
    return {"index": index, "token_id": index + 1, "token": f"t{index}", "text": str(index),
            "features": {"nll": value * 3, "entropy_normalized": value,
                         "selected_probability": 1-value, "margin": 1-value},
            "hidden_state": [value, -value, value * 2] if hidden else None, "label": label}


def sources(count=16, hidden=True):
    return [{"question": f"q{i}", "model": "tiny", "model_revision": "commit1", "token_hidden_layer": 2,
             "token_records": [record(0, 0, .1+i*.001, hidden), record(1, 1, .9-i*.001, hidden),
                               record(2, None, .5, hidden)],
             "entity_spans": [{"start": 0, "end": 1, "label": 0}, {"start": 1, "end": 2, "label": 1}]}
            for i in range(count)]


def train(data=None, **kwargs):
    config = tokens.TokenTrainingConfig(epochs=30, batch_sequences=16, validation_fraction=.2,
                                       calibration_fraction=.2, masking_probability=0., **kwargs)
    return tokens.train_token_calibrator([tokens.prepare_sequence(row) for row in (data or sources())], config)


def test_token_labels_never_inherit_answer_label(tmp_path):
    source = {"label": 1, "token_records": [record(0, None)]}
    assert tokens.prepare_sequence(source)["labels"] == [None]
    path = tmp_path / "unlabelled.jsonl"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="Cevap etiketi"):
        tokens.read_token_data(path)


def test_new_token_schema_excludes_generation_metadata():
    rows = sources(hidden=False)
    for row in rows:
        row["context_features"] = {"top_p": 0.9}
        row["token_records"][0]["features"]["temperature"] = 0.8
    model = train(rows, feature_mode="signals")
    assert {"temperature", "context:top_p"}.isdisjoint(model["scalar_features"])


def test_span_annotation_and_unknown_background():
    source = {"token_records": [record(i) for i in range(4)],
              "entity_spans": [{"start": 1, "end": 3, "label": 1}]}
    sequence = tokens.prepare_sequence(source)
    assert sequence["labels"] == [None, 1, 1, None]
    assert sequence["entity"] == [False, True, True, False]
    source["annotations_complete"] = True
    assert tokens.prepare_sequence(source)["labels"] == [0, 1, 1, 0]


@pytest.mark.parametrize("spans", [
    [{"start": -1, "end": 2, "label": 1}], [{"start": 0, "end": 4, "label": 1}],
    [{"start": 0, "end": 1, "label": None}],
    [{"start": 0, "end": 2, "label": 1}, {"start": 1, "end": 3, "label": 1}],
])
def test_bad_spans_rejected(spans):
    with pytest.raises(ValueError):
        tokens.prepare_sequence({"token_records": [record(i) for i in range(3)], "entity_spans": spans})


def test_conflicting_token_and_span_labels_rejected():
    with pytest.raises(ValueError, match="uyuşmazlığı"):
        tokens.prepare_sequence({"token_records": [record(0, 0)], "entity_spans": [{"start": 0, "end": 1, "label": 1}]})


def test_unknown_tokens_receive_no_bce_gradient():
    logits = torch.tensor([0., 0., 0.], requires_grad=True)
    loss = tokens.probe_loss(logits, torch.tensor([0., -100., 1.]))
    loss.backward()
    assert logits.grad[1].item() == 0
    assert logits.grad[0].item() > 0 and logits.grad[2].item() < 0


def test_span_max_loss_focuses_gradient_on_max_token():
    logits = torch.tensor([-2., 1., -3.], requires_grad=True)
    loss = tokens.probe_loss(logits, torch.tensor([1., 1., 1.]), [([0, 1, 2], 1)], omega=1.)
    loss.backward()
    assert logits.grad[0] == logits.grad[2] == 0
    assert logits.grad[1] < 0
    assert loss.item() == pytest.approx(torch.nn.functional.softplus(torch.tensor(-1.)).item())


def test_entity_weight_changes_bce_without_changing_label_polarity():
    logits = torch.tensor([-2., -2.])
    labels = torch.tensor([0., 1.])
    ordinary = tokens.probe_loss(logits, labels)
    weighted = tokens.probe_loss(logits, labels, entity_mask=torch.tensor([False, True]), entity_weight=10)
    assert weighted > ordinary


@pytest.mark.parametrize("mode", ["signals", "hidden", "hybrid"])
def test_train_score_roundtrip_and_heldout_calibration(tmp_path, mode):
    result = train(feature_mode=mode)
    path = tmp_path / "token_model.json"
    atomic_write_json(path, result)
    assert tokens.load_token_calibrator(path) == result
    assert result["probability_calibration"]["method"] == "platt"
    assert result["validation"]["auc"] > .9
    assert result["validation"]["span_auc"] > .9
    assert result["validation"]["brier_score"] < .1
    assert result["training_tokens"] + result["probability_calibration"]["tokens"] + result["validation"]["tokens"] == 32
    assert sum(result["split_groups"].values()) == 16
    scores = tokens.score_tokens(sources()[0]["token_records"], result, source_model="tiny",
                                 source_revision="commit1", hidden_layer=2)
    assert len(scores) == 3
    assert scores[0]["hallucination_score"] < scores[1]["hallucination_score"]
    assert all(0 <= item["hallucination_score"] <= 1 for item in scores)
    assert scores[0]["score_kind"] == "heldout_calibrated_estimate"
    assert (result["hidden_dim"] == 0) == (mode == "signals")


def test_training_reproducibility_and_input_immutable():
    data = sources()
    before = copy.deepcopy(data)
    assert train(data) == train(data)
    assert data == before


def test_group_partitions_are_disjoint_and_training_only_scaling(monkeypatch):
    seen = []
    actual = tokens.split_validation
    def capture(labels, keys, fraction, seed):
        result = actual(labels, keys, fraction, seed)
        if result:
            left, right = result
            assert {keys[i] for i in left}.isdisjoint(keys[i] for i in right)
            seen.append(({keys[i] for i in left}, {keys[i] for i in right}))
        return result
    monkeypatch.setattr(tokens, "split_validation", capture)
    result = train()
    assert len(seen) == 2
    assert seen[0][1].isdisjoint(seen[1][0] | seen[1][1])
    assert seen[1][0].isdisjoint(seen[1][1])
    # Both labelled values in each training response average to exactly 0.5.
    index = result["scalar_features"].index("entropy_normalized")
    assert result["means"][index] == pytest.approx(.5)


def test_no_holdout_does_not_claim_calibration():
    result = train(sources(count=1))
    assert result["validation"] is None
    assert result["probability_calibration"]["method"] == "none"
    assert tokens.score_tokens(sources()[0]["token_records"], result, source_model="tiny", source_revision="commit1", hidden_layer=2)[0]["score_kind"] == "uncalibrated_learned_estimate"


def test_heuristic_fallback_is_explicit_and_per_token():
    scores = tokens.score_tokens([record(0, value=.1), record(1, value=.9)])
    assert scores[0]["hallucination_score"] == pytest.approx(.1)
    assert scores[1]["hallucination_score"] == pytest.approx(.9)
    assert scores[0]["score_kind"] == "uncalibrated_suspicion"


@pytest.mark.parametrize("change", [{"source_model": "other"}, {"source_revision": "other"}, {"hidden_layer": 1}])
def test_wrong_hidden_coordinates_rejected(change):
    kwargs = dict(source_model="tiny", source_revision="commit1", hidden_layer=2)
    kwargs.update(change)
    with pytest.raises(ValueError):
        tokens.score_tokens(sources()[0]["token_records"], train(), **kwargs)


def test_hybrid_missing_hidden_supported_but_hidden_only_fails():
    rows = sources(hidden=False)[0]["token_records"]
    assert len(tokens.score_tokens(rows, train())) == 3
    with pytest.raises(ValueError, match="hiçbir özellik"):
        tokens.score_tokens(rows, train(feature_mode="hidden"))


@pytest.mark.parametrize("field,value", [("weights", [float("nan")]), ("hidden_dim", -1),
    ("mask_weights", []), ("bias", float("inf")), ("hidden_layer", -1),
    ("probability_calibration", {"method": "platt", "scale": -1, "bias": 0})])
def test_bad_probe_rejected(field, value):
    result = train()
    result[field] = value
    with pytest.raises(ValueError):
        tokens.validate_token_calibrator(result)


def test_token_file_training_and_jsonl_log(tmp_path):
    path, target = tmp_path / "tokens.jsonl", tmp_path / "probe.json"
    rows = sources()
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    fitted = tokens.train_token_file(path, target, tokens.TokenTrainingConfig(epochs=10))
    assert tokens.load_token_calibrator(target) == fitted
    output = tmp_path / "collection.jsonl"
    analysis = {"answer": "test", "token_records": rows[0]["token_records"], "token_hidden_layer": 2}
    tokens.log_token_result(output, "question", analysis, "tiny", "commit1")
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["annotations_complete"] is False
    assert saved["token_records"] == analysis["token_records"]
    with pytest.raises(ValueError):
        tokens.train_token_file(path, path)


def test_csv_token_data_is_supported(tmp_path):
    import csv
    path = tmp_path / "tokens.csv"
    rows = sources()
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if key in ("token_records", "entity_spans") else value
                             for key, value in row.items()})
    assert len(tokens.read_token_data(path)) == len(rows)


def test_feature_mask_keeps_hidden_as_one_block():
    mask = torch.tensor([[1., 0.], [0., 1.]])
    expanded = tokens._expand_mask(mask, {"hidden_dim": 3})
    assert expanded.tolist() == [[1., 0., 0., 0.], [0., 1., 1., 1.]]


def test_mixed_hidden_model_sources_rejected():
    data = sources()
    data[0]["model"] = "other"
    with pytest.raises(ValueError, match="birleştirilemez"):
        train(data)


def test_token_raw_logit_alignment_and_selected_layer(monkeypatch):
    class Model(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            length = input_ids.shape[1]
            logits = torch.arange(length * 8, dtype=torch.float32).reshape(1, length, 8)
            states = torch.arange(length * 3, dtype=torch.float32).reshape(1, length, 3)
            return type("Output", (), {"logits": logits, "hidden_states": (states, states + 100)})()
    class Tokenizer:
        def convert_ids_to_tokens(self, ids):
            return [str(i) for i in ids]
        def decode(self, ids, **kwargs):
            return str(ids[0])
    monkeypatch.setattr(app, "model", Model())
    monkeypatch.setattr(app, "tokenizer", Tokenizer())
    monkeypatch.setattr(app, "DEVICE", "cpu")
    monkeypatch.setattr(app, "max_positions", None)
    monkeypatch.setattr(app, "model_hidden_size", 3)
    result = app.score_answer([1, 2], [3, 4], True, True, 0)
    assert result["token_records"][0]["hidden_state"] == [6., 7., 8.]
    assert result["token_records"][1]["hidden_state"] == [9., 10., 11.]
    assert result["hidden_state_vector"] == [107.5, 108.5, 109.5]
    assert result["token_hidden_layer"] == 0
    expected = -torch.arange(8, dtype=torch.float32).log_softmax(0)
    assert result["token_records"][0]["features"]["nll"] == pytest.approx(expected[3].item())
    assert result["token_records"][1]["features"]["nll"] == pytest.approx(expected[4].item())
    with pytest.raises(ValueError, match="katmanı"):
        app.score_answer([1], [2], False, True, 3)

def test_dynamic_hybrid_learns_custom_signals_and_hidden_jointly(tmp_path):
    data = sources()
    for source in data:
        for index, row in enumerate(source["token_records"]):
            value = .9 if index == 1 else .1
            row["features"] = {"retrieval_support": value, **{f"custom_{i}": i / 20 for i in range(12)}}
            if index == 0:
                row["features"].pop("custom_11")
    probe = train(data)
    assert len(probe["scalar_features"]) == 13  # no fixed eight-signal ceiling
    assert probe["hidden_dim"] == 3
    path = tmp_path / "dynamic.json"
    atomic_write_json(path, probe)
    probe = tokens.load_token_calibrator(path)
    base = copy.deepcopy(data[0]["token_records"][0])
    custom_changed = copy.deepcopy(base)
    custom_changed["features"]["retrieval_support"] = .9
    hidden_changed = copy.deepcopy(base)
    hidden_changed["hidden_state"] = data[0]["token_records"][1]["hidden_state"]
    def probability(row):
        return tokens.score_tokens([row], probe, source_model="tiny", source_revision="commit1", hidden_layer=2)[0]["hallucination_score"]
    assert probability(custom_changed) > probability(base)
    assert probability(hidden_changed) > probability(base)
    partial = copy.deepcopy(base)
    partial["features"] = {}
    assert math.isfinite(probability(partial))  # hidden alone is still available
    partial["features"] = {"retrieval_support": .1}
    partial["hidden_state"] = None
    assert math.isfinite(probability(partial))  # arbitrary sparse scalar subset


def test_dynamic_feature_present_only_in_holdout_is_not_learned(monkeypatch):
    data = sources()
    data[-1]["token_records"][0]["features"]["holdout_only"] = 500.
    calls = 0
    def deterministic_split(labels, groups, fraction, seed):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ([i for i, group in enumerate(groups) if group != "question:q15"],
                    [i for i, group in enumerate(groups) if group == "question:q15"])
        return None
    monkeypatch.setattr(tokens, "split_validation", deterministic_split)
    assert "holdout_only" not in train(data)["scalar_features"]


@pytest.mark.parametrize("name,value", [("label", 1), ("context:label", 1), ("hallucination_score", .9),
    ("custom", float("nan")), ("custom", "not numeric"), ("custom", True)])
def test_dynamic_feature_validation_blocks_leaks_and_invalid_values(name, value):
    row = record(0)
    row["features"][name] = value
    with pytest.raises(ValueError):
        tokens.validate_records([row])


def test_shared_context_and_extra_features_preserve_token_alignment():
    rows = [record(0), record(1)]
    before = copy.deepcopy(rows)
    result = tokens.enrich_token_records(rows, {"semantic_entropy": .4, "optional": None},
                                        [{"retrieval_similarity": .2}, {"retrieval_similarity": .8}])
    assert rows == before
    assert all(row["features"]["context:semantic_entropy"] == .4 for row in result)
    assert result[1]["features"]["retrieval_similarity"] == .8
    with pytest.raises(ValueError, match="hizalı"):
        tokens.enrich_token_records(rows, extra_features=[{}])
    with pytest.raises(ValueError, match="ezilemez"):
        tokens.enrich_token_records(rows, extra_features=[{"nll": 5}, {}])
    prepared = tokens.prepare_sequence({"token_records": rows, "context_features": {"source_agreement": .7}})
    assert prepared["records"][0]["features"]["context:source_agreement"] == .7


def test_previous_feature_schema_loads_and_new_untrained_signals_do_not_change_score():
    probe = train()
    probe["feature_schema_version"] = 1
    tokens.validate_token_calibrator(probe)
    rows = sources()[0]["token_records"]
    kwargs = dict(source_model="tiny", source_revision="commit1", hidden_layer=2)
    baseline = tokens.score_tokens(rows, probe, **kwargs)
    extended = tokens.enrich_token_records(rows, {"new_context_signal": 10})
    assert tokens.score_tokens(extended, probe, **kwargs) == baseline
