"""Precision and batching preserve the selected documents and optimizer boundaries."""
import threading

import pytest

from encoder_execution import packed_documents, prepared_training_groups, training_precision


def test_cpu_precision_is_full_precision_and_does_not_silently_enable_half():
    assert training_precision("cpu", "auto") == ("fp32", None)
    assert training_precision("cpu", "fp32") == ("fp32", None)
    for request in ("fp16", "bf16", "invalid"):
        with pytest.raises(ValueError):
            training_precision("cpu", request)


def test_small_packs_preserve_each_document_scale_and_bound_window_count():
    documents = [{"id": i, "windows": [{"input_ids": [1] * length}] * count, "scale": .25}
                 for i, (count, length) in enumerate([(1, 16), (5, 1024), (1, 8), (2, 100)])]
    packs = list(packed_documents(documents, max_windows=4, max_documents=4))
    assert sorted(d["id"] for pack in packs for d in pack) == list(range(4))
    assert all(d["scale"] == .25 for pack in packs for d in pack)
    assert all(sum(len(d["windows"]) for d in pack) <= 4 or len(pack) == 1 for pack in packs)
    assert len(packs[0]) == 3 and len(packs[1][0]["windows"]) == 5


@pytest.mark.parametrize("prefetch", [False, True])
def test_preparation_keeps_order_and_only_reads_selected_indices(prefetch):
    calls = []

    class Dataset:
        def __getitem__(self, index):
            calls.append((index, threading.current_thread().name))
            assert index in (3, 0, 1)
            return {"id": index}

    class Cache:
        def get(self, row):
            return [{"input_ids": [row["id"]]}]

    settings = {"gradient_accumulation": 2, "prefetch": prefetch}
    prepared = list(prepared_training_groups(Dataset(), None, [3, 0, 1], settings, Cache()))
    assert [[row["id"] for row, _ in group] for group in prepared] == [[3, 0], [1]]
    assert [index for index, _ in calls] == [3, 0, 1]
    if prefetch:
        assert all(name.startswith("encoder-input") for _, name in calls)
