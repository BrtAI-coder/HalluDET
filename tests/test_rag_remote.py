import io
import json
import ssl
from types import SimpleNamespace

import pytest

from rag import remote


SHA = "abcde" * 8


class Opener:
    def __init__(self, responses):
        self.responses, self.calls, self.handles = responses, [], []

    def __call__(self, request, timeout):
        url = request.full_url
        self.calls.append((url, timeout))
        data = self.responses[url]
        handle = io.BytesIO(data.encode() if isinstance(data, str) else data)
        self.handles.append(handle)
        return handle


def source(kind, **kwargs):
    return {"id": "fixture", "source_splits": ["train"], "remote": {"format": kind, **kwargs}}


def test_jsonl_is_lazy_and_first_n_close_releases_http_stream():
    url = "https://source.example/train.jsonl"
    opener = Opener({url: '{"id":1}\n{"id":2}\n{"id":3}\n'})
    stream = remote.iter_remote_rows(source("jsonl", url=url), opener=opener)
    assert opener.calls == []
    row = next(stream)
    assert row["id"] == 1 and row["_row_index"] == 0 and row["_split"] == "train"
    assert row["_source_file_url"] == url
    stream.close()
    assert len(opener.calls) == 1 and opener.handles[0].closed


def test_every_jsonl_row_is_yielded_without_any_default_sample_cap():
    url = "https://source.example/train.jsonl"
    opener = Opener({url: "\n".join(json.dumps({"id": n}) for n in range(1203))})
    rows = list(remote.iter_remote_rows(source("jsonl", url=url), opener=opener))
    assert len(rows) == 1203 and rows[-1]["_row_index"] == 1202


def test_hf_repo_path_resolves_immutable_revision_in_memory_at_iteration_only():
    api = "https://huggingface.co/api/datasets/owner/data/revision/main"
    url = f"https://huggingface.co/datasets/owner/data/resolve/{SHA}/data/train.jsonl"
    opener = Opener({api: json.dumps({"sha": SHA}), url: '{"claim":"Türkçe iddia"}\n'})
    stream = remote.iter_remote_rows(source("jsonl", repo="owner/data", path="data/train.jsonl"), opener=opener)
    assert opener.calls == []
    row = next(stream)
    assert row["_source_revision"] == SHA and row["claim"] == "Türkçe iddia"
    stream.close()
    assert [call[0] for call in opener.calls] == [api, url]


def test_pinned_hf_revision_avoids_metadata_lookup():
    url = f"https://huggingface.co/datasets/owner/data/resolve/{SHA}/train.jsonl"
    opener = Opener({url: '{"id":1}'})
    rows = list(remote.iter_remote_rows(source("jsonl", repo="owner/data", path="train.jsonl", revision=SHA), opener=opener))
    assert rows[0]["_source_revision"] == SHA and len(opener.calls) == 1


def test_csv_multiline_unicode_and_original_strings_are_preserved():
    url = "https://source.example/train.csv"
    opener = Opener({url: 'id,evidence,label\n1,"Türkçe kanıt\nikinci satır",Supports\n2,"Başka, kanıt",Neutral\n'})
    previous_limit = remote.csv.field_size_limit()
    rows = list(remote.iter_remote_rows(source("csv", url=url), opener=opener))
    assert rows[0]["evidence"] == "Türkçe kanıt\nikinci satır"
    assert rows[1]["evidence"] == "Başka, kanıt" and rows[1]["id"] == "2"
    assert remote.csv.field_size_limit() == previous_limit


def test_csv_first_n_close_restores_parser_global_field_bound():
    url = "https://source.example/train.csv"
    opener = Opener({url: 'id,text\n1,a\n2,b\n'})
    previous_limit = remote.csv.field_size_limit()
    stream = remote.iter_remote_rows(source("csv", url=url), opener=opener)
    next(stream)
    stream.close()
    assert remote.csv.field_size_limit() == previous_limit
    assert opener.handles[0].closed


def test_xfact_style_tsv_preserves_literal_and_unbalanced_quotation_marks():
    url = "https://source.example/train.tsv"
    body = ('claim\tevidence\tlabel\n'
            'Türkçe iddia\t"Alıntı" - açıklama\ttrue\n'
            'ქართული\t"ევროპული ღირებულებები" - ტექსტი\tfalse\n'
            'Unbalanced "claim\t"unfinished evidence\tunknown\n')
    opener = Opener({url: body})
    rows = list(remote.iter_remote_rows(source("csv", url=url, delimiter="\t",
                                              quoting="none", quotechar=None), opener=opener))
    assert len(rows) == 3
    assert rows[0]["evidence"] == '"Alıntı" - açıklama'
    assert rows[1]["evidence"] == '"ევროპული ღირებულებები" - ტექსტი'
    assert rows[2]["claim"] == 'Unbalanced "claim'
    assert rows[2]["evidence"] == '"unfinished evidence'
    assert opener.handles[0].closed


def test_no_quote_tsv_still_rejects_wrong_row_width():
    url = "https://source.example/train.tsv"
    opener = Opener({url: 'claim\tlabel\n"claim\textra\ttrue\n'})
    with pytest.raises(remote.RemoteSourceError, match="row width"):
        list(remote.iter_remote_rows(source("csv", url=url, delimiter="\t", quoting="none"), opener=opener))


@pytest.mark.parametrize("options", [
    {"quoting": "auto"}, {"quoting": None}, {"quoting": "minimal", "quotechar": None},
    {"delimiter": "tabs"}, {"delimiter": "\n"}, {"quotechar": "''"},
])
def test_invalid_csv_dialect_is_rejected_without_guessing(options):
    url = "https://source.example/train.csv"
    opener = Opener({url: "id,text\n1,a\n"})
    with pytest.raises(remote.RemoteSourceNotReady):
        list(remote.iter_remote_rows(source("csv", url=url, **options), opener=opener))
    assert opener.handles[0].closed


@pytest.mark.parametrize("body", ['{"id":1}\nnot-json\n', '[1,2]\n'])
def test_invalid_jsonl_fails_explicitly_and_does_not_silently_skip(body):
    url = "https://source.example/train.jsonl"
    opener = Opener({url: body})
    with pytest.raises(remote.RemoteSourceError):
        list(remote.iter_remote_rows(source("jsonl", url=url), opener=opener))
    assert opener.handles[0].closed


@pytest.mark.parametrize("body", ['id,id\n1,2\n', 'id,text\n1\n', 'id,text\n1,"unclosed\n'])
def test_malformed_csv_fails_explicitly(body):
    url = "https://source.example/train.csv"
    opener = Opener({url: body})
    with pytest.raises(remote.RemoteSourceError):
        list(remote.iter_remote_rows(source("csv", url=url), opener=opener))


def test_record_size_bound_is_memory_protection_not_a_record_count_limit(monkeypatch):
    url = "https://source.example/train.jsonl"
    monkeypatch.setattr(remote, "MAX_RECORD_BYTES", 12)
    opener = Opener({url: '{"text":"far too long"}\n'})
    with pytest.raises(remote.RemoteSourceError, match="memory bound"):
        list(remote.iter_remote_rows(source("jsonl", url=url), opener=opener))


def test_split_specific_urls_preserve_all_rows_and_original_splits():
    train, dev = "https://source.example/train.jsonl", "https://source.example/dev.jsonl"
    spec = source("jsonl", urls={"train": train, "validation": dev})
    spec["source_splits"] = ["train", "validation"]
    opener = Opener({train: '{"id":1}\n', dev: '{"id":2}\n'})
    rows = list(remote.iter_remote_rows(spec, opener=opener))
    assert [row["_split"] for row in rows] == ["train", "validation"]
    assert [row["_row_index"] for row in rows] == [0, 0]


def test_hf_streaming_uses_all_configurations_without_corpus_download(monkeypatch):
    calls = []
    def parquet(url, **kwargs):
        calls.append((url, kwargs))
        return iter([{"id": url}])
    monkeypatch.setattr(remote, "_parquet_rows", parquet)
    api = f"https://huggingface.co/api/datasets/owner/data/revision/{SHA}"
    files = [f"{config}/{split}-00000-of-00001.parquet" for config in ("finance", "science") for split in ("train", "validation")]
    opener = Opener({api: json.dumps({"sha": SHA, "siblings": [{"rfilename": name} for name in files]})})
    spec = source("hf", repo="owner/data", configs=["finance", "science"], revision=SHA)
    spec["source_splits"] = ["train", "validation"]
    stream = remote.iter_remote_rows(spec, opener=opener)
    assert calls == []
    rows = list(stream)
    assert len(rows) == 4
    assert all(f"/resolve/{SHA}/" in url for url, _ in calls)
    assert [row["_source_config"] for row in rows] == ["finance", "finance", "science", "science"]
    assert {row["_split"] for row in rows} == {"train", "validation"}
    assert len(opener.calls) == 1  # One pinned file listing shared across configs/splits.


def test_parquet_reads_each_shard_directly_and_preserves_exact_attribution(monkeypatch):
    calls = []
    def parquet(url, **kwargs):
        calls.append((url, kwargs))
        return iter([{"id": 1}, {"id": 2}])
    monkeypatch.setattr(remote, "_parquet_rows", parquet)
    urls = ["https://source.example/part1.parquet", "https://source.example/part2.parquet"]
    rows = list(remote.iter_remote_rows(source("parquet", urls=urls)))
    assert [call[0] for call in calls] == urls and len(rows) == 4
    assert [row["_source_file_url"] for row in rows] == [urls[0],urls[0],urls[1],urls[1]]
    assert rows[0]["_source_file_urls"] == urls
    assert [row["_row_index"] for row in rows] == [0,1,2,3]


def test_missing_source_and_unsupported_format_fail_only_when_consumed():
    for spec in ({"id": "missing"}, source("zip", url="https://source.example/data.zip")):
        stream = remote.iter_remote_rows(spec)
        with pytest.raises(remote.RemoteSourceNotReady):
            next(stream)


def test_network_failure_does_not_fall_back_to_another_dataset():
    def broken(*args, **kwargs):
        raise TimeoutError("fixture")
    with pytest.raises(remote.RemoteSourceError, match="TimeoutError"):
        list(remote.iter_remote_rows(source("jsonl", url="https://source.example/data.jsonl"), opener=broken))


def test_multiple_splits_cannot_accidentally_read_the_same_literal_file_twice():
    spec = source("jsonl", url="https://source.example/train.jsonl")
    spec["source_splits"] = ["train", "test"]
    with pytest.raises(remote.RemoteSourceNotReady, match="split-specific"):
        list(remote.iter_remote_rows(spec))


def test_direct_parquet_reader_uses_ram_cache_and_verified_tls_and_closes_first_n(monkeypatch,tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    buffer=pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist([{"id":index,"text":"sample"} for index in range(301)]),buffer)
    payload=buffer.getvalue().to_pybytes()
    calls,handles=[],[]
    def opening(url,mode,**kwargs):
        calls.append((url,mode,kwargs))
        stream=io.BytesIO(payload);handles.append(stream)
        return stream
    original=remote.importlib.import_module
    monkeypatch.setattr(remote.importlib,"import_module",lambda name:SimpleNamespace(open=opening) if name=="fsspec" else original(name))
    stream=remote._parquet_rows("https://source.example/actual.parquet")
    assert calls==[]
    assert next(stream)["id"]==0
    stream.close()
    assert handles[0].closed and list(tmp_path.iterdir())==[]
    options=calls[0][2]
    assert options["cache_type"]=="bytes" and options["block_size"]==1024*1024
    assert options["ssl"].verify_mode==ssl.CERT_REQUIRED and options["ssl"].check_hostname


def test_outer_first_n_close_releases_parquet_iterator(monkeypatch):
    closed=[]
    def rows(url,**kwargs):
        try:
            for index in range(500):yield {"id":index}
        finally:closed.append(url)
    monkeypatch.setattr(remote,"_parquet_rows",rows)
    url="https://source.example/train.parquet"
    stream=remote.iter_remote_rows(source("parquet",url=url))
    assert next(stream)["id"]==0
    stream.close()
    assert closed==[url]


def test_missing_optional_http_dependency_gives_install_action_and_original_cause(monkeypatch):
    dependency_error = ImportError("HTTPFileSystem requires aiohttp")
    def opening(*args, **kwargs):
        raise dependency_error
    original = remote.importlib.import_module
    monkeypatch.setattr(remote.importlib, "import_module",
                        lambda name: SimpleNamespace(open=opening) if name == "fsspec" else original(name))
    with pytest.raises(remote.RemoteSourceNotReady, match=r"aiohttp.*fsspec\[http\]>=2024.6") as raised:
        list(remote.iter_remote_rows(source("parquet", url="https://source.example/train.parquet")))
    assert raised.value.__cause__ is dependency_error


def test_hf_loader_scripts_are_not_executed_when_no_parquet_descriptor_exists(monkeypatch):
    api=f"https://huggingface.co/api/datasets/owner/data/revision/{SHA}"
    opener=Opener({api:json.dumps({"sha":SHA,"siblings":[{"rfilename":"loader.py"},{"rfilename":"README.md"}]})})
    monkeypatch.setattr(remote,"_parquet_rows",lambda *a,**k:pytest.fail("No fallback should read another corpus"))
    with pytest.raises(remote.RemoteSourceNotReady,match="explicit JSONL/CSV/Parquet path"):
        list(remote.iter_remote_rows(source("hf",repo="owner/data",revision=SHA),opener=opener))
    assert len(opener.calls)==1


def test_hf_file_listing_must_match_pinned_commit(monkeypatch):
    api=f"https://huggingface.co/api/datasets/owner/data/revision/{SHA}"
    opener=Opener({api:json.dumps({"sha":"0"*40,"siblings":[{"rfilename":"data/train-0.parquet"}]})})
    with pytest.raises(remote.RemoteSourceError,match="pinned revision"):
        list(remote.iter_remote_rows(source("hf",repo="owner/data",revision=SHA),opener=opener))
