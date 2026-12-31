"""Lazy remote corpus rows, with no local corpus copies and no sample quotas.

JSONL/CSV use bounded line/record memory through urllib. HF Parquet layouts are
resolved through the public Hub metadata API, then read with direct HTTPS range
requests and PyArrow. No Hub client, dataset script or persistent corpus cache
is needed; TLS certificate verification remains enabled.
Importing this module and constructing an iterator perform no network I/O.
"""
from contextlib import closing
import csv
import importlib
import fnmatch
import json
import re
import io
import ssl
import zipfile
import xml.etree.ElementTree as ET
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


# These are parser/network resource bounds, not record-count or source quotas.
MAX_RECORD_BYTES = 8 * 1024 * 1024
MAX_METADATA_BYTES = 1024 * 1024
HTTP_TIMEOUT = 30


class RemoteSourceError(RuntimeError):
    """A remote stream failed; no fallback corpus was silently substituted."""


class RemoteSourceNotReady(RemoteSourceError):
    """A selected source lacks a usable remote descriptor or required metadata."""


def _open(opener, url):
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise RemoteSourceNotReady("Remote corpus URL must be HTTP(S) without credentials")
    request = Request(url, headers={"User-Agent": "HalluDET-RAG/1.0", "Accept-Encoding": "identity"})
    operation = urlopen if opener is None else getattr(opener, "open", opener)
    return operation(request, timeout=HTTP_TIMEOUT)


def _hf_revision(repo, revision, opener, resolved):
    key = repo, revision
    if key in resolved:
        return resolved[key]
    if revision and re.fullmatch(r"[0-9a-fA-F]{40}", str(revision)):
        return str(revision).lower()
    endpoint = "https://huggingface.co/api/datasets/" + quote(repo, safe="/") + "/revision/" + quote(str(revision or "main"), safe="")
    with closing(_open(opener, endpoint)) as response:
        body = response.read(MAX_METADATA_BYTES + 1)
    if len(body) > MAX_METADATA_BYTES:
        raise RemoteSourceError("Hugging Face revision metadata exceeds memory bound")
    try:
        commit = json.loads(body.decode("utf-8"))["sha"]
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as error:
        raise RemoteSourceError("Invalid Hugging Face revision metadata") from error
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise RemoteSourceError("Hugging Face did not return an immutable commit")
    resolved[key] = commit.lower()
    return resolved[key]


def _physical_lines(response):
    while True:
        raw = response.readline(MAX_RECORD_BYTES + 1)
        if not raw:
            return
        if len(raw) > MAX_RECORD_BYTES:
            raise RemoteSourceError("Remote physical line exceeds memory bound")
        try:
            yield raw.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise RemoteSourceError("Remote corpus must use UTF-8") from error


def _jsonl_rows(response):
    for line_number, line in enumerate(_physical_lines(response), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            raise RemoteSourceError(f"Invalid JSONL at physical line {line_number}") from error
        if not isinstance(row, dict):
            raise RemoteSourceError(f"JSONL line {line_number} is not an object")
        yield row


class _CSVLines:
    def __init__(self, response):
        self.lines = iter(_physical_lines(response))
        self.record_bytes = 0

    def __iter__(self):
        return self

    def __next__(self):
        line = next(self.lines)
        self.record_bytes += len(line.encode("utf-8"))
        if self.record_bytes > MAX_RECORD_BYTES:
            raise RemoteSourceError("Remote CSV record exceeds memory bound")
        return line


def _csv_rows(response, delimiter=",", *, quoting="minimal", quotechar='"'):
    # TSV is a delimiter, not a quoting convention: X-Fact's published reader
    # uses quotechar=None, so quotation marks in its claims are literal text.
    # Keep ordinary CSV quoting as the default for quoted/multiline sources.
    modes = {"minimal": csv.QUOTE_MINIMAL, "none": csv.QUOTE_NONE}
    if not isinstance(quoting, str) or quoting not in modes:
        raise RemoteSourceNotReady("CSV quoting must be 'minimal' or 'none'")
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\r\n":
        raise RemoteSourceNotReady("CSV delimiter must be one non-newline character")
    if quotechar is not None and (not isinstance(quotechar, str) or len(quotechar) != 1 or quotechar in "\r\n"):
        raise RemoteSourceNotReady("CSV quotechar must be one non-newline character or null")
    if quoting != "none" and quotechar is None:
        raise RemoteSourceNotReady("CSV quoting requires a quotechar")
    lines = _CSVLines(response)
    reader = csv.reader(lines, strict=True, delimiter=delimiter,
                        quoting=modes[quoting], quotechar=quotechar)
    previous_limit = csv.field_size_limit()
    csv.field_size_limit(MAX_RECORD_BYTES)
    try:
        try:
            header = next(reader)
        except StopIteration:
            raise RemoteSourceError("Remote CSV has no header")
        if not header or any(not name for name in header) or len(header) != len(set(header)):
            raise RemoteSourceError("Remote CSV needs unique, nonempty column names")
        lines.record_bytes = 0
        for fields in reader:
            lines.record_bytes = 0
            if not fields:
                continue
            if len(fields) != len(header):
                raise RemoteSourceError("Remote CSV row width differs from its header")
            yield dict(zip(header, fields))
    except csv.Error as error:
        raise RemoteSourceError(f"Malformed remote CSV: {error}") from error
    finally:
        csv.field_size_limit(previous_limit)


def _splits(source, remote):
    configured = remote.get("split")
    values = [configured] if isinstance(configured, str) else source.get("source_splits", ["train"])
    if isinstance(values, dict):
        values = list(values)
    if not isinstance(values, (list, tuple)) or not values or not all(isinstance(v, str) and v for v in values):
        raise RemoteSourceNotReady("source_splits must identify one or more source partitions")
    if len(values) != len(set(values)):
        raise RemoteSourceNotReady("Duplicate source partition requested")
    if len(values) > 1 and remote.get("format") != "hf":
        locations = remote.get("path", remote.get("urls", remote.get("url")))
        if not isinstance(locations, dict) and "{split}" not in str(locations):
            raise RemoteSourceNotReady("Multiple source splits require split-specific URLs or paths")
    return list(values)


def _urls(source, remote, split, opener, resolved):
    revision = remote.get("revision", source.get("revision"))
    repo = remote.get("repo", source.get("repo"))
    if remote.get("path"):
        if not repo:
            raise RemoteSourceNotReady("Remote path requires a Hugging Face repo")
        revision = _hf_revision(repo, revision, opener, resolved)
        paths = remote["path"]
        paths = paths.get(split) if isinstance(paths, dict) else paths
        if isinstance(paths, str):
            paths = [paths]
        if not isinstance(paths, list) or not paths:
            raise RemoteSourceNotReady(f"No remote paths configured for split {split}")
        base = "https://huggingface.co/datasets/" + quote(repo, safe="/") + "/resolve/" + revision + "/"
        urls = [base + quote(path.format(split=split), safe="/") for path in paths]
        return urls, revision
    values = remote.get("urls", remote.get("url"))
    if isinstance(values, dict):
        values = values.get(split)
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
        raise RemoteSourceNotReady(f"No remote URLs configured for split {split}")
    return [url.format(split=split) for url in values], revision


def _parquet_rows(url, *, columns=None):
    """Stream one HTTPS Parquet file using a bounded RAM range cache.

    fsspec's HTTP filesystem is selected from the HTTPS URL directly, avoiding
    conversion to HuggingFaceFileSystem/httpx and its separate CA handling.
    The SSL context verifies both certificates and hostnames; no verification
    bypass or whole-file download to disk is used.
    """
    try:
        fsspec = importlib.import_module("fsspec")
        parquet = importlib.import_module("pyarrow.parquet")
    except ImportError as error:
        raise RemoteSourceNotReady("Remote Parquet requires fsspec HTTP support and pyarrow; install 'fsspec[http]>=2024.6' and pyarrow") from error
    parsed = urlsplit(url)
    if parsed.scheme not in ("https", "http") or not parsed.hostname or parsed.username or parsed.password:
        raise RemoteSourceNotReady("Parquet source must be an HTTP(S) URL without credentials")
    tls = ssl.create_default_context()
    try:
        with fsspec.open(url, "rb", block_size=1024 * 1024, cache_type="bytes",
                         client_kwargs={"trust_env": True}, ssl=tls) as stream:
            reader = parquet.ParquetFile(stream)
            for batch in reader.iter_batches(batch_size=128, columns=columns):
                yield from batch.to_pylist()
    except ImportError as error:
        # fsspec imports optional HTTP dependencies when the URL is opened,
        # after importing fsspec itself has already succeeded. Keep the cause
        # while exposing an actionable message through the public iterator.
        raise RemoteSourceNotReady("Remote Parquet HTTP transport requires aiohttp; install 'fsspec[http]>=2024.6' and pyarrow") from error


def _hf_parquet_paths(repo, revision, config, split, opener, cache):
    """Resolve published data files only; never execute a dataset loader script."""
    key = "siblings", repo, revision
    if key not in cache:
        endpoint = "https://huggingface.co/api/datasets/" + quote(repo, safe="/") + "/revision/" + quote(revision, safe="")
        with closing(_open(opener, endpoint)) as response:
            body = response.read(MAX_METADATA_BYTES + 1)
        if len(body) > MAX_METADATA_BYTES:
            raise RemoteSourceError("Hugging Face file metadata exceeds memory bound")
        try:
            payload = json.loads(body.decode("utf-8"))
            if payload.get("sha") != revision:
                raise RemoteSourceError("Hugging Face file listing does not match the pinned revision")
            paths = [item["rfilename"] for item in payload["siblings"]]
        except (ValueError, KeyError, TypeError, UnicodeDecodeError) as error:
            raise RemoteSourceError("Invalid Hugging Face file metadata") from error
        if any(not isinstance(path, str) or "\\" in path or path.startswith("/") or ".." in path.split("/") for path in paths):
            raise RemoteSourceError("Invalid repository-relative source filename")
        cache[key] = paths
    prefix = str(config).strip("/") if config is not None else None
    patterns = ([f"{prefix}/{split}-*.parquet", f"{prefix}/{split}/*.parquet", f"{prefix}/{split}.parquet"]
                if prefix else [])
    if config in (None, "default"):
        patterns += [f"data/{split}-*.parquet", f"data/{split}/*.parquet", f"data/{split}.parquet",
                     f"{split}-*.parquet", f"{split}/*.parquet", f"{split}.parquet",
                     f"default/{split}/*.parquet"]
    matched = sorted(path for path in cache[key] if any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns))
    if not matched:
        raise RemoteSourceNotReady(f"No published Parquet layout for {repo} config={config!r} split={split!r}; configure an explicit JSONL/CSV/Parquet path")
    return matched


def _xlsx_rows(response):
    """Read published spreadsheet rows in RAM; never extract an archive to disk."""
    data = response.read(256 * 1024 * 1024 + 1)
    if len(data) > 256 * 1024 * 1024:
        raise RemoteSourceError("Remote spreadsheet exceeds the per-file memory bound")
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(item.file_size for item in archive.infolist()) > 512 * 1024 * 1024:
            raise RemoteSourceError("Spreadsheet archive expands beyond the memory bound")
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ["".join(item.itertext()) for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("x:si", ns)]
        sheets = sorted(name for name in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", name))
        if not sheets:
            raise RemoteSourceError("Spreadsheet contains no worksheet")
        header = None
        for item in ET.fromstring(archive.read(sheets[0])).findall(".//x:row", ns):
            values = {}
            for entry in item.findall("x:c", ns):
                letters = re.match(r"([A-Z]+)", entry.get("r", ""))
                if not letters:
                    continue
                column = 0
                for char in letters.group(1):
                    column = column * 26 + ord(char) - ord("A") + 1
                node = entry.find("x:v", ns)
                value = node.text or "" if node is not None else ""
                if entry.get("t") == "s" and value:
                    value = shared[int(value)]
                elif entry.get("t") == "inlineStr":
                    value = "".join(entry.find("x:is", ns).itertext())
                values[column - 1] = value
            if not values or not any(values.values()):
                continue
            if header is None:
                header = {index: str(value).strip() for index, value in values.items() if str(value).strip()}
                if len(set(header.values())) != len(header):
                    raise RemoteSourceError("Spreadsheet contains duplicate column headers")
            else:
                yield {name: values.get(index, "") for index, name in header.items()}


def _decorate(row, split, row_index, url, revision, config=None):
    if not isinstance(row, dict):
        raise RemoteSourceError("Remote dataset yielded a non-object row")
    result = dict(row)
    result.update(_split=split, _row_index=row_index, _source_file_url=url, _source_revision=revision)
    if config is not None:
        result["_source_config"] = config
    return result


def iter_remote_rows(source, *, opener=None):
    """Yield every selected source row lazily; callers may stop with first-N.

    Descriptors support ``jsonl``, ``csv``, ``parquet`` and ``hf``. Raw formats
    accept ``url``/``urls`` (optionally mapped by split) or HF ``repo``+``path``.
    CSV accepts ``delimiter``, ``quoting`` (``minimal`` or ``none``) and
    ``quotechar``; quote handling follows the declared source dialect.
    HF accepts ``repo``, ``config`` or ``configs`` and selected source splits.
    No iterator-construction network I/O, persistent corpus cache or sample cap.
    """
    if not isinstance(source, dict) or not isinstance(source.get("remote"), dict):
        raise RemoteSourceNotReady("Selected source has no remote streaming descriptor")
    remote = source["remote"]
    kind = remote.get("format")
    if kind not in ("jsonl", "csv", "parquet", "hf", "xlsx"):
        raise RemoteSourceNotReady("Remote format must be jsonl, csv, parquet, hf or xlsx")
    splits = _splits(source, remote)
    resolved = {}
    try:
        if kind == "hf":
            repo = remote.get("repo", source.get("repo"))
            if not isinstance(repo, str) or not repo:
                raise RemoteSourceNotReady("HF streaming source requires repo")
            revision = _hf_revision(repo, remote.get("revision", source.get("revision")), opener, resolved)
            configs = remote.get("configs", [remote.get("config")])
            if not isinstance(configs, list) or not configs:
                raise RemoteSourceNotReady("HF configs must be a nonempty list")
            for config in configs:
                for split in splits:
                    paths = _hf_parquet_paths(repo, revision, config, split, opener, resolved)
                    base = "https://huggingface.co/datasets/" + quote(repo, safe="/") + "/resolve/" + revision + "/"
                    row_index = 0
                    for path in paths:
                        url = base + quote(path, safe="/")
                        stream = _parquet_rows(url, columns=remote.get("columns"))
                        try:
                            for row in stream:
                                yield _decorate(row, split, row_index, url, revision, config)
                                row_index += 1
                        finally:
                            close = getattr(stream, "close", None)
                            if close:
                                close()
            return
        for split in splits:
            urls, revision = _urls(source, remote, split, opener, resolved)
            row_index = 0
            if kind == "parquet":
                for url in urls:
                    stream = _parquet_rows(url, columns=remote.get("columns"))
                    try:
                        for row in stream:
                            # Each shard is read explicitly, so URL attribution
                            # reflects the actual file, not a guessed origin.
                            result = _decorate(row, split, row_index, url, revision)
                            if len(urls) > 1:
                                result["_source_file_urls"] = list(urls)
                            yield result
                            row_index += 1
                    finally:
                        close = getattr(stream, "close", None)
                        if close:
                            close()
                continue
            for url in urls:
                with closing(_open(opener, url)) as response:
                    parser = (_jsonl_rows(response) if kind == "jsonl" else _xlsx_rows(response) if kind == "xlsx"
                              else _csv_rows(response, delimiter=remote.get("delimiter", ","),
                                             quoting=remote.get("quoting", "minimal"),
                                             quotechar=remote.get("quotechar", '"')))
                    try:
                        for row in parser:
                            yield _decorate(row, split, row_index, url, revision)
                            row_index += 1
                    finally:
                        parser.close()
    except RemoteSourceError:
        raise
    except Exception as error:
        raise RemoteSourceError(f"Remote source {source.get('id', '<unnamed>')} failed: {type(error).__name__}") from error
