"""Read unlimited remote sources at execution time; optional --first-n only.

Corpus files are written only when --export-dataset is explicitly selected.
"""
import argparse
import copy
import json
from pathlib import Path
import csv

from .dataset import validate_record


def read_rows(path):
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            yield from batch.to_pylist()
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    elif path.suffix.lower() in (".jsonl", ".ndjson"):
        with path.open(encoding="utf-8-sig") as stream:
            for index, line in enumerate(stream, 1):
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError(f"{path}:{index}: expected a JSON object")
                    yield row
    elif path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError("JSON input must be a list of records; use JSONL for large corpora")
        yield from data
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")


def _json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _canonical(source, raw, context):
    if raw.get("schema_version") == "halludet-rag-1":
        row = copy.deepcopy(raw)
        validate_record(row)
        metadata = row.setdefault("metadata", {})
        if metadata.get("source_dataset") != source:
            raise ValueError("Reviewed canonical input must retain metadata.source_dataset matching the selected source")
        if metadata.get("label_reviewed") is not True:
            raise ValueError("Reviewed canonical input must explicitly set metadata.label_reviewed=true")
        if len(row["claims"]) != 1:
            raise ValueError("Split reviewed input into one canonical claim per record")
        return [row]
    from .source_adapters import convert_many
    return convert_many(source, raw, retrieved_at=context["retrieved_at"], source_revision=context.get("revision"))


def prepare(config_path, inputs=None, output_dir=None, **kwargs):
    """Default runtime API: no corpus files or implicit sample caps."""
    from .runtime_data import prepare_runtime
    return prepare_runtime(config_path, inputs=inputs, output_dir=output_dir, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rag_sources.json")
    parser.add_argument("--source", action="append", default=[], metavar="ID=PATH")
    parser.add_argument("--source-split", action="append", default=[], metavar="ID=SPLIT",
                        help="Required for raw files that do not preserve their original source split")
    parser.add_argument("--output-dir")
    parser.add_argument("--first-n", type=int, default=None, help="First N valid merged records; omitted means unlimited")
    parser.add_argument("--export-dataset", action="store_true", help="Explicitly save corpus files")
    parser.add_argument("--check-config", action="store_true", help="Check readiness without downloading data")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args(argv)
    inputs = {}
    for value in args.source:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in inputs:
            parser.error("--source must be unique ID=PATH entries")
        inputs[name] = path
    splits = {}
    for value in args.source_split:
        name, separator, split = value.partition("=")
        if not separator or name not in inputs or name in splits or not split:
            parser.error("--source-split must be unique ID=SPLIT entries for supplied sources")
        splits[name] = split
    from .runtime_data import check_config
    report = (check_config(args.config, args.first_n) if args.check_config else
              prepare(args.config, inputs, args.output_dir, finalize=args.finalize, input_splits=splits,
                      first_n=args.first_n, export_dataset=args.export_dataset))
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if not args.finalize or report["final_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
