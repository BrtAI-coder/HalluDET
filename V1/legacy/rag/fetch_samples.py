"""Fetch bounded, pinned source samples for schema checks, not a final corpus."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request


SOURCES = {
    "atif": ("furkanbekmezci/atif-turkish-attribution-data", "data/train.jsonl"),
    "vitaminc": ("tals/vitaminc", "train.jsonl"),
}


def fetch_sample(source, output_dir, max_rows=20):
    if source not in SOURCES or type(max_rows) is not int or not 1 <= max_rows <= 1000:
        raise ValueError("Choose atif/vitaminc and max_rows in 1..1000 for schema smoke checks")
    repo, filename = SOURCES[source]
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=20) as response:
        metadata = json.load(response)
    revision = metadata["sha"]
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("The source did not return an immutable commit")
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
    target = Path(output_dir) / f"{source}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"A source sample already exists: {target}")
    rows = 0
    with urllib.request.urlopen(url, timeout=30) as response, target.open("w", encoding="utf-8", newline="\n") as stream:
        while rows < max_rows:
            line = response.readline(1_000_001)
            if not line:
                break
            if len(line) > 1_000_000:
                raise ValueError("Source record exceeds the schema-check size limit")
            if not line.strip():
                continue
            row = json.loads(line)
            row.update(_split="train", _row_index=rows, _source_file_url=url)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            rows += 1
    lock = {"source": source, "repo": repo, "revision": revision, "url": url,
            "accessed_at": datetime.now(timezone.utc).isoformat(), "rows": rows, "sample_only": True,
            "selection": "first_rows_schema_smoke_only", "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    Path(str(target) + ".source.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return target, lock


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", choices=sorted(SOURCES), required=True)
    parser.add_argument("--max-rows", type=int, default=20)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    for source in dict.fromkeys(args.source):
        path, lock = fetch_sample(source, args.output_dir, args.max_rows)
        print(json.dumps({"source": source, "path": str(path), "rows": lock["rows"], "revision": lock["revision"]}))


if __name__ == "__main__":
    main()
