"""Download the full, pinned PsiloQA release and create a grouped 90/10 split."""
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from detector_support import UNIFIED_FORMAT, atomic_write_json
from prepare_datasets import Groups

DATASET = "s-nlp/PsiloQA"
REVISION = "375c3321b8331a689d664f77eb2753c6cdb17159"
FIELDS = ["__dataset_format", "dataset", "split", "source_split", "id", "group_id", "source_id",
          "language", "model_id", "question", "answer", "label", "char_spans", "annotations_complete", "metadata"]


def download(folder, revision=REVISION):
    """Keep the three original parquet files locally, including their original splits."""
    import pyarrow.parquet as pq
    original = Path(folder) / "original"
    original.mkdir(parents=True, exist_ok=True)
    rows, files = [], {}
    for split in ("train", "validation", "test"):
        name = f"{split}-00000-of-00001.parquet"
        path = original / name
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/data/{name}"
        if not path.exists():
            temporary = path.with_suffix(".partial")
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            temporary.replace(path)
        batch = pq.read_table(path).to_pylist()
        rows.extend({**row, "source_split": split} for row in batch)
        files[name] = {"rows": len(batch), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "url": url}
        print(f"[PSILOQA] {split}: {len(batch):,}", flush=True)
    return rows, files


def normalize(rows):
    groups = Groups()
    normalized = []
    for index, raw in enumerate(rows, 1):
        question, answer, spans = raw["question"], raw["llm_answer"], raw["labels"]
        if not question.strip() or not answer.strip() or not isinstance(spans, list):
            raise ValueError(f"Invalid PsiloQA record {index}")
        if any(len(span) != 2 or not 0 <= span[0] < span[1] <= len(answer) for span in spans):
            raise ValueError(f"Invalid character annotations in record {index}")
        row = dict(__dataset_format=UNIFIED_FORMAT, dataset="PsiloQA", split="train",
                   source_split=raw["source_split"], id=raw["id"], source_id=raw["wiki_url"],
                   language=raw["lang"], model_id=raw["llm_checkpoint"], question=question,
                   answer=answer, label=int(bool(spans)), annotations_complete=True,
                   char_spans=[dict(start=a, end=b, label=1) for a, b in spans],
                   metadata={"wiki_title": raw["wiki_title"], "complexity": raw["complexity"]})
        row["group_id"] = groups.add(row)
        normalized.append(row)
    for row in normalized:
        row["group_id"] = groups.root(row["group_id"])
    return normalized


def exact_group_subset(groups, target, rng):
    """Subset-sum over group sizes: preserve sources while meeting a row-count quota."""
    keys = sorted(groups)
    rng.shuffle(keys)
    reachable, history = 1, []
    mask = (1 << (target + 1)) - 1
    for key in keys:
        history.append((key, reachable))
        reachable |= reachable << len(groups[key])
        reachable &= mask
        if reachable & (1 << target):
            break
    if not reachable & (1 << target):
        raise ValueError(f"Cannot allocate exactly {target} rows without splitting source groups")
    chosen = set()
    for key, previous in reversed(history):
        if not previous & (1 << target):
            chosen.add(key)
            target -= len(groups[key])
    assert target == 0
    return chosen


def partition(rows, test_fraction=.1, seed=2026):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row["group_id"]].append(index)
    strata = defaultdict(dict)
    for key, indices in grouped.items():
        # A shared question can connect languages; keep such a group intact too.
        language = tuple(sorted({rows[i]["language"] for i in indices}))
        strata[language][key] = indices
    total_test = round(len(rows) * test_fraction)
    sizes = {key: sum(map(len, groups.values())) for key, groups in strata.items()}
    quotas = {key: math.floor(size * test_fraction) for key, size in sizes.items()}
    order = sorted(sizes, key=lambda key: (-(sizes[key] * test_fraction - quotas[key]), key))
    for key in order[:total_test - sum(quotas.values())]:
        quotas[key] += 1
    rng, heldout = random.Random(seed), set()
    for language in sorted(strata):
        groups, target = strata[language], quotas[language]
        negatives = sum(rows[i]["label"] == 0 for indices in groups.values() for i in indices)
        expected_negatives = negatives * target / sizes[language]
        best = None
        for _ in range(24):
            candidate = exact_group_subset(groups, target, rng)
            actual = sum(rows[i]["label"] == 0 for key in candidate for i in groups[key])
            error = abs(actual - expected_negatives)
            if best is None or error < best[0]:
                best = error, candidate
        heldout.update(best[1])
    train, test = [], []
    for row in rows:
        split = "test" if row["group_id"] in heldout else "train"
        (test if split == "test" else train).append({**row, "split": split})
    # Shuffling makes 'first N' a reproducible mixture of languages/models/labels.
    rng.shuffle(train)
    rng.shuffle(test)
    assert len(test) == total_test and len(train) + len(test) == len(rows)
    return train, test


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict, bool))
                             else value for key, value in row.items()})
    temporary.replace(path)


def summary(rows):
    return {"rows": len(rows), "labels": dict(Counter(str(row["label"]) for row in rows)),
            "languages": dict(sorted(Counter(row["language"] for row in rows).items())),
            "groups": len({row["group_id"] for row in rows})}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/raw/psiloqa")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--test-fraction", type=float, default=.1)
    args = parser.parse_args(argv)
    folder = Path(args.output_dir)
    raw, files = download(folder)
    train, test = partition(normalize(raw), args.test_fraction, args.seed)
    train_groups = {r["group_id"] for r in train}
    assert train_groups.isdisjoint(r["group_id"] for r in test)
    write_csv(folder / "train.csv", train)
    write_csv(folder / "test.csv", test)
    report = {"dataset": DATASET, "revision": REVISION, "license": "CC-BY-4.0", "seed": args.seed,
              "protocol": "All original splits combined and re-split by source/question, per user request; not the original benchmark split.",
              "test_fraction": args.test_fraction, "total": len(raw), "train": summary(train), "test": summary(test),
              "source_group_overlap": 0, "original_files": files,
              "prompt_policy": "Question only, matching no-context answer generation; wiki_passage/golden_answer remain in original files, not in model inputs."}
    atomic_write_json(folder / "split_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
