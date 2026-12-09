"""Deterministic, leakage-safe custom train/validation/test partitions.

The unit is one canonical record. Connected claim/document families stay in one
partition. Official held-out rows remain excluded from training. Selected ones
can be explicitly forced into the final test; they are never recycled into train.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math

from .dataset import _digest, _identities, validate_dataset, validate_record


def _metadata_identity(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _record_identities(row):
    yield from _identities(row)
    for claim in row["claims"]:
        yield "claim_text", _digest(claim["text"])
    metadata = row.get("metadata", {})
    for link in metadata.get("deduplicated_identities", []):
        if (not isinstance(link, (list, tuple)) or len(link) != 2
                or not all(isinstance(value, str) for value in link)):
            raise ValueError("metadata.deduplicated_identities must contain string identity pairs")
        yield tuple(link)
    # source_family is a namespace (e.g. FEVER), not a reason to group an
    # entire dataset. The original claim ID joins its translated/derived rows.
    original = metadata.get("original_claim_id")
    if original is not None:
        origin = (metadata.get("origin_dataset") or metadata.get("source_family")
                  or metadata.get("source_dataset") or metadata.get("dataset") or "unscoped")
        yield "origin_claim", _metadata_identity([origin, original])
    for field in ("translation_group_id", "evidence_family_id", "document_family_id"):
        value = metadata.get(field)
        if value is not None:
            yield field, _metadata_identity(value)
    # A joined annotation can cite several original pages. Join each page,
    # including other sources whose evidence already uses that source_id.
    families = metadata.get("document_family_ids", [])
    if not isinstance(families, (list, tuple)):
        raise ValueError("metadata.document_family_ids must be a list of source IDs")
    for family in families:
        if not isinstance(family, str) or not family.strip():
            raise ValueError("metadata.document_family_ids must contain nonempty source IDs")
        yield "source", family


def _components(rows, seed):
    parents = list(range(len(rows)))
    ranks = [0] * len(rows)

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(a, b):
        a, b = find(a), find(b)
        if a == b:
            return
        if ranks[a] < ranks[b]:
            a, b = b, a
        parents[b] = a
        ranks[a] += int(ranks[a] == ranks[b])

    owners = {}
    for index, row in enumerate(rows):
        for identity in _record_identities(row):
            if identity in owners:
                join(index, owners[identity])
            else:
                owners[identity] = index
    grouped = defaultdict(list)
    for index in range(len(rows)):
        grouped[find(index)].append(index)
    components = []
    for indexes in grouped.values():
        ids = sorted(rows[index]["id"] for index in indexes)
        identity = hashlib.sha256(_metadata_identity(ids).encode()).hexdigest()
        order = hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()
        components.append({"id": "rag-group-" + identity, "indexes": indexes,
                           "size": len(indexes), "order": order})
    return sorted(components, key=lambda group: (group["order"], group["id"]))


def _choose_components(components, target):
    """Nearest achievable row count using bounded count-bucket subset sum.

    Components of the same size are packed in binary bundles. At 200k records
    this avoids a group-count x target-count matrix; each reachable sum needs
    one predecessor, and all group sizes together sum to the corpus size.
    """
    if target <= 0 or not components:
        return set(), 0
    total = sum(group["size"] for group in components)
    bound = min(total, target + max(group["size"] for group in components))
    buckets = defaultdict(list)
    for index, group in enumerate(components):
        buckets[group["size"]].append(index)
    bundles = []
    # Seeded component ordering determines selection among equal-sized groups.
    for size in sorted(buckets):
        indexes, position, power = buckets[size], 0, 1
        while position < len(indexes):
            count = min(power, len(indexes) - position)
            bundles.append((size * count, indexes[position:position + count]))
            position += count
            power *= 2
    reachable, mask = 1, (1 << (bound + 1)) - 1
    previous, chosen_bundle = [-1] * (bound + 1), [-1] * (bound + 1)
    for bundle_index, (weight, _) in enumerate(bundles):
        if weight > bound:
            continue
        fresh = ((reachable << weight) & mask) & ~reachable
        reachable |= fresh
        while fresh:
            bit = fresh & -fresh
            value = bit.bit_length() - 1
            previous[value] = value - weight
            chosen_bundle[value] = bundle_index
            fresh ^= bit
        if (reachable >> target) & 1:
            break
    lower = (reachable & ((1 << (target + 1)) - 1)).bit_length() - 1
    upper_bits = reachable >> target
    upper = target + (upper_bits & -upper_bits).bit_length() - 1 if upper_bits else None
    count = min((value for value in (lower, upper) if value is not None),
                key=lambda value: (abs(value - target), value))
    selected, cursor = set(), count
    while cursor:
        bundle_index = chosen_bundle[cursor]
        if bundle_index < 0:
            raise RuntimeError("Subset-sum predecessor is missing")
        selected.update(bundles[bundle_index][1])
        cursor = previous[cursor]
    return selected, count


def _fraction(value, field, *, zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not (0 <= value < 1 if zero else 0 < value < 1)):
        raise ValueError(f"{field} must be a finite fraction {'in [0, 1)' if zero else 'in (0, 1)'}")


def split_records(records, test_fraction=.05, validation_fraction=.05, seed=2026,
                  require_exact_test=False, forced_test_ids=()):
    """Return copied records and an explicit split report.

    Metadata can supply original_claim_id with origin_dataset/source_family,
    translation_group_id, evidence_family_id and document_family_id to join
    known derivations. Near duplicates/translations are not inferred magically.
    `require_exact_test=True` rejects a fractional row target or a target that
    cannot be reached without splitting a connected component.
    `forced_test_ids` reserves whole connected components for test, including
    any training-eligible relatives of an explicitly selected held-out record.
    """
    _fraction(test_fraction, "test_fraction")
    _fraction(validation_fraction, "validation_fraction", zero=True)
    if test_fraction + validation_fraction >= 1:
        raise ValueError("test_fraction + validation_fraction must be below one")
    if type(seed) is not int or type(require_exact_test) is not bool:
        raise ValueError("seed must be an integer and require_exact_test a boolean")
    if isinstance(forced_test_ids, (str, bytes)):
        raise ValueError("forced_test_ids must be an iterable of nonempty record IDs")
    try:
        forced_ids = set(forced_test_ids)
    except TypeError as exc:
        raise ValueError("forced_test_ids must contain hashable record IDs") from exc
    if any(not isinstance(value, str) or not value.strip() for value in forced_ids):
        raise ValueError("forced_test_ids must contain nonempty string record IDs")
    rows, ids = [], set()
    for row in records:
        validate_record(row)
        if row["id"] in ids:
            raise ValueError(f"Duplicate record id: {row['id']}")
        ids.add(row["id"])
        metadata = dict(row.get("metadata", {}))
        if metadata.get("training_eligible") is False and row["id"] not in forced_ids:
            raise ValueError(f"{row['id']}: training_eligible=False; reserve official held-out rows as an external benchmark")
        metadata.setdefault("original_split", row["split"])
        metadata.setdefault("original_group_id", row["group_id"])
        rows.append(dict(row, metadata=metadata))
    if not rows:
        raise ValueError("Cannot split an empty corpus")
    if forced_ids - ids:
        raise ValueError("Unknown forced_test_ids: " + ", ".join(sorted(forced_ids - ids)[:10]))
    desired_test = len(rows) * test_fraction
    target_test = int(math.floor(desired_test + .5))
    if require_exact_test and not math.isclose(desired_test, target_test, abs_tol=1e-9):
        raise ValueError("Exact requested test fraction requires an integer number of records")
    components = _components(rows, seed)
    forced = {index for index, group in enumerate(components)
              if any(rows[row_index]["id"] in forced_ids for row_index in group["indexes"])}
    forced_count = sum(components[index]["size"] for index in forced)
    if require_exact_test and forced_count > target_test:
        raise ValueError(f"Forced test components contain {forced_count} records, exceeding the exact test target {target_test}")
    available_indexes = [index for index in range(len(components)) if index not in forced]
    available = [components[index] for index in available_indexes]
    added, added_count = _choose_components(available, max(0, target_test - forced_count))
    test = forced | {available_indexes[index] for index in added}
    test_count = forced_count + added_count
    if require_exact_test and test_count != target_test:
        sizes = sorted(Counter(group["size"] for group in components).items())
        raise ValueError(f"Cannot allocate exactly {target_test} test records without splitting related groups; group sizes/counts: {sizes[:12]}")
    remaining_indexes = [index for index in range(len(components)) if index not in test]
    remaining = [components[index] for index in remaining_indexes]
    target_validation = int(math.floor(len(rows) * validation_fraction + .5))
    selected_validation, _ = _choose_components(remaining, target_validation)
    validation = {remaining_indexes[index] for index in selected_validation}
    counts, group_counts = Counter(), Counter()
    for index, group in enumerate(components):
        partition = "test" if index in test else "validation" if index in validation else "train"
        counts[partition] += group["size"]
        group_counts[partition] += 1
        for row_index in group["indexes"]:
            rows[row_index]["split"] = partition
            rows[row_index]["group_id"] = group["id"]
    checked = validate_dataset(rows)
    if not checked["valid"]:
        raise RuntimeError("Constructed split failed leakage validation: " + "; ".join(checked["errors"][:5]))
    fractions = {name: counts[name] / len(rows) for name in ("train", "validation", "test")}
    distributions = {}
    for partition in ("train", "validation", "test"):
        selected_rows = [row for row in rows if row["split"] == partition]
        distributions[partition] = {
            "languages": dict(Counter(row["language"] for row in selected_rows)),
            "labels": dict(Counter(claim["label"] for row in selected_rows for claim in row["claims"])),
            "source_datasets": dict(Counter(str(row.get("metadata", {}).get("source_dataset", "unspecified"))
                                            for row in selected_rows)),
        }
    report = {"protocol": "rag-connected-groups-v1", "seed": seed, "record_count": len(rows),
              "group_count": len(components), "largest_group_records": max(group["size"] for group in components),
              "requested_fractions": {"train": 1 - test_fraction - validation_fraction,
                                      "validation": validation_fraction, "test": test_fraction},
              "target_counts": {"test": target_test, "validation": target_validation},
              "split_counts": {name: counts[name] for name in ("train", "validation", "test")},
              "split_group_counts": {name: group_counts[name] for name in ("train", "validation", "test")},
              "actual_fractions": fractions, "test_count_exact": test_count == target_test,
              "test_fraction_exact": math.isclose(fractions["test"], test_fraction, abs_tol=1e-12),
              "test_records_deviation": test_count - target_test,
              "forced_test_requested_ids": len(forced_ids), "forced_test_count": forced_count,
              "forced_test_components": len(forced),
              "official_heldout_policy": "explicit_forced_test_or_external_benchmark",
              "distributions": distributions, "balance_policy": "seeded_group_selection_with_reported_distributions",
              "leakage_validation": checked}
    return rows, report


def _maximum_runtime_allocation(components, forced_components):
    """Maximize retained records with test/non-test ratio exactly 1/19.

    Count variables are grouped by component size and eligibility, keeping a
    large corpus out of a row-by-row integer model. A second objective retains
    as much official-test material as the largest feasible cohort allows.
    """
    total = sum(group["size"] for group in components)
    free = [index for index in range(len(components)) if index not in forced_components]
    free_total = sum(components[index]["size"] for index in free)
    maximum_test = min(total // 20, free_total // 19)
    if maximum_test < 1:
        raise ValueError("No nonempty exact-5%-test cohort can retain whole groups and leave training-eligible records outside test")
    if all(group["size"] == 1 for group in components):
        official = sorted(forced_components)
        kept_official = official[:min(len(official), maximum_test)]
        test = set(kept_official)
        needed_free_test = maximum_test - len(test)
        test.update(free[:needed_free_test])
        non_test = set(free[needed_free_test:needed_free_test + 19 * maximum_test])
        return test, non_test, {"method": "singleton_exact_count", "optimality_proven": True,
                               "integer_solution_validated": True}
    try:
        import numpy as np
        import scipy
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix
    except ImportError as exc:
        raise RuntimeError("Normalizing grouped cohorts requires scipy>=1.9; install the RAG runtime dependencies") from exc
    free_buckets, official_buckets = defaultdict(list), defaultdict(list)
    for index, group in enumerate(components):
        bucket = official_buckets if index in forced_components else free_buckets
        bucket[group["size"]].append(index)
    variables, upper = [], []
    for size, indexes in sorted(free_buckets.items()):
        variables.extend((("free_test", size), ("free_non_test", size)))
        upper.extend((len(indexes), len(indexes)))
    for size, indexes in sorted(official_buckets.items()):
        variables.append(("official_test", size))
        upper.append(len(indexes))
    variables.append(("test_count", 1))
    upper.append(maximum_test)
    count_index = len(variables) - 1
    objective = np.zeros(len(variables))
    # One added test unit means twenty retained records. Its coefficient
    # dominates all possible changes to the secondary official-row objective.
    objective[count_index] = -(total + 1)
    matrix_rows, matrix_columns, coefficients = [], [], []
    free_sizes = sorted(free_buckets)
    capacity_rows = {size: position + 2 for position, size in enumerate(free_sizes)}
    for column, (kind, size) in enumerate(variables):
        if kind == "test_count":
            matrix_rows.extend((0, 1))
            matrix_columns.extend((column, column))
            coefficients.extend((-1., -19.))
        else:
            matrix_rows.append(1 if kind == "free_non_test" else 0)
            matrix_columns.append(column)
            coefficients.append(float(size))
            if kind.startswith("free_"):
                matrix_rows.append(capacity_rows[size])
                matrix_columns.append(column)
                coefficients.append(1.)
            else:
                objective[column] = -size
    matrix = csc_matrix((coefficients, (matrix_rows, matrix_columns)),
                        shape=(2 + len(free_sizes), len(variables)))
    lower_constraints = np.zeros(matrix.shape[0])
    upper_constraints = np.array([0., 0.] + [float(len(free_buckets[size])) for size in free_sizes])
    lower_bounds = np.zeros(len(variables))
    lower_bounds[count_index] = 1
    result = milp(objective, integrality=np.ones(len(variables)),
                  bounds=Bounds(lower_bounds, np.asarray(upper, dtype=float)),
                  constraints=LinearConstraint(matrix, lower_constraints, upper_constraints),
                  options={"mip_rel_gap": 0., "presolve": True})
    if result.status == 2:
        raise ValueError("No nonempty exact-5%-test cohort exists without splitting related claim/document groups")
    if not result.success or result.status != 0 or result.x is None:
        raise RuntimeError("Exact cohort optimizer did not prove an optimal allocation: " + str(result.message))
    rounded = np.rint(result.x)
    if np.max(np.abs(result.x - rounded)) > 1e-6:
        raise RuntimeError("Exact cohort optimizer returned non-integral component counts")
    chosen = [int(value) for value in rounded]
    if any(value < 0 or value > limit for value, limit in zip(chosen, upper)):
        raise RuntimeError("Exact cohort optimizer returned out-of-range component counts")
    test, non_test = set(), set()
    for size, indexes in sorted(free_buckets.items()):
        test_count = chosen[variables.index(("free_test", size))]
        non_test_count = chosen[variables.index(("free_non_test", size))]
        if test_count + non_test_count > len(indexes):
            raise RuntimeError("Exact cohort optimizer reused a free component")
        test.update(indexes[:test_count])
        non_test.update(indexes[test_count:test_count + non_test_count])
    for size, indexes in sorted(official_buckets.items()):
        count = chosen[variables.index(("official_test", size))]
        test.update(indexes[:count])
    final_test = sum(components[index]["size"] for index in test)
    final_non_test = sum(components[index]["size"] for index in non_test)
    if (test & non_test or final_test != chosen[count_index]
            or final_non_test != 19 * final_test or non_test & forced_components):
        raise RuntimeError("Exact cohort optimizer's integer allocation failed independent validation")
    return test, non_test, {"method": "grouped_integer_optimization", "scipy_version": scipy.__version__,
                           "solver_status": int(result.status), "solver_mip_gap": float(result.mip_gap),
                           "optimality_proven": True, "integer_solution_validated": True}


def finalize_runtime_split(records, forced_test_ids=(), *, validation_fraction=.05, seed=2026):
    """Return `(split_rows, external_rows, report)` with an exact 5% test.

    Whole connected components can be reserved outside the cohort to make the
    percentage integral and to avoid overfilling test with official-only rows.
    Retain the globally largest feasible multiple-of-20 cohort. Every removed
    record is returned explicitly, including training-eligible relatives of a
    removed official-test component; no selected-N count is silently preserved.

    Source/class coverage remains visible in the standard split report. This
    operation does not invent missing labels or promise all classes in a tiny
    validation/test partition; callers must enforce their evaluation needs.
    """
    _fraction(validation_fraction, "validation_fraction", zero=True)
    if validation_fraction >= .95 or type(seed) is not int:
        raise ValueError("validation_fraction must leave training data and seed must be an integer")
    if isinstance(forced_test_ids, (str, bytes)):
        raise ValueError("forced_test_ids must be an iterable of nonempty record IDs")
    try:
        forced_ids = set(forced_test_ids)
    except TypeError as exc:
        raise ValueError("forced_test_ids must contain hashable record IDs") from exc
    if any(not isinstance(value, str) or not value.strip() for value in forced_ids):
        raise ValueError("forced_test_ids must contain nonempty string record IDs")
    rows, identities = [], set()
    for row in records:
        validate_record(row)
        if row["id"] in identities:
            raise ValueError(f"Duplicate record id: {row['id']}")
        identities.add(row["id"])
        if row.get("metadata", {}).get("training_eligible") is False and row["id"] not in forced_ids:
            raise ValueError(f"{row['id']}: training_eligible=False; reserve official held-out rows as an external benchmark or explicitly force test")
        rows.append(row)
    if not rows:
        raise ValueError("Cannot split an empty corpus")
    if forced_ids - identities:
        raise ValueError("Unknown forced_test_ids: " + ", ".join(sorted(forced_ids - identities)[:10]))
    # If every input row fits, no optimization can retain a larger cohort.
    if len(rows) % 20 == 0:
        try:
            divided, report = split_records(rows, validation_fraction=validation_fraction, seed=seed,
                                             require_exact_test=True, forced_test_ids=forced_ids)
        except ValueError:
            pass
        else:
            report["dataset_cohort_normalization"] = {
                "enabled": True, "input_records": len(rows), "retained_records": len(rows),
                "external_records": 0, "removed_records": 0, "removed_components": 0,
                "input_forced_test_ids": len(forced_ids), "retained_forced_test_ids": len(forced_ids),
                "external_forced_test_ids": 0, "method": "full_cohort_exact_split",
                "optimality_proven": True, "integer_solution_validated": True,
            }
            return divided, [], report
    components = _components(rows, seed)
    forced_components = {index for index, group in enumerate(components)
                         if any(rows[row_index]["id"] in forced_ids for row_index in group["indexes"])}
    test, non_test, allocation = _maximum_runtime_allocation(components, forced_components)
    retained = test | non_test
    retained_indexes = {row_index for index in retained for row_index in components[index]["indexes"]}
    test_indexes = {row_index for index in test for row_index in components[index]["indexes"]}
    planned_test_ids = {rows[index]["id"] for index in test_indexes}
    cohort = [row for index, row in enumerate(rows) if index in retained_indexes]
    divided, report = split_records(cohort, validation_fraction=validation_fraction, seed=seed,
                                    require_exact_test=True, forced_test_ids=planned_test_ids)
    excluded_reason = {}
    for index, group in enumerate(components):
        if index not in retained:
            reason = "official_test_component_reserved" if index in forced_components else "exact_split_group_reserve"
            excluded_reason.update((row_index, reason) for row_index in group["indexes"])
    external = []
    for row_index, row in enumerate(rows):
        if row_index in retained_indexes:
            continue
        metadata = dict(row.get("metadata", {}))
        metadata.setdefault("original_split", row["split"])
        metadata.setdefault("original_group_id", row["group_id"])
        metadata["training_eligible_before_cohort_reserve"] = metadata.get("training_eligible", True)
        metadata["training_eligible"] = False
        metadata["runtime_cohort_exclusion"] = {"reason": excluded_reason[row_index], "seed": seed}
        external.append(dict(row, split="test", metadata=metadata))
    retained_forced_ids = forced_ids & {row["id"] for row in cohort}
    # The inner strict splitter was given all planned test IDs. Report original
    # official-test requests separately from that implementation detail.
    report["forced_test_requested_ids"] = len(retained_forced_ids)
    report["forced_test_count"] = sum(components[index]["size"] for index in retained & forced_components)
    report["forced_test_components"] = len(retained & forced_components)
    report["dataset_cohort_normalization"] = {
        "enabled": True, "input_records": len(rows), "retained_records": len(divided),
        "external_records": len(external), "removed_records": len(external),
        "removed_components": len(components) - len(retained),
        "input_forced_test_ids": len(forced_ids), "retained_forced_test_ids": len(retained_forced_ids),
        "external_forced_test_ids": len(forced_ids - retained_forced_ids),
        "input_forced_component_records": sum(components[index]["size"] for index in forced_components),
        "external_official_component_records": sum(components[index]["size"] for index in forced_components - retained),
        "external_reasons": dict(Counter(excluded_reason.values())),
        **allocation,
    }
    return divided, external, report
