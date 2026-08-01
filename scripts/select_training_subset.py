#!/usr/bin/env python3
"""Select a coverage-aware subset of a Tesseract training_text corpus.

The selector keeps the natural dominance of common material while giving
progressively higher retention probability to rarer Unicode units, canonical
combining stacks, and character n-grams.  It is intentionally separate from
chunking: first select and validate the corpus, then split the selected output
for rendering.

The algorithm is deterministic and streaming-oriented:

1. Count global features and validate NFC labels against a Tesseract
   unicharset.
2. Keep every line containing a protected feature whose global occurrence
   count is at or below ``--rare-threshold``; choose the rest with a weighted
   deterministic reservoir, stratified by script.
3. Write exactly the requested number of lines in NFC and report feature
   coverage before and after selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import math
import os
import tempfile
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

try:
    from scripts.unicode_analysis_common import (
        codepoints,
        display_text,
        read_unicharset_entries,
        unicode_escape,
        unicode_names,
    )
except ModuleNotFoundError:
    from unicode_analysis_common import (  # type: ignore
        codepoints,
        display_text,
        read_unicharset_entries,
        unicode_escape,
        unicode_names,
    )


FEATURE_SEPARATOR = "\0"
PROTECTED_PREFIXES = frozenset(("U", "S", "M2", "M3", "M4"))
IMPLICIT_UNICHARSET_UNITS = frozenset((" ",))
FEATURE_REPORT_FIELDS = (
    "category",
    "display",
    "unicode_escape",
    "codepoints",
    "names",
    "original_count",
    "target_count",
    "selected_count",
    "protected",
    "rare_protected",
    "target_met",
)


def feature_key(category: str, value: str) -> str:
    return category + FEATURE_SEPARATOR + value


def split_feature_key(key: str) -> tuple[str, str]:
    return tuple(key.split(FEATURE_SEPARATOR, 1))  # type: ignore[return-value]


@lru_cache(maxsize=None)
def is_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


@lru_cache(maxsize=None)
def letter_script(char: str) -> int:
    """Return a bit mask: Greek/Coptic=1, Latin=2, other/non-letter=0."""
    if not unicodedata.category(char).startswith("L"):
        return 0
    name = unicodedata.name(char, "")
    if "GREEK" in name or "COPTIC" in name:
        return 1
    if "LATIN" in name:
        return 2
    return 0


def iter_combining_clusters(text: str) -> Iterator[str]:
    cluster: list[str] = []
    for char in text:
        if is_mark(char) and cluster:
            cluster.append(char)
        else:
            if cluster:
                yield "".join(cluster)
            cluster = [char]
    if cluster:
        yield "".join(cluster)


def unsupported_units(
    nfc_text: str, entries: set[tuple[str, ...]]
) -> tuple[str, ...]:
    """Return NFC units which cannot be segmented using unicharset entries.

    U+0020 is implicit in a Tesseract unicharset and therefore normally has no
    entry of its own. Other separators and controls are deliberately not
    exempted: they should be audited rather than treated as ordinary spaces.
    """
    unsupported: list[str] = []
    for cluster in iter_combining_clusters(nfc_text):
        if cluster in IMPLICIT_UNICHARSET_UNITS:
            continue
        unit = tuple(cluster)
        if unit in entries or all((char,) in entries for char in cluster):
            continue
        unsupported.append(cluster)
    return tuple(unsupported)


def line_stratum(text: str) -> str:
    scripts = 0
    for char in text:
        scripts |= letter_script(char)
        if scripts == 3:
            return "bilingual"
    if scripts == 1:
        return "greek_coptic"
    if scripts == 2:
        return "latin"
    if scripts == 3:
        return "bilingual"
    return "other"


def extract_features(nfc_text: str, context_order: int = 3) -> Counter[str]:
    """Extract NFC units plus NFD context/stack features from one line."""
    features: Counter[str] = Counter()
    for char in nfc_text:
        features[feature_key("U", char)] += 1

    nfd = unicodedata.normalize("NFD", nfc_text)
    for cluster in iter_combining_clusters(nfd):
        if len(cluster) > 1 and any(is_mark(char) for char in cluster[1:]):
            features[feature_key("S", cluster)] += 1

    # Prefix sums avoid re-running the Unicode category lookup for every
    # overlapping window and avoid constructing ordinary n-grams of orders
    # that the caller did not request.
    mark_prefix = [0]
    for char in nfd:
        mark_prefix.append(mark_prefix[-1] + is_mark(char))
    for order in (2, 3, 4):
        marked_category = f"M{order}"
        ordinary_category = f"N{order}"
        for index in range(max(0, len(nfd) - order + 1)):
            has_mark = mark_prefix[index + order] != mark_prefix[index]
            if not has_mark and order > context_order:
                continue
            ngram = nfd[index : index + order]
            category = marked_category if has_mark else ordinary_category
            features[feature_key(category, ngram)] += 1
    return features


def protected_feature(key: str) -> bool:
    return split_feature_key(key)[0] in PROTECTED_PREFIXES


def proportional_allocation(counts: Mapping[str, int], target: int) -> dict[str, int]:
    """Allocate an exact integer target using largest remainders."""
    total = sum(counts.values())
    if target < 0 or target > total:
        raise ValueError(f"target {target} is outside available range 0..{total}")
    if not total:
        return {key: 0 for key in counts}
    exact = {key: target * value / total for key, value in counts.items()}
    allocation = {key: math.floor(value) for key, value in exact.items()}
    remainder = target - sum(allocation.values())
    order = sorted(
        counts,
        key=lambda key: (-(exact[key] - allocation[key]), key),
    )
    for key in order[:remainder]:
        allocation[key] += 1
    return allocation


def adjust_allocation_for_mandatory(
    desired: Mapping[str, int], mandatory: Mapping[str, int], target: int
) -> dict[str, int]:
    allocation = {
        key: max(desired.get(key, 0), mandatory.get(key, 0))
        for key in set(desired) | set(mandatory)
    }
    excess = sum(allocation.values()) - target
    if excess <= 0:
        return allocation
    while excess:
        candidates = [
            key
            for key in allocation
            if allocation[key] > mandatory.get(key, 0)
        ]
        if not candidates:
            raise ValueError("mandatory coverage exceeds requested target")
        share = max(1, math.ceil(excess / len(candidates)))
        for key in sorted(candidates):
            slack = allocation[key] - mandatory.get(key, 0)
            reduction = min(slack, share, excess)
            allocation[key] -= reduction
            excess -= reduction
            if not excess:
                break
    return allocation


def quota_for_feature(
    count: int,
    category_max: int,
    keep_fraction: float,
    alpha: float,
    rare_threshold: int,
    protected: bool,
) -> int:
    if count <= 0:
        return 0
    scale = keep_fraction * (category_max ** (1.0 - alpha))
    concave = math.ceil(scale * (count**alpha))
    floor = min(count, rare_threshold) if protected else 1
    return min(count, max(floor, concave))


def stable_priority(seed: int, line_number: int, weight: float) -> float:
    payload = f"{seed}:{line_number}".encode("ascii")
    integer = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
    uniform = (integer + 1) / (2**64 + 1)
    return -math.log(uniform) / max(weight, 1e-12)


def feature_rarity_boosts(
    global_counts: Mapping[str, int],
    category_max: Mapping[str, int],
    alpha: float,
    max_rarity_boost: float,
) -> dict[str, float]:
    """Precompute the expensive concave rarity term once per feature type."""
    boosts: dict[str, float] = {}
    for key, frequency in global_counts.items():
        category, _ = split_feature_key(key)
        candidate = (category_max[category] / frequency) ** (1.0 - alpha)
        boosts[key] = min(candidate, max_rarity_boost)
    return boosts


def iter_normalized_lines(path: Path) -> Iterator[tuple[int, str]]:
    with path.open(encoding="utf-8", errors="strict", newline="") as handle:
        for number, raw_line in enumerate(handle, 1):
            yield number, unicodedata.normalize("NFC", raw_line.rstrip("\r\n"))


def analyze_corpus(
    input_path: Path,
    entries: set[tuple[str, ...]],
    *,
    context_order: int,
    unknown_policy: str,
) -> dict:
    counts: Counter[str] = Counter()
    strata: Counter[str] = Counter()
    unknown_units: Counter[str] = Counter()
    stats: Counter[str] = Counter()

    for _, line in iter_normalized_lines(input_path):
        stats["input_lines"] += 1
        if not line:
            stats["empty_lines"] += 1
            continue
        unsupported = unsupported_units(line, entries)
        if unsupported:
            unknown_units.update(unsupported)
            stats["lines_with_unknown_units"] += 1
            if unknown_policy in ("reject", "error"):
                continue
        stratum = line_stratum(line)
        strata[stratum] += 1
        stats["eligible_lines"] += 1
        counts.update(extract_features(line, context_order))

    if unknown_policy == "error" and unknown_units:
        examples = ", ".join(
            f"{unicode_escape(unit)} ({count})"
            for unit, count in unknown_units.most_common(10)
        )
        raise ValueError(f"unsupported unicharset units found: {examples}")
    return {
        "counts": counts,
        "strata": strata,
        "unknown_units": unknown_units,
        "stats": stats,
    }


def category_maxima(counts: Mapping[str, int]) -> dict[str, int]:
    maxima: dict[str, int] = defaultdict(int)
    for key, count in counts.items():
        category, _ = split_feature_key(key)
        maxima[category] = max(maxima[category], count)
    return dict(maxima)


def collect_selection(
    input_path: Path,
    entries: set[tuple[str, ...]],
    global_counts: Mapping[str, int],
    strata: Mapping[str, int],
    *,
    target_lines: int,
    context_order: int,
    unknown_policy: str,
    rare_threshold: int,
    alpha: float,
    rarity_strength: float,
    max_rarity_boost: float,
    seed: int,
) -> tuple[set[int], set[int], dict[str, int]]:
    desired = proportional_allocation(strata, target_lines)
    maxima = category_maxima(global_counts)
    rare_features = {
        key
        for key, count in global_counts.items()
        if protected_feature(key) and count <= rare_threshold
    }
    rarity_boosts = feature_rarity_boosts(
        global_counts, maxima, alpha, max_rarity_boost
    )
    mandatory: set[int] = set()
    mandatory_strata: Counter[str] = Counter()
    # Max-heaps represented by negative priority.  Capacity is the initial
    # proportional allocation; final nonmandatory allocations never exceed it.
    heaps: dict[str, list[tuple[float, int]]] = {
        key: [] for key in strata
    }

    for number, line in iter_normalized_lines(input_path):
        if not line:
            continue
        unsupported = unsupported_units(line, entries)
        if unsupported and unknown_policy in ("reject", "error"):
            continue
        stratum = line_stratum(line)
        features = extract_features(line, context_order)
        is_mandatory = not rare_features.isdisjoint(features)
        if is_mandatory:
            mandatory.add(number)
            mandatory_strata[stratum] += 1
            continue

        capacity = desired.get(stratum, 0)
        if not capacity:
            continue
        boost = max((rarity_boosts[key] for key in features), default=1.0)
        weight = 1.0 + rarity_strength * (boost - 1.0)
        priority = stable_priority(seed, number, weight)
        item = (-priority, -number)
        heap = heaps[stratum]
        if len(heap) < capacity:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)

    if len(mandatory) > target_lines:
        eligible = sum(strata.values())
        minimum_fraction = len(mandatory) / eligible if eligible else 0.0
        raise ValueError(
            f"rare-feature protection requires {len(mandatory)} lines, "
            f"more than target {target_lines} "
            f"({minimum_fraction:.2%} of {eligible} eligible lines); "
            "raise the target or lower --rare-threshold"
        )
    allocation = adjust_allocation_for_mandatory(
        desired, mandatory_strata, target_lines
    )
    selected = set(mandatory)
    for stratum, heap in heaps.items():
        needed = allocation.get(stratum, 0) - mandatory_strata.get(stratum, 0)
        while len(heap) > needed:
            heapq.heappop(heap)
        selected.update(-line_number for _, line_number in heap)
    if len(selected) != target_lines:
        raise RuntimeError(
            f"internal selection error: selected {len(selected)}, expected {target_lines}"
        )
    return selected, mandatory, allocation


def safe_destinations(
    input_path: Path, destinations: Sequence[Path | None], force: bool
) -> list[Path]:
    paths = [path for path in destinations if path is not None]
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("output paths must be distinct")
    for path in paths:
        if path.resolve() == input_path.resolve():
            raise ValueError(f"refusing to overwrite input: {path}")
        if path.exists() and not force:
            raise FileExistsError(f"output already exists (use --force): {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    return paths


def temp_for(path: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    return Path(name)


def feature_summary(
    original: Mapping[str, int],
    selected: Mapping[str, int],
    quotas: Mapping[str, int],
) -> dict[str, dict[str, int]]:
    summary: dict[str, Counter[str]] = defaultdict(Counter)
    for key, count in original.items():
        category, _ = split_feature_key(key)
        chosen = selected.get(key, 0)
        summary[category]["types"] += 1
        summary[category]["original_occurrences"] += count
        summary[category]["selected_occurrences"] += chosen
        summary[category]["types_lost"] += chosen == 0
        summary[category]["types_below_target"] += chosen < quotas[key]
    return {category: dict(values) for category, values in sorted(summary.items())}


def write_selected_output(
    input_path: Path,
    output_path: Path,
    selected_lines: set[int],
    mandatory_lines: set[int],
    *,
    context_order: int,
    index_path: Path | None,
) -> tuple[Counter[str], Counter[str]]:
    output_tmp = temp_for(output_path)
    index_tmp = temp_for(index_path) if index_path is not None else None
    selected_features: Counter[str] = Counter()
    selected_strata: Counter[str] = Counter()
    mode = input_path.stat().st_mode & 0o777
    try:
        with output_tmp.open("w", encoding="utf-8", newline="") as output:
            index_handle = (
                index_tmp.open("w", encoding="utf-8", newline="")
                if index_tmp is not None
                else None
            )
            try:
                index_writer = None
                if index_handle is not None:
                    index_writer = csv.writer(
                        index_handle, delimiter="\t", lineterminator="\n"
                    )
                    index_writer.writerow(("input_line_number", "reason", "stratum"))
                for number, line in iter_normalized_lines(input_path):
                    if number not in selected_lines:
                        continue
                    output.write(line + "\n")
                    stratum = line_stratum(line)
                    selected_strata[stratum] += 1
                    selected_features.update(extract_features(line, context_order))
                    if index_writer is not None:
                        index_writer.writerow(
                            (
                                number,
                                "rare_feature" if number in mandatory_lines else "weighted",
                                stratum,
                            )
                        )
            finally:
                if index_handle is not None:
                    index_handle.close()
        os.chmod(output_tmp, mode)
        os.replace(output_tmp, output_path)
        if index_tmp is not None and index_path is not None:
            os.chmod(index_tmp, mode)
            os.replace(index_tmp, index_path)
    except Exception:
        output_tmp.unlink(missing_ok=True)
        if index_tmp is not None:
            index_tmp.unlink(missing_ok=True)
        raise
    return selected_features, selected_strata


def write_feature_report(
    path: Path,
    original: Mapping[str, int],
    selected: Mapping[str, int],
    quotas: Mapping[str, int],
    rare_threshold: int,
    mode: int,
) -> None:
    temporary = temp_for(path)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=FEATURE_REPORT_FIELDS,
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            for key in sorted(
                original,
                key=lambda item: (
                    split_feature_key(item)[0],
                    original[item],
                    split_feature_key(item)[1],
                ),
            ):
                category, value = split_feature_key(key)
                protected = protected_feature(key)
                chosen = selected.get(key, 0)
                target = quotas[key]
                writer.writerow(
                    {
                        "category": category,
                        "display": display_text(value),
                        "unicode_escape": unicode_escape(value),
                        "codepoints": codepoints(value),
                        "names": unicode_names(value),
                        "original_count": original[key],
                        "target_count": target,
                        "selected_count": chosen,
                        "protected": protected,
                        "rare_protected": protected
                        and original[key] <= rare_threshold,
                        "target_met": chosen >= target,
                    }
                )
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def default_sidecar(output_path: Path, suffix: str) -> Path:
    return output_path.with_name(output_path.name + suffix)


def select_training_subset(
    input_path: Path,
    output_path: Path,
    unicharset_path: Path,
    *,
    target_lines: int | None = None,
    keep_fraction: float | None = None,
    rare_threshold: int = 100,
    alpha: float = 0.8,
    context_order: int = 3,
    rarity_strength: float = 1.0,
    max_rarity_boost: float = 20.0,
    seed: int = 0,
    unknown_policy: str = "reject",
    summary_path: Path | None = None,
    feature_report_path: Path | None = None,
    index_path: Path | None = None,
    force: bool = False,
) -> dict:
    if (target_lines is None) == (keep_fraction is None):
        raise ValueError("provide exactly one of target_lines or keep_fraction")
    if keep_fraction is not None and not 0 < keep_fraction <= 1:
        raise ValueError("keep_fraction must be in (0, 1]")
    if rare_threshold < 0 or not 0 < alpha <= 1 or context_order not in range(0, 4):
        raise ValueError("invalid threshold, alpha, or context_order")
    summary_path = summary_path or default_sidecar(output_path, ".selection.json")
    safe_destinations(
        input_path,
        (output_path, summary_path, feature_report_path, index_path),
        force,
    )

    entries = read_unicharset_entries(unicharset_path)
    analysis = analyze_corpus(
        input_path,
        entries,
        context_order=context_order,
        unknown_policy=unknown_policy,
    )
    eligible = analysis["stats"]["eligible_lines"]
    if target_lines is None:
        target_lines = max(1, round(eligible * keep_fraction))  # type: ignore[arg-type]
    if target_lines < 1 or target_lines > eligible:
        raise ValueError(f"target_lines must be in 1..{eligible}")
    actual_fraction = target_lines / eligible

    selected_lines, mandatory_lines, allocation = collect_selection(
        input_path,
        entries,
        analysis["counts"],
        analysis["strata"],
        target_lines=target_lines,
        context_order=context_order,
        unknown_policy=unknown_policy,
        rare_threshold=rare_threshold,
        alpha=alpha,
        rarity_strength=rarity_strength,
        max_rarity_boost=max_rarity_boost,
        seed=seed,
    )
    selected_features, selected_strata = write_selected_output(
        input_path,
        output_path,
        selected_lines,
        mandatory_lines,
        context_order=context_order,
        index_path=index_path,
    )

    maxima = category_maxima(analysis["counts"])
    quotas = {
        key: quota_for_feature(
            count,
            maxima[split_feature_key(key)[0]],
            actual_fraction,
            alpha,
            rare_threshold,
            protected_feature(key),
        )
        for key, count in analysis["counts"].items()
    }
    unknown_top = [
        {
            "display": display_text(unit),
            "unicode_escape": unicode_escape(unit),
            "count": count,
        }
        for unit, count in analysis["unknown_units"].most_common(100)
    ]
    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "unicharset": str(unicharset_path),
        "unicode_version": unicodedata.unidata_version,
        "parameters": {
            "target_lines": target_lines,
            "keep_fraction_of_eligible": actual_fraction,
            "rare_threshold": rare_threshold,
            "alpha": alpha,
            "context_order": context_order,
            "rarity_strength": rarity_strength,
            "max_rarity_boost": max_rarity_boost,
            "seed": seed,
            "unknown_policy": unknown_policy,
        },
        "corpus": dict(analysis["stats"]),
        "original_strata": dict(analysis["strata"]),
        "target_strata": allocation,
        "selected_strata": dict(selected_strata),
        "mandatory_rare_feature_lines": len(mandatory_lines),
        "selected_lines": len(selected_lines),
        "unicharset_entries_parsed": len(entries),
        "unknown_units": {
            "types": len(analysis["unknown_units"]),
            "occurrences": sum(analysis["unknown_units"].values()),
            "top": unknown_top,
        },
        "features": feature_summary(
            analysis["counts"], selected_features, quotas
        ),
    }
    summary_tmp = temp_for(summary_path)
    try:
        summary_tmp.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.chmod(summary_tmp, input_path.stat().st_mode & 0o777)
        os.replace(summary_tmp, summary_path)
    except Exception:
        summary_tmp.unlink(missing_ok=True)
        raise

    if feature_report_path is not None:
        write_feature_report(
            feature_report_path,
            analysis["counts"],
            selected_features,
            quotas,
            rare_threshold,
            input_path.stat().st_mode & 0o777,
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--unicharset", required=True, type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--target-lines", type=int)
    target.add_argument("--keep-fraction", type=float)
    parser.add_argument("--rare-threshold", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument(
        "--context-order",
        type=int,
        choices=range(0, 4),
        default=3,
        help="ordinary context n-grams up to this order; marked n-grams use 2-4",
    )
    parser.add_argument("--rarity-strength", type=float, default=1.0)
    parser.add_argument("--max-rarity-boost", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--unknown-policy",
        choices=("reject", "error", "keep"),
        default="reject",
    )
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--feature-report", type=Path)
    parser.add_argument("--index-output", type=Path)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"input file not found: {args.input}")
    if not args.unicharset.is_file():
        raise SystemExit(f"unicharset not found: {args.unicharset}")
    try:
        summary = select_training_subset(
            args.input,
            args.output,
            args.unicharset,
            target_lines=args.target_lines,
            keep_fraction=args.keep_fraction,
            rare_threshold=args.rare_threshold,
            alpha=args.alpha,
            context_order=args.context_order,
            rarity_strength=args.rarity_strength,
            max_rarity_boost=args.max_rarity_boost,
            seed=args.seed,
            unknown_policy=args.unknown_policy,
            summary_path=args.summary,
            feature_report_path=args.feature_report,
            index_path=args.index_output,
            force=args.force,
        )
    except (FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(
        f"eligible_lines={summary['corpus']['eligible_lines']} "
        f"selected_lines={summary['selected_lines']} "
        f"mandatory_rare_lines={summary['mandatory_rare_feature_lines']} "
        f"unknown_lines={summary['corpus'].get('lines_with_unknown_units', 0)}"
    )
    print(f"wrote {args.output}")
    print(f"wrote {args.summary or default_sidecar(args.output, '.selection.json')}")
    if args.feature_report:
        print(f"wrote {args.feature_report}")
    if args.index_output:
        print(f"wrote {args.index_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
