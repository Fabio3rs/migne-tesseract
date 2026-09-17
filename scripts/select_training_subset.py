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
from concurrent.futures import ProcessPoolExecutor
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
DEFAULT_BATCH_SIZE = 4000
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


_WORKER_ENTRIES: set[tuple[str, ...]] = set()
_WORKER_CONTEXT_ORDER: int = 3
_WORKER_UNKNOWN_POLICY = "reject"
_WORKER_RARE_FEATURES: frozenset[str] = frozenset()
_WORKER_RARITY_BOOSTS: dict[str, float] = {}
_WORKER_RARITY_STRENGTH: float = 1.0
_WORKER_SEED: int = 0
_WORKER_KEEP_ALL_BILINGUAL: bool = False
_WORKER_BILINGUAL_PRIORITY: float = 1.0


def _init_worker(entries: tuple[tuple[str, ...], ...]) -> None:
    """Initialize worker-local data for multiprocessed feature extraction."""
    global _WORKER_ENTRIES
    _WORKER_ENTRIES = set(entries)


def _init_collect_worker(
    entries: tuple[tuple[str, ...], ...],
    context_order: int,
    unknown_policy: str,
    rare_features: frozenset[str],
    rarity_boosts: dict[str, float],
    rarity_strength: float,
    seed: int,
    keep_all_bilingual: bool,
    bilingual_priority: float,
) -> None:
    """Initialize collect-worker local state."""
    global _WORKER_ENTRIES
    global _WORKER_CONTEXT_ORDER
    global _WORKER_UNKNOWN_POLICY
    global _WORKER_RARE_FEATURES
    global _WORKER_RARITY_BOOSTS
    global _WORKER_RARITY_STRENGTH
    global _WORKER_SEED
    global _WORKER_KEEP_ALL_BILINGUAL
    global _WORKER_BILINGUAL_PRIORITY
    _WORKER_ENTRIES = set(entries)
    _WORKER_CONTEXT_ORDER = context_order
    _WORKER_UNKNOWN_POLICY = unknown_policy
    _WORKER_RARE_FEATURES = rare_features
    _WORKER_RARITY_BOOSTS = rarity_boosts
    _WORKER_RARITY_STRENGTH = rarity_strength
    _WORKER_SEED = seed
    _WORKER_KEEP_ALL_BILINGUAL = keep_all_bilingual
    _WORKER_BILINGUAL_PRIORITY = bilingual_priority


def _batched(iterable: Iterable[tuple[int, str]], size: int) -> Iterator[tuple[tuple[int, str], ...]]:
    if size < 1:
        raise ValueError("batch size must be >= 1")
    batch: list[tuple[int, str]] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield tuple(batch)
            batch.clear()
    if batch:
        yield tuple(batch)


def _analyze_batch(
    batch: tuple[tuple[int, str], ...],
    context_order: int,
    unknown_policy: str,
) -> tuple[Counter[str], Counter[str], Counter[str], Counter[str]]:
    counts: Counter[str] = Counter()
    strata: Counter[str] = Counter()
    unknown_units: Counter[str] = Counter()
    stats: Counter[str] = Counter()
    for _, line in batch:
        stats["input_lines"] += 1
        if not line:
            stats["empty_lines"] += 1
            continue
        unsupported = unsupported_units(line, _WORKER_ENTRIES)
        if unsupported:
            unknown_units.update(unsupported)
            stats["lines_with_unknown_units"] += 1
            if unknown_policy in ("reject", "error"):
                continue
        strata[line_stratum(line)] += 1
        stats["eligible_lines"] += 1
        counts.update(extract_features(line, context_order))
    return counts, strata, unknown_units, stats


def _analyze_batch_wrapper(
    args: tuple[tuple[tuple[int, str], ...], int, str],
) -> tuple[Counter[str], Counter[str], Counter[str], Counter[str]]:
    batch, context_order, unknown_policy = args
    return _analyze_batch(batch, context_order, unknown_policy)


def _collect_batch(
    batch: tuple[tuple[int, str], ...],
) -> tuple[list[int], Counter[str], list[tuple[str, float, int]]]:
    mandatory_lines: list[int] = []
    mandatory_strata: Counter[str] = Counter()
    candidates: list[tuple[str, float, int]] = []
    check_unknown = _WORKER_UNKNOWN_POLICY in ("reject", "error")
    for number, line in batch:
        if not line:
            continue
        if check_unknown:
            unsupported = unsupported_units(line, _WORKER_ENTRIES)
            if unsupported:
                continue
        stratum = line_stratum(line)
        if _WORKER_KEEP_ALL_BILINGUAL and stratum == "bilingual":
            mandatory_lines.append(number)
            mandatory_strata[stratum] += 1
            continue
        features = extract_features(line, _WORKER_CONTEXT_ORDER)
        is_mandatory = False
        boost = 1.0
        for key in features:
            if key in _WORKER_RARE_FEATURES:
                is_mandatory = True
                break
            score = _WORKER_RARITY_BOOSTS.get(key)
            if score is not None and score > boost:
                boost = score
        if is_mandatory:
            mandatory_lines.append(number)
            mandatory_strata[stratum] += 1
            continue
        weight = 1.0 + _WORKER_RARITY_STRENGTH * (boost - 1.0)
        if stratum == "bilingual":
            weight *= _WORKER_BILINGUAL_PRIORITY
        priority = stable_priority(_WORKER_SEED, number, weight)
        candidates.append((stratum, -priority, -number))
    return mandatory_lines, mandatory_strata, candidates


def _collect_batch_wrapper(
    batch: tuple[tuple[int, str], ...],
) -> tuple[list[int], Counter[str], list[tuple[str, float, int]]]:
    return _collect_batch(batch)


def _analyze_corpus_serial(
    input_path: Path,
    entries: set[tuple[str, ...]],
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
        strata[line_stratum(line)] += 1
        stats["eligible_lines"] += 1
        counts.update(extract_features(line, context_order))
    return {
        "counts": counts,
        "strata": strata,
        "unknown_units": unknown_units,
        "stats": stats,
    }


def _analyze_corpus_parallel(
    input_path: Path,
    context_order: int,
    unknown_policy: str,
    jobs: int,
    entries: set[tuple[str, ...]],
    batch_size: int,
) -> dict:
    total_counts: Counter[str] = Counter()
    total_strata: Counter[str] = Counter()
    total_unknown_units: Counter[str] = Counter()
    total_stats: Counter[str] = Counter()

    with ProcessPoolExecutor(
        max_workers=jobs,
        initializer=_init_worker,
        initargs=(tuple(entries),),
    ) as executor:
        payloads = (
            (batch, context_order, unknown_policy)
            for batch in _batched(iter_normalized_lines(input_path), batch_size)
        )
        for batch_counts, batch_strata, batch_unknown, batch_stats in executor.map(
            _analyze_batch_wrapper,
            payloads,
        ):
            total_counts.update(batch_counts)
            total_strata.update(batch_strata)
            total_unknown_units.update(batch_unknown)
            total_stats.update(batch_stats)

    return {
        "counts": total_counts,
        "strata": total_strata,
        "unknown_units": total_unknown_units,
        "stats": total_stats,
    }


def _collect_selection_serial(
    input_path: Path,
    entries: set[tuple[str, ...]],
    global_counts: Mapping[str, int],
    desired: Mapping[str, int],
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
    keep_all_bilingual: bool,
    bilingual_priority: float,
) -> tuple[set[int], set[int], dict[str, int]]:
    rare_features = {
        key
        for key, count in global_counts.items()
        if protected_feature(key) and count <= rare_threshold
    }
    rarity_boosts = feature_rarity_boosts(
        global_counts, category_maxima(global_counts), alpha, max_rarity_boost
    )
    mandatory: set[int] = set()
    mandatory_strata: Counter[str] = Counter()
    heaps: dict[str, list[tuple[float, int]]] = {key: [] for key in strata}

    for number, line in iter_normalized_lines(input_path):
        if not line:
            continue
        unsupported = unsupported_units(line, entries)
        if unsupported and unknown_policy in ("reject", "error"):
            continue
        stratum = line_stratum(line)
        if keep_all_bilingual and stratum == "bilingual":
            mandatory.add(number)
            mandatory_strata[stratum] += 1
            continue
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
        if stratum == "bilingual":
            weight *= bilingual_priority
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

    return selected, mandatory, allocation


def _collect_selection_parallel(
    input_path: Path,
    entries: set[tuple[str, ...]],
    global_counts: Mapping[str, int],
    desired: Mapping[str, int],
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
    jobs: int,
    batch_size: int,
    keep_all_bilingual: bool,
    bilingual_priority: float,
) -> tuple[set[int], set[int], dict[str, int]]:
    rare_features = frozenset(
        key
        for key, count in global_counts.items()
        if protected_feature(key) and count <= rare_threshold
    )
    rarity_boosts = feature_rarity_boosts(
        global_counts, category_maxima(global_counts), alpha, max_rarity_boost
    )
    mandatory: set[int] = set()
    mandatory_strata: Counter[str] = Counter()
    heaps: dict[str, list[tuple[float, int]]] = {
        key: [] for key in strata
    }

    with ProcessPoolExecutor(
        max_workers=jobs,
        initializer=_init_collect_worker,
        initargs=(
            tuple(entries),
            context_order,
            unknown_policy,
            rare_features,
            rarity_boosts,
            rarity_strength,
            seed,
            keep_all_bilingual,
            bilingual_priority,
        ),
    ) as executor:
        payloads = (
            batch
            for batch in _batched(iter_normalized_lines(input_path), batch_size)
        )
        for mandatory_batch, mandatory_strata_batch, candidates in executor.map(
            _collect_batch_wrapper,
            payloads,
        ):
            mandatory.update(mandatory_batch)
            mandatory_strata.update(mandatory_strata_batch)
            for stratum, neg_priority, neg_line_number in candidates:
                capacity = desired.get(stratum, 0)
                if not capacity:
                    continue
                item = (neg_priority, neg_line_number)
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

    allocation = adjust_allocation_for_mandatory(desired, mandatory_strata, target_lines)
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
    jobs: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    if jobs <= 1:
        result = _analyze_corpus_serial(input_path, entries, context_order, unknown_policy)
    else:
        result = _analyze_corpus_parallel(
            input_path,
            context_order,
            unknown_policy,
            jobs,
            entries,
            batch_size,
        )

    if unknown_policy == "error" and result["unknown_units"]:
        unknown_units = result["unknown_units"]
        examples = ", ".join(
            f"{unicode_escape(unit)} ({count})"
            for unit, count in unknown_units.most_common(10)
        )
        raise ValueError(f"unsupported unicharset units found: {examples}")
    return result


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
    jobs: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    keep_all_bilingual: bool = False,
    bilingual_priority: float = 1.0,
) -> tuple[set[int], set[int], dict[str, int]]:
    desired = proportional_allocation(strata, target_lines)
    if jobs <= 1:
        return _collect_selection_serial(
            input_path,
            entries,
            global_counts,
            desired,
            strata,
            target_lines=target_lines,
            context_order=context_order,
            unknown_policy=unknown_policy,
            rare_threshold=rare_threshold,
            alpha=alpha,
            rarity_strength=rarity_strength,
            max_rarity_boost=max_rarity_boost,
            seed=seed,
            keep_all_bilingual=keep_all_bilingual,
            bilingual_priority=bilingual_priority,
        )

    return _collect_selection_parallel(
        input_path,
        entries,
        global_counts,
        desired,
        strata,
        target_lines=target_lines,
        context_order=context_order,
        unknown_policy=unknown_policy,
        rare_threshold=rare_threshold,
        alpha=alpha,
        rarity_strength=rarity_strength,
        max_rarity_boost=max_rarity_boost,
        seed=seed,
        jobs=jobs,
        batch_size=batch_size,
        keep_all_bilingual=keep_all_bilingual,
        bilingual_priority=bilingual_priority,
    )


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
    jobs: int = 1,
    batch_size: int = DEFAULT_BATCH_SIZE,
    keep_all_bilingual: bool = False,
    bilingual_priority: float = 1.0,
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
    if jobs < 1 or batch_size < 1:
        raise ValueError("jobs and batch_size must be >= 1")
    if bilingual_priority <= 0:
        raise ValueError("bilingual-priority must be > 0")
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
        jobs=jobs,
        batch_size=batch_size,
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
        jobs=jobs,
        batch_size=batch_size,
        keep_all_bilingual=keep_all_bilingual,
        bilingual_priority=bilingual_priority,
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
            "jobs": jobs,
            "batch_size": batch_size,
            "keep_all_bilingual": keep_all_bilingual,
            "bilingual_priority": bilingual_priority,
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
        "--jobs",
        type=int,
        default=1,
        help="number of parallel worker processes (1 = serial)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="lines per worker batch when --jobs > 1",
    )
    parser.add_argument(
        "--keep-all-bilingual-lines",
        action="store_true",
        help="force all bilingual lines into the output regardless of target fraction",
    )
    parser.add_argument(
        "--bilingual-priority",
        type=float,
        default=1.0,
        help="multiply selection weight for bilingual lines (default: 1.0)",
    )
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
            jobs=args.jobs,
            batch_size=args.batch_size,
            keep_all_bilingual=args.keep_all_bilingual_lines,
            bilingual_priority=args.bilingual_priority,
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
