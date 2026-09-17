#!/usr/bin/env python3
"""Normalize contextual Greek apostrophe-like marks using a unicharset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tempfile

try:
    from scripts.greek_punctuation_normalization import (
        describe_character,
        normalize_greek_punctuation,
        policy_from_unicharset,
    )
except ModuleNotFoundError:
    from greek_punctuation_normalization import (  # type: ignore
        describe_character,
        normalize_greek_punctuation,
        policy_from_unicharset,
    )


def temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    return Path(name)


def normalize_file(
    input_path: Path,
    output_path: Path,
    unicharset_path: Path,
    *,
    dry_run: bool = False,
    force: bool = False,
    backup: bool = True,
) -> dict[str, object]:
    policy = policy_from_unicharset(unicharset_path)
    inplace = input_path.resolve() == output_path.resolve()
    if output_path.exists() and not inplace and not force:
        raise FileExistsError(f"output exists (use --force): {output_path}")

    stats: dict[str, object] = {
        "input_lines": 0,
        "changed_lines": 0,
        "apostrophe_repairs": 0,
        "numeral_repairs": 0,
        "apostrophe": policy.apostrophe,
        "numeral": policy.numeral,
    }
    temporary = None if dry_run else temporary_path(output_path)
    try:
        with input_path.open(encoding="utf-8", errors="strict", newline="") as source:
            target = (
                temporary.open("w", encoding="utf-8", newline="")
                if temporary is not None
                else None
            )
            try:
                for raw_line in source:
                    stats["input_lines"] = int(stats["input_lines"]) + 1
                    if raw_line.endswith("\r\n"):
                        line, ending = raw_line[:-2], "\r\n"
                    elif raw_line.endswith("\n"):
                        line, ending = raw_line[:-1], "\n"
                    else:
                        line, ending = raw_line, ""
                    normalized, repairs = normalize_greek_punctuation(line, policy)
                    if repairs:
                        stats["changed_lines"] = int(stats["changed_lines"]) + 1
                    for repair in repairs:
                        key = f"{repair.role}_repairs"
                        stats[key] = int(stats[key]) + 1
                    if target is not None:
                        target.write(normalized + ending)
            finally:
                if target is not None:
                    target.close()

        if temporary is not None:
            os.chmod(temporary, input_path.stat().st_mode & 0o777)
            if inplace and backup:
                backup_path = input_path.with_name(input_path.name + ".bak")
                if backup_path.exists() and not force:
                    raise FileExistsError(
                        f"backup exists (use --force or --no-backup): {backup_path}"
                    )
                shutil.copy2(input_path, backup_path)
                stats["backup"] = str(backup_path)
            os.replace(temporary, output_path)
            temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--unicharset", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="default: normalize input in place")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-backup", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"input file not found: {args.input}")
    if not args.unicharset.is_file():
        raise SystemExit(f"unicharset not found: {args.unicharset}")
    output = args.output or args.input
    try:
        stats = normalize_file(
            args.input,
            output,
            args.unicharset,
            dry_run=args.dry_run,
            force=args.force,
            backup=not args.no_backup,
        )
    except (FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    mode = "dry-run" if args.dry_run else "written"
    print(
        f"apostrophe_target={describe_character(str(stats['apostrophe']))} "
        f"numeral_target={describe_character(str(stats['numeral']))}"
    )
    print(
        f"input_lines={stats['input_lines']} changed_lines={stats['changed_lines']} "
        f"apostrophe_repairs={stats['apostrophe_repairs']} "
        f"numeral_repairs={stats['numeral_repairs']}"
    )
    print(f"{mode}: {output}")
    if "backup" in stats:
        print(f"backup: {stats['backup']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
