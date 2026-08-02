#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/normalize-greek-prime.sh --input <file> [--output <file>] [--from-hex 02B9] [--to-hex 1FBD]
                                     [--no-backup] [--dry-run] [--force]

Normalize problematic Greek modifier/combining-like characters.
Default replaces U+02B9 (MODIFIER LETTER PRIME) with U+1FBD (GREEK KORONIS).

Options:
  --input <file>      Input file (required)
  --output <file>     Output file (if omitted, runs in-place)
  --from-hex <hex>    Source codepoint in hex without prefix (default: 02B9)
  --to-hex <hex>      Target codepoint in hex without prefix (default: 1FBD)
  --no-backup         Skip creating backup when running in-place (default creates .bak)
  --dry-run           Report how many occurrences would be replaced, no write
  --force             Overwrite existing output file
  -h, --help          Show this help

Example:
  scripts/normalize-greek-prime.sh --input teste2.cleaned.training_text
EOF
}

input_file=""
output_file=""
from_hex="02B9"
to_hex="1FBD"
keep_backup=1
dry_run=0
force=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input)
      input_file="${2:-}"
      shift 2
      ;;
    --output)
      output_file="${2:-}"
      shift 2
      ;;
    --from-hex)
      from_hex="${2:-}"
      shift 2
      ;;
    --to-hex)
      to_hex="${2:-}"
      shift 2
      ;;
    --no-backup)
      keep_backup=0
      shift
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    --force)
      force=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$input_file" ]]; then
  echo "error: --input is required" >&2
  usage
  exit 1
fi

if [[ ! -f "$input_file" ]]; then
  echo "error: input file not found: $input_file" >&2
  exit 1
fi

if ! printf '%s' "$from_hex" | rg -q '^[0-9A-Fa-f]+$'; then
  echo "error: invalid --from-hex value: $from_hex" >&2
  exit 1
fi
if ! printf '%s' "$to_hex" | rg -q '^[0-9A-Fa-f]+$'; then
  echo "error: invalid --to-hex value: $to_hex" >&2
  exit 1
fi

if [[ -z "$output_file" ]]; then
  output_file="$input_file"
  inplace=1
else
  inplace=0
  if [[ -e "$output_file" && $force -eq 0 ]]; then
    echo "error: output exists: $output_file (use --force to overwrite)" >&2
    exit 1
  fi
fi

count_before=$(perl -CSD -ne "BEGIN { \$n = 0 } while (/\\x{$from_hex}/g) { \$n++ } END { print \$n }" "$input_file")
if [[ "$count_before" -eq 0 ]]; then
  echo "no occurrences of U+$from_hex found in $input_file"
  exit 0
fi

if [[ "$dry_run" -eq 1 ]]; then
  echo "dry-run: found $count_before occurrences of U+$from_hex in $input_file"
  echo "would replace with U+$to_hex"
  exit 0
fi

if [[ "$inplace" -eq 1 ]]; then
  backup_file="${input_file}.bak"
  if [[ $keep_backup -eq 1 ]]; then
    cp -- "$input_file" "$backup_file"
    cleanup_backup=0
  fi
  perl -CSD -pi -e "s/\x{$from_hex}/\x{$to_hex}/g" "$input_file"
else
  cp -- "$input_file" "$output_file"
  perl -CSD -pi -e "s/\x{$from_hex}/\x{$to_hex}/g" "$output_file"
fi

count_after=$(perl -CSD -ne "BEGIN { \$n = 0 } while (/\\x{$from_hex}/g) { \$n++ } END { print \$n }" "$output_file")
echo "replaced=$count_before occurrences of U+$from_hex -> U+$to_hex in $output_file"
echo "remaining_U+$from_hex=$count_after"
if [[ "$inplace" -eq 1 && "$keep_backup" -eq 1 ]]; then
  echo "backup: $input_file.bak"
fi
if [[ "$inplace" -eq 0 ]]; then
  echo "written: $output_file"
fi
