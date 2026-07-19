#!/usr/bin/env python3
"""
count_scripts.py — Analisa distribuição de scripts Unicode em arquivos de texto
ou em diretórios de chunks (estrutura do chunk_manager.py).

Uso:
  # Arquivo único
  python3 count_scripts.py arquivo.txt

  # Diretório de chunks (ex: work/migne-splits/chunks)
  python3 count_scripts.py work/migne-splits/chunks --chunks

  # Com detalhes por chunk
  python3 count_scripts.py work/migne-splits/chunks --chunks --verbose
"""

import argparse
import pathlib
import unicodedata
from collections import Counter, defaultdict


# Mapeamento de bloco Unicode → nome legível de script
# Baseado nos intervalos Unicode 15.0
SCRIPT_RANGES = [
    (0x0000, 0x007F, "Latin-Basic"),
    (0x0080, 0x00FF, "Latin-Supplement"),
    (0x0100, 0x024F, "Latin-Extended"),
    (0x0250, 0x02AF, "IPA"),
    (0x0370, 0x03FF, "Greek"),
    (0x0400, 0x04FF, "Cyrillic"),
    (0x0500, 0x052F, "Cyrillic-Supplement"),
    (0x0530, 0x058F, "Armenian"),
    (0x0590, 0x05FF, "Hebrew"),
    (0x0600, 0x06FF, "Arabic"),
    (0x1D00, 0x1D7F, "Phonetic-Extensions"),
    (0x1E00, 0x1EFF, "Latin-Extended-Additional"),
    (0x1F00, 0x1FFF, "Greek-Extended"),   # ← grego politônico!
    (0x2000, 0x206F, "General-Punctuation"),
    (0x2070, 0x209F, "Superscripts-Subscripts"),
    (0x20A0, 0x20CF, "Currency"),
    (0x2100, 0x214F, "Letterlike-Symbols"),
    (0x2150, 0x218F, "Number-Forms"),
    (0x2C00, 0x2C5F, "Glagolitic"),
    (0x2C60, 0x2C7F, "Latin-Extended-C"),
    (0x2C80, 0x2CFF, "Coptic"),
    (0x2D00, 0x2D2F, "Georgian-Supplement"),
    (0xFB00, 0xFB06, "Latin-Ligatures"),
]

def get_script(char: str) -> str:
    """Retorna o nome do script para um caractere."""
    cp = ord(char)
    for start, end, name in SCRIPT_RANGES:
        if start <= cp <= end:
            return name
    # Fallback: categoria Unicode geral
    cat = unicodedata.category(char)
    if cat.startswith('Z'):
        return "Whitespace"
    if cat.startswith('P') or cat.startswith('S'):
        return "Punctuation/Symbol"
    if cat.startswith('N'):
        return "Number"
    if cat == 'Cc':
        return "Control"
    return f"Other (U+{cp:04X} cat={cat})"


def analyze_text(text: str) -> dict:
    """Analisa um bloco de texto e retorna contagens por script."""
    script_chars = Counter()
    script_examples = defaultdict(set)
    total = 0

    for char in text:
        if char == '\n':
            continue
        script = get_script(char)
        script_chars[script] += 1
        if len(script_examples[script]) < 8:
            script_examples[script].add(char)
        total += 1

    return {
        'total_chars': total,
        'scripts': dict(script_chars),
        'examples': {k: sorted(v) for k, v in script_examples.items()},
    }


def print_report(stats: dict, label: str = "", verbose: bool = False):
    """Imprime relatório formatado."""
    total = stats['total_chars']
    if total == 0:
        print(f"  {label}: (vazio)")
        return

    scripts = sorted(stats['scripts'].items(), key=lambda x: -x[1])

    if label:
        print(f"\n{'─'*60}")
        print(f"  {label}  ({total:,} caracteres)")
        print(f"{'─'*60}")

    for script, count in scripts:
        pct = count / total * 100
        bar = '█' * int(pct / 2)
        examples = ''.join(stats['examples'].get(script, []))
        print(f"  {script:<28} {count:>8,}  {pct:5.1f}%  {bar:<25}  ex: {examples}")

    # Resumo greco-latino
    greek_count = sum(
        v for k, v in stats['scripts'].items()
        if 'Greek' in k
    )
    latin_count = sum(
        v for k, v in stats['scripts'].items()
        if 'Latin' in k or 'IPA' in k
    )
    other_count = total - greek_count - latin_count

    greek_pct = greek_count / total * 100
    latin_pct = latin_count / total * 100
    other_pct = other_count / total * 100

    print()
    print(f"  {'RESUMO':─<56}")
    print(f"  {'Grego (Basic + Extended):':<30} {greek_count:>8,}  {greek_pct:5.1f}%")
    print(f"  {'Latino (todos blocos):':<30} {latin_count:>8,}  {latin_pct:5.1f}%")
    print(f"  {'Outros:':<30} {other_count:>8,}  {other_pct:5.1f}%")

    # Alertas
    if greek_pct < 30:
        print(f"\n  ⚠️  ALERTA: Apenas {greek_pct:.1f}% grego — corpus pode ser majoritariamente latino!")
    if latin_pct > 60:
        print(f"  ⚠️  ALERTA: {latin_pct:.1f}% latino — verifique se LANG='grc' é adequado")
    if greek_pct > 5 and latin_pct > 5:
        print(f"  ℹ️  Corpus MISTO: {greek_pct:.1f}% grego + {latin_pct:.1f}% latino")


def analyze_file(path: pathlib.Path, verbose: bool = False) -> dict:
    """Analisa um arquivo de texto."""
    text = path.read_text(encoding='utf-8', errors='replace')
    stats = analyze_text(text)
    print_report(stats, label=str(path), verbose=verbose)
    return stats


def analyze_chunks_dir(chunks_dir: pathlib.Path, verbose: bool = False):
    """Analisa todos os chunks em um diretório.
    
    Suporta dois formatos:
    - Arquivos: chunk_NNNN.training_text  (make_train.sh)
    - Pastas:   chunk_NNNN/text.txt       (chunk_manager.py)
    """
    # Detectar formato: arquivos soltos ou subpastas
    chunk_files = sorted(chunks_dir.glob("chunk_*.training_text"))
    chunk_dirs_list = sorted(chunks_dir.glob("chunk_*/"))

    if chunk_files:
        entries = chunk_files
        mode = 'files'
    elif chunk_dirs_list:
        entries = chunk_dirs_list
        mode = 'dirs'
    else:
        print(f"✗ Nenhum chunk encontrado em: {chunks_dir}")
        return

    print(f"\n{'═'*60}")
    print(f"  ANÁLISE DE CHUNKS: {chunks_dir}")
    print(f"  Formato: {'arquivos .training_text' if mode == 'files' else 'subpastas/text.txt'}")
    print(f"  Total de chunks: {len(entries)}")
    print(f"{'═'*60}")

    # Acumulador global
    global_scripts = Counter()
    global_total = 0
    global_examples = defaultdict(set)

    chunk_summaries = []

    for entry in entries:
        if mode == 'files':
            text_file = entry
            chunk_name = entry.stem
        else:
            text_file = entry / 'text.txt'
            chunk_name = entry.name

        if not text_file.exists():
            print(f"  ⚠ {chunk_name}: arquivo não encontrado")
            continue

        text = text_file.read_text(encoding='utf-8', errors='replace')
        stats = analyze_text(text)

        # Acumular globais
        global_total += stats['total_chars']
        for script, count in stats['scripts'].items():
            global_scripts[script] += count
        for script, examples in stats['examples'].items():
            global_examples[script].update(examples)

        # Calcular % grego para o chunk
        greek = sum(v for k, v in stats['scripts'].items() if 'Greek' in k)
        latin = sum(v for k, v in stats['scripts'].items() if 'Latin' in k)
        total = stats['total_chars']
        greek_pct = greek / total * 100 if total > 0 else 0
        latin_pct = latin / total * 100 if total > 0 else 0

        chunk_summaries.append({
            'name': chunk_name,
            'total': total,
            'greek_pct': greek_pct,
            'latin_pct': latin_pct,
        })

        if verbose:
            print_report(stats, label=chunk_name, verbose=True)

    # Tabela resumo por chunk
    print(f"\n  {'CHUNK':<14} {'TOTAL':>10}  {'GREGO':>7}  {'LATINO':>7}  STATUS")
    print(f"  {'─'*14} {'─'*10}  {'─'*7}  {'─'*7}  {'─'*20}")
    for s in chunk_summaries:
        status = ""
        if s['greek_pct'] < 10:
            status = "⚠️ pouco grego"
        elif s['greek_pct'] > 5 and s['latin_pct'] > 5:
            status = "✅ misto"
        elif s['greek_pct'] > 50:
            status = "✅ predomin. grego"
        else:
            status = "ℹ️ predomin. latino"

        print(
            f"  {s['name']:<14} {s['total']:>10,}  "
            f"{s['greek_pct']:>6.1f}%  {s['latin_pct']:>6.1f}%  {status}"
        )

    # Relatório global
    global_stats = {
        'total_chars': global_total,
        'scripts': dict(global_scripts),
        'examples': {k: sorted(v)[:8] for k, v in global_examples.items()},
    }
    print_report(global_stats, label="TOTAL GLOBAL")


def main():
    parser = argparse.ArgumentParser(
        description='Analisa distribuição de scripts Unicode em corpus OCR'
    )
    parser.add_argument('path', help='Arquivo .txt ou diretório de chunks')
    parser.add_argument(
        '--chunks', '-c',
        action='store_true',
        help='Tratar path como diretório de chunks (estrutura chunk_manager.py)'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Mostrar detalhes por chunk'
    )
    args = parser.parse_args()

    path = pathlib.Path(args.path)

    if not path.exists():
        print(f"✗ Caminho não encontrado: {path}")
        raise SystemExit(1)

    if args.chunks or path.is_dir():
        analyze_chunks_dir(path, verbose=args.verbose)
    else:
        analyze_file(path, verbose=args.verbose)


if __name__ == '__main__':
    main()
