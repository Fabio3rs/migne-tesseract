#!/usr/bin/env python3
"""
Chunk Manager: Divisão inteligente de texto para treinamento Tesseract.

Em vez de dividir por número de linhas (naive), divide respeitando:
- Charsets (cobertura completa de Unicode em cada chunk)
- Distribuição de bigramas
- Limites de palavras
- Coerência semântica (opcional)
"""

import json
import logging
import pathlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Optional, Dict, Set

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


@dataclass
class ChunkStats:
    """Metadados de um chunk."""
    chunk_id: int
    line_count: int
    char_count: int
    unique_chars: Set[str]
    bigram_coverage: Dict[str, int]
    start_line: int
    end_line: int
    
    def to_dict(self):
        return {
            'chunk_id': self.chunk_id,
            'line_count': self.line_count,
            'char_count': self.char_count,
            'unique_chars_count': len(self.unique_chars),
            'unique_chars': sorted(self.unique_chars),
            'bigram_count': sum(self.bigram_coverage.values()),
            'start_line': self.start_line,
            'end_line': self.end_line,
        }


class ChunkManager:
    """
    Divide texto inteligentemente para treinamento OCR.
    
    Estratégias:
    1. smart_by_charset: Garante cobertura de chars em cada chunk
    2. smart_by_bigramas: Distribui bigramas uniformemente
    3. smart_balanced: Combina charset + bigramas + tamanho
    """
    
    def __init__(
        self,
        text_file: str,
        target_chunk_chars: int = 2_000_000,
        target_chunk_lines: int = 50_000,
        overlap_lines: int = 100,
    ):
        self.text_file = pathlib.Path(text_file)
        self.target_chunk_chars = target_chunk_chars
        self.target_chunk_lines = target_chunk_lines
        self.overlap_lines = overlap_lines
        
        log.info(f'Loading text file: {self.text_file}')
        raw = self.text_file.read_text(encoding='utf-8')
        import unicodedata as _ud
        normalized = _ud.normalize('NFC', raw)
        self.lines = normalized.split('\n')
        log.info(f'Total lines: {len(self.lines)}')
        
        # Pré-processar caracteres e bigramas
        self._analyze_text()
    
    def _analyze_text(self):
        """Analisa o texto para estatísticas globais."""
        self.all_chars: Set[str] = set()
        self.all_bigramas: Counter = Counter()
        self.char_frequency: Counter = Counter()
        
        for line in self.lines:
            for char in line:
                self.all_chars.add(char)
                self.char_frequency[char] += 1
                
            # Bigramas
            for i in range(len(line) - 1):
                bigram = line[i:i+2]
                self.all_bigramas[bigram] += 1
        
        log.info(f'Total unique characters: {len(self.all_chars)}')
        log.info(f'Total unique bigramas: {len(self.all_bigramas)}')
        
        # Unicode categories
        self._categorize_chars()
    
    def _categorize_chars(self):
        """Categoriza caracteres por tipo Unicode."""
        import unicodedata
        
        self.char_categories = defaultdict(set)
        for char in self.all_chars:
            try:
                category = unicodedata.category(char)
                name = unicodedata.name(char, 'UNNAMED')
                self.char_categories[category].add(char)
            except:
                pass
        
        log.info(f'Character categories: {dict(self.char_categories)}')
    
    def smart_by_charset(self) -> List[List[str]]:
        """
        Divide texto garantindo que CADA chunk contenha:
        - Todos os caracteres raros (Low frequency)
        - 80% dos caracteres comuns
        
        Uso: Treinamento em idiomas com scripts especiais
        """
        log.info('=== Strategy: smart_by_charset ===')
        
        # Caracteres raros (< 10 ocorrências)
        rare_chars = {c for c, freq in self.char_frequency.items() if freq < 10}
        log.info(f'Rare characters: {len(rare_chars)} -> {rare_chars}')
        
        chunks = []
        current_chunk = []
        current_rare_chars = set()
        current_char_count = 0
        
        for line in self.lines:
            current_chunk.append(line)
            current_char_count += len(line)
            current_rare_chars.update(set(line) & rare_chars)
            
            # Chunking triggers
            should_split = (
                current_char_count >= self.target_chunk_chars
                and len(current_rare_chars) >= len(rare_chars) * 0.9
            ) or current_char_count >= self.target_chunk_chars * 1.5            
            if should_split and len(current_chunk) > 100:
                chunks.append(current_chunk)
                log.info(
                    f'Chunk {len(chunks)}: {len(current_chunk)} linhas, '
                    f'{current_char_count} chars, {len(current_rare_chars)} rare chars'
                )
                current_chunk = []
                current_rare_chars = set()
                current_char_count = 0
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def smart_by_bigramas(self) -> List[List[str]]:
        """
        Divide texto garantindo distribuição uniforme de bigramas.
        
        Útil para: Idiomas com padrões de bigrama importantes (CJK, árabe)
        """
        log.info('=== Strategy: smart_by_bigramas ===')
        
        # Calcula bigram targets para cada chunk
        n_chunks_estimated = len(self.lines) // self.target_chunk_lines
        target_bigram_freq = sum(self.all_bigramas.values()) / max(1, n_chunks_estimated)
        
        chunks = []
        current_chunk = []
        current_bigram_freq = 0
        
        for line in self.lines:
            current_chunk.append(line)
            
            # Soma frequência dos bigramas nesta linha
            for i in range(len(line) - 1):
                bigram = line[i:i+2]
                current_bigram_freq += self.all_bigramas[bigram]
            
            if current_bigram_freq >= target_bigram_freq and len(current_chunk) > 100:
                chunks.append(current_chunk)
                log.info(
                    f'Chunk {len(chunks)}: {len(current_chunk)} linhas, '
                    f'bigram_freq={current_bigram_freq}'
                )
                current_chunk = []
                current_bigram_freq = 0
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def smart_balanced(self) -> List[List[str]]:
        """
        Estratégia equilibrada: combina charset + bigramas + tamanho.
        
        **Recomendado para a maioria dos casos.**
        """
        log.info('=== Strategy: smart_balanced ===')

        # Caracteres raros (devem aparecer em cada chunk)
        rare_chars = {c for c, freq in self.char_frequency.items() if freq < 20}

        target_bigram_freq = sum(self.all_bigramas.values()) / max(
            1, len(self.lines) // self.target_chunk_lines
        )
        
        chunks = []
        current_chunk = []
        current_chars = set()
        current_rare_chars = set()
        current_bigram_freq = 0
        current_char_count = 0
        current_lines = 0
        
        def should_chunk():
            # Critério principal: número de linhas
            # Quebra obrigatória ao atingir o limite máximo
            if current_lines >= self.target_chunk_lines:
                return True

            # Quebra antecipada (a partir de 80% do target) se charset
            # e bigramas já estiverem bem cobertos — evita cortar no meio
            # de um bloco coeso desnecessariamente, mas nunca atrasa demais
            if current_lines >= int(self.target_chunk_lines * 0.8):
                char_score = min(len(current_rare_chars) / max(1, len(rare_chars)), 1.0)
                bigram_score = min(current_bigram_freq / max(1, target_bigram_freq), 1.0)
                if char_score >= 0.9 and bigram_score >= 0.9:
                    return True

            return False
        
        for line in self.lines:
            current_chunk.append(line)
            current_lines += 1
            current_char_count += len(line)
            current_chars.update(set(line))
            current_rare_chars.update(set(line) & rare_chars)
            
            for i in range(len(line) - 1):
                bigram = line[i:i+2]
                current_bigram_freq += self.all_bigramas[bigram]
            
            if should_chunk():
                chunks.append(current_chunk)
                stats = {
                    'chunk_id': len(chunks),
                    'lines': len(current_chunk),
                    'chars': current_char_count,
                    'rare_chars': len(current_rare_chars),
                    'bigram_freq': current_bigram_freq,
                }
                log.info(f'Chunk {len(chunks)}: {stats}')
                
                current_chunk = []
                current_chars = set()
                current_rare_chars = set()
                current_bigram_freq = 0
                current_char_count = 0
                current_lines = 0
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def save_chunks(
        self,
        chunks: List[List[str]],
        output_dir: str,
        strategy_name: str = 'default',
    ) -> Dict[int, ChunkStats]:
        """
        Salva chunks em disco e retorna metadados.
        
        Estrutura:
            output_dir/
            ├── chunk_0000/
            │   ├── text.txt
            │   └── stats.json
            ├── chunk_0001/
            ...
            └── metadata.json  (sumário de todos chunks)
        """
        output_path = pathlib.Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        all_stats = {}
        
        for chunk_id, chunk_lines in enumerate(chunks):
            chunk_dir = output_path / f'chunk_{chunk_id:04d}'
            chunk_dir.mkdir(exist_ok=True)
            
            # Escrever texto
            text_file = chunk_dir / 'text.txt'
            text_file.write_text('\n'.join(chunk_lines), encoding='utf-8')
            
            # Calcular estatísticas
            chunk_text = '\n'.join(chunk_lines)
            chunk_chars = set(chunk_text)
            bigram_counter = Counter()
            
            for i in range(len(chunk_text) - 1):
                bigram = chunk_text[i:i+2]
                bigram_counter[bigram] += 1
            
            stats = ChunkStats(
                chunk_id=chunk_id,
                line_count=len(chunk_lines),
                char_count=len(chunk_text),
                unique_chars=chunk_chars,
                bigram_coverage=dict(bigram_counter.most_common(100)),
                start_line=sum(len(chunks[i]) for i in range(chunk_id)),
                end_line=sum(len(chunks[i]) for i in range(chunk_id + 1)),
            )
            
            all_stats[chunk_id] = stats
            
            # Salvar metadata do chunk
            stats_file = chunk_dir / 'stats.json'
            stats_file.write_text(
                json.dumps(stats.to_dict(), indent=2),
                encoding='utf-8'
            )
            
            log.info(f'Chunk {chunk_id:04d}: {stats.to_dict()}')
        
        # Salvar metadata global
        metadata = {
            'strategy': strategy_name,
            'total_chunks': len(chunks),
            'total_lines': len(self.lines),
            'stats_per_chunk': {
                str(cid): stats.to_dict() for cid, stats in all_stats.items()
            }
        }
        
        metadata_file = output_path / 'metadata.json'
        metadata_file.write_text(
            json.dumps(metadata, indent=2),
            encoding='utf-8'
        )
        
        log.info(f'Chunks saved to {output_path}')
        log.info(f'Metadata: {metadata_file}')
        
        return all_stats


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Intelligent text chunking for Tesseract training'
    )
    parser.add_argument('input_text', help='Input text file')
    parser.add_argument('output_dir', help='Output directory for chunks')
    parser.add_argument(
        '--strategy',
        choices=['charset', 'bigramas', 'balanced'],
        default='balanced',
        help='Chunking strategy'
    )
    parser.add_argument(
        '--chunk-chars',
        type=int,
        default=2_000_000,
        help='Target characters per chunk'
    )
    parser.add_argument(
        '--chunk-lines',
        type=int,
        default=50_000,
        help='Target lines per chunk'
    )
    
    args = parser.parse_args()
    
    manager = ChunkManager(
        text_file=args.input_text,
        target_chunk_chars=args.chunk_chars,
        target_chunk_lines=args.chunk_lines,
    )
    
    # Selecionar estratégia
    if args.strategy == 'charset':
        chunks = manager.smart_by_charset()
    elif args.strategy == 'bigramas':
        chunks = manager.smart_by_bigramas()
    else:
        chunks = manager.smart_balanced()
    
    # Salvar chunks
    manager.save_chunks(chunks, args.output_dir, args.strategy)
    
    print(f'\n✓ Created {len(chunks)} chunks in {args.output_dir}')
