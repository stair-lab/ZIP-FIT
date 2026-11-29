"""ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment."""

from collections import defaultdict
import gzip
import importlib
import json
import lzma
from multiprocessing import Pool, cpu_count
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings

import lz4.frame
import numpy as np

SUPPORTED_ALGORITHMS = ("gzip", "lz4", "zstd", "brotli", "lzma")
_DEFAULT_COMPRESS_LEVELS: Dict[str, Optional[int]] = {
    "gzip": 1,
    "lz4": 0,
    "zstd": 1,
    "brotli": None,
    "lzma": None,
}
_COMPRESS_LEVEL_BOUNDS: Dict[str, Tuple[int, int]] = {
    "gzip": (0, 9),
    "lz4": (0, 16),
    "zstd": (-131072, 22),
    "brotli": (0, 11),
    "lzma": (0, 9),
}
_OPTIONAL_MODULES: Dict[str, str] = {
    "zstd": "zstandard",
    "brotli": "brotli",
}


def _import_optional(module_name: str, algorithm: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"{module_name} is required for compression_algorithm='{algorithm}'. "
            "Install it with `pip install zip-fit[compression]`."
        ) from exc


def _compress_brotli(encoded: bytes, level: Optional[int]) -> bytes:
    brotli = _import_optional("brotli", "brotli")
    return brotli.compress(encoded) if level is None else brotli.compress(encoded, quality=level)


def _compress_lzma(encoded: bytes, level: Optional[int]) -> bytes:
    return lzma.compress(encoded) if level is None else lzma.compress(encoded, preset=level)


_COMPRESSORS: Dict[str, Callable[[bytes, Optional[int]], bytes]] = {
    "gzip": lambda encoded, level: gzip.compress(encoded, compresslevel=level),
    "lz4": lambda encoded, level: lz4.frame.compress(encoded, compression_level=level),
    "zstd": lambda encoded, level: _import_optional("zstandard", "zstd")
    .ZstdCompressor(level=level)
    .compress(encoded),
    "brotli": _compress_brotli,
    "lzma": _compress_lzma,
}


def _validate_int(name: str, value: Any, *, non_negative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if non_negative and value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _parse_jsonl_text(line: str, line_num: int) -> str:
    record = json.loads(line)
    if not isinstance(record, dict) or not isinstance(record.get("text"), str):
        raise ValueError(
            f"Invalid JSONL record on line {line_num}: "
            "expected a JSON object with a string 'text' key."
        )
    return record["text"]


def _resolve_compress_level(
    compression_algorithm: str, compress_level: Optional[int]
) -> Optional[int]:
    if compression_algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Unsupported compression algorithm: {compression_algorithm}")
    if compression_algorithm in _OPTIONAL_MODULES:
        _import_optional(_OPTIONAL_MODULES[compression_algorithm], compression_algorithm)
    if compress_level is None:
        return _DEFAULT_COMPRESS_LEVELS[compression_algorithm]
    if isinstance(compress_level, bool) or not isinstance(compress_level, int):
        raise TypeError(
            f"compress_level must be an int or None, got {type(compress_level).__name__}"
        )
    lo, hi = _COMPRESS_LEVEL_BOUNDS[compression_algorithm]
    if not lo <= compress_level <= hi:
        raise ValueError(
            f"{compression_algorithm} compress_level must be in {lo}..{hi}, got {compress_level}"
        )
    if compression_algorithm == "gzip" and compress_level == 0:
        warnings.warn(
            "gzip compress_level=0 disables compression (store mode); "
            "use compress_level>=1 (default 1) for meaningful alignment scores.",
            UserWarning,
            stacklevel=3,
        )
    return compress_level


def _compress_bytes(
    data: str, compression_algorithm: str, compress_level: Optional[int]
) -> int:
    compressor = _COMPRESSORS.get(compression_algorithm)
    if compressor is None:
        raise ValueError(f"Unsupported compression algorithm: {compression_algorithm}")
    level = (
        _DEFAULT_COMPRESS_LEVELS[compression_algorithm]
        if compress_level is None
        else compress_level
    )
    return len(compressor(data.encode("utf-8"), level))


def _pool_chunksize(total_items: int, num_workers: int, max_chunk: int = 2000) -> int:
    return max(1, min(max_chunk, total_items // max(1, num_workers * 4)))


def _compress_worker(args: Tuple[str, str, Optional[int]]) -> int:
    text, compression_algorithm, compress_level = args
    return _compress_bytes(text, compression_algorithm, compress_level)


def _similarity_worker(
    args: Tuple[str, str, int, int, int, str, Optional[int]],
) -> Tuple[int, float]:
    s1, s2, c1, c2, source_idx, compression_algorithm, compress_level = args
    c12 = _compress_bytes(s1 + s2, compression_algorithm, compress_level)
    return (source_idx, 1.0 - ZIPFIT.normalized_compression_distance(c1, c2, c12))


class ZIPFIT:
    """Compression-based data selection framework via Normalized Compression Distance.

    Selects the top-``k`` sequences from ``source_dataset`` whose average
    compression-based similarity ``1 - NCD(s, t)`` against ``target_dataset``
    is highest.
    """

    def __init__(
        self,
        source_dataset: Any,
        target_dataset: Any,
        k: int,
        source_load_fn: Optional[Callable[[Any], List[Any]]] = None,
        source_parse_fn: Optional[Callable[[Any], str]] = None,
        target_load_fn: Optional[Callable[[Any], List[Any]]] = None,
        target_parse_fn: Optional[Callable[[Any], str]] = None,
        output_file: Union[str, os.PathLike] = "top_k_sequences.jsonl",
        compression_algorithm: str = "lz4",
        compress_level: Optional[int] = None,
        cache_size: int = 100000,
    ):
        if (source_load_fn is None) != (source_parse_fn is None) or (
            target_load_fn is None
        ) != (target_parse_fn is None):
            raise ValueError(
                "Invalid input: Both load_fn and parse_fn must be provided together."
            )
        self.source_dataset = source_dataset
        self.target_dataset = target_dataset
        self.source_load_fn = source_load_fn
        self.source_parse_fn = source_parse_fn
        self.target_load_fn = target_load_fn
        self.target_parse_fn = target_parse_fn
        self.output_file = output_file
        self.compress_cache: Dict[str, int] = {}
        self.cache_size = _validate_int("cache_size", cache_size)
        self.k = _validate_int("k", k, non_negative=True)
        self.compression_algorithm = compression_algorithm
        self.compress_level = _resolve_compress_level(
            compression_algorithm, compress_level
        )

    def load_jsonl(self, file_path: Union[str, os.PathLike]) -> List[str]:
        """Load text strings from a JSONL file expecting a ``'text'`` key per line."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return [
                    _parse_jsonl_text(line, line_num)
                    for line_num, line in enumerate(f, start=1)
                    if line.strip()
                ]
        except FileNotFoundError:
            print(f"Error: The file {file_path} was not found.")
        except json.JSONDecodeError:
            print("Error: Failed to decode JSON from the file.")
        return []

    def load_and_process_datasets(
        self,
        file_path: Any,
        load_fn: Optional[Callable],
        parse_fn: Optional[Callable],
    ) -> List[str]:
        """Load and parse a dataset using custom callables or a ``.jsonl`` path."""
        if (load_fn is None) != (parse_fn is None):
            raise ValueError(
                "Invalid input: Both load_fn and parse_fn must be provided together."
            )
        if load_fn is not None and parse_fn is not None:
            return [parse_fn(ex) for ex in load_fn(file_path)]
        if isinstance(file_path, (str, os.PathLike)):
            path_str = os.fspath(file_path)
            if isinstance(path_str, str) and path_str.endswith(".jsonl"):
                return self.load_jsonl(path_str)
        raise ValueError(
            "Invalid input: Provide a JSONL file path or valid loading/parsing functions."
        )

    def compress(self, data: str) -> int:
        """Compress ``data`` and return its compressed byte length, using cache."""
        if data in self.compress_cache:
            return self.compress_cache[data]

        compressed_size = _compress_bytes(
            data, self.compression_algorithm, self.compress_level
        )
        if self.cache_size <= 0:
            return compressed_size

        if len(self.compress_cache) >= self.cache_size:
            evict_count = max(
                len(self.compress_cache) - self.cache_size + 1,
                self.cache_size // 2,
            )
            for key in list(self.compress_cache)[:evict_count]:
                del self.compress_cache[key]
        self.compress_cache[data] = compressed_size
        return compressed_size

    @staticmethod
    def normalized_compression_distance(c1: int, c2: int, c12: int) -> float:
        """Compute Normalized Compression Distance from compressed lengths."""
        denom = max(c1, c2)
        if denom == 0:
            return 0.0
        return (c12 - min(c1, c2)) / denom

    def similarity(self, args: Tuple[str, str, int, int, int]) -> Tuple[int, float]:
        """Return ``(source_idx, 1 - NCD)`` for a single source/target pair."""
        s1, s2, c1, c2, source_idx = args
        c12 = self.compress(s1 + s2)
        return (source_idx, 1.0 - self.normalized_compression_distance(c1, c2, c12))

    def precompute_gzip_sizes(self, data: List[str]) -> List[int]:
        """Precompute compressed byte sizes for a list of strings in parallel."""
        if not data:
            return []
        num_workers = cpu_count()
        chunksize = _pool_chunksize(len(data), num_workers)
        worker_args = [
            (text, self.compression_algorithm, self.compress_level) for text in data
        ]
        with Pool(num_workers) as pool:
            return pool.map(_compress_worker, worker_args, chunksize=chunksize)

    def rank_sequences_by_alignment(
        self, source_data: List[str], target_data: List[str]
    ) -> List[Tuple[str, float]]:
        """Rank source sequences by mean similarity to ``target_data`` and return top-k."""
        if not source_data or not target_data or self.k <= 0:
            return []

        print("Precomputing compression sizes...")
        source_compressed = self.precompute_gzip_sizes(source_data)
        target_compressed = self.precompute_gzip_sizes(target_data)

        print("Computing similarities...")
        num_workers = cpu_count()
        chunksize = _pool_chunksize(
            len(source_data) * len(target_data), num_workers
        )
        args_iter = (
            (
                seq,
                ref,
                source_compressed[i],
                target_compressed[j],
                i,
                self.compression_algorithm,
                self.compress_level,
            )
            for i, seq in enumerate(source_data)
            for j, ref in enumerate(target_data)
        )

        similarities_by_source: Dict[int, List[float]] = defaultdict(list)
        with Pool(num_workers) as pool:
            for source_idx, similarity in pool.imap(
                _similarity_worker, args_iter, chunksize=chunksize
            ):
                similarities_by_source[source_idx].append(similarity)

        avg_similarities = [
            (source_data[idx], float(np.mean(similarities_by_source[idx])))
            for idx in range(len(source_data))
        ]
        return sorted(avg_similarities, key=lambda x: x[1], reverse=True)[: self.k]

    def compute_zipfit_alignment(
        self, texts_a: List[str], texts_b: List[str]
    ) -> float:
        """Compute average pairwise compression-based similarity between two text sets."""
        if not texts_a or not texts_b:
            return 0.0

        compressed_a = [self.compress(text) for text in texts_a]
        compressed_b = [self.compress(text) for text in texts_b]

        total_alignment = 0.0
        for i, text_a in enumerate(texts_a):
            for j, text_b in enumerate(texts_b):
                _, similarity = self.similarity(
                    (text_a, text_b, compressed_a[i], compressed_b[j], i)
                )
                total_alignment += similarity

        return total_alignment / (len(texts_a) * len(texts_b))

    def run(self) -> None:
        """Load datasets, rank sequences by alignment, and write top-k to ``output_file``."""
        print("Loading datasets...")
        source_data = self.load_and_process_datasets(
            self.source_dataset, self.source_load_fn, self.source_parse_fn
        )
        target_data = self.load_and_process_datasets(
            self.target_dataset, self.target_load_fn, self.target_parse_fn
        )
        print(
            f"Loaded {len(source_data)} source sequences and {len(target_data)} target sequences"
        )

        top_k = self.rank_sequences_by_alignment(source_data, target_data)

        print(f"Writing top {len(top_k)} sequences to {self.output_file}")
        with open(self.output_file, "w", encoding="utf-8") as f:
            for text, _score in top_k:
                f.write(json.dumps({"text": text}) + "\n")
