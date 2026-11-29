"""ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment."""

from collections import defaultdict
import gzip
import json
import lzma
from multiprocessing import Pool, cpu_count
from typing import Any, Callable, Dict, List, Optional, Tuple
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


def _import_zstd():
    try:
        import zstandard as zstd

        return zstd
    except ImportError as exc:
        raise ImportError(
            "zstandard is required for compression_algorithm='zstd'. "
            "Install it with `pip install zip-fit[compression]`."
        ) from exc


def _import_brotli():
    try:
        import brotli

        return brotli
    except ImportError as exc:
        raise ImportError(
            "brotli is required for compression_algorithm='brotli'. "
            "Install it with `pip install zip-fit[compression]`."
        ) from exc


def _resolve_compress_level(
    compression_algorithm: str, compress_level: Optional[int]
) -> Optional[int]:
    if compression_algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Unsupported compression algorithm: {compression_algorithm}")
    if compress_level is None:
        return _DEFAULT_COMPRESS_LEVELS[compression_algorithm]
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
    encoded = data.encode("utf-8")
    if compression_algorithm == "gzip":
        level = 1 if compress_level is None else compress_level
        return len(gzip.compress(encoded, compresslevel=level))
    if compression_algorithm == "lz4":
        level = 0 if compress_level is None else compress_level
        return len(lz4.frame.compress(encoded, compression_level=level))
    if compression_algorithm == "zstd":
        zstd = _import_zstd()
        level = 1 if compress_level is None else compress_level
        return len(zstd.ZstdCompressor(level=level).compress(encoded))
    if compression_algorithm == "brotli":
        brotli = _import_brotli()
        if compress_level is None:
            return len(brotli.compress(encoded))
        return len(brotli.compress(encoded, quality=compress_level))
    if compression_algorithm == "lzma":
        if compress_level is None:
            return len(lzma.compress(encoded))
        return len(lzma.compress(encoded, preset=compress_level))
    raise ValueError(f"Unsupported compression algorithm: {compression_algorithm}")


def _ncd(c1: int, c2: int, c12: int) -> float:
    denom = max(c1, c2)
    if denom == 0:
        return 0.0
    return (c12 - min(c1, c2)) / denom


def _compress_worker(args: Tuple[str, str, Optional[int]]) -> int:
    text, compression_algorithm, compress_level = args
    return _compress_bytes(text, compression_algorithm, compress_level)


def _similarity_worker(
    args: Tuple[str, str, int, int, int, str, Optional[int]],
) -> Tuple[int, float]:
    s1, s2, c1, c2, source_idx, compression_algorithm, compress_level = args
    c12 = _compress_bytes(s1 + s2, compression_algorithm, compress_level)
    return (source_idx, 1.0 - _ncd(c1, c2, c12))


class ZIPFIT:
    """Compression-based data selection framework via Normalized Compression Distance.

    Selects the top-``k`` sequences from ``source_dataset`` whose average
    compression-based similarity ``1 - NCD(s, t)`` against ``target_dataset``
    is highest.
    """

    def __init__(
        self,
        source_dataset: Optional[str],
        target_dataset: Optional[str],
        k: int,
        source_load_fn: Optional[Callable[[str], List[Any]]] = None,
        source_parse_fn: Optional[Callable[[Any], str]] = None,
        target_load_fn: Optional[Callable[[str], List[Any]]] = None,
        target_parse_fn: Optional[Callable[[Any], str]] = None,
        output_file: str = "top_k_sequences.jsonl",
        compression_algorithm: str = "lz4",
        compress_level: Optional[int] = None,
        cache_size: int = 100000,
    ):
        self.source_dataset = source_dataset
        self.target_dataset = target_dataset
        self.source_load_fn = source_load_fn
        self.source_parse_fn = source_parse_fn
        self.target_load_fn = target_load_fn
        self.target_parse_fn = target_parse_fn
        self.output_file = output_file
        self.compress_cache: Dict[str, int] = {}
        self.cache_size = cache_size
        self.k = k
        self.compression_algorithm = compression_algorithm
        self.compress_level = _resolve_compress_level(
            compression_algorithm, compress_level
        )

    def load_jsonl(self, file_path: str) -> List[str]:
        """Load text strings from a JSONL file expecting a ``'text'`` key per line."""
        data: List[str] = []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    data.append(item["text"])
        except FileNotFoundError:
            print(f"Error: The file {file_path} was not found.")
        except json.JSONDecodeError:
            print("Error: Failed to decode JSON from the file.")
        return data

    def load_and_process_datasets(
        self,
        file_path: Optional[str],
        load_fn: Optional[Callable],
        parse_fn: Optional[Callable],
    ) -> List[str]:
        """Load and parse a dataset using custom callables or a ``.jsonl`` path."""
        if load_fn and parse_fn:
            raw_data = load_fn(file_path)
            return [parse_fn(ex) for ex in raw_data]
        if file_path and file_path.endswith(".jsonl"):
            return self.load_jsonl(file_path)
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

        if self.cache_size > 0:
            if len(self.compress_cache) >= self.cache_size:
                evict_count = max(1, self.cache_size // 2)
                for key in list(self.compress_cache.keys())[:evict_count]:
                    del self.compress_cache[key]
            self.compress_cache[data] = compressed_size

        return compressed_size

    def normalized_compression_distance(self, c1: int, c2: int, c12: int) -> float:
        """Compute Normalized Compression Distance from compressed lengths."""
        return _ncd(c1, c2, c12)

    def similarity(self, args: Tuple[str, str, int, int, int]) -> Tuple[int, float]:
        """Return ``(source_idx, 1 - NCD)`` for a single source/target pair."""
        s1, s2, c1, c2, source_idx = args
        c12 = self.compress(s1 + s2)
        return (source_idx, 1.0 - self.normalized_compression_distance(c1, c2, c12))

    def precompute_gzip_sizes(self, data: List[str]) -> List[int]:
        """Precompute compressed byte sizes for a list of strings in parallel."""
        if not data:
            return []
        worker_args = [
            (text, self.compression_algorithm, self.compress_level) for text in data
        ]
        with Pool(cpu_count()) as pool:
            return pool.map(_compress_worker, worker_args, chunksize=2000)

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
        args_list = [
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
        ]

        similarities_by_source: Dict[int, List[float]] = defaultdict(list)
        with Pool(cpu_count()) as pool:
            for source_idx, similarity in pool.imap_unordered(
                _similarity_worker, args_list, chunksize=2000
            ):
                similarities_by_source[source_idx].append(similarity)

        avg_similarities = [
            (source_data[idx], float(np.mean(scores)))
            for idx, scores in similarities_by_source.items()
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
        count = 0
        for i, text_a in enumerate(texts_a):
            for j, text_b in enumerate(texts_b):
                _, similarity = self.similarity(
                    (text_a, text_b, compressed_a[i], compressed_b[j], i)
                )
                total_alignment += similarity
                count += 1

        return total_alignment / count if count > 0 else 0.0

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

        print(f"Writing top {self.k} sequences to {self.output_file}")
        with open(self.output_file, "w", encoding="utf-8") as f:
            for text, _score in top_k:
                f.write(json.dumps({"text": text}) + "\n")
