from typing import List, Optional

from .zipfit import ZIPFIT


def compute_zipfit_alignment(
    texts_a: List[str],
    texts_b: List[str],
    compression_algorithm: str = "gzip",
    compress_level: Optional[int] = None,
) -> float:
    """Compute the average compression-based alignment score between two text sets.

    Measures how well two collections of texts align using the ZIP-FIT
    Normalized Compression Distance (NCD) similarity metric (``1 - NCD``).
    Higher scores indicate stronger alignment.

    Args:
        texts_a: First collection of text strings.
        texts_b: Second collection of text strings.
        compression_algorithm: Compression backend to use
            (``'gzip'``, ``'lz4'``, ``'zstd'``, ``'brotli'``, or ``'lzma'``).
        compress_level: Optional compression level. Defaults to ``None``,
            which selects the algorithm's paper-aligned default (``1`` for
            ``gzip``/``zstd``, ``0`` for ``lz4``, library default for
            ``brotli``/``lzma``).

    Returns:
        Average alignment score (typically in ``[0, 1]``; ``0.0`` if either
        input collection is empty).
    """
    zipfit = ZIPFIT(
        None,
        None,
        k=1,
        compression_algorithm=compression_algorithm,
        compress_level=compress_level,
    )
    return zipfit.compute_zipfit_alignment(texts_a, texts_b)


__all__ = ["ZIPFIT", "compute_zipfit_alignment"]
