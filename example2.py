"""Quick, self-contained demo of ZIP-FIT compression-based alignment (gzip & lz4)."""

from typing import Dict

from zip_fit import compute_zipfit_alignment


def run_examples() -> Dict[str, float]:
    """Run a small offline gzip alignment demo comparing aligned vs misaligned texts."""
    target_python = [
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ]

    aligned_python = [
        "def linear_search(arr, target):\n"
        "    for idx, val in enumerate(arr):\n"
        "        if val == target:\n"
        "            return idx\n"
        "    return -1\n"
    ]

    misaligned_prose = [
        "Preheat the oven to 375 degrees Fahrenheit, whisk flour and sugar in a large "
        "mixing bowl, fold in fresh blueberries gently, and bake until golden brown."
    ]

    identical_score = compute_zipfit_alignment(
        target_python, target_python, compression_algorithm="gzip"
    )
    aligned_score = compute_zipfit_alignment(
        aligned_python, target_python, compression_algorithm="gzip"
    )
    misaligned_score = compute_zipfit_alignment(
        misaligned_prose, target_python, compression_algorithm="gzip"
    )
    lz4_aligned_score = compute_zipfit_alignment(
        aligned_python, target_python, compression_algorithm="lz4"
    )

    print("ZIP-FIT Gzip Alignment Demo (higher = stronger alignment)")
    print(f"  Identical Python vs Python   (gzip): {identical_score:.4f}")
    print(f"  Aligned Python vs Python     (gzip): {aligned_score:.4f}")
    print(f"  Misaligned Prose vs Python   (gzip): {misaligned_score:.4f}")
    print(f"  Aligned Python vs Python     (lz4) : {lz4_aligned_score:.4f}")

    return {
        "identical": identical_score,
        "aligned": aligned_score,
        "misaligned": misaligned_score,
        "lz4_aligned": lz4_aligned_score,
    }


if __name__ == "__main__":
    run_examples()
