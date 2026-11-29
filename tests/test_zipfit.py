import importlib
import json
import sys
import warnings

import pytest

import example2
import zip_fit.zipfit as zipfit_module
from zip_fit import ZIPFIT, compute_zipfit_alignment


PYTHON_SAMPLE_A = (
    "def merge_sort(items):\n"
    "    if len(items) <= 1:\n"
    "        return items\n"
    "    mid = len(items) // 2\n"
    "    left = merge_sort(items[:mid])\n"
    "    right = merge_sort(items[mid:])\n"
    "    return left + right\n"
)

PYTHON_SAMPLE_B = (
    "def quick_sort(items):\n"
    "    if len(items) <= 1:\n"
    "        return items\n"
    "    pivot = items[len(items) // 2]\n"
    "    left = [x for x in items if x < pivot]\n"
    "    mid = [x for x in items if x == pivot]\n"
    "    right = [x for x in items if x > pivot]\n"
    "    return quick_sort(left) + mid + quick_sort(right)\n"
)

PROSE_SAMPLE = (
    "The Mediterranean coastline features rocky cliffs, olive groves, and warm "
    "summer breezes blowing gently across ancient harbor towns at sunset."
)


def test_gzip_default_alignment_ordering():
    identical = compute_zipfit_alignment(
        [PYTHON_SAMPLE_A], [PYTHON_SAMPLE_A], compression_algorithm="gzip"
    )
    aligned = compute_zipfit_alignment(
        [PYTHON_SAMPLE_B], [PYTHON_SAMPLE_A], compression_algorithm="gzip"
    )
    misaligned = compute_zipfit_alignment(
        [PROSE_SAMPLE], [PYTHON_SAMPLE_A], compression_algorithm="gzip"
    )
    assert identical > aligned > misaligned
    assert 0.0 < misaligned < 1.0
    assert 0.0 < identical <= 1.0


def test_gzip_explicit_levels_and_level_zero_warning():
    with pytest.warns(UserWarning, match="compress_level=0 disables compression"):
        compute_zipfit_alignment(
            [PYTHON_SAMPLE_A],
            [PYTHON_SAMPLE_B],
            compression_algorithm="gzip",
            compress_level=0,
        )

    for level in (1, 6):
        aligned = compute_zipfit_alignment(
            [PYTHON_SAMPLE_B],
            [PYTHON_SAMPLE_A],
            compression_algorithm="gzip",
            compress_level=level,
        )
        misaligned = compute_zipfit_alignment(
            [PROSE_SAMPLE],
            [PYTHON_SAMPLE_A],
            compression_algorithm="gzip",
            compress_level=level,
        )
        assert aligned > misaligned


def test_empty_inputs_return_zero():
    assert compute_zipfit_alignment([], [PYTHON_SAMPLE_A]) == 0.0
    assert compute_zipfit_alignment([PYTHON_SAMPLE_A], []) == 0.0
    assert compute_zipfit_alignment([], []) == 0.0


@pytest.mark.parametrize("algorithm", ["lz4", "lzma"])
def test_builtin_and_core_algorithms(algorithm):
    identical = compute_zipfit_alignment(
        [PYTHON_SAMPLE_A], [PYTHON_SAMPLE_A], compression_algorithm=algorithm
    )
    aligned = compute_zipfit_alignment(
        [PYTHON_SAMPLE_B], [PYTHON_SAMPLE_A], compression_algorithm=algorithm
    )
    misaligned = compute_zipfit_alignment(
        [PROSE_SAMPLE], [PYTHON_SAMPLE_A], compression_algorithm=algorithm
    )
    assert identical > aligned > misaligned


def test_optional_brotli_if_installed():
    try:
        importlib.import_module("brotli")
    except ImportError:
        pytest.skip("brotli not installed or incompatible in this environment")
    aligned = compute_zipfit_alignment(
        [PYTHON_SAMPLE_B], [PYTHON_SAMPLE_A], compression_algorithm="brotli"
    )
    misaligned = compute_zipfit_alignment(
        [PROSE_SAMPLE], [PYTHON_SAMPLE_A], compression_algorithm="brotli"
    )
    assert aligned > misaligned


def test_optional_zstd_if_installed():
    try:
        importlib.import_module("zstandard")
    except ImportError:
        pytest.skip("zstandard not installed or incompatible in this environment")
    aligned = compute_zipfit_alignment(
        [PYTHON_SAMPLE_B], [PYTHON_SAMPLE_A], compression_algorithm="zstd"
    )
    misaligned = compute_zipfit_alignment(
        [PROSE_SAMPLE], [PYTHON_SAMPLE_A], compression_algorithm="zstd"
    )
    assert aligned > misaligned


def test_unsupported_algorithm_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported compression algorithm"):
        ZIPFIT(None, None, k=1, compression_algorithm="unknown_algo")


def test_missing_optional_backend_raises_clear_importerror(monkeypatch):
    monkeypatch.setitem(sys.modules, "zstandard", None)
    with pytest.raises(ImportError, match=r"zip-fit\[compression\]"):
        compute_zipfit_alignment(
            [PYTHON_SAMPLE_A], [PYTHON_SAMPLE_B], compression_algorithm="zstd"
        )

    monkeypatch.setitem(sys.modules, "brotli", None)
    with pytest.raises(ImportError, match=r"zip-fit\[compression\]"):
        compute_zipfit_alignment(
            [PYTHON_SAMPLE_A], [PYTHON_SAMPLE_B], compression_algorithm="brotli"
        )


def test_cache_eviction_and_zero_cache():
    zf = ZIPFIT(None, None, k=1, compression_algorithm="gzip", cache_size=2)
    zf.compress("alpha")
    zf.compress("beta")
    assert len(zf.compress_cache) == 2
    zf.compress("gamma")
    assert len(zf.compress_cache) == 2
    assert "gamma" in zf.compress_cache

    zf_nocache = ZIPFIT(None, None, k=1, compression_algorithm="gzip", cache_size=0)
    assert zf_nocache.compress("alpha") > 0
    assert zf_nocache.compress_cache == {}


def test_ncd_and_similarity():
    zf = ZIPFIT(None, None, k=1, compression_algorithm="gzip")
    assert zf.normalized_compression_distance(0, 0, 0) == 0.0
    assert zf.normalized_compression_distance(10, 20, 20) == pytest.approx(0.5)
    c1 = zf.compress(PYTHON_SAMPLE_A)
    c2 = zf.compress(PYTHON_SAMPLE_B)
    idx, sim = zf.similarity((PYTHON_SAMPLE_A, PYTHON_SAMPLE_B, c1, c2, 3))
    assert idx == 3
    assert 0.0 < sim < 1.0


def test_load_jsonl_and_process_datasets(tmp_path):
    jsonl_file = tmp_path / "data.jsonl"
    jsonl_file.write_text(
        json.dumps({"text": "first"}) + "\n\n" + json.dumps({"text": "second"}) + "\n",
        encoding="utf-8",
    )
    zf = ZIPFIT(None, None, k=1)
    assert zf.load_jsonl(str(jsonl_file)) == ["first", "second"]
    assert zf.load_and_process_datasets(str(jsonl_file), None, None) == [
        "first",
        "second",
    ]

    assert zf.load_jsonl(str(tmp_path / "missing.jsonl")) == []

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not valid json}\n", encoding="utf-8")
    assert zf.load_jsonl(str(bad_json)) == []

    with pytest.raises(ValueError, match="Invalid input"):
        zf.load_and_process_datasets("not_a_jsonl.txt", None, None)


def test_rank_sequences_empty_and_k_zero():
    zf = ZIPFIT(None, None, k=2, compression_algorithm="gzip")
    assert zf.rank_sequences_by_alignment([], [PYTHON_SAMPLE_A]) == []
    assert zf.rank_sequences_by_alignment([PYTHON_SAMPLE_A], []) == []

    zf_zero = ZIPFIT(None, None, k=0, compression_algorithm="gzip")
    assert zf_zero.rank_sequences_by_alignment([PYTHON_SAMPLE_A], [PYTHON_SAMPLE_B]) == []


def test_run_end_to_end_jsonl_and_local_closures(tmp_path):
    source_path = tmp_path / "source.jsonl"
    target_path = tmp_path / "target.jsonl"
    out_path = tmp_path / "out.jsonl"

    source_texts = [PROSE_SAMPLE, PYTHON_SAMPLE_B]
    target_texts = [PYTHON_SAMPLE_A]

    source_path.write_text(
        "".join(json.dumps({"text": t}) + "\n" for t in source_texts), encoding="utf-8"
    )
    target_path.write_text(
        "".join(json.dumps({"text": t}) + "\n" for t in target_texts), encoding="utf-8"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zf = ZIPFIT(
            source_dataset=str(source_path),
            target_dataset=str(target_path),
            k=1,
            output_file=str(out_path),
            compression_algorithm="gzip",
        )
        zf.run()

    selected = [json.loads(line)["text"] for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert selected == [PYTHON_SAMPLE_B]

    # Verify local unpicklable closures for load_fn/parse_fn do not break macOS spawn Pool
    closure_out = tmp_path / "closure_out.jsonl"

    def local_load(items):
        return [{"body": s} for s in items]

    def local_parse(ex):
        return ex["body"]

    zf_closure = ZIPFIT(
        source_dataset=source_texts,
        target_dataset=target_texts,
        k=1,
        source_load_fn=local_load,
        source_parse_fn=local_parse,
        target_load_fn=local_load,
        target_parse_fn=local_parse,
        output_file=str(closure_out),
        compression_algorithm="lz4",
    )
    zf_closure.run()
    closure_selected = [
        json.loads(line)["text"]
        for line in closure_out.read_text(encoding="utf-8").splitlines()
    ]
    assert closure_selected == [PYTHON_SAMPLE_B]


def test_example2_demo_runs():
    scores = example2.run_examples()
    assert scores["identical"] > scores["aligned"] > scores["misaligned"]
    assert scores["lz4_aligned"] > 0.0
    assert zipfit_module._DEFAULT_COMPRESS_LEVELS["gzip"] == 1


def test_edge_cases_validation_and_pathlike(tmp_path):
    jsonl_file = tmp_path / "pathlike.jsonl"
    jsonl_file.write_text(json.dumps({"text": "hello"}) + "\n", encoding="utf-8")
    zf = ZIPFIT(None, None, k=1)

    # PathLike object works without AttributeError
    assert zf.load_and_process_datasets(jsonl_file, None, None) == ["hello"]

    # Non-path object without load_fn/parse_fn raises ValueError, not AttributeError
    with pytest.raises(ValueError, match="Invalid input"):
        zf.load_and_process_datasets(["hello"], None, None)

    # Providing only one of load_fn / parse_fn raises ValueError instead of silently ignoring it
    with pytest.raises(ValueError, match="Both load_fn and parse_fn"):
        zf.load_and_process_datasets(str(jsonl_file), lambda p: ["x"], None)
    with pytest.raises(ValueError, match="Both load_fn and parse_fn"):
        zf.load_and_process_datasets(str(jsonl_file), None, lambda x: x)

    # bool or out-of-range compress_level rejected cleanly
    with pytest.raises(TypeError, match="compress_level must be an int"):
        ZIPFIT(None, None, k=1, compression_algorithm="gzip", compress_level=False)
    with pytest.raises(ValueError, match="gzip compress_level must be in 0..9"):
        ZIPFIT(None, None, k=1, compression_algorithm="gzip", compress_level=10)


def test_deterministic_tie_breaking_in_ranking():
    zf = ZIPFIT(None, None, k=2, compression_algorithm="gzip")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        zf_tie = ZIPFIT(None, None, k=1, compression_algorithm="gzip", compress_level=0)
    # Two distinct equal-length strings under store mode produce identical NCD against target
    candidates = ["aaaa_first_candidate", "bbbb_equal_candidate"]
    targets = ["target_reference_1", "target_reference_2", "target_reference_3"]
    first_picks = [
        zf_tie.rank_sequences_by_alignment(candidates, targets)[0][0] for _ in range(2)
    ]
    assert first_picks == ["aaaa_first_candidate", "aaaa_first_candidate"]

    # Identical source entries receive bit-identical mean scores
    dup_ranked = zf.rank_sequences_by_alignment(
        [PYTHON_SAMPLE_B, PYTHON_SAMPLE_B], [PYTHON_SAMPLE_A, PROSE_SAMPLE]
    )
    assert dup_ranked[0][1] == dup_ranked[1][1]


def test_setup_py_and_pyproject_parity():
    import ast
    from pathlib import Path
    from setuptools import find_namespace_packages
    from setuptools.config.pyprojecttoml import read_configuration

    repo_root = Path(__file__).resolve().parent.parent
    pyproject = read_configuration(str(repo_root / "pyproject.toml"))
    project = pyproject["project"]

    setup_tree = ast.parse((repo_root / "setup.py").read_text(encoding="utf-8"))
    setup_call = next(
        node
        for node in ast.walk(setup_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "setup"
    )
    setup_kwargs = {kw.arg: kw.value for kw in setup_call.keywords if kw.arg}

    assert ast.literal_eval(setup_kwargs["version"]) == project["version"]
    assert ast.literal_eval(setup_kwargs["install_requires"]) == project["dependencies"]
    assert (
        ast.literal_eval(setup_kwargs["extras_require"])
        == project["optional-dependencies"]
    )
    assert ast.literal_eval(setup_kwargs["classifiers"]) == project["classifiers"]
    assert ast.literal_eval(setup_kwargs["project_urls"]) == project["urls"]
    assert ast.literal_eval(setup_kwargs["keywords"]) == project["keywords"]
    assert ast.literal_eval(setup_kwargs["python_requires"]) == project["requires-python"]

    assert set(pyproject["tool"]["setuptools"]["packages"]) == set(
        find_namespace_packages(
            where=str(repo_root),
            include=["zip_fit*"],
            exclude=["*.tests", "*.tests.*", "tests", "tests.*"],
        )
    )


def test_compress_level_bounds_and_zstd_validation(monkeypatch):
    import types

    for algo, bad_levels in [("lz4", (-1, 17)), ("lzma", (-1, 10))]:
        for level in bad_levels:
            with pytest.raises(ValueError, match=f"{algo} compress_level must be in"):
                ZIPFIT(None, None, k=1, compression_algorithm=algo, compress_level=level)

    assert compute_zipfit_alignment(["a" * 30], ["a" * 30], compression_algorithm="lz4", compress_level=0) > 0.0
    assert compute_zipfit_alignment(["a" * 30], ["a" * 30], compression_algorithm="lz4", compress_level=16) > 0.0
    assert compute_zipfit_alignment(["a" * 30], ["a" * 30], compression_algorithm="lzma", compress_level=0) > 0.0
    assert compute_zipfit_alignment(["a" * 30], ["a" * 30], compression_algorithm="lzma", compress_level=9) > 0.0

    try:
        importlib.import_module("brotli")
    except ImportError:
        pass
    else:
        for level in (-1, 12):
            with pytest.raises(ValueError, match="brotli compress_level must be in"):
                ZIPFIT(None, None, k=1, compression_algorithm="brotli", compress_level=level)

    class _FakeZstdCompressor:
        def __init__(self, level=1):
            self.level = level

        def compress(self, data):
            return data

    fake_zstd = types.SimpleNamespace(ZstdCompressor=_FakeZstdCompressor)
    monkeypatch.setitem(sys.modules, "zstandard", fake_zstd)
    with pytest.raises(ValueError, match="zstd compress_level must be in"):
        ZIPFIT(None, None, k=1, compression_algorithm="zstd", compress_level=23)


def test_init_validation_and_cache_resize():
    with pytest.raises(ValueError, match="k must be non-negative"):
        ZIPFIT(None, None, k=-1)
    with pytest.raises(TypeError, match="k must be an int"):
        ZIPFIT(None, None, k=True)
    with pytest.raises(TypeError, match="k must be an int"):
        ZIPFIT(None, None, k=1.5)
    with pytest.raises(TypeError, match="cache_size must be an int"):
        ZIPFIT(None, None, k=1, cache_size=False)
    with pytest.raises(TypeError, match="cache_size must be an int"):
        ZIPFIT(None, None, k=1, cache_size=None)
    with pytest.raises(ValueError, match="Both load_fn and parse_fn"):
        ZIPFIT("s.jsonl", "t.jsonl", k=1, source_load_fn=lambda x: [])
    with pytest.raises(ValueError, match="Both load_fn and parse_fn"):
        ZIPFIT("s.jsonl", "t.jsonl", k=1, target_parse_fn=lambda x: "")

    zf_one = ZIPFIT(None, None, k=1, compression_algorithm="gzip", cache_size=1)
    zf_one.compress("alpha")
    zf_one.compress("beta")
    assert list(zf_one.compress_cache) == ["beta"]

    zf_shrink = ZIPFIT(None, None, k=1, compression_algorithm="gzip", cache_size=5)
    for item in ("a", "b", "c", "d"):
        zf_shrink.compress(item)
    zf_shrink.cache_size = 2
    zf_shrink.compress("e")
    assert len(zf_shrink.compress_cache) <= 2
    assert "e" in zf_shrink.compress_cache


def test_load_jsonl_schema_and_midfile_decode_error(tmp_path):
    zf = ZIPFIT(None, None, k=1)

    non_dict = tmp_path / "non_dict.jsonl"
    non_dict.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL record on line 1"):
        zf.load_jsonl(non_dict)

    missing_key = tmp_path / "missing_key.jsonl"
    missing_key.write_text(json.dumps({"body": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL record on line 1"):
        zf.load_jsonl(missing_key)

    non_str_text = tmp_path / "non_str.jsonl"
    non_str_text.write_text(json.dumps({"text": 123}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL record on line 1"):
        zf.load_jsonl(non_str_text)

    mid_bad = tmp_path / "mid_bad.jsonl"
    mid_bad.write_text(json.dumps({"text": "ok"}) + "\n{bad\n", encoding="utf-8")
    assert zf.load_jsonl(mid_bad) == []


def test_empty_and_whitespace_texts():
    for algo in ("gzip", "lz4", "lzma"):
        assert compute_zipfit_alignment([""], [""], compression_algorithm=algo) == pytest.approx(1.0)
        assert compute_zipfit_alignment(["   "], ["   "], compression_algorithm=algo) > 0.0
    zf = ZIPFIT(None, None, k=2, compression_algorithm="gzip")
    ranked = zf.rank_sequences_by_alignment(["", "   ", PYTHON_SAMPLE_A], [PYTHON_SAMPLE_A])
    assert ranked[0][0] == PYTHON_SAMPLE_A


def test_lazy_import_without_optional_deps():
    import subprocess

    script = "\n".join([
        "import sys",
        "for m in ('zstandard', 'brotli', 'datasets', 'torch', 'transformers'):",
        "    sys.modules[m] = None",
        "import zip_fit",
        "score = zip_fit.compute_zipfit_alignment(['def f(): pass'], ['def g(): pass'], compression_algorithm='gzip')",
        "assert 0.0 <= score <= 1.0",
    ])
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
