"""Shared helpers for Exp 13 (Exp 12 pipeline, Qwen2.5-7B, autoImplicit off, length-stratified NCD arms)."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP11 = os.path.join(HERE, "..", "11_tmlr_major_revision_phase1_start_29Nov2026")
sys.path.insert(0, EXP11)  # reuse Phase 1 selector + trainer implementations unchanged

PROMPT_NL = "Natural language statement:\n"
PROMPT_FL = "Lean 4 formal statement:\n"
METHODS = ["zipfit_gzip_l6", "length_matched_random", "gzip_level0_control", "random", "ncd_top_lenstrat", "ncd_bottom_lenstrat"]
LEAN_OPT = "set_option autoImplicit false\n"  # Exp 13: autoImplicit off for every compile (PREREG section 4)
SEEDS = [42, 43, 44]


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def strip_header(formal: str) -> str:
    """Drop import/open/set_option lines and any trailing proof, return the bare statement ending in ':='."""
    lines = [l for l in formal.splitlines() if not re.match(r"\s*(import|open|set_option|namespace|end\s|section|universe|variable)\b", l)]
    s = "\n".join(lines).strip()
    s = re.sub(r":=\s*(by\s+)?sorry\s*$", ":=", s, flags=re.S)
    if not s.endswith(":="):
        s = s + " :="
    return s


def statement_doc(nl: str, formal_stmt: str) -> str:
    """Training / target document format. formal_stmt ends with ':='."""
    return f"{PROMPT_NL}{nl.strip()}\n{PROMPT_FL}{formal_stmt.strip()} by sorry\n"


def eval_prompt(nl: str) -> str:
    return f"{PROMPT_NL}{nl.strip()}\n{PROMPT_FL}"


def extract_statement(gen: str):
    """Model continuation -> (candidate statement ending ':= by sorry', ok_shape).
    Cut at the next document marker or blank line; keep text up to the first ':=' that starts the proof."""
    g = gen.split("\n" + PROMPT_NL.strip())[0].split("Natural language statement:")[0]
    g = g.split("\n\n")[0].strip()
    m = re.search(r":=\s*(by\b|sorry\b|$)", g, flags=re.S)
    if m:
        stmt = g[: m.start()].rstrip()
    elif ":=" in g:
        stmt = g[: g.index(":=")].rstrip()
    else:
        stmt = g.rstrip()
    ok_shape = bool(re.match(r"(theorem|lemma)\s+\S", stmt)) and not re.search(r"\b(sorry|axiom|import|admit|native_decide)\b", stmt)
    return stmt + " := by sorry", ok_shape
