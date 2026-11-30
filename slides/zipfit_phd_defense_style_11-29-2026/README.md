# ZIP-FIT — Doctor of Philosophy (PhD) Defense Style Deck (`11-29-2026`)

**Doc link:** <https://github.com/stair-lab/ZIP-FIT/blob/main/slides/zipfit_phd_defense_style_11-29-2026/README.md>

**As of:** `11-29-2026` (`main` @ [`4ba8d4c`](https://github.com/stair-lab/ZIP-FIT/commit/4ba8d4c9d5170b838d4e2f349738320c6a469048))

**TLDR:** 17-slide Stanford PhD-defense-style deck (**12 main slides + 5 defense backup slides `BACKUP · 1/5`–`5/5`**) presenting *ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment* (`arXiv:2410.18194`, `paper_latex/DMLR_2026_ZipFit/`, `paper_latex/TMLR_2026_ZipFit/`) alongside the `11-29-2026` open-source package hardening on `stair-lab/ZIP-FIT` (`4ba8d4c`), with honest caveats and verified citations throughout.

## Deliverables

- Editable PowerPoint deck: [`zipfit-slides-with-backup-11-29-2026.pptx`](zipfit-slides-with-backup-11-29-2026.pptx)
- Synchronized Portable Document Format (PDF) export: [`zipfit-slides-with-backup-11-29-2026.pptx.pdf`](zipfit-slides-with-backup-11-29-2026.pptx.pdf)
- Synchronized text and notes mirror: [`zipfit-slides-with-backup-11-29-2026.pptx.md`](zipfit-slides-with-backup-11-29-2026.pptx.md)
- Reproducible generator and custom chart: [`build_deck.py`](build_deck.py) and [`assets/fig_humaneval_passk_runtime.png`](assets/fig_humaneval_passk_runtime.png)
- Repository hash manifest: [`../../.slide-sync.json`](../../.slide-sync.json)

## Google Slides Delivery Status: `PENDING_GOOGLE_AUTH`

- Verified on `11-29-2026`:
  - `AGY_ACCOUNT=brandojazz@gmail.com gslides readonly info 1OtuAvJCC0Nwo-XI15tT8LJ04VBKSj4CiGugrwd_UICg` -> `no credentials found: run 'gslides auth login' to log in, or set GCLI_ACCESS_TOKEN`
  - `AGY_ACCOUNT=brandojazz@gmail.com gdrive readonly info 1OtuAvJCC0Nwo-XI15tT8LJ04VBKSj4CiGugrwd_UICg` -> `no credentials found: run 'gdrive auth login' to log in, or set GCLI_ACCESS_TOKEN`
  - `google-drive` MCP `get_file_metadata` -> `Unauthorized: rejected by transport`
- Once Google Drive/Slides OAuth is authenticated, upload and convert directly to Google Slides with link-viewer sharing:

```bash
gdrive mutate upload slides/zipfit_phd_defense_style_11-29-2026/zipfit-slides-with-backup-11-29-2026.pptx \
  --mime-type "application/vnd.google-apps.presentation"
# Capture <FILE_ID> from the JSON output and grant viewer access by link:
gdrive mutate share <FILE_ID> --type anyone --role reader
```

## Slide Index (12 Main + 5 Defense Backup)

### Main Talk (Slides 1–12)
1. **Title** — *ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment* (`11-29-2026`, `arXiv:2410.18194`, `main @ 4ba8d4c`).
2. **Part 1 · Motivation** — Contrasts supervised classifiers (FastText/DeepSeekMath), embedding/gradient methods (D4 `5h` App. F code profiling / `7h 40m` Table 1 code pool, LESS `19h` code pool for top 1M tokens), and hashed n-grams (Data Selection via Importance Resampling [DSIR]) vs. compression on 1 central processing unit (CPU) node.
3. **Part 2 · Method** — Normalized Compression Distance (NCD) formula, Figure 1 / Algorithm 1 schematic (`zip-fit-final-schematic.png`), and why LZ77 + Huffman coding capture syntax without embeddings.
4. **Part 2 · Validation** — ProofNet test cross-entropy (CE) loss at 22k training tokens (Figure 3): GPT-2 `R² = 0.90 (p = 0.001, 7 corpora)` and Mistral-7B `R² = 0.75 (p = 0.025, 6 corpora)`, with regular-syntax caveat.
5. **Part 2 · Mechanism** — Learning curves up to 100k tokens (Figure 4, `more_alignment_lower_loss.png`): high-alignment formal datasets (`a = 0.32` on GPT-2 & Mistral-7B; `a = 0.27–0.31` on Mistral-7B) drop loss steeply in 25k–40k tokens while C4 (`a = 0.08`) and WikiText (`a = 0.11`) stay near baseline.
6. **Part 3 · Autoformalization** — Up to `62.79%` faster CE convergence than DSIR across InternLM-Math-Plus-1.8B, Gemma2-2B, and Mistral-7B (`~185k` pool, `n = 185` ProofNet validation target; Figure 5 & Appendix A.2/F: up to `65.8%` faster selection than DSIR (§5.1); `~211x` faster than D4 in App. F code profiling); Lean 4 `Pass@k` pending caveat.
7. **Part 3 · Code Generation** — Up to `85.11%` faster held-out HumanEval CE loss reduction on CodeGemma-2B and `82.65%` on Gemma2-2B (`n = 82` HumanEval validation target vs. `n = 82` held-out test; Figure 2 & Figure 9: `85s` vs. `97s` DSIR & `5h` D4).
8. **Part 3 · HumanEval Pass@k** — Custom dual-panel chart from Appendix D, Table 1 (Gemma2-2B, top 1M tokens): Full FT `18.86% Pass@1` (`+3.62 pp` vs. base, `+0.80 pp` vs. LESS, `+0.88 pp` vs. DSIR) and 4-bit quantized Low-Rank Adaptation (`QLoRA`) `12.19% Pass@1` in `32s` vs. `19h` for LESS; explicitly reports DSIR's Full-FT `Pass@10` lead (`44.27%` vs. `41.78%`) and single-model scope.
9. **Part 4 · Misalignment** — Nested Mistral-7B threshold study (Figure 6, `>0.3 ⊂ >0.2 ⊂ >0.1`): `>0.2` (`~79k` tokens, `~0.81` CE) slightly beats `>0.1` (`~222k` tokens) in ProofNet test CE loss.
10. **Part 4 · Compressors & Code** — Compression-level ablation (Appendix E, Figure 8 `zipf.png`: LZ4 `12.19%`, gzip `11.58%` at min level vs. `zstd` & aggressive compression) paired with the `11-29-2026` open-source package update (`4ba8d4c`, fixing Python `gzip` default level `0 -> 1`, lazy optional backends, `22` passed / `1` skipped `zstd` in `tests/test_zipfit.py`).
11. **Synthesis** — Balanced columns comparing established claims (`4` models across `3` families in §5) against honest limitations and OpenReview gaps (Sections 8–9: general natural language understanding [NLU], `Pass@10`, Lean 4 AF `Pass@k`, target-size `n` ablation, dense embedding baselines).
12. **Next Steps** — TMLR submission readiness (`experiments/03_tmlr_submission/`), PyPI `v1.0.10+` release (`zip-fit`), Lean 4 `Pass@k` + NLU follow-ups, and Section 9 / Appendix H extensions (hybrid compression + embeddings, Diversity Coefficient balance, synthetic target sets).

### Defense Backup Summary (`BACKUP · 1/5`–`5/5`, Slides 13–17)
13. **Backup 1/5** — Four executive takeaways (headline claim, impact, mechanism, boundary condition; no raw result tables).
14. **Backup 2/5** — Main Result 1: ProofNet interventional CE regression (`R² = 0.90`/`0.75`) and Autoformalization speedups (`62.79%`/`56.25%`/`40.35%`) with explicit speedup formula and CE-loss / regular-syntax caveats.
15. **Backup 3/5** — Main Result 2: Full Appendix D, Table 1 HumanEval `Pass@1`/`Pass@10` and `3x–2,138x` runtime table (`n = 82` val / `n = 82` held-out test) with explicit subtraction order (`ZIP-FIT − comparison` in percentage points [`pp`]).
16. **Backup 4/5** — Main Result 3: Threshold filtering (`>0.2` vs. `>0.1`, Lower CE = better) and light-compression sensitivity (`LZ4-0` `+6.10 pp` / `gzip-1` `+5.49 pp` vs. `6.09%` base, Higher `Pass@1` = better), single-model caveats, plus `4ba8d4c` package default note.
17. **Backup 5/5** — Verified related work (`02_introduction.tex` §1, `07_conclusion.tex` §7, `00_dmlr_zipfit.bbl`) and strictly new contributions vs. `11-29-2026` package hardening.

## Rebuild & Sync Commands

```bash
uv run --no-project --with python-pptx --with matplotlib --with pillow \
  python3 slides/zipfit_phd_defense_style_11-29-2026/build_deck.py
python3 -m zipfile -t slides/zipfit_phd_defense_style_11-29-2026/zipfit-slides-with-backup-11-29-2026.pptx
python3 ~/agents-config/scripts/sync_slide_decks.py \
  slides/zipfit_phd_defense_style_11-29-2026/zipfit-slides-with-backup-11-29-2026.pptx
python3 ~/agents-config/scripts/sync_slide_decks.py --check
```
