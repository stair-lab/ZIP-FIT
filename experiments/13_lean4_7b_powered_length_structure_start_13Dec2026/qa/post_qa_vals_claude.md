ly just clears 25%.
    - vs gzip0: +1.21 pp and +23.1% fail both bars.
    - The 3.56% unparsed rate also breaches the 2% judge gate.
  - **Scientific conclusion:** a small but real positive effect.
    - Both CIs exclude 0, Holm p = 0.0066 and 0.0024, and 3/3 seeds agree.
    - compile@1 is stronger (+2.95 and +2.23 pp, p < 0.0001).
  - **Size caveat:** +1.3 pp is about 2–3 of 186 problems.
  - **Wording:** "directionally supported; preregistered magnitude threshold not met."
  - **Optimistic parse:** vs LMR it gives +1.62 pp (about 29%), which would pass. vs gzip0 it gives +1.40 pp, which still fails. Report it as sensitivity only, not as a rescue.

- **H13b.** I am assuming it means length-controlled NCD ordering matters; correct me if the definition differs.
  - **Top − bottom (+3.84 pp, KS = 0.005):** clears the effect-size bars by a wide margin. This part is supported.
  - **Top − random (+1.23 pp):** fails the 1.5 pp bar.
  - **Strict PREREG:** fail overall, because the judge gate fails and top − random misses.
  - **Scientific conclusion:** NCD ranking separates good data from bad at matched length. It does not show that picking the top beats random.
    - ncd_top_lenstrat (5.13%) ≈ LMR (5.15%).
    - The gap comes mostly from the bottom arm being harmful (1.29% vs random 3.90%).
    - Frame it as "NCD helps you avoid bad data," not "NCD finds good data."

- **The 3.56% unparsed gate.** Report it as a preregistered gate violation, with no softening.
  - **Argument for validity:** unparsed outputs are format failures, not wrong labels. Gold faithful is 98.4%, mismatch 0.0%, corrupt 0.79%.
  - **Sensitivity:** the conservative and optimistic bounds give the same ranking of arms.
  - **Direction of bias:** zipfit has more unparsed outputs than LMR (3.62% vs 2.31%). Conservative scoring therefore works against zipfit, so the win is not an artifact of the parse failures.
  - **Top vs bottom:** the unparsed rates (3.25% vs 4.09%) cannot account for a 3.8 pp gap.
  - **Do not write** "gate passed" or "negligible."
  - **Fix [p 8/10]:** re-judge the 244 unparsed items with a retry or a larger token budget. Label it as a post-hoc deviation and report both versions.

- **Length vs structure (~50/50).** The point estimates are:
  - random → LMR: +1.25 pp (length).
  - LMR → zipfit: +1.29 pp (structure).
  - **Share of the total:** roughly 49% length and 51% structure.
  - **Uncertainty:** the length leg has no reported CI. The structure leg's CI of [0.32, 2.37] implies a structure share anywhere from about 12% to 93%.
  - **Say:** "length explains about half and the remainder is consistent with compressor structure." Do not say "exactly 50/50."
  - **Support:** gzip0 ≈ LMR, so compression level adds about 1.2 pp beyond length.
  - **Complication:** top_lenstrat ≈ LMR, as noted under H13b.

- **Remaining Reviewer-2 threats.**
  - **Seeds and bootstrap:** only 3 training seeds, and the bootstrap resamples problems only. 3/3 sign agreement is not a variance estimate.
  - **Scope:** one model, one scale, one benchmark (n = 186).
  - **Floor:** absolute faithful@1 is at most 6.4%, close to the 5% floor.
  - **Negative controls:** 0/5 only bounds the false-positive rate below about 50%.
  - **Positive controls:** 177/186 means about 9 problems cannot compile, so the compile ceiling is about 95%.
  - **Judge:** a single judge (Qwen3.6-27B). A small human audit of faithful labels would help [p 7/10].

- **Publishability.**
  - **arXiv / SDR (Stanford Digital Repository): GO now,** with a PREREG-deviation table and the scoped wording above.
  - **TMLR: plausible,** since it judges correctness of claims rather than novelty. It is conditional on scoping the claims, re-judging the unparsed items, and adding a second model or benchmark [p 8/10].
  - **DMLR: weak** unless you add a released data artifact and at least 2 benchmarks.

- **Claims to avoid:** "preregistered hypotheses confirmed," "structure beats length," and "NCD selects better data than random." Claims that are safe: "small, consistent gain over matched controls," "NCD ordering avoids harmful data," and "roughly half the gain over random is explained by length."

**TLDR-end:** [ZIP-FIT Exp 13: Reviewer-2 post-QA verdict] GO WITH CAVEATS. H13a and H13b both fail the strict PREREG but are scientifically supported in a narrower form. Disclose the 3.56% unparsed breach, re-judge the 244 unparsed items, and ship to arXiv/SDR now. TMLR needs the extra evidence listed above.
