# BUCT P2 Statistical Inference — Reworked v2

Independent public release created on 2026-12-15. Earlier BUCT P2 repositories and the previous statistical-analysis submission remain unchanged.

The independent Skill is in [research-statistical-inference](research-statistical-inference/). It includes `SKILL.md`, `SUBMISSION.md`, `GITHUB_URL.txt`, portable resources, the v2 CLI, and offline regression tests.

## Main changes

- Prespecified estimands, hypotheses, sampling units, primary/fallback analyses, claim context, and multiplicity families.
- Diagnostics before the test-statistic branch: residual Shapiro–Wilk, Brown–Forsythe, ties, small-sample, missingness, and leave-one-unit-out influence.
- Sensitivity results remain distinct from primary results and never enter primary multiplicity families.
- Claim-strength lint, explicit unavailable-decision handling, ordered analysis logs, exact input/code copies, and deterministic numerical rerun hashes.

## Validation scope

Twenty-one offline tests passed. Two final synthetic runs each produced two primary results and one sensitivity result with the same numerical hash. Diagnostic PNGs were generated and inspected. Package structure, UTF-8 text, relative links, Python syntax, resource limits, and credential scans passed.

No official fixed-case score, official Harness result, or baseline-Agent improvement is claimed in this repository.
