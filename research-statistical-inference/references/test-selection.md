# Design-first selection and diagnostics

This is a decision aid, not a significance-driven algorithm. Read the research question, protocol, data dictionary and actual source before choosing. The executed `analysis_plan.json` must be frozen before any test.

## 1. Prespecification gate

Record the target population, conditions, outcome summary, contrast and time point; outcome/predictor and units; independent sampling unit; pairing/blocking/clustering/weighting; intervention assignment; confirmatory, exploratory or sensitivity intent; hypotheses, alpha, alternative and multiplicity family.

- **Estimand:** the quantity the analysis estimates, not merely the test name. Examples include a population mean difference, a mean within-person change, or a probability-based ordinal contrast.
- **Independent designs:** supply a non-repeating `unit`, or a substantive `row_independence_justification` when rows are independent but have no identifier. A row is not automatically an independent subject.
- **Paired/repeated designs:** supply `pair`, require one row per block×condition, and count independent complete blocks. Incomplete blocks are explicitly excluded and reported.
- **Claim context:** declare `randomized`, `observational`, `quasi_experimental` or `unknown`; default to unknown rather than inferring allocation. `adequately_powered` is a design declaration, not post-hoc observed power.
- **Fallback:** declare `fallback: {method, estimand}` before the primary result. Hypotheses may also be overridden. A fallback can change the estimand and must not be described as a different estimate of exactly the same quantity.

## 2. Implemented methods

| Structure | Method | Main target / effect | Qualifications |
|---|---|---|---|
| Two independent groups | `welch_t` | Mean difference and Hedges g | Does not assume equal variances; independent units and residual shape still matter. |
| Two independent groups | `student_t` | Mean difference and Hedges g | Use only with a design/scientific basis for equal population variances. |
| Two independent groups | `mann_whitney` | Rank-biserial correlation | Concerns stochastic ordering/distribution differences; not automatically a median test. |
| Two paired conditions | `paired_t` | Mean within-pair difference and Cohen dz | Analyze second-listed minus first-listed pair differences. |
| Two paired conditions | `wilcoxon` | Matched rank-biserial correlation | Zero differences are omitted by the signed-rank calculation; location interpretation needs distribution context. |
| 3+ independent groups | `anova` | Omnibus F and eta squared | Equal population variances and independent errors are assumed. |
| 3+ independent groups | `welch_anova` | Omnibus Welch F and eta squared | Accommodates unequal variances, not dependence or arbitrary distributions. |
| 3+ independent groups | `kruskal` | Omnibus H and epsilon squared | Distribution/stochastic-order comparison, not necessarily medians. |
| 3+ repeated conditions | `friedman` | Friedman chi-square and Kendall W | Requires complete blocks; bootstrap resamples whole blocks. |

Independent two-group contrasts are first group minus second; paired contrasts are second condition minus first. Omnibus significance does not identify pairwise contrasts. The CLI does not auto-generate post-hoc tests.

## 3. Actual diagnostics

Version 2 computes diagnostics and influence before the test-statistic branch; their p-values never select or replace a test.

- **Residual normality:** for independent t/ANOVA, residuals are outcome minus analysis-group mean. For paired t, use complete-pair differences. Shapiro–Wilk is computed when at least three residuals/differences exist. Do not substitute raw-outcome normality for residual diagnostics or treat non-rejection as proof of normality.
- **Variance diagnostic:** independent groups use median-centered Levene (Brown–Forsythe). Welch methods remain valid primary choices without equal variances; the diagnostic informs interpretation rather than automatically selecting Student/ordinary ANOVA.
- **Rank diagnostics:** record tie groups, tied observations and zero paired differences. SciPy's exact/asymptotic method and tie handling remain visible in the result.
- **Small samples:** any group/condition with n < 10 produces a warning. This does not authorize trying tests until one is significant.
- **Missingness:** declared missing required fields are counted by source row. A proportion above 5% triggers a sensitivity warning; incomplete blocks are tracked separately.
- **Influence:** leave one independent unit/block out and summarize the effect-size range and maximum absolute change. The full-data primary observations remain unchanged.
- **Plots:** on request, Matplotlib Agg writes actual residual/difference Q-Q and group boxplot PNGs. If Matplotlib or plotting fails, numerical diagnostics remain available and no preview is claimed.

## 4. Multiplicity and sensitivity families

Declare each primary family before analysis. Use Holm for strong family-wise error control with arbitrary dependence, Bonferroni for a simple conservative family-wise correction, or Benjamini–Hochberg for false-discovery-rate control under its assumptions.

The planned size and planned/successful/failed membership are frozen. Bonferroni can use the planned size when a member fails. Holm/BH adjusted p-values are undefined with missing planned members and are suppressed rather than calculated only for successful tests. When adjusted p is unavailable, no significance decision is made from raw p; raw p is descriptive only.

Each fallback has an isolated `sensitivity::<primary-id>` family and never changes the primary family. It runs even if the primary fails, but the overall failure remains visible and the fallback is not a replacement primary result.

## 5. Outside the CLI

Use a suitable regression/ANCOVA, mixed model, GEE, survey model, survival model or other method for covariates, clustering, weights, censoring or complex longitudinal designs. Use an equivalence procedure such as TOST with a scientifically justified margin for equivalence claims. Do not implement these designs by dropping structure and running independent tests.
