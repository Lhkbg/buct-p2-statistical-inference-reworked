#!/usr/bin/env python3
"""Deterministic, design-first inference for CSV or read-only SQLite sources.

Version 2 freezes hypotheses, claim context, sensitivity analyses, and multiplicity
families before testing. Diagnostics inform interpretation only: they never select
or replace a test. See assets/analysis-spec.example.json.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import scipy
from scipy import stats

VERSION = "2.0.0"
METHODS = {
    "welch_t", "student_t", "mann_whitney", "paired_t", "wilcoxon",
    "anova", "welch_anova", "kruskal", "friedman",
}
CORRECTIONS = {"none", "holm", "bonferroni", "bh"}
ALLOCATIONS = {"randomized", "observational", "quasi_experimental", "unknown"}
INTENTS = {"confirmatory", "exploratory", "sensitivity"}
GENERATED = {
    "result.json", "report.md", "analysis_sample.csv", "excluded_rows.csv", "audit.json",
    "analysis_plan.json", "analysis_log.json", "diagnostics.csv", "claim_lint.json",
    "analysis_spec.json", "analysis.py",
}
DIAGNOSTIC_COLUMNS = [
    "analysis_id", "role", "parent_analysis_id", "method", "status", "analysis_n",
    "residual_n", "shapiro_statistic", "shapiro_p", "brown_forsythe_statistic",
    "brown_forsythe_p", "tie_group_count", "tied_observation_count", "missing_proportion",
    "missing_over_5pct", "complete_blocks", "incomplete_blocks_excluded", "influence_units",
    "influence_min", "influence_max", "influence_max_absolute_change", "qq_plot",
    "boxplot", "warnings_json",
]


class AnalysisError(Exception):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean(value):
    """Convert numpy/pandas values to strict JSON values; non-finite numbers become null."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if not math.isfinite(float(value)):
            return None
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fmt(x) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "not estimable"
    if isinstance(x, (float, np.floating)):
        return format(float(x), ".12g")
    return str(x)


def reject_json_constant(value):
    raise ValueError(f"Non-standard JSON numeric constant: {value}")


def load_spec(path: Path) -> dict:
    try:
        spec = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_json_constant)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as e:
        raise AnalysisError(f"Cannot read valid strict UTF-8 JSON spec: {e}") from e
    if not isinstance(spec, dict):
        raise AnalysisError("Spec must be a JSON object")
    if spec.get("analyses") is None:
        spec["analyses"] = [{k: v for k, v in spec.items() if k not in {"correction", "bootstrap", "seed"}}]
    if not isinstance(spec["analyses"], list) or not spec["analyses"]:
        raise AnalysisError("analyses must be a non-empty list")
    correction = spec.get("correction", "none")
    if correction not in CORRECTIONS:
        raise AnalysisError(f"correction must be one of {sorted(CORRECTIONS)}")
    ids = [a.get("id") if isinstance(a, dict) else None for a in spec["analyses"]]
    if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise AnalysisError("Every analysis needs a unique non-empty string id")
    spec.setdefault("missing_tokens", ["", "NA", "ND", "<LOD"])
    tokens = spec["missing_tokens"]
    if not isinstance(tokens, list) or any(not isinstance(x, str) for x in tokens):
        raise AnalysisError("missing_tokens must be an array of literal strings")
    if len(set(tokens)) != len(tokens):
        raise AnalysisError("missing_tokens must not contain duplicates")
    if "diagnostic_plots" in spec and not isinstance(spec["diagnostic_plots"], bool):
        raise AnalysisError("diagnostic_plots must be boolean")
    return spec


def load_data(path: Path, spec: dict):
    if not path.is_file():
        raise AnalysisError(f"Input does not exist or is not a file: {path}")
    lineage = {"input_path": str(path.resolve()), "input_bytes": path.stat().st_size, "input_sha256": sha256(path)}
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
            lineage.update({"source_type": "csv", "query": None})
        elif suffix in {".sqlite", ".sqlite3", ".db"}:
            uri = "file:" + quote(str(path.resolve()), safe="/") + "?mode=ro"
            con = sqlite3.connect(uri, uri=True)
            try:
                query = spec.get("query")
                table = spec.get("table")
                if bool(query) == bool(table):
                    raise AnalysisError("SQLite requires exactly one of query or table")
                if table:
                    if not isinstance(table, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
                        raise AnalysisError("table must be a simple SQL identifier")
                    query = f'SELECT * FROM "{table}"'
                if not isinstance(query, str) or not re.match(r"^\s*(SELECT|WITH)\b", query, re.I):
                    raise AnalysisError("Only a SELECT or WITH query is accepted")
                lineage.update({"source_type": "sqlite_read_only", "query": query, "table": table})
                df = pd.read_sql_query(query, con)
            finally:
                con.close()
        else:
            raise AnalysisError("Input extension must be .csv, .sqlite, .sqlite3, or .db")
    except AnalysisError:
        raise
    except (pd.errors.ParserError, UnicodeError, sqlite3.Error, OSError, ValueError) as e:
        raise AnalysisError(f"Source read/query failed; no inference was performed: {type(e).__name__}: {e}") from e
    if df.empty:
        raise AnalysisError("Source returned zero rows")
    if df.columns.duplicated().any():
        raise AnalysisError("Source has duplicate column names")
    df = df.copy()
    df.insert(0, "source_row", np.arange(1, len(df) + 1))
    lineage["returned_rows"] = len(df)
    lineage["returned_columns"] = [c for c in df.columns if c != "source_row"]
    lineage["missing_tokens"] = list(spec["missing_tokens"])
    lineage["csv_na_policy"] = "keep_default_na=False, na_filter=False; only declared literal tokens are missing"
    return df, lineage


def declared_missing(series: pd.Series, tokens: list[str]) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise TypeError("declared_missing expects a Series")
    text = series.astype("string")
    stripped = text.str.strip()
    return series.isna() | stripped.isin(tokens)


def numeric_column(df: pd.DataFrame, name: str, missing_tokens: list[str]) -> pd.Series:
    if name not in df:
        raise AnalysisError(f"Required field is absent: {name}")
    original = df[name]
    missing = declared_missing(original, missing_tokens)
    converted = pd.to_numeric(original.mask(missing), errors="coerce")
    bad = ~missing & converted.isna()
    if bad.any():
        examples = df.loc[bad, ["source_row", name]].head(5).to_dict("records")
        raise AnalysisError(f"Outcome {name!r} contains non-numeric, non-missing values; examples: {examples}")
    return converted.astype(float)


def iqr_outliers(values: np.ndarray):
    if len(values) < 4:
        return {"count": 0, "lower_fence": None, "upper_fence": None, "note": "IQR flags not computed for n < 4"}
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {"count": int(np.sum((values < lo) | (values > hi))), "lower_fence": float(lo), "upper_fence": float(hi),
            "note": "Screening flag only; observations remain in the analysis"}


def describe(values: np.ndarray, unit: str):
    values = np.asarray(values, dtype=float)
    ans = {"n": int(len(values)), "unit": unit}
    if not len(values):
        return ans
    ans.update({
        "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "median": float(np.median(values)), "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)), "min": float(np.min(values)), "max": float(np.max(values)),
        "iqr_outliers": iqr_outliers(values),
    })
    return ans


def normal_cdf_interval(estimate, se, alpha):
    if not np.isfinite(estimate) or not np.isfinite(se):
        return None
    z = stats.norm.ppf(1 - alpha / 2)
    return [float(estimate - z * se), float(estimate + z * se)]


def bootstrap_effect(groups, effect_func, paired, seed, reps, alpha):
    if reps <= 0:
        return None, "not requested"
    rng = np.random.default_rng(seed)
    estimates = []
    try:
        if paired:
            a = np.asarray(groups[0], float)
            b = np.asarray(groups[1], float) if len(groups) > 1 else None
            for _ in range(reps):
                idx = rng.integers(0, len(a), len(a))
                val = effect_func(a[idx], b[idx])
                if np.isfinite(val):
                    estimates.append(float(val))
        else:
            arrays = [np.asarray(g, float) for g in groups]
            for _ in range(reps):
                resampled = [g[rng.integers(0, len(g), len(g))] for g in arrays]
                val = effect_func(*resampled)
                if np.isfinite(val):
                    estimates.append(float(val))
    except (ValueError, FloatingPointError, ZeroDivisionError):
        pass
    if len(estimates) < max(20, reps // 2):
        return None, f"not estimable: only {len(estimates)} finite bootstrap replicates"
    lo, hi = np.percentile(estimates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(lo), float(hi)], f"percentile bootstrap, {reps} resamples, seed={seed}, {len(estimates)} finite"


def hedges_g(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sp2 = ((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2)
    if sp2 == 0:
        return 0.0 if np.mean(a) == np.mean(b) else float("nan")
    d = (np.mean(a) - np.mean(b)) / math.sqrt(sp2)
    return float((1 - 3 / (4 * (na + nb) - 9)) * d)


def eta_squared(groups):
    all_values = np.concatenate(groups)
    total = np.sum((all_values - np.mean(all_values)) ** 2)
    if total == 0:
        return 0.0
    return float(sum(len(g) * (np.mean(g) - np.mean(all_values)) ** 2 for g in groups) / total)


def epsilon_squared(groups):
    all_values = np.concatenate(groups)
    if np.all(all_values == all_values[0]):
        return 0.0
    h = stats.kruskal(*groups).statistic
    return float(max(0.0, (h - len(groups) + 1) / (len(all_values) - len(groups))))


def kendall_w(matrix):
    stat = stats.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])
    return float(stat.statistic / (matrix.shape[0] * (matrix.shape[1] - 1)))


def rank_biserial_independent(a, b):
    u = stats.mannwhitneyu(a, b, alternative="two-sided", method="auto").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def rank_biserial_paired(differences):
    d = np.asarray(differences, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    wp, wm = np.sum(ranks[d > 0]), np.sum(ranks[d < 0])
    return float((wp - wm) / (wp + wm))


def expected_design(method: str) -> str:
    if method in {"paired_t", "wilcoxon"}:
        return "paired"
    if method == "friedman":
        return "repeated"
    return "independent"


def validate_analysis(analysis: dict) -> None:
    aid = analysis.get("id", "unknown")
    required = ["estimand", "outcome", "group", "design", "method", "null_hypothesis", "alternative_hypothesis"]
    missing = [k for k in required if not isinstance(analysis.get(k), str) or not analysis.get(k).strip()]
    if missing:
        raise AnalysisError(f"Analysis {aid}: missing or non-string prespecified fields {missing}")
    method, design = analysis["method"], analysis["design"]
    if method not in METHODS:
        raise AnalysisError(f"Analysis {aid}: unsupported method {method!r}")
    if design != expected_design(method):
        raise AnalysisError(f"Analysis {aid}: method {method} requires design={expected_design(method)}, not {design}")
    if design == "independent":
        justification = analysis.get("row_independence_justification")
        if not analysis.get("unit") and (not isinstance(justification, str) or not justification.strip()):
            raise AnalysisError(f"Analysis {aid}: independent design requires a non-repeating unit or nonempty row_independence_justification")
    else:
        if not isinstance(analysis.get("pair"), str) or not analysis.get("pair").strip():
            raise AnalysisError(f"Analysis {aid}: paired/repeated designs require pair (independent block/subject id)")
    context = analysis.get("claim_context")
    if not isinstance(context, dict):
        raise AnalysisError(f"Analysis {aid}: claim_context must be an object")
    if context["allocation"] not in ALLOCATIONS:
        raise AnalysisError(f"Analysis {aid}: invalid claim_context.allocation")
    if context["analysis_intent"] not in INTENTS:
        raise AnalysisError(f"Analysis {aid}: invalid claim_context.analysis_intent")
    if not isinstance(context["adequately_powered"], bool):
        raise AnalysisError(f"Analysis {aid}: claim_context.adequately_powered must be boolean")
    alternative = analysis.get("alternative", "two-sided")
    if alternative not in {"two-sided", "less", "greater"}:
        raise AnalysisError(f"Analysis {aid}: invalid alternative")
    if method in {"anova", "welch_anova", "kruskal", "friedman"} and alternative != "two-sided":
        raise AnalysisError(f"Analysis {aid}: omnibus methods support only two-sided")
    alpha = float(analysis.get("alpha", 0.05))
    if not 0 < alpha < 1:
        raise AnalysisError(f"Analysis {aid}: alpha must be between 0 and 1")
    family = analysis.get("family", "default")
    if not isinstance(family, str) or not family:
        raise AnalysisError(f"Analysis {aid}: family must be a nonempty string")


def resolve_analysis(analysis: dict, defaults: dict) -> dict:
    resolved = copy.deepcopy(analysis)
    context = resolved.get("claim_context", {})
    if not isinstance(context, dict):
        raise AnalysisError(f"Analysis {resolved.get('id')}: claim_context must be an object")
    resolved["claim_context"] = {
        "allocation": context.get("allocation", "unknown"),
        "analysis_intent": context.get("analysis_intent", "exploratory"),
        "adequately_powered": context.get("adequately_powered", False),
    }
    resolved.setdefault("alpha", defaults["alpha"])
    resolved.setdefault("role", "primary")
    resolved.setdefault("parent_analysis_id", None)
    resolved.setdefault("family", "default")
    validate_analysis(resolved)
    return resolved


def build_execution_plan(spec: dict, defaults: dict) -> dict:
    primaries, fallbacks = [], {}
    used_ids = set()
    for raw in spec["analyses"]:
        if not isinstance(raw, dict):
            raise AnalysisError("Every analysis must be an object")
        primary = resolve_analysis(raw, defaults)
        primary["role"], primary["parent_analysis_id"] = "primary", None
        if primary["family"].startswith("sensitivity::"):
            raise AnalysisError(f"Analysis {primary['id']}: family IDs beginning 'sensitivity::' are reserved for isolated fallback families")
        aid = primary["id"]
        if aid in used_ids:
            raise AnalysisError(f"Duplicate execution id: {aid}")
        used_ids.add(aid)
        fallback_spec = raw.get("fallback")
        if fallback_spec is not None:
            if not isinstance(fallback_spec, dict):
                raise AnalysisError(f"Analysis {aid}: fallback must be an object")
            unknown = set(fallback_spec) - {"method", "estimand", "null_hypothesis", "alternative_hypothesis"}
            if unknown:
                raise AnalysisError(f"Analysis {aid}: fallback may override only method/estimand/hypotheses, not {sorted(unknown)}")
            if not isinstance(fallback_spec.get("method"), str) or not fallback_spec.get("method"):
                raise AnalysisError(f"Analysis {aid}: fallback requires method")
            if not isinstance(fallback_spec.get("estimand"), str) or not fallback_spec["estimand"].strip():
                raise AnalysisError(f"Analysis {aid}: fallback requires a nonempty estimand because it may differ")
            fallback = copy.deepcopy(primary)
            fallback.pop("fallback", None)
            fallback.update(fallback_spec)
            fallback.update({
                "id": f"{aid}__sensitivity", "role": "sensitivity", "parent_analysis_id": aid,
                "family": f"sensitivity::{aid}", "analysis_intent_note": "Predeclared sensitivity; not a replacement for the primary",
            })
            # A sensitivity claim remains explicitly sensitivity even when the primary is confirmatory.
            fallback["claim_context"]["analysis_intent"] = "sensitivity"
            validate_analysis(fallback)
            if fallback["design"] != primary["design"] or fallback["outcome"] != primary["outcome"] or fallback["group"] != primary["group"]:
                raise AnalysisError(f"Analysis {aid}: fallback is incompatible with the primary outcome/group/design")
            if fallback["id"] in used_ids:
                raise AnalysisError(f"Duplicate execution id: {fallback['id']}")
            used_ids.add(fallback["id"])
            fallbacks[aid] = fallback
        primaries.append(primary)
    execution = []
    for primary in primaries:
        execution.append(primary)
        if primary["id"] in fallbacks:
            execution.append(fallbacks[primary["id"]])
    families = {}
    correction = spec.get("correction", "none")
    for analysis in execution:
        fid = analysis["family"]
        method = "none" if analysis["role"] == "sensitivity" else correction
        if fid in families and families[fid]["method"] != method:
            raise AnalysisError(f"Family {fid!r} mixes primary and sensitivity correction policies")
        family = families.setdefault(fid, {
            "family_id": fid, "method": method, "planned_ids": [], "successful_ids": [], "failed_ids": [],
            "scope": "predeclared sensitivity only" if analysis["role"] == "sensitivity" else "primary analyses only",
        })
        family["planned_ids"].append(analysis["id"])
    return {
        "schema_version": "2.0", "script_version": VERSION, "frozen_before_execution": True,
        "diagnostic_test_switching": False, "primary_correction": correction,
        "analyses": execution, "families": list(families.values()),
        "policy": "Primary and fallback IDs, estimands, hypotheses, and families are frozen before any test; fallback p-values never enter primary families.",
    }


def adjust_family(results, method, planned_ids, failed_ids):
    """Adjust without redefining a planned family as only its successful members."""
    valid = [r for r in results if r.get("p_value") is not None and np.isfinite(r["p_value"])]
    planned_size = len(planned_ids)
    if not valid:
        return {"method": method, "adjusted_p_status": "unavailable_no_successful_p_values", "error": None}
    raw = np.array([r["p_value"] for r in valid], float)
    mixed = bool(failed_ids)
    error = None
    status = "adjusted_using_planned_family"
    if method == "none":
        adjusted = raw.copy()
    elif method == "bonferroni":
        adjusted = np.minimum(raw * planned_size, 1)
        if mixed:
            status = "adjusted_conservatively_using_planned_family_size_with_failed_members"
    elif method in {"holm", "bh"} and mixed:
        adjusted = np.full(len(valid), np.nan)
        status = "suppressed_undefined_with_failed_planned_members"
        error = {"method": method, "code": "multiplicity_undefined_for_incomplete_planned_family",
                 "planned_ids": planned_ids, "failed_ids": failed_ids,
                 "error": f"{method} adjusted p-values are undefined when planned family members have no p-value; adjusted values suppressed rather than shrinking m={planned_size} to {len(valid)}"}
    elif method == "holm":
        adjusted = np.empty(len(valid))
        order = np.argsort(raw)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (planned_size - rank) * raw[idx]))
            adjusted[idx] = running
    elif method == "bh":
        adjusted = np.empty(len(valid))
        order = np.argsort(raw)[::-1]
        running = 1.0
        for reverse_rank, idx in enumerate(order):
            rank = planned_size - reverse_rank
            running = min(running, raw[idx] * planned_size / rank)
            adjusted[idx] = min(1.0, running)
    else:
        raise AnalysisError(f"Unsupported correction {method}")
    for r, p in zip(valid, adjusted):
        r["p_adjusted"] = float(p) if np.isfinite(p) else None
        r["multiplicity"] = {"method": method, "family_size": planned_size,
                             "planned_family_size": planned_size,
                             "successful_count": len(valid), "failed_count": len(failed_ids),
                             "failed_ids": failed_ids, "adjusted_p_status": status,
                             "scope": "all analyses planned with this family id before execution"}
    return {"method": method, "adjusted_p_status": status, "error": error}


def effect_point(method, groups, matrix=None, differences=None):
    if method in {"welch_t", "student_t"}:
        return hedges_g(groups[0], groups[1])
    if method == "mann_whitney":
        return rank_biserial_independent(groups[0], groups[1])
    if method == "paired_t":
        sd = np.std(differences, ddof=1)
        return float(np.mean(differences) / sd) if sd > 0 else float("nan")
    if method == "wilcoxon":
        return rank_biserial_paired(differences)
    if method in {"anova", "welch_anova"}:
        return eta_squared(groups)
    if method == "kruskal":
        return epsilon_squared(groups)
    if method == "friedman":
        return kendall_w(matrix)
    return float("nan")


def influence_summary(analysis, sample, groups, matrix, differences, order, baseline, effect_name):
    """Leave one independent unit/block out only for a sensitivity summary."""
    method = analysis["method"]
    if analysis["design"] == "independent":
        unit = analysis.get("unit") or "source_row"
        identifiers = list(pd.unique(sample[unit]))
        estimates, skipped = [], 0
        for identifier in identifiers:
            keep = sample[unit] != identifier
            reduced = [sample.loc[keep & (sample[analysis["group"]] == g), "_outcome"].to_numpy(float) for g in order]
            try:
                if any(len(g) == 0 for g in reduced):
                    skipped += 1
                    continue
                estimate = effect_point(method, reduced)
                if np.isfinite(estimate):
                    estimates.append((str(identifier), float(estimate)))
                else:
                    skipped += 1
            except (ValueError, FloatingPointError, ZeroDivisionError):
                skipped += 1
        complete_blocks = None
    else:
        pair = analysis["pair"]
        identifiers = list(sample.attrs.get("complete_unit_order", pd.unique(sample[pair])))
        estimates, skipped = [], 0
        for index, identifier in enumerate(identifiers):
            reduced_matrix = np.delete(matrix, index, axis=0)
            if reduced_matrix.shape[0] < 1:
                skipped += 1
                continue
            reduced_groups = [reduced_matrix[:, j] for j in range(reduced_matrix.shape[1])]
            reduced_differences = reduced_matrix[:, 1] - reduced_matrix[:, 0] if reduced_matrix.shape[1] == 2 else None
            try:
                estimate = effect_point(method, reduced_groups, reduced_matrix, reduced_differences)
                if np.isfinite(estimate):
                    estimates.append((str(identifier), float(estimate)))
                else:
                    skipped += 1
            except (ValueError, FloatingPointError, ZeroDivisionError):
                skipped += 1
        complete_blocks = len(identifiers)
    summary = {
        "kind": "leave-one-independent-unit-out effect-size sensitivity",
        "effect_name": effect_name, "baseline_estimate": baseline,
        "independent_units": len(identifiers), "successful_omissions": len(estimates), "skipped_omissions": skipped,
        "primary_observations_unchanged": True, "complete_blocks": complete_blocks,
    }
    if not estimates or baseline is None or not np.isfinite(baseline):
        summary.update({"status": "unavailable", "minimum": None, "maximum": None,
                        "maximum_absolute_change": None, "most_influential_unit": None})
        return summary
    values = np.array([v for _, v in estimates], float)
    changes = np.abs(values - baseline)
    most = int(np.argmax(changes))
    summary.update({
        "status": "computed", "minimum": float(np.min(values)), "maximum": float(np.max(values)),
        "maximum_absolute_change": float(np.max(changes)), "most_influential_unit": estimates[most][0],
        "estimates": [{"unit": unit, "estimate": value} for unit, value in estimates],
    })
    return summary


def compute_diagnostics(analysis, raw_df, sample, groups, matrix, differences, order,
                        missing_masks, incomplete_blocks, baseline, effect_name, warnings):
    method, design = analysis["method"], analysis["design"]
    diagnostics = {
        "diagnostic_p_values_used_for_test_selection": False,
        "residual_definition": None, "residuals": [], "shapiro_wilk": {"status": "not_applicable"},
        "brown_forsythe": {"status": "not_applicable"}, "ties": {"applicable": method in {"mann_whitney", "wilcoxon", "kruskal", "friedman"}},
    }
    residuals = None
    if method in {"welch_t", "student_t", "anova", "welch_anova"}:
        residuals = np.concatenate([g - np.mean(g) for g in groups])
        diagnostics["residual_definition"] = "outcome minus its analysis-group mean"
    elif method == "paired_t":
        residuals = np.asarray(differences, float)
        diagnostics["residual_definition"] = "complete-pair differences (second listed group minus first)"
    if residuals is not None:
        diagnostics["residuals"] = [float(x) for x in residuals]
        if len(residuals) >= 3:
            test = stats.shapiro(residuals)
            diagnostics["shapiro_wilk"] = {"status": "computed", "n": len(residuals), "statistic": float(test.statistic), "p_value": float(test.pvalue)}
        else:
            diagnostics["shapiro_wilk"] = {"status": "not_computed_n_less_than_3", "n": len(residuals), "statistic": None, "p_value": None}
            warnings.append("Shapiro-Wilk requires at least three residuals/differences; normality was not assessed.")
    if design == "independent":
        if all(len(g) >= 2 for g in groups):
            test = stats.levene(*groups, center="median")
            diagnostics["brown_forsythe"] = {
                "status": "computed" if np.isfinite(test.statistic) and np.isfinite(test.pvalue) else "undefined",
                "center": "median", "statistic": float(test.statistic), "p_value": float(test.pvalue),
                "n_by_group": [len(g) for g in groups],
            }
        else:
            diagnostics["brown_forsythe"] = {"status": "not_computed_group_n_less_than_2", "center": "median", "statistic": None, "p_value": None}
    if diagnostics["ties"]["applicable"]:
        values = np.concatenate(groups) if matrix is None else matrix.ravel()
        _, counts = np.unique(values, return_counts=True)
        by_group = {}
        for label, values_g in zip(order, groups):
            _, counts_g = np.unique(values_g, return_counts=True)
            by_group[str(label)] = {"tie_groups": int(np.sum(counts_g > 1)), "tied_observations": int(np.sum(counts_g - 1))}
        diagnostics["ties"].update({
            "tie_groups": int(np.sum(counts > 1)), "tied_observations": int(np.sum(counts - 1)), "by_group": by_group,
            "zero_paired_differences": int(np.sum(differences == 0)) if method == "wilcoxon" else None,
        })
        if np.any(counts > 1):
            warnings.append("Ties are present; rank-statistic handling and any asymptotic p-value tie correction require attention.")
    sizes = [len(g) for g in groups]
    small = bool(sizes and min(sizes) < 10)
    diagnostics["small_n"] = {"minimum_group_or_condition_n": min(sizes) if sizes else 0, "small_n_threshold": 10, "flag": small}
    if small:
        warnings.append("At least one group/condition has n < 10; estimates, diagnostics, and p-values are small-sample sensitive.")
    missing_counts = {name: int(mask.sum()) for name, mask in missing_masks.items()}
    missing_any = pd.Series(False, index=raw_df.index)
    for mask in missing_masks.values():
        missing_any = missing_any | mask
    missing_n = int(missing_any.sum())
    proportion = missing_n / len(raw_df)
    diagnostics["missingness"] = {
        "source_rows": len(raw_df), "rows_with_missing_required_field": missing_n,
        "proportion": float(proportion), "by_field_missing_counts": missing_counts,
        "incomplete_blocks_excluded_separately": len(incomplete_blocks),
        "policy": "Only declared tokens/source nulls count as missing; incomplete-block exclusions are reported separately.",
    }
    if proportion > 0.05:
        diagnostics["missingness"]["sensitivity_warning"] = True
        warnings.append(f"Missing required fields affect {proportion:.1%} of source rows (>5%); missingness sensitivity and selection into complete cases require attention.")
    else:
        diagnostics["missingness"]["sensitivity_warning"] = False
    if design == "independent":
        unit = analysis.get("unit")
        diagnostics["design_check"] = {
            "status": "pass", "design": design,
            "unit_field": unit or "source_row",
            "independent_unit_count": int(sample[unit or "source_row"].nunique()),
            "basis": "observed non-repeating unit" if unit else "prespecified row-independence justification",
        }
    else:
        diagnostics["design_check"] = {
            "status": "pass", "design": design, "pair_field": analysis["pair"],
            "complete_blocks": int(matrix.shape[0]), "incomplete_blocks_excluded": len(incomplete_blocks),
            "one_row_per_complete_block_condition": True,
        }
    diagnostics["influence"] = influence_summary(analysis, sample, groups, matrix, differences, order, baseline, effect_name)
    diagnostics["assumptions_recorded"] = True
    return diagnostics


def run_analysis(df, spec, analysis, defaults):
    aid = analysis["id"]
    validate_analysis(analysis)
    outcome, group_col = analysis["outcome"], analysis["group"]
    design, method = analysis["design"], analysis["method"]
    for field in [outcome, group_col]:
        if field not in df:
            raise AnalysisError(f"Analysis {aid}: required field is absent: {field}")
    unit_label = analysis.get("unit_label", "not supplied")
    alpha = float(analysis.get("alpha", defaults.get("alpha", 0.05)))
    alternative = analysis.get("alternative", "two-sided")
    work = df.copy()
    missing_tokens = defaults["missing_tokens"]
    work["_outcome"] = numeric_column(work, outcome, missing_tokens)
    exclusion_reasons = []
    missing_outcome = work["_outcome"].isna()
    missing_group = declared_missing(work[group_col], missing_tokens)
    pair_col = analysis.get("pair") if design in {"paired", "repeated"} else None
    if pair_col and pair_col not in work:
        raise AnalysisError(f"Analysis {aid}: required pair field is absent: {pair_col}")
    missing_pair = declared_missing(work[pair_col], missing_tokens) if pair_col else pd.Series(False, index=work.index)
    missing_masks = {"outcome": missing_outcome, "group": missing_group}
    if pair_col:
        missing_masks["pair"] = missing_pair
    unit = analysis.get("unit")
    if design == "independent" and unit:
        if unit not in work:
            raise AnalysisError(f"Analysis {aid}: independent sampling unit field is absent: {unit}")
        missing_masks["unit"] = declared_missing(work[unit], missing_tokens)
        if missing_masks["unit"].any():
            raise AnalysisError(f"Analysis {aid}: independent unit {unit!r} has missing identifiers; non-repeating units cannot be verified")
    keep = ~(missing_outcome | missing_group | missing_pair)
    excluded = work.loc[~keep].copy()
    for idx, row in excluded.iterrows():
        reasons = []
        if missing_outcome.loc[idx]: reasons.append("missing outcome")
        if missing_group.loc[idx]: reasons.append("missing group")
        if pair_col and missing_pair.loc[idx]: reasons.append("missing pair/block")
        raw_record = {str(k): clean(v) for k, v in row.drop(labels=["_outcome"]).items()}
        exclusion_reasons.append({"source_row": int(row.source_row), "analysis_id": aid,
                                  "outcome_raw": clean(row[outcome]), "group_raw": clean(row[group_col]),
                                  "pair_raw": clean(row[pair_col]) if pair_col else None,
                                  "reasons": "; ".join(reasons),
                                  "raw_record_json": json.dumps(raw_record, ensure_ascii=False, sort_keys=True)})
    work = work.loc[keep].copy()
    if work.empty:
        raise AnalysisError(f"Analysis {aid}: no complete outcome/group/pair rows")
    observed = list(pd.unique(work[group_col]))
    requested_order = analysis.get("group_order")
    if requested_order:
        if not isinstance(requested_order, list) or len(set(requested_order)) != len(requested_order):
            raise AnalysisError(f"Analysis {aid}: group_order must contain unique labels")
        absent = [g for g in requested_order if g not in observed]
        extra = [g for g in observed if g not in requested_order]
        if absent or extra:
            raise AnalysisError(f"Analysis {aid}: group_order mismatch; absent={absent}, unlisted={extra}")
        order = requested_order
    else:
        order = sorted(observed, key=lambda x: str(x))
    if len(order) < 2:
        raise AnalysisError(f"Analysis {aid}: requires at least two observed groups; found {order}")
    if method in {"paired_t", "wilcoxon"} and len(order) != 2:
        raise AnalysisError(f"Analysis {aid}: paired two-group method requires exactly two groups")
    if method in {"anova", "welch_anova", "kruskal", "friedman"} and len(order) < 3:
        raise AnalysisError(f"Analysis {aid}: multi-group method requires at least three groups")
    warnings = []
    if design == "independent" and unit:
        duplicated = work[unit].duplicated(keep=False) & work[unit].notna()
        if duplicated.any():
            examples = work.loc[duplicated, unit].astype(str).head(5).tolist()
            raise AnalysisError(f"Analysis {aid}: unit {unit!r} repeats across analysis rows; independent-unit assumption violated: {examples}")
    elif design == "independent":
        warnings.append("Row independence is based on the supplied justification, not verified from a sampling-unit identifier.")
    sample = work.copy()
    sample["analysis_id"] = aid
    sample["analysis_group"] = sample[group_col].astype(str)
    sample["analysis_group_raw"] = sample[group_col]
    sample["analysis_outcome"] = sample["_outcome"]
    sample["analysis_outcome_raw"] = sample[outcome]
    groups = [sample.loc[sample[group_col] == g, "_outcome"].to_numpy(float) for g in order]
    descriptives = {str(g): describe(v, unit_label) for g, v in zip(order, groups)}
    contrast, matrix, differences = None, None, None
    incomplete_blocks = []
    if design in {"paired", "repeated"}:
        counts = sample.groupby([pair_col, group_col], dropna=False).size()
        bad_counts = counts[counts != 1]
        if len(bad_counts):
            raise AnalysisError(f"Analysis {aid}: duplicate block/group rows (expected one per combination): {bad_counts.head(5).to_dict()}")
        wide = sample.pivot(index=pair_col, columns=group_col, values="_outcome")
        complete = wide[order].notna().all(axis=1)
        incomplete_blocks = wide.index[~complete].tolist()
        if incomplete_blocks:
            rows = sample[sample[pair_col].isin(incomplete_blocks)]
            for _, row in rows.iterrows():
                raw_record = {str(k): clean(v) for k, v in row.drop(labels=["_outcome"]).items()}
                exclusion_reasons.append({"source_row": int(row.source_row), "analysis_id": aid,
                                          "outcome_raw": clean(row[outcome]), "group_raw": clean(row[group_col]),
                                          "pair_raw": clean(row[pair_col]),
                                          "reasons": "incomplete paired/repeated block",
                                          "raw_record_json": json.dumps(raw_record, ensure_ascii=False, sort_keys=True)})
            warnings.append(f"Excluded {len(incomplete_blocks)} incomplete blocks; see excluded_rows.csv")
        sample = sample[sample[pair_col].isin(wide.index[complete])].copy()
        wide = wide.loc[complete, order]
        sample.attrs["complete_unit_order"] = wide.index.tolist()
        if wide.empty:
            raise AnalysisError(f"Analysis {aid}: no complete blocks")
        matrix = wide.to_numpy(float)
        groups = [matrix[:, j] for j in range(len(order))]
        descriptives = {str(g): describe(matrix[:, j], unit_label) for j, g in enumerate(order)}
        contrast = f"{order[1]} - {order[0]}" if len(order) == 2 else None
        differences = matrix[:, 1] - matrix[:, 0] if len(order) == 2 else None
    else:
        contrast = f"{order[0]} - {order[1]}" if len(order) == 2 else None
    assumptions = [
        "The prespecified design, outcome, estimand, hypotheses, and method govern the analysis.",
        "Diagnostic p-values do not select or replace the test.",
    ]
    if design == "independent":
        assumptions.append("Independent units: " + (f"verified as non-repeating in {unit!r} for analyzed rows." if unit else analysis["row_independence_justification"]))
    else:
        assumptions.append(f"Independent {pair_col!r} blocks; one observation per condition in each complete block.")
    if method == "student_t":
        assumptions.append("Student t additionally assumes equal population variances and approximately normal residuals.")
    elif method in {"welch_t", "welch_anova"}:
        assumptions.append("Welch procedure accommodates unequal variances; residual/difference shape remains relevant to interpretation.")
    elif method in {"anova", "paired_t"}:
        assumptions.append("Parametric interpretation uses approximately normal residuals/differences and the stated design.")
    else:
        assumptions.append("Rank-based inference concerns its explicitly stated estimand and uses SciPy's recorded tie/exact/asymptotic handling.")
    result = {
        "id": aid, "role": analysis["role"], "parent_analysis_id": analysis.get("parent_analysis_id"),
        "estimand": analysis["estimand"], "null_hypothesis": analysis["null_hypothesis"],
        "alternative_hypothesis": analysis["alternative_hypothesis"], "claim_context": analysis["claim_context"],
        "outcome": outcome, "predictor": group_col, "design": design,
        "sampling_unit": unit or pair_col or "row (justified independent)", "pair_block": pair_col,
        "group_order": [str(g) for g in order], "contrast": contrast, "method": method,
        "alternative": alternative, "alpha": alpha, "unit": unit_label,
        "analysis_n": int(len(sample)), "complete_blocks": int(matrix.shape[0]) if matrix is not None else None,
        "descriptives": descriptives, "warnings": warnings, "assumptions": assumptions,
        "decision_rule": "Use adjusted p when a multiplicity family is declared; p >= alpha is not evidence of equivalence.",
    }
    # Diagnostics and influence are computed before the test-statistic branch.
    # Their p-values are evidence for interpretation, never a test-selection rule.
    baseline = effect_point(method, groups, matrix, differences)
    effect_name = {
        "welch_t": "Hedges g", "student_t": "Hedges g",
        "mann_whitney": "rank-biserial correlation", "paired_t": "Cohen dz",
        "wilcoxon": "matched rank-biserial correlation", "anova": "eta squared",
        "welch_anova": "eta squared", "kruskal": "epsilon squared", "friedman": "Kendall W",
    }[method]
    diagnostics = compute_diagnostics(analysis, df, sample, groups, matrix, differences, order,
                                      missing_masks, incomplete_blocks, baseline, effect_name, warnings)
    # Numerical branches intentionally retain the v1 definitions and SciPy calls.
    if method in {"welch_t", "student_t"}:
        a, b = groups
        if len(a) < 2 or len(b) < 2:
            raise AnalysisError(f"Analysis {aid}: t-test needs n >= 2 in each group")
        equal_var = method == "student_t"
        test = stats.ttest_ind(a, b, equal_var=equal_var, alternative=alternative)
        va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
        if equal_var and va + vb == 0:
            raise AnalysisError(f"Analysis {aid}: zero pooled variance; t statistic and CI are undefined")
        if not equal_var and va + vb == 0:
            raise AnalysisError(f"Analysis {aid}: zero variance in both groups; t statistic and CI are undefined")
        se = math.sqrt(va / len(a) + vb / len(b))
        estimate = float(np.mean(a) - np.mean(b))
        dfree = len(a) + len(b) - 2 if equal_var else (va / len(a) + vb / len(b)) ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
        tcrit = stats.t.ppf(1 - alpha / 2, dfree)
        ci = [float(estimate - tcrit * se), float(estimate + tcrit * se)] if alternative == "two-sided" else None
        g = hedges_g(a, b)
        gse = math.sqrt((len(a) + len(b)) / (len(a) * len(b)) + g * g / (2 * (len(a) + len(b) - 2))) if np.isfinite(g) else float("nan")
        result.update({"statistic_name": "t", "statistic": float(test.statistic), "df": float(dfree), "p_value": float(test.pvalue),
                       "primary_estimate": {"name": "mean difference", "estimate": estimate, "ci": ci, "ci_method": "two-sided t CI; one-sided alternatives have no two-sided CI"},
                       "effect_size": {"name": "Hedges g", "estimate": g, "ci": normal_cdf_interval(g, gse, alpha), "ci_method": "approximate normal CI using large-sample variance"}})
    elif method == "mann_whitney":
        a, b = groups
        test = stats.mannwhitneyu(a, b, alternative=alternative, method="auto")
        effect = rank_biserial_independent(a, b)
        seed = int(defaults.get("seed", 20261213)) + int(hashlib.sha256(aid.encode()).hexdigest()[:8], 16) % 100000
        ci, ci_method = bootstrap_effect([a, b], rank_biserial_independent, False, seed, int(defaults.get("bootstrap", 2000)), alpha)
        result.update({"statistic_name": "Mann-Whitney U (first group)", "statistic": float(test.statistic), "p_value": float(test.pvalue),
                       "p_method": "scipy auto (exact/asymptotic according to ties and size)",
                       "primary_estimate": {"name": "rank-biserial correlation", "estimate": effect, "ci": ci, "ci_method": ci_method},
                       "effect_size": {"name": "rank-biserial correlation", "estimate": effect, "ci": ci, "ci_method": ci_method}})
    elif method == "paired_t":
        d = differences
        if len(d) < 2:
            raise AnalysisError(f"Analysis {aid}: paired t-test needs at least two complete pairs")
        sd = np.std(d, ddof=1)
        if sd == 0:
            raise AnalysisError(f"Analysis {aid}: zero variance of paired differences; t statistic and CI are undefined")
        test = stats.ttest_rel(groups[1], groups[0], alternative=alternative)
        mean_d = float(np.mean(d))
        se = sd / math.sqrt(len(d))
        tcrit = stats.t.ppf(1 - alpha / 2, len(d) - 1)
        ci = [float(mean_d - tcrit * se), float(mean_d + tcrit * se)] if alternative == "two-sided" else None
        dz = mean_d / sd
        dz_se = math.sqrt(1 / len(d) + dz * dz / (2 * len(d)))
        result.update({"statistic_name": "t", "statistic": float(test.statistic), "df": len(d) - 1, "p_value": float(test.pvalue),
                       "primary_estimate": {"name": "mean paired difference", "estimate": mean_d, "ci": ci, "ci_method": "two-sided paired t CI"},
                       "effect_size": {"name": "Cohen dz", "estimate": float(dz), "ci": normal_cdf_interval(dz, dz_se, alpha), "ci_method": "approximate normal CI"}})
    elif method == "wilcoxon":
        d = differences
        nonzero = d[d != 0]
        effect = rank_biserial_paired(d)
        if not len(nonzero):
            statistic, p = 0.0, 1.0
            warnings.append("All paired differences are zero; signed-rank statistic is degenerate and p is reported as 1.")
        else:
            test = stats.wilcoxon(d, zero_method="wilcox", alternative=alternative, method="auto")
            statistic, p = float(test.statistic), float(test.pvalue)
        seed = int(defaults.get("seed", 20261213)) + int(hashlib.sha256(aid.encode()).hexdigest()[:8], 16) % 100000
        ci, ci_method = bootstrap_effect([np.zeros(len(d)), d], lambda _z, dd: rank_biserial_paired(dd), True, seed, int(defaults.get("bootstrap", 2000)), alpha)
        result.update({"statistic_name": "Wilcoxon signed-rank W", "statistic": statistic, "p_value": p,
                       "p_method": "scipy auto; zero differences omitted by zero_method=wilcox",
                       "primary_estimate": {"name": "matched rank-biserial correlation", "estimate": effect, "ci": ci, "ci_method": ci_method},
                       "effect_size": {"name": "matched rank-biserial correlation", "estimate": effect, "ci": ci, "ci_method": ci_method}})
    elif method in {"anova", "welch_anova"}:
        if any(len(g) < 2 for g in groups):
            raise AnalysisError(f"Analysis {aid}: ANOVA needs n >= 2 in every group")
        if method == "anova":
            test = stats.f_oneway(*groups)
            statistic, p, df1, df2 = float(test.statistic), float(test.pvalue), len(groups) - 1, int(sum(map(len, groups)) - len(groups))
            if np.sum(np.var(np.concatenate(groups))) == 0:
                raise AnalysisError(f"Analysis {aid}: all outcomes are constant; ANOVA is undefined")
            method_note = "ordinary one-way ANOVA; equal population variances assumed"
        else:
            if any(np.var(g, ddof=1) == 0 for g in groups):
                raise AnalysisError(f"Analysis {aid}: Welch ANOVA requires positive within-group variance in every group")
            ns = np.array([len(g) for g in groups], float)
            variances = np.array([np.var(g, ddof=1) for g in groups])
            means = np.array([np.mean(g) for g in groups])
            weights = ns / variances
            sw = weights.sum()
            weighted_mean = np.sum(weights * means) / sw
            k = len(groups)
            term = np.sum((1 - weights / sw) ** 2 / (ns - 1))
            statistic = float((np.sum(weights * (means - weighted_mean) ** 2) / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * term))
            df1 = k - 1
            df2 = float((k ** 2 - 1) / (3 * term))
            p = float(stats.f.sf(statistic, df1, df2))
            method_note = "Welch one-way ANOVA; unequal variances accommodated"
        effect = eta_squared(groups)
        seed = int(defaults.get("seed", 20261213)) + int(hashlib.sha256(aid.encode()).hexdigest()[:8], 16) % 100000
        ci, ci_method = bootstrap_effect(groups, lambda *g: eta_squared(list(g)), False, seed, int(defaults.get("bootstrap", 2000)), alpha)
        result.update({"statistic_name": "F", "statistic": statistic, "df": [df1, df2], "p_value": p, "p_method": method_note,
                       "primary_estimate": {"name": "eta squared", "estimate": effect, "ci": ci, "ci_method": ci_method},
                       "effect_size": {"name": "eta squared", "estimate": effect, "ci": ci, "ci_method": ci_method}})
    elif method == "kruskal":
        all_values = np.concatenate(groups)
        if np.all(all_values == all_values[0]):
            statistic, p = 0.0, 1.0
            warnings.append("All outcomes identical; Kruskal-Wallis H is degenerate and p is reported as 1.")
        else:
            test = stats.kruskal(*groups)
            statistic, p = float(test.statistic), float(test.pvalue)
        effect = epsilon_squared(groups)
        seed = int(defaults.get("seed", 20261213)) + int(hashlib.sha256(aid.encode()).hexdigest()[:8], 16) % 100000
        ci, ci_method = bootstrap_effect(groups, lambda *g: epsilon_squared(list(g)), False, seed, int(defaults.get("bootstrap", 2000)), alpha)
        result.update({"statistic_name": "Kruskal-Wallis H", "statistic": statistic, "df": len(groups) - 1, "p_value": p,
                       "p_method": "chi-square approximation with tie correction via scipy",
                       "primary_estimate": {"name": "epsilon squared", "estimate": effect, "ci": ci, "ci_method": ci_method},
                       "effect_size": {"name": "epsilon squared", "estimate": effect, "ci": ci, "ci_method": ci_method}})
    elif method == "friedman":
        if matrix.shape[0] < 2:
            raise AnalysisError(f"Analysis {aid}: Friedman needs at least two complete blocks")
        try:
            test = stats.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])
        except ValueError as e:
            raise AnalysisError(f"Analysis {aid}: Friedman failed (constant/degenerate blocks): {e}") from e
        if not np.isfinite(test.statistic):
            raise AnalysisError(f"Analysis {aid}: Friedman statistic is undefined (constant/degenerate blocks)")
        effect = kendall_w(matrix)
        seed = int(defaults.get("seed", 20261213)) + int(hashlib.sha256(aid.encode()).hexdigest()[:8], 16) % 100000
        reps = int(defaults.get("bootstrap", 2000))
        rng = np.random.default_rng(seed)
        estimates = []
        for _ in range(reps):
            idx = rng.integers(0, matrix.shape[0], matrix.shape[0])
            try:
                w = kendall_w(matrix[idx])
                if np.isfinite(w): estimates.append(w)
            except ValueError:
                pass
        if len(estimates) >= max(20, reps // 2):
            ci = [float(x) for x in np.percentile(estimates, [100 * alpha / 2, 100 * (1 - alpha / 2)])]
            ci_method = f"block percentile bootstrap, {reps} resamples, seed={seed}"
        else:
            ci, ci_method = None, "not estimable from finite block bootstrap replicates"
        result.update({"statistic_name": "Friedman chi-square", "statistic": float(test.statistic), "df": len(groups) - 1,
                       "p_value": float(test.pvalue), "p_method": "chi-square approximation; complete blocks only",
                       "primary_estimate": {"name": "Kendall W", "estimate": effect, "ci": ci, "ci_method": ci_method},
                       "effect_size": {"name": "Kendall W", "estimate": effect, "ci": ci, "ci_method": ci_method}})
    if result.get("p_value") is not None and not np.isfinite(result["p_value"]):
        raise AnalysisError(f"Analysis {aid}: test produced a non-finite p-value")
    result["diagnostics"] = diagnostics
    result["warnings"] = warnings
    return result, sample, exclusion_reasons


def safe_plot_stem(aid: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", aid).strip("._") or "analysis"
    return stem[:80] + "_" + hashlib.sha256(aid.encode("utf-8")).hexdigest()[:8]


def add_diagnostic_plots(result, sample, out: Path, requested: bool) -> None:
    diagnostics = result["diagnostics"]
    diagnostics["plots"] = {"requested": requested, "status": "not_requested", "qq": None, "boxplot": None}
    if not requested:
        return
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except (ImportError, ModuleNotFoundError) as exc:
        diagnostics["plots"]["status"] = "unavailable_matplotlib"
        result["warnings"].append(f"Diagnostic plots requested but Matplotlib is unavailable ({type(exc).__name__}); no plot was generated.")
        return
    stem = safe_plot_stem(result["id"])
    made = []
    try:
        residuals = diagnostics.get("residuals") or []
        if residuals:
            qq_name = f"{stem}_qq.png"
            fig, ax = plt.subplots(figsize=(6, 5), dpi=120)
            stats.probplot(np.asarray(residuals, float), dist="norm", plot=ax)
            ax.set_title(f"Q-Q residuals/differences: {result['id']}")
            fig.tight_layout()
            fig.savefig(out / qq_name)
            plt.close(fig)
            if (out / qq_name).is_file():
                diagnostics["plots"]["qq"] = qq_name
                made.append("Q-Q")
        box_name = f"{stem}_boxplot.png"
        # String group labels are matched back through the formatted analysis_group column.
        values = [sample.loc[sample["analysis_group"] == str(g), "analysis_outcome"].to_numpy(float) for g in result["group_order"]]
        fig, ax = plt.subplots(figsize=(7, 5), dpi=120)
        try:
            ax.boxplot(values, tick_labels=result["group_order"])
        except TypeError:  # Matplotlib < 3.9
            ax.boxplot(values, labels=result["group_order"])
        ax.set_ylabel(result["outcome"])
        ax.set_title(f"Analysis groups: {result['id']}")
        fig.tight_layout()
        fig.savefig(out / box_name)
        plt.close(fig)
        if (out / box_name).is_file():
            diagnostics["plots"]["boxplot"] = box_name
            made.append("boxplot")
        diagnostics["plots"]["status"] = "generated" if len(made) == 2 or (made and not residuals) else "partial"
    except Exception as exc:
        plt.close("all")
        diagnostics["plots"]["status"] = "plotting_failed"
        diagnostics["plots"]["error"] = f"{type(exc).__name__}: {exc}"
        result["warnings"].append(f"Diagnostic plotting failed ({type(exc).__name__}: {exc}); available outputs are listed explicitly.")


def result_for_decision(result):
    correction = result.get("multiplicity", {}).get("method", "none")
    adjusted = result.get("p_adjusted")
    if correction != "none":
        if adjusted is not None:
            return adjusted, "adjusted"
        return None, "adjusted unavailable"
    return result.get("p_value"), "raw"


def make_interpretation(result) -> str:
    context = result["claim_context"]
    gate = context["allocation"] == "randomized" and context["analysis_intent"] == "confirmatory" and context["adequately_powered"]
    pe = result["primary_estimate"]
    estimate, ci = pe.get("estimate"), pe.get("ci")
    p, p_kind = result_for_decision(result)
    alpha = result["alpha"]
    sentences = []
    if gate:
        sentences.append(f"Intervention-effect estimate for the randomized, confirmatory, adequately powered analysis: {pe['name']} = {fmt(estimate)}.")
    else:
        sentences.append(f"Observed contrast (association) for this {context['allocation']} design: {pe['name']} = {fmt(estimate)}.")
    if context["analysis_intent"] == "exploratory":
        sentences.append("This exploratory finding is hypothesis-generating.")
    elif context["analysis_intent"] == "sensitivity":
        sentences.append("This predeclared sensitivity result assesses robustness and does not replace the primary analysis.")
    ci_text = f"{100 * (1 - alpha):g}% CI {fmt(ci)}" if ci is not None else "no available two-sided CI"
    decision_unavailable = p is None
    if decision_unavailable:
        sentences.append(f"The planned {p_kind}-p decision is unavailable at alpha {alpha:g}; raw p = {fmt(result.get('p_value'))} is descriptive only and is not used for a significance decision; adjusted p = {fmt(result.get('p_adjusted'))}; {ci_text}.")
    else:
        sentences.append(f"The {p_kind} p-value is {fmt(p)} at alpha {alpha:g}; raw p = {fmt(result.get('p_value'))}, adjusted p = {fmt(result.get('p_adjusted'))}; {ci_text}.")
    significant = p is not None and np.isfinite(p) and p < alpha
    if decision_unavailable:
        pass
    elif significant:
        sentences.append("The result is below the prespecified significance threshold; the estimate and interval quantify the observed contrast and its precision.")
    else:
        sentences.append("There is no clear evidence against the prespecified null at the stated threshold.")
        if ci is not None:
            sentences.append(f"CI compatibility: values within {fmt(ci)} remain compatible with the data, and interval width is important when interpreting this nonsignificant result.")
        else:
            sentences.append("CI compatibility cannot be assessed because a two-sided interval is unavailable.")
    if result["method"] in {"anova", "welch_anova", "kruskal", "friedman"}:
        sentences.append("This omnibus result does not identify pairwise contrasts.")
    return " ".join(sentences)


BANNED_CLAIM_PATTERNS = {
    "causal": re.compile(r"\b(?:causal|causality|causation|cause|causes|caused|led to|leads to|lead to)\b", re.I),
    "proof": re.compile(r"\b(?:proof|prove|proves|proved|proven)\b", re.I),
    "equality_or_absence": re.compile(r"\b(?:equivalent|equivalence|equal|equality|no effect|no difference)\b", re.I),
}


def lint_claims(results) -> dict:
    checks = []
    for result in results:
        text = result.get("interpretation", "")
        context = result["claim_context"]
        gate = context["allocation"] == "randomized" and context["analysis_intent"] == "confirmatory" and context["adequately_powered"]
        banned = [name for name, pattern in BANNED_CLAIM_PATTERNS.items() if pattern.search(text)]
        if not gate and re.search(r"intervention[- ]effect", text, re.I):
            banned.append("intervention_effect_without_design_gate")
        p, _ = result_for_decision(result)
        decision_unavailable = p is None
        nonsignificant = not decision_unavailable and (not np.isfinite(p) or p >= result["alpha"])
        decision_unavailable_wording_present = "decision is unavailable" in text.lower()
        pe = result.get("primary_estimate", {})
        ci_present = pe.get("ci") is not None
        issues = []
        if pe.get("estimate") is None:
            issues.append("primary estimate absent")
        if not ci_present:
            issues.append("primary two-sided CI absent; interval interpretation limited")
        if banned:
            issues.append("banned generated claim language: " + ", ".join(banned))
        if decision_unavailable and not decision_unavailable_wording_present:
            issues.append("unavailable adjusted-p decision lacks explicit unavailable-decision wording")
        if nonsignificant and "no clear evidence" not in text.lower():
            issues.append("nonsignificant interpretation lacks 'no clear evidence'")
        if nonsignificant and "CI compatibility" not in text:
            issues.append("nonsignificant interpretation lacks CI compatibility statement")
        language_fail = bool(banned) or (decision_unavailable and not decision_unavailable_wording_present) or (nonsignificant and ("no clear evidence" not in text.lower() or "CI compatibility" not in text))
        checks.append({
            "analysis_id": result["id"], "role": result["role"],
            "scanned_fields": ["interpretation"],
            "user_estimand_scanned_as_generated_prose": False,
            "estimate_present": pe.get("estimate") is not None, "ci_present": ci_present,
            "nonsignificant": nonsignificant, "decision_unavailable": decision_unavailable,
            "decision_unavailable_wording_present": decision_unavailable_wording_present,
            "no_clear_evidence_wording_present": "no clear evidence" in text.lower(),
            "ci_compatibility_wording_present": "CI compatibility" in text,
            "banned_language": banned, "intervention_wording_gate_passed": gate,
            "status": "fail" if language_fail else ("warn" if issues else "pass"), "issues": issues,
        })
    status = "fail" if any(c["status"] == "fail" for c in checks) else ("warn" if any(c["status"] == "warn" for c in checks) else "pass")
    return {"status": status, "scope": "Generated interpretation fields only; user-supplied estimands are never linted as generated prose.", "checks": checks}


def diagnostics_row(result) -> dict:
    d = result["diagnostics"]
    shapiro, bf = d["shapiro_wilk"], d["brown_forsythe"]
    ties, missing, influence = d["ties"], d["missingness"], d["influence"]
    return {
        "analysis_id": result["id"], "role": result["role"], "parent_analysis_id": result.get("parent_analysis_id"),
        "method": result["method"], "status": "computed", "analysis_n": result["analysis_n"],
        "residual_n": len(d.get("residuals") or []), "shapiro_statistic": shapiro.get("statistic"),
        "shapiro_p": shapiro.get("p_value"), "brown_forsythe_statistic": bf.get("statistic"),
        "brown_forsythe_p": bf.get("p_value"), "tie_group_count": ties.get("tie_groups"),
        "tied_observation_count": ties.get("tied_observations"),
        "missing_proportion": missing["proportion"], "missing_over_5pct": missing["sensitivity_warning"],
        "complete_blocks": result.get("complete_blocks"),
        "incomplete_blocks_excluded": missing["incomplete_blocks_excluded_separately"],
        "influence_units": influence.get("independent_units"), "influence_min": influence.get("minimum"),
        "influence_max": influence.get("maximum"), "influence_max_absolute_change": influence.get("maximum_absolute_change"),
        "qq_plot": d.get("plots", {}).get("qq"), "boxplot": d.get("plots", {}).get("boxplot"),
        "warnings_json": json.dumps(result["warnings"], ensure_ascii=False),
    }


def failed_diagnostic_row(analysis, error) -> dict:
    row = {c: None for c in DIAGNOSTIC_COLUMNS}
    row.update({"analysis_id": analysis.get("id"), "role": analysis.get("role"), "parent_analysis_id": analysis.get("parent_analysis_id"),
                "method": analysis.get("method"), "status": "not_available_analysis_failed", "warnings_json": json.dumps([str(error)], ensure_ascii=False)})
    return row


def numeric_result_hash(results, families, audit) -> str:
    excluded = {"argv", "commands", "artifacts", "artifact_verification", "plots", "timestamps"}

    def canonical(value):
        if isinstance(value, dict):
            return {str(k): canonical(v) for k, v in value.items()
                    if k not in excluded and k not in {"input_path", "spec_path"} and not k.endswith("_path") and "timestamp" not in k}
        if isinstance(value, (list, tuple)):
            return [canonical(v) for v in value]
        return clean(value)

    material = {"results": canonical(results), "multiplicity_families": canonical(families), "audit": canonical(audit)}
    encoded = json.dumps(material, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_report(payload):
    lines = ["# Statistical inference report", "", f"Status: **{payload['status']}**", "",
             "Version 2 froze hypotheses, claim context, sensitivity analyses, and multiplicity families before testing. Diagnostic p-values never selected or replaced a test.", "",
             "## Prespecified hypotheses and analysis roles", ""]
    planned = {a["id"]: a for a in payload.get("analysis_plan", {}).get("analyses", [])}
    for aid, analysis in planned.items():
        role = analysis["role"]
        lines += [f"### {aid} ({role})", "", f"- Estimand: {analysis['estimand']}",
                  f"- H0: {analysis['null_hypothesis']}", f"- H1: {analysis['alternative_hypothesis']}",
                  f"- Method/design: `{analysis['method']}` / `{analysis['design']}`",
                  f"- Claim context: `{analysis['claim_context']}`"]
        if role == "sensitivity":
            lines.append(f"- Predeclared sensitivity to `{analysis['parent_analysis_id']}`; it is not a replacement or automatic switch and has its own estimand and family.")
        lines.append("")
    lineage = payload["lineage"]
    lines += ["## Source lineage", "", f"- Source SHA-256: `{lineage['input_sha256']}`",
              f"- Source rows returned: {lineage['returned_rows']}", f"- SQL query: `{lineage.get('query') or 'not applicable (CSV)'}`", ""]
    for r in payload["results"]:
        lines += [f"## Result: {r['id']} ({r['role']})", "", f"- Estimand: {r['estimand']}",
                  f"- H0 / H1: {r['null_hypothesis']} / {r['alternative_hypothesis']}",
                  f"- Outcome / predictor: `{r['outcome']}` / `{r['predictor']}`",
                  f"- Design / sampling unit: {r['design']} / `{r['sampling_unit']}`",
                  f"- Method: {r['method']}; analysis n = {r['analysis_n']}",
                  f"- Claim context: `{r['claim_context']}`"]
        if r["role"] == "sensitivity":
            lines.append(f"- Parent primary analysis: `{r['parent_analysis_id']}`; sensitivity p-values are outside the primary family.")
        if r.get("complete_blocks") is not None: lines.append(f"- Complete blocks: {r['complete_blocks']}")
        if r.get("contrast"): lines.append(f"- Contrast direction: {r['contrast']}")
        lines += ["", "| Group | n | Mean | SD | Median | Q1 | Q3 | Min | Max | IQR flags | Unit |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for g, d in r["descriptives"].items():
            lines.append(f"| {g} | {d['n']} | {fmt(d.get('mean'))} | {fmt(d.get('sd'))} | {fmt(d.get('median'))} | {fmt(d.get('q1'))} | {fmt(d.get('q3'))} | {fmt(d.get('min'))} | {fmt(d.get('max'))} | {d.get('iqr_outliers', {}).get('count', '')} | {d['unit']} |")
        pe = r["primary_estimate"]
        lines += ["", f"- {r['statistic_name']} = {fmt(r['statistic'])}; df = {fmt(r.get('df'))}; raw p = {fmt(r.get('p_value'))}; adjusted p = {fmt(r.get('p_adjusted'))}",
                  f"- {pe['name']} = {fmt(pe['estimate'])}; {100*(1-r['alpha']):g}% CI = {fmt(pe.get('ci'))} ({pe.get('ci_method')})",
                  f"- Multiplicity: {r.get('multiplicity', {'method':'none','family_size':1})}",
                  f"- Interpretation: {r['interpretation']}"]
        d = r["diagnostics"]
        shapiro, bf, missing, influence = d["shapiro_wilk"], d["brown_forsythe"], d["missingness"], d["influence"]
        lines += ["", "### Diagnostics and limitations", "",
                  f"- Residual definition: {d.get('residual_definition') or 'not applicable'}; Shapiro-Wilk W = {fmt(shapiro.get('statistic'))}, p = {fmt(shapiro.get('p_value'))}, status = {shapiro['status']}.",
                  f"- Brown-Forsythe (median-centered Levene) = {fmt(bf.get('statistic'))}, p = {fmt(bf.get('p_value'))}, status = {bf['status']}.",
                  f"- Ties: `{d['ties']}`.",
                  f"- Missing required fields: {missing['rows_with_missing_required_field']}/{missing['source_rows']} ({missing['proportion']:.2%}); incomplete blocks excluded separately = {missing['incomplete_blocks_excluded_separately']}.",
                  f"- Leave-one-independent-unit-out effect influence: status = {influence['status']}; units = {influence['independent_units']}; range = [{fmt(influence.get('minimum'))}, {fmt(influence.get('maximum'))}]; maximum absolute change = {fmt(influence.get('maximum_absolute_change'))}. The primary analysis retained all eligible observations.",
                  f"- Design check: `{d['design_check']}`."]
        for assumption in r["assumptions"]: lines.append(f"- Assumption: {assumption}")
        for w in r["warnings"]: lines.append(f"- Warning: {w}")
        lines.append("")
    if payload.get("multiplicity_families"):
        lines += ["## Planned multiplicity families", ""]
        for family in payload["multiplicity_families"]:
            lines.append(f"- {family['family_id']} ({family.get('scope')}): correction={family['method']}; planned={family['planned_ids']}; successful={family['successful_ids']}; failed={family['failed_ids']}; planned size={family['planned_size']}; adjusted-p status={family['adjusted_p_status']}.")
        lines += ["", "Fallback/sensitivity p-values never enter primary families. No agreement between primary and fallback results is claimed unless directly supported by their reported estimates and intervals.", ""]
    if payload["errors"]:
        lines += ["## Analysis errors", ""] + [f"- {e['analysis_id']} ({e.get('role')}): {e['error']}" for e in payload["errors"]]
    if payload.get("multiplicity_errors"):
        lines += ["## Multiplicity errors", ""] + [f"- {e['family_id']}: {e['error']}" for e in payload["multiplicity_errors"]]
    lines += ["## General limitations", ""] + [f"- {x}" for x in payload["limitations"]]
    if payload.get("artifact_verification"):
        lines += ["", "## Artifact verification", ""]
        for item in payload["artifact_verification"]:
            lines.append(f"- `{item['file']}`: {'present' if item['exists'] else 'MISSING'}")
    return "\n".join(lines) + "\n"


def log_event(log, event, status, evidence):
    log.append({"sequence": len(log) + 1, "event": event, "status": status, "evidence": clean(evidence)})


def base_artifacts(plot_names=None) -> dict:
    artifacts = {
        "result": "result.json", "report": "report.md", "analysis_sample": "analysis_sample.csv",
        "excluded_rows": "excluded_rows.csv", "audit": "audit.json", "analysis_plan": "analysis_plan.json",
        "analysis_log": "analysis_log.json", "diagnostics": "diagnostics.csv", "claim_lint": "claim_lint.json",
        "analysis_spec": "analysis_spec.json", "analysis.py": "analysis.py",
    }
    artifacts["diagnostic_plots"] = list(plot_names or [])
    return artifacts


def write_core_tables(out, samples, exclusions, diagnostic_rows, audit, claim_lint):
    dump(out / "audit.json", audit)
    if samples:
        pd.concat(samples, ignore_index=True).drop(columns=["_outcome"], errors="ignore").to_csv(out / "analysis_sample.csv", index=False)
    else:
        pd.DataFrame(columns=["source_row", "analysis_id"]).to_csv(out / "analysis_sample.csv", index=False)
    pd.DataFrame(exclusions, columns=["source_row", "analysis_id", "outcome_raw", "group_raw", "pair_raw", "reasons", "raw_record_json"]).to_csv(out / "excluded_rows.csv", index=False)
    pd.DataFrame(diagnostic_rows, columns=DIAGNOSTIC_COLUMNS).to_csv(out / "diagnostics.csv", index=False)
    dump(out / "claim_lint.json", claim_lint)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="CSV or SQLite database (read-only)")
    parser.add_argument("--spec", required=True, type=Path, help="UTF-8 analysis JSON specification")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--case-id", default=None, help="optional exact task case identifier preserved in success/failure results")
    parser.add_argument("--diagnostic-plots", action="store_true", help="Generate actual Q-Q and group boxplot PNGs with Matplotlib Agg")
    parser.add_argument("--overwrite", action="store_true", help="Replace only this program's generated artifacts")
    args = parser.parse_args(argv)
    out = args.output_dir.resolve()
    source = args.input.resolve()
    spec_path = args.spec.resolve()
    if out == source or out == spec_path:
        parser.error("output-dir must be a directory distinct from inputs")
    out.mkdir(parents=True, exist_ok=True)
    collisions = [p for p in [source, spec_path] if p.parent == out and p.name in GENERATED]
    if collisions:
        raise AnalysisError(f"Refusing to overwrite input/spec: {collisions}")
    if list(out.iterdir()) and not args.overwrite:
        raise AnalysisError("Output directory is not empty; choose a new directory or use --overwrite for generated artifacts")
    log = []
    current_step = "intake"
    try:
        # Byte-for-byte copies preserve the exact executed inputs, independent of JSON normalization.
        try:
            shutil.copyfile(spec_path, out / "analysis_spec.json")
            cli_path = Path(__file__).resolve()
            if cli_path != (out / "analysis.py").resolve():
                shutil.copyfile(cli_path, out / "analysis.py")
        except OSError as exc:
            raise AnalysisError(f"Could not preserve exact spec/CLI copies: {type(exc).__name__}: {exc}") from exc
        spec = load_spec(spec_path)
        spec_hash = sha256(spec_path)
        df, lineage = load_data(source, spec)
        lineage["spec_path"] = str(spec_path)
        lineage["spec_sha256"] = spec_hash
        log_event(log, "intake", "pass", {"source_type": lineage["source_type"], "input_sha256": lineage["input_sha256"],
                                           "spec_sha256": spec_hash, "input_bytes": lineage["input_bytes"], "returned_rows": lineage["returned_rows"]})
        defaults = {"alpha": spec.get("alpha", 0.05), "bootstrap": spec.get("bootstrap", 2000),
                    "seed": spec.get("seed", 20261213), "missing_tokens": spec["missing_tokens"]}
        if not isinstance(defaults["bootstrap"], int) or isinstance(defaults["bootstrap"], bool) or defaults["bootstrap"] < 0:
            raise AnalysisError("bootstrap must be a nonnegative integer")
        current_step = "data_audit"
        raw = df.drop(columns="source_row")
        missing_masks = {c: declared_missing(raw[c], spec["missing_tokens"]) for c in raw.columns}
        audit = {
            "rows": len(df), "missing_by_field": {c: int(missing_masks[c].sum()) for c in raw.columns},
            "declared_missing_tokens": spec["missing_tokens"],
            "raw_missing_token_counts": {c: {token: int((raw[c].astype("string").str.strip() == token).sum()) for token in spec["missing_tokens"]} for c in raw.columns},
            "full_row_duplicates": int(raw.duplicated().sum()),
            "full_duplicate_source_rows": df.loc[raw.duplicated(keep=False), "source_row"].astype(int).tolist(),
            "policy": "Only declared literal missing tokens are excluded per analysis and listed with raw values. IQR outliers and duplicates are flagged, never silently removed.",
        }
        audit_status = "warn" if audit["full_row_duplicates"] or any(audit["missing_by_field"].values()) else "pass"
        log_event(log, "data_audit", audit_status, audit)
        current_step = "plan"
        plan = build_execution_plan(spec, defaults)
        dump(out / "analysis_plan.json", plan)
        log_event(log, "plan", "pass", {"analysis_plan_sha256": sha256(out / "analysis_plan.json"),
                                        "planned_ids": [a["id"] for a in plan["analyses"]],
                                        "families": plan["families"], "frozen_before_tests": True})
        families = copy.deepcopy({f["family_id"]: f for f in plan["families"]})
        primary = [a for a in plan["analyses"] if a["role"] == "primary"]
        sensitivity = {a["parent_analysis_id"]: a for a in plan["analyses"] if a["role"] == "sensitivity"}
        results, samples, exclusions, errors, diagnostic_rows = [], [], [], [], []
        plot_names = []
        plots_requested = args.diagnostic_plots or spec.get("diagnostic_plots", False)
        for primary_analysis in primary:
            executions = [primary_analysis]
            if primary_analysis["id"] in sensitivity:
                executions.append(sensitivity[primary_analysis["id"]])
            for analysis in executions:
                event_name = "primary" if analysis["role"] == "primary" else "sensitivity"
                current_step = event_name
                family = families[analysis["family"]]
                try:
                    r, s, e = run_analysis(df, spec, analysis, defaults)
                    add_diagnostic_plots(r, s, out, plots_requested)
                    results.append(r); samples.append(s); exclusions.extend(e)
                    diagnostic_rows.append(diagnostics_row(r))
                    family["successful_ids"].append(analysis["id"])
                    for key in ("qq", "boxplot"):
                        name = r["diagnostics"].get("plots", {}).get(key)
                        if name:
                            plot_names.append(name)
                    diag_status = "warn" if r["warnings"] else "pass"
                    log_event(log, "diagnostic", diag_status, {"analysis_id": r["id"], "role": r["role"],
                              "shapiro_wilk": r["diagnostics"]["shapiro_wilk"], "brown_forsythe": r["diagnostics"]["brown_forsythe"],
                              "missingness": r["diagnostics"]["missingness"], "influence_status": r["diagnostics"]["influence"]["status"],
                              "plots": r["diagnostics"].get("plots"), "test_switching": False, "warnings": r["warnings"]})
                    log_event(log, event_name, "warn" if r["warnings"] else "pass", {"analysis_id": r["id"],
                              "method": r["method"], "estimand": r["estimand"], "statistic": r["statistic"],
                              "p_value": r["p_value"], "parent_analysis_id": r.get("parent_analysis_id")})
                except (AnalysisError, ValueError, FloatingPointError) as exc:
                    errors.append({"analysis_id": analysis.get("id", "unknown"), "role": analysis["role"],
                                   "parent_analysis_id": analysis.get("parent_analysis_id"), "error": str(exc)})
                    diagnostic_rows.append(failed_diagnostic_row(analysis, exc))
                    family["failed_ids"].append(analysis["id"])
                    log_event(log, "diagnostic", "fail", {"analysis_id": analysis["id"], "role": analysis["role"],
                                                          "error": str(exc), "test_switching": False})
                    log_event(log, event_name, "fail", {"analysis_id": analysis["id"], "method": analysis["method"], "error": str(exc)})
        if not sensitivity:
            log_event(log, "sensitivity", "pass", {"message": "No fallback was predeclared; no sensitivity test was run.", "fallback_count": 0})
        current_step = "multiplicity"
        multiplicity_errors = []
        by_id = {r["id"]: r for r in results}
        for family_id, family in families.items():
            family["planned_size"] = len(family["planned_ids"])
            family_results = [by_id[aid] for aid in family["successful_ids"]]
            adjustment = adjust_family(family_results, family["method"], family["planned_ids"], family["failed_ids"])
            family["adjusted_p_status"] = adjustment["adjusted_p_status"]
            if adjustment["error"]:
                family["multiplicity_error"] = adjustment["error"]["error"]
                multiplicity_errors.append({"family_id": family_id, **adjustment["error"]})
        for r in results:
            r["interpretation"] = make_interpretation(r)
        claim_lint = lint_claims(results)
        log_event(log, "multiplicity", "fail" if multiplicity_errors else "pass", {"families": list(families.values()),
                                                                                    "errors": multiplicity_errors,
                                                                                    "fallbacks_in_primary_families": False})
        status = "error" if errors or claim_lint["status"] == "fail" else "success"
        numeric_hash = numeric_result_hash(results, list(families.values()), audit)
        payload = {
            "case_id": args.case_id, "status": status, "skill": "research-statistical-inference", "script_version": VERSION,
            "lineage": lineage, "analysis_plan": plan, "results": results, "errors": errors,
            "multiplicity_families": list(families.values()), "multiplicity_errors": multiplicity_errors,
            "claim_lint_status": claim_lint["status"], "numeric_result_sha256": numeric_hash,
            "numeric_hash_scope": "Canonical results, multiplicity families, and audit; paths, argv, plot metadata, and timestamps excluded.",
            "artifacts": base_artifacts(plot_names),
            "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
            "commands": {"argv": sys.argv if argv is None else [sys.argv[0]] + list(argv), "seed": defaults["seed"], "bootstrap": defaults["bootstrap"]},
            "limitations": ["IQR flags are not proof of error.",
                            "Bootstrap and approximate effect-size CIs are labeled and are not exact small-sample intervals.",
                            "Omnibus significance does not identify which groups differ or establish pairwise differences.",
                            "Observational, quasi-experimental, and unknown allocations support observed-contrast/association wording only; no randomized allocation is inferred.",
                            "Nonsignificant findings do not establish absence or equality; interval precision and missingness remain important.",
                            "Leave-one-unit-out summaries are sensitivity diagnostics and never alter the full-data primary result."],
        }
        current_step = "delivery"
        write_core_tables(out, samples, exclusions, diagnostic_rows, audit, claim_lint)
        dump(out / "result.json", payload)
        (out / "report.md").write_text(make_report(payload), encoding="utf-8")
        log_event(log, "delivery", "pass", {"verification": "pending final existence check"})
        dump(out / "analysis_log.json", {"script_version": VERSION, "events": log})
        expected = [out / name for name in base_artifacts(plot_names).values() if isinstance(name, str)] + [out / p for p in plot_names]
        verification = [{"file": p.name, "exists": p.is_file()} for p in expected]
        payload["artifact_verification"] = verification
        log[-1]["evidence"] = {"artifacts": verification, "all_present": all(v["exists"] for v in verification)}
        log[-1]["status"] = "pass" if all(v["exists"] for v in verification) else "fail"
        dump(out / "result.json", payload)
        (out / "report.md").write_text(make_report(payload), encoding="utf-8")
        dump(out / "analysis_log.json", {"script_version": VERSION, "events": log})
        if not all(v["exists"] for v in verification):
            raise AnalysisError("One or more declared delivery artifacts are missing")
        if errors or claim_lint["status"] == "fail":
            print(f"ERROR: {len(errors)} analysis/analyses failed; claim lint={claim_lint['status']}; partial diagnostics saved in {out}", file=sys.stderr)
            return 2
        print(json.dumps({"status": status, "analyses": len(results), "numeric_result_sha256": numeric_hash, "output_dir": str(out)}, ensure_ascii=False))
        return 0
    except AnalysisError as exc:
        current = current_step
        log_event(log, current, "fail", {"error": str(exc)})
        error = {"case_id": args.case_id, "status": "error", "skill": "research-statistical-inference", "script_version": VERSION,
                 "results": [], "artifacts": base_artifacts(), "multiplicity_families": [], "multiplicity_errors": [],
                 "errors": [{"analysis_id": "source/spec" if current in {"intake", "data_audit", "plan"} else "delivery", "error": str(exc)}]}
        dump(out / "result.json", error)
        # Failure artifacts remain explicit and machine-readable; no success is claimed.
        if not (out / "audit.json").exists(): dump(out / "audit.json", {})
        if not (out / "analysis_sample.csv").exists(): pd.DataFrame(columns=["source_row", "analysis_id"]).to_csv(out / "analysis_sample.csv", index=False)
        if not (out / "excluded_rows.csv").exists(): pd.DataFrame(columns=["source_row", "analysis_id", "outcome_raw", "group_raw", "pair_raw", "reasons", "raw_record_json"]).to_csv(out / "excluded_rows.csv", index=False)
        if not (out / "diagnostics.csv").exists(): pd.DataFrame(columns=DIAGNOSTIC_COLUMNS).to_csv(out / "diagnostics.csv", index=False)
        if not (out / "claim_lint.json").exists(): dump(out / "claim_lint.json", {"status": "not_run", "checks": []})
        if not (out / "analysis_plan.json").exists(): dump(out / "analysis_plan.json", {"frozen_before_execution": False, "error": str(exc)})
        (out / "report.md").write_text(f"# Statistical inference report\n\nStatus: **error**\n\n{exc}\n", encoding="utf-8")
        log_event(log, "delivery", "pass", {"verification": "pending final existence check"})
        dump(out / "analysis_log.json", {"script_version": VERSION, "events": log})
        expected = [out / name for name in base_artifacts().values() if isinstance(name, str)]
        verification = [{"file": p.name, "exists": p.is_file()} for p in expected]
        error["artifact_verification"] = verification
        log[-1]["evidence"] = {"artifacts": verification, "all_present": all(v["exists"] for v in verification)}
        log[-1]["status"] = "pass" if all(v["exists"] for v in verification) else "fail"
        dump(out / "result.json", error)
        dump(out / "analysis_log.json", {"script_version": VERSION, "events": log})
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(3)
