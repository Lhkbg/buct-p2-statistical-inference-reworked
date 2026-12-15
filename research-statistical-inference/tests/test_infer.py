"""Offline regression tests for the v2 statistical inference CLI."""
from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sqlite3
import subprocess
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "infer.py"
SPEC_LOADER = importlib.util.spec_from_file_location("infer_v2", SCRIPT)
infer = importlib.util.module_from_spec(SPEC_LOADER)
SPEC_LOADER.loader.exec_module(infer)


def analysis(method="welch_t", aid="primary", outcome="y", design="independent", **overrides):
    value = {
        "id": aid,
        "estimand": "Prespecified outcome contrast",
        "outcome": outcome,
        "group": "group",
        "design": design,
        "method": method,
        "null_hypothesis": "The prespecified null contrast is zero.",
        "alternative_hypothesis": "The prespecified contrast differs from zero.",
        "alternative": "two-sided",
        "claim_context": {"allocation": "observational", "analysis_intent": "exploratory", "adequately_powered": False},
    }
    if design == "independent":
        value["unit"] = "unit"
    else:
        value["pair"] = "pair"
    if method in {"anova", "welch_anova", "kruskal", "friedman"}:
        value["group_order"] = ["A", "B", "C"]
    elif method in {"paired_t", "wilcoxon"}:
        value["group_order"] = ["pre", "post"]
    else:
        value["group_order"] = ["A", "B"]
    value.update(overrides)
    return value


def independent_rows(three_groups=False, a=None, b=None, c=None):
    a = a if a is not None else [1.0, 2.1, 2.9, 4.2, 5.1]
    b = b if b is not None else [2.0, 3.2, 4.1, 5.3, 6.4]
    c = c if c is not None else [3.0, 4.1, 5.2, 6.3, 8.0]
    rows = []
    groups = [("A", a), ("B", b)] + ([("C", c)] if three_groups else [])
    number = 0
    for group, values in groups:
        for value in values:
            number += 1
            rows.append({"unit": f"u{number}", "group": group, "y": value, "y2": value + 0.5})
    return rows


def paired_rows():
    pre = [1.0, 2.0, 2.5, 4.0, 5.0, 6.0]
    post = [1.5, 1.8, 3.5, 4.2, 6.5, 6.2]
    rows = []
    for i, (before, after) in enumerate(zip(pre, post), 1):
        rows.extend([{"pair": f"p{i}", "group": "pre", "y": before},
                     {"pair": f"p{i}", "group": "post", "y": after}])
    return rows


def repeated_rows():
    rows = []
    for i in range(1, 7):
        for j, group in enumerate(["A", "B", "C"]):
            rows.append({"pair": f"b{i}", "group": group, "y": float(i + 2 * j + (0.2 if i % 2 else 0.0))})
    return rows


class InferV2Tests(unittest.TestCase):
    def setUp(self):
        # Unique, workspace-local temporary fixtures also work in restricted Windows
        # sandboxes where tempfile.mkdtemp applies an unusable directory ACL.
        self.root = ROOT / ("v2test-" + uuid.uuid4().hex)
        self.root.mkdir()
        self.counter = 0

    def tearDown(self):
        shutil.rmtree(self.root)

    def run_case(self, rows, analyses, correction="none", plots=False, raw_spec=None, input_name="data.csv"):
        self.counter += 1
        case = self.root / f"case_{self.counter}"
        case.mkdir()
        data_path = case / input_name
        if rows is not None:
            fields = list(rows[0])
            with data_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        spec = raw_spec if raw_spec is not None else {
            "correction": correction, "bootstrap": 0, "seed": 1729,
            "missing_tokens": ["", "NA", "ND", "<LOD"], "analyses": analyses,
        }
        spec_path = case / "spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        output = case / "out"
        command = [sys.executable, str(SCRIPT), "--input", str(data_path), "--spec", str(spec_path),
                   "--output-dir", str(output)]
        if plots:
            command.append("--diagnostic-plots")
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        result_path = output / "result.json"
        payload = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
        return completed, payload, output, data_path, spec_path

    def assert_success(self, completed, payload):
        self.assertEqual(completed.returncode, 0, msg=completed.stderr + completed.stdout)
        self.assertEqual(payload["status"], "success")

    def test_known_answers_all_nine_methods(self):
        configurations = []
        for method in ["welch_t", "student_t", "mann_whitney"]:
            configurations.append((method, independent_rows(), analysis(method)))
        for method in ["anova", "welch_anova", "kruskal"]:
            configurations.append((method, independent_rows(three_groups=True), analysis(method)))
        configurations.extend([
            ("paired_t", paired_rows(), analysis("paired_t", design="paired")),
            ("wilcoxon", paired_rows(), analysis("wilcoxon", design="paired")),
            ("friedman", repeated_rows(), analysis("friedman", design="repeated")),
        ])
        for method, rows, spec_analysis in configurations:
            with self.subTest(method=method):
                completed, payload, _, _, _ = self.run_case(rows, [spec_analysis])
                self.assert_success(completed, payload)
                result = payload["results"][0]
                a = np.array([1.0, 2.1, 2.9, 4.2, 5.1])
                b = np.array([2.0, 3.2, 4.1, 5.3, 6.4])
                c = np.array([3.0, 4.1, 5.2, 6.3, 8.0])
                if method in {"welch_t", "student_t"}:
                    expected = stats.ttest_ind(a, b, equal_var=method == "student_t")
                elif method == "mann_whitney":
                    expected = stats.mannwhitneyu(a, b, alternative="two-sided", method="auto")
                elif method == "anova":
                    expected = stats.f_oneway(a, b, c)
                elif method == "kruskal":
                    expected = stats.kruskal(a, b, c)
                elif method == "paired_t":
                    matrix = np.array([[r["y"] for r in paired_rows() if r["pair"] == f"p{i}"] for i in range(1, 7)])
                    expected = stats.ttest_rel(matrix[:, 1], matrix[:, 0])
                elif method == "wilcoxon":
                    matrix = np.array([[r["y"] for r in paired_rows() if r["pair"] == f"p{i}"] for i in range(1, 7)])
                    expected = stats.wilcoxon(matrix[:, 1] - matrix[:, 0], zero_method="wilcox", method="auto")
                elif method == "friedman":
                    matrix = np.array([[i + 2 * j + (0.2 if i % 2 else 0.0) for j in range(3)] for i in range(1, 7)])
                    expected = stats.friedmanchisquare(*matrix.T)
                else:  # Welch ANOVA, using the retained v1 closed form.
                    groups = [a, b, c]
                    ns = np.array([len(g) for g in groups], float)
                    variances = np.array([np.var(g, ddof=1) for g in groups])
                    means = np.array([np.mean(g) for g in groups])
                    weights = ns / variances
                    sw = weights.sum()
                    weighted_mean = np.sum(weights * means) / sw
                    k = 3
                    term = np.sum((1 - weights / sw) ** 2 / (ns - 1))
                    statistic = (np.sum(weights * (means - weighted_mean) ** 2) / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * term)
                    df2 = (k ** 2 - 1) / (3 * term)
                    expected = type("Answer", (), {"statistic": statistic, "pvalue": stats.f.sf(statistic, k - 1, df2)})()
                self.assertAlmostEqual(result["statistic"], float(expected.statistic), places=12)
                self.assertAlmostEqual(result["p_value"], float(expected.pvalue), places=12)
                self.assertEqual(result["method"], method)

    def test_residual_shapiro_and_brown_forsythe_match_scipy(self):
        rows = independent_rows()
        completed, payload, output, _, _ = self.run_case(rows, [analysis()])
        self.assert_success(completed, payload)
        result = payload["results"][0]
        groups = [np.array([float(r["y"]) for r in rows if r["group"] == g]) for g in ["A", "B"]]
        residuals = np.concatenate([g - g.mean() for g in groups])
        shapiro = stats.shapiro(residuals)
        brown = stats.levene(*groups, center="median")
        diagnostic = result["diagnostics"]
        self.assertAlmostEqual(diagnostic["shapiro_wilk"]["statistic"], shapiro.statistic, places=15)
        self.assertAlmostEqual(diagnostic["shapiro_wilk"]["p_value"], shapiro.pvalue, places=15)
        self.assertAlmostEqual(diagnostic["brown_forsythe"]["statistic"], brown.statistic, places=15)
        self.assertAlmostEqual(diagnostic["brown_forsythe"]["p_value"], brown.pvalue, places=15)
        self.assertEqual(diagnostic["residuals"], list(residuals))
        self.assertEqual(diagnostic["small_n"]["small_n_threshold"], 10)
        self.assertTrue(diagnostic["small_n"]["flag"])
        with (output / "diagnostics.csv").open(encoding="utf-8") as handle:
            saved = list(csv.DictReader(handle))
        self.assertEqual(len(saved), 1)
        self.assertAlmostEqual(float(saved[0]["shapiro_p"]), shapiro.pvalue, places=14)
        self.assertAlmostEqual(float(saved[0]["brown_forsythe_p"]), brown.pvalue, places=14)

    def test_fallback_runs_outside_primary_multiplicity(self):
        primary = analysis()
        primary["fallback"] = {"method": "mann_whitney", "estimand": "Prespecified ordinal rank-biserial contrast"}
        second = analysis(aid="second", outcome="y2")
        completed, payload, _, _, _ = self.run_case(independent_rows(), [primary, second], correction="holm")
        self.assert_success(completed, payload)
        self.assertEqual(len(payload["results"]), 3)
        primary_result = next(r for r in payload["results"] if r["id"] == "primary")
        fallback = next(r for r in payload["results"] if r["role"] == "sensitivity")
        self.assertEqual(fallback["parent_analysis_id"], "primary")
        self.assertEqual(fallback["estimand"], "Prespecified ordinal rank-biserial contrast")
        family = next(f for f in payload["multiplicity_families"] if f["family_id"] == "default")
        self.assertEqual(family["planned_ids"], ["primary", "second"])
        self.assertEqual(family["planned_size"], 2)
        self.assertNotIn(fallback["id"], family["planned_ids"])
        self.assertEqual(primary_result["multiplicity"]["family_size"], 2)
        self.assertEqual(fallback["multiplicity"]["method"], "none")
        self.assertEqual(fallback["p_adjusted"], fallback["p_value"])

    def test_fallback_runs_when_primary_fails_and_failure_is_retained(self):
        primary = analysis()
        primary["fallback"] = {"method": "mann_whitney", "estimand": "Ordinal sensitivity contrast"}
        rows = independent_rows(a=[1, 1, 1, 1, 1], b=[2, 2, 2, 2, 2])
        completed, payload, output, _, _ = self.run_case(rows, [primary])
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(payload["status"], "error")
        self.assertTrue(any(e["analysis_id"] == "primary" and "zero variance" in e["error"] for e in payload["errors"]))
        fallback = next(r for r in payload["results"] if r["role"] == "sensitivity")
        self.assertEqual(fallback["method"], "mann_whitney")
        log = json.loads((output / "analysis_log.json").read_text(encoding="utf-8"))
        sensitivity_events = [e for e in log["events"] if e["event"] == "sensitivity"]
        self.assertTrue(any(e["status"] in {"pass", "warn"} and e["evidence"].get("analysis_id") == fallback["id"] for e in sensitivity_events))
        self.assertTrue(any(e["event"] == "primary" and e["status"] == "fail" for e in log["events"]))

    def test_missing_unit_and_justification_fails_before_primary(self):
        spec = analysis()
        del spec["unit"]
        completed, payload, output, _, _ = self.run_case(independent_rows(), [spec])
        self.assertEqual(completed.returncode, 2)
        self.assertIn("row_independence_justification", payload["errors"][0]["error"])
        self.assertEqual(payload["results"], [])
        log = json.loads((output / "analysis_log.json").read_text(encoding="utf-8"))
        self.assertLess(next(i for i, e in enumerate(log["events"]) if e["event"] == "plan" and e["status"] == "fail"), len(log["events"]))

    def test_repeated_independent_unit_fails(self):
        rows = independent_rows()
        rows[1]["unit"] = rows[0]["unit"]
        completed, payload, _, _, _ = self.run_case(rows, [analysis()])
        self.assertEqual(completed.returncode, 2)
        self.assertIn("repeats", payload["errors"][0]["error"])
        self.assertEqual(payload["results"], [])

    def test_no_diagnostic_auto_switch(self):
        rows = independent_rows(a=[0, 0, 0, 1, 20], b=[0, 1, 2, 3, 30])
        completed, payload, _, _, _ = self.run_case(rows, [analysis()])
        self.assert_success(completed, payload)
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(payload["results"][0]["method"], "welch_t")
        self.assertFalse(payload["analysis_plan"]["diagnostic_test_switching"])
        self.assertFalse(payload["results"][0]["diagnostics"]["diagnostic_p_values_used_for_test_selection"])

    def test_diagnostics_execute_before_test_statistic(self):
        events = []
        diagnostic_original = infer.compute_diagnostics
        test_original = stats.ttest_ind

        def diagnostic_spy(*args, **kwargs):
            events.append("diagnostics")
            return diagnostic_original(*args, **kwargs)

        def test_spy(*args, **kwargs):
            events.append("test")
            return test_original(*args, **kwargs)

        frame = pd.DataFrame(independent_rows())
        frame.insert(0, "source_row", np.arange(1, len(frame) + 1))
        resolved = infer.resolve_analysis(analysis(), {"alpha": 0.05})
        defaults = {"alpha": 0.05, "bootstrap": 0, "seed": 1729, "missing_tokens": ["", "NA", "ND", "<LOD"]}
        with mock.patch.object(infer, "compute_diagnostics", side_effect=diagnostic_spy), \
                mock.patch.object(infer.stats, "ttest_ind", side_effect=test_spy):
            result, _, _ = infer.run_analysis(frame, {}, resolved, defaults)
        self.assertEqual(result["method"], "welch_t")
        self.assertEqual(events, ["diagnostics", "test"])

    def test_claim_language_gates_and_estimand_not_linted(self):
        spec = analysis()
        spec["estimand"] = "User text: proves no effect and equivalence; this is not generated prose"
        rows = independent_rows(a=[1, 2, 3, 4, 5], b=[1, 2, 3, 4, 5])
        completed, payload, output, _, _ = self.run_case(rows, [spec])
        self.assert_success(completed, payload)
        result = payload["results"][0]
        self.assertIn("Observed contrast (association)", result["interpretation"])
        self.assertIn("hypothesis-generating", result["interpretation"])
        self.assertIn("no clear evidence", result["interpretation"])
        self.assertIn("CI compatibility", result["interpretation"])
        self.assertNotIn("intervention-effect", result["interpretation"].lower())
        lint = json.loads((output / "claim_lint.json").read_text(encoding="utf-8"))
        self.assertEqual(lint["status"], "pass")
        self.assertFalse(lint["checks"][0]["user_estimand_scanned_as_generated_prose"])
        self.assertEqual(lint["checks"][0]["scanned_fields"], ["interpretation"])

    def test_only_full_randomized_confirmatory_gate_uses_intervention_wording(self):
        spec = analysis()
        spec["claim_context"] = {"allocation": "randomized", "analysis_intent": "confirmatory", "adequately_powered": True}
        completed, payload, _, _, _ = self.run_case(independent_rows(), [spec])
        self.assert_success(completed, payload)
        self.assertIn("Intervention-effect estimate", payload["results"][0]["interpretation"])
        spec["claim_context"]["adequately_powered"] = False
        completed, payload, _, _, _ = self.run_case(independent_rows(), [spec])
        self.assert_success(completed, payload)
        self.assertNotIn("Intervention-effect estimate", payload["results"][0]["interpretation"])

    def test_plan_precedes_execution_and_input_copies_are_exact(self):
        primary = analysis()
        primary["fallback"] = {"method": "mann_whitney", "estimand": "Ordinal sensitivity contrast"}
        completed, payload, output, data_path, spec_path = self.run_case(independent_rows(), [primary])
        self.assert_success(completed, payload)
        log = json.loads((output / "analysis_log.json").read_text(encoding="utf-8"))
        names = [event["event"] for event in log["events"]]
        self.assertLess(names.index("plan"), names.index("primary"))
        self.assertEqual(names[:3], ["intake", "data_audit", "plan"])
        self.assertIn("multiplicity", names)
        self.assertIn("delivery", names)
        plan = json.loads((output / "analysis_plan.json").read_text(encoding="utf-8"))
        self.assertTrue(plan["frozen_before_execution"])
        self.assertEqual((output / "analysis_spec.json").read_bytes(), spec_path.read_bytes())
        self.assertEqual((output / "analysis.py").read_bytes(), SCRIPT.read_bytes())
        for name in ["result.json", "report.md", "analysis_sample.csv", "excluded_rows.csv", "audit.json",
                     "analysis_plan.json", "analysis_log.json", "diagnostics.csv", "claim_lint.json", "analysis_spec.json", "analysis.py"]:
            self.assertTrue((output / name).is_file(), name)
        self.assertTrue(all(item["exists"] for item in payload["artifact_verification"]))

    @unittest.skipUnless(importlib.util.find_spec("matplotlib") is not None, "Matplotlib not installed")
    def test_optional_diagnostic_plots_are_real_pngs(self):
        completed, payload, output, _, _ = self.run_case(independent_rows(), [analysis()], plots=True)
        self.assert_success(completed, payload)
        plots = payload["results"][0]["diagnostics"]["plots"]
        self.assertEqual(plots["status"], "generated")
        for key in ["qq", "boxplot"]:
            path = output / plots[key]
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_zero_variance_fails_nonzero(self):
        rows = independent_rows(a=[1, 1, 1, 1, 1], b=[2, 2, 2, 2, 2])
        completed, payload, _, _, _ = self.run_case(rows, [analysis()])
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(payload["results"], [])
        self.assertIn("zero variance", payload["errors"][0]["error"])

    def test_paired_complete_block_exclusion_and_numeric_answer(self):
        rows = paired_rows()
        # One declared-missing outcome makes p6 an incomplete block; p5 has only pre.
        for row in rows:
            if row["pair"] == "p6" and row["group"] == "post":
                row["y"] = "NA"
        rows = [row for row in rows if not (row["pair"] == "p5" and row["group"] == "post")]
        completed, payload, output, _, _ = self.run_case(rows, [analysis("paired_t", design="paired")])
        self.assert_success(completed, payload)
        result = payload["results"][0]
        self.assertEqual(result["complete_blocks"], 4)
        expected = stats.ttest_rel([1.5, 1.8, 3.5, 4.2], [1.0, 2.0, 2.5, 4.0])
        self.assertAlmostEqual(result["statistic"], expected.statistic, places=12)
        with (output / "excluded_rows.csv").open(encoding="utf-8") as handle:
            exclusions = list(csv.DictReader(handle))
        self.assertTrue(any("missing outcome" in row["reasons"] for row in exclusions))
        self.assertTrue(any("incomplete" in row["reasons"] for row in exclusions))
        self.assertEqual(result["diagnostics"]["design_check"]["incomplete_blocks_excluded"], 2)

    def test_planned_family_behavior_with_failed_member(self):
        good = {"id": "good", "p_value": 0.01}
        adjustment = infer.adjust_family([good], "bonferroni", ["good", "failed"], ["failed"])
        self.assertAlmostEqual(good["p_adjusted"], 0.02)
        self.assertIsNone(adjustment["error"])
        for method in ["holm", "bh"]:
            result = {"id": "good", "p_value": 0.01}
            adjustment = infer.adjust_family([result], method, ["good", "failed"], ["failed"])
            self.assertIsNone(result["p_adjusted"])
            self.assertEqual(adjustment["error"]["code"], "multiplicity_undefined_for_incomplete_planned_family")

    def test_suppressed_adjusted_p_does_not_use_raw_significance_decision(self):
        rows = independent_rows()
        for row in rows:
            row["y2"] = 1.0
        completed, payload, output, _, _ = self.run_case(
            rows, [analysis(), analysis(aid="failed", outcome="y2")], correction="holm")
        self.assertEqual(completed.returncode, 2)
        good = next(r for r in payload["results"] if r["id"] == "primary")
        self.assertIsNone(good["p_adjusted"])
        self.assertIn("decision is unavailable", good["interpretation"])
        self.assertIn("descriptive only", good["interpretation"])
        self.assertNotIn("below the prespecified significance threshold", good["interpretation"])
        self.assertNotIn("no clear evidence", good["interpretation"])
        lint = json.loads((output / "claim_lint.json").read_text(encoding="utf-8"))
        good_lint = next(c for c in lint["checks"] if c["analysis_id"] == "primary")
        self.assertTrue(good_lint["decision_unavailable"])
        self.assertTrue(good_lint["decision_unavailable_wording_present"])
        self.assertEqual(good_lint["status"], "pass")

    def test_missingness_warning_and_leave_unit_out_do_not_change_primary(self):
        rows = independent_rows(a=[1, 2, 3, 4, 5, 6], b=[2, 3, 4, 5, 6, 7])
        rows[0]["y"] = "NA"  # 1/12 = 8.3% missing
        completed, payload, _, _, _ = self.run_case(rows, [analysis()])
        self.assert_success(completed, payload)
        result = payload["results"][0]
        self.assertEqual(result["analysis_n"], 11)
        self.assertTrue(result["diagnostics"]["missingness"]["sensitivity_warning"])
        self.assertTrue(any(">5%" in warning for warning in result["warnings"]))
        influence = result["diagnostics"]["influence"]
        self.assertEqual(influence["independent_units"], 11)
        self.assertEqual(influence["successful_omissions"], 11)
        self.assertTrue(influence["primary_observations_unchanged"])

    def test_exact_numeric_hash_on_clean_rerun(self):
        primary = analysis()
        primary["fallback"] = {"method": "mann_whitney", "estimand": "Ordinal sensitivity contrast"}
        first = self.run_case(independent_rows(), [primary, analysis(aid="second", outcome="y2")], correction="holm")
        second = self.run_case(independent_rows(), [primary, analysis(aid="second", outcome="y2")], correction="holm")
        self.assert_success(first[0], first[1])
        self.assert_success(second[0], second[1])
        self.assertRegex(first[1]["numeric_result_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(first[1]["numeric_result_sha256"], second[1]["numeric_result_sha256"])

    def test_incompatible_fallback_aborts_before_any_test(self):
        primary = analysis()
        primary["fallback"] = {"method": "friedman", "estimand": "Incompatible repeated-measures contrast"}
        completed, payload, output, _, _ = self.run_case(independent_rows(), [primary])
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(payload["results"], [])
        self.assertIn("requires design=repeated", payload["errors"][0]["error"])
        log = json.loads((output / "analysis_log.json").read_text(encoding="utf-8"))
        self.assertFalse(any(event["event"] == "primary" for event in log["events"]))

    def test_default_claim_context_and_row_independence_justification(self):
        spec = analysis()
        del spec["unit"]
        del spec["claim_context"]
        spec["row_independence_justification"] = "Each source row is a separately enrolled synthetic participant."
        completed, payload, _, _, _ = self.run_case(independent_rows(), [spec])
        self.assert_success(completed, payload)
        context = payload["results"][0]["claim_context"]
        self.assertEqual(context, {"allocation": "unknown", "analysis_intent": "exploratory", "adequately_powered": False})
        self.assertIn("Observed contrast (association)", payload["results"][0]["interpretation"])
        self.assertTrue(any("supplied justification" in warning for warning in payload["results"][0]["warnings"]))

    def test_sqlite_read_only_lineage_and_strict_json(self):
        self.counter += 1
        case = self.root / f"case_{self.counter}"
        case.mkdir()
        database = case / "data.sqlite"
        connection = sqlite3.connect(database)
        connection.execute("CREATE TABLE observations (unit TEXT, group_name TEXT, y REAL)")
        for row in independent_rows():
            connection.execute("INSERT INTO observations VALUES (?, ?, ?)", (row["unit"], row["group"], row["y"]))
        connection.commit()
        connection.close()
        spec_analysis = analysis(group="group_name")
        spec = {"table": "observations", "bootstrap": 0, "missing_tokens": ["", "NA"], "analyses": [spec_analysis]}
        spec_path = case / "spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        completed = subprocess.run([sys.executable, str(SCRIPT), "--input", str(database), "--spec", str(spec_path),
                                    "--output-dir", str(case / "out")], text=True, capture_output=True, check=False)
        payload = json.loads((case / "out" / "result.json").read_text(encoding="utf-8"))
        self.assert_success(completed, payload)
        self.assertEqual(payload["lineage"]["source_type"], "sqlite_read_only")
        self.assertEqual(payload["lineage"]["query"], 'SELECT * FROM "observations"')
        bad_spec = case / "bad.json"
        bad_spec.write_text('{"alpha": NaN, "analyses": []}', encoding="utf-8")
        failed = subprocess.run([sys.executable, str(SCRIPT), "--input", str(database), "--spec", str(bad_spec),
                                 "--output-dir", str(case / "bad_out")], text=True, capture_output=True, check=False)
        self.assertEqual(failed.returncode, 2)
        self.assertIn("strict", failed.stderr)


if __name__ == "__main__":
    unittest.main()
