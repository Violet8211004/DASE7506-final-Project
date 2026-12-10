"""Recompute DASE7506 results from archived records; never call a model."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def recompute():
    manifest = read(HERE / "manifest.json")
    for filename, expected_hash in manifest["fixture_sha256"].items():
        actual = hashlib.sha256((HERE / "fixtures" / filename).read_bytes()).hexdigest()
        if actual != expected_hash:
            raise ValueError(f"Fixture hash differs: {filename}")
    samples = read(HERE / "fixtures/reference_samples.json")
    references = {}
    for sample in samples:
        if "labels" in sample:
            for dimension, value in sample["labels"].items():
                references[sample["point"], dimension] = value["my_score"]
        else:
            for value in sample["items"]:
                references[sample["point"], value["dimension"]] = value["my_score"]
    archive = read(HERE / "fixtures/grading_archive.json")
    exact_per_run, errors, per_item, confusion = [], [], {}, Counter()
    quotes = locatable = 0
    for run in archive["runs"]:
        seen = set()
        exact = 0
        for row in run["records"]:
            key = (row["knowledge_point"], row["dimension"])
            if key in seen:
                raise ValueError(f"Duplicate item: {key}")
            seen.add(key)
            reference = references[key]
            model = row["model_score"]
            if reference != row["reference_score"] or type(model) is not int or not 0 <= model <= 4:
                raise ValueError(f"Invalid score: {key}")
            error = abs(model - reference)
            errors.append(error)
            exact += error == 0
            per_item.setdefault(key, []).append(model)
            confusion[f"{reference}-{model}"] += 1
            for assessment in row["assessments"]:
                answer = assessment.get("answer") or ""
                for evidence in assessment["evidence"]:
                    quotes += 1
                    quote = evidence["quote"]
                    locatable += bool(quote) and quote in answer
        if seen != set(references):
            raise ValueError("Run does not cover the reference item set")
        exact_per_run.append(exact)
    runs = len(archive["runs"])
    return {
        "unique_items": len(per_item), "runs": runs, "scoring_events": len(errors),
        "exact_per_run": exact_per_run, "pooled_exact": sum(exact_per_run),
        "within_one": sum(error <= 1 for error in errors),
        "mae": float(Fraction(sum(errors), len(errors))),
        "stable_items": sum(len(scores) == runs and len(set(scores)) == 1 for scores in per_item.values()),
        "quotes": quotes, "locatable_quotes": locatable,
        "confusion": dict(sorted(confusion.items())),
    }


def run_tests(output: Path):
    manifest = read(HERE / "manifest.json")
    xml_path = output / "selected-tests.xml"
    result = subprocess.run([
        sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *manifest["test_modules"],
        "--basetemp", str(output / "pytest-temp"), "--junitxml", str(xml_path),
    ], cwd=PROJECT)
    if result.returncode:
        raise RuntimeError(f"Selected tests exited with {result.returncode}")
    suites = ET.parse(xml_path).getroot().findall("testsuite")
    counts = {key: sum(int(s.get(key, "0")) for s in suites)
              for key in ["tests", "failures", "errors", "skipped"]}
    if counts != {"tests": manifest["expected_selected_tests"], "failures": 0, "errors": 0, "skipped": 0}:
        raise ValueError(f"Selected test scope differs: {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", action="store_true", help="also run the exact 16-module regression scope")
    parser.add_argument("--output", type=Path, default=PROJECT / ".cache/dase7506-reproduction")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    actual = recompute()
    expected = read(HERE / "expected_results.json")
    if actual != expected:
        raise ValueError(f"Results differ.\nExpected: {expected}\nActual: {actual}")
    result = {"grading": actual, "grading_matches_expected": True,
              "source": "archived synthetic model outputs; no new inference"}
    if args.tests:
        result["selected_tests"] = run_tests(output)
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))
    print(f"Verified output: {output / 'results.json'}")


if __name__ == "__main__":
    main()
