# DASE7506 reproduction

This package reproduces the report's assessment table, confusion matrix counts, quotation audit, and selected 288-test regression result. It runs without API keys, network requests, or live model calls. The inspected implementation is commit `57349136e4a7e6666706c1d7acdd178c48e167a7`.

## Environment and setup

Use Python 3.12 and uv. Exact direct and transitive package versions are pinned in the root `uv.lock`; `pyproject.toml` specifies FSRS 6.3.2 and the test/MCP extras. Run these commands from the repository root on Windows, Linux, or macOS:

The verification environment used Python 3.12.14, FastAPI 0.143.3, FSRS 6.3.2, httpx 0.28.1, pathspec 0.12.1, Typer 0.27.2, uvicorn 0.54.0, pytest 8.4.2, and MCP 1.30.0. `uv lock --check --offline` passes for the supplied lockfile.

```sh
git clone https://github.com/zjsyxzjsyx/Koyo.git
cd Koyo
uv sync --locked --python 3.12 --extra test --extra mcp
uv run python repro/dase7506/reproduce.py
uv run python repro/dase7506/reproduce.py --tests
```

The first analysis command uses only Python's standard library. The second also executes the exact 16 test modules named in `manifest.json`. It requires 288 tests, zero failures, zero errors, and zero skips. Results are written to `.cache/dase7506-reproduction/results.json`; the test command also writes `selected-tests.xml`. An unavailable dependency or changed test count produces a failing exit status.

## Data and expected results

All required evaluation data are in `fixtures/`; no private database or download is required. `reference_samples.json` is the original public synthetic sample set. `grading_archive.json` exports the relevant dimension scores, questions, answers, rationales, evidence quotations, and source offsets from three archived runs. These are saved model outputs, not regenerated outputs. The archive contains 30 unique items and 90 scoring events. `manifest.json` records fixture SHA-256 hashes and the original database hashes for provenance. The reproduction command checks the fixture hashes and all reported counts against `expected_results.json`.

Expected values:

| Quantity | Expected |
|---|---:|
| Exact matches, runs 1 / 2 / 3 | 27 / 24 / 23 out of 30 |
| Pooled exact matches | 74/90 = 82.22% |
| Within one point | 88/90 = 97.78% |
| Mean absolute error | 0.20 |
| Items stable across runs | 23/30 = 76.67% |
| Quotations found in their source answers | 158/158 |

The confusion matrix is returned as `confusion`, with keys `reference-model`. Quotation correspondence means a nonempty stored quote occurs in its associated original answer; it does not establish the semantic correctness of the score.

## Running the application

Run a deterministic learning-and-review demonstration without credentials:

```sh
uv run python examples/demo.py
```

For the browser workbench demonstration used by the report:

```sh
uv run python repro/dase7506/demo_web.py --self-check
uv run python repro/dase7506/demo_web.py
```

The self-check exercises the actual local HTTP workflow and verifies a binary-search score of 93 and a next-review date of 2026-12-16. The serving command prints the local URL and keeps the workbench available until Ctrl+C. Each run creates a fresh directory under `.cache/`; an explicit `--output` directory must not contain an existing demonstration database. Demo data and model behavior are scripted and are separate from the archived grading evaluation.

For live inference, follow the root README's configuration instructions and run `uv run zhiqiu web --open`. The root `examples/grading_eval.py` can generate new paid model runs; it is not part of the offline reproduction command, and contemporary model outputs may differ from historical outputs.

## Checkpoints and scope

This project does not train an LLM or a scheduler, so there is no project-trained checkpoint to distribute. The reported analysis uses the bundled archived outputs and the ordinary FSRS package. Optional speech recognition weights are not needed for the reported results; the application can acquire them with `uv run zhiqiu voice install` if that separate feature is used. The runtime's prompts, configuration examples, skills, implementation, fixtures, and tests are supplied in the repository.

The reference scores are developer-defined judgments on synthetic development samples. Recomputing these results does not independently validate teaching quality, student learning, usability, or the current behavior of a model endpoint.
