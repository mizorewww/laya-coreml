# Upstream compatibility

Host behavior follows [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya) **v0.7.2**
(`15546aa3ef325fce31a319b7169f49b3bfb6047e`). CI checks that commit out into `.upstream`, runs its
unchanged host suites against this package on Linux and macOS, and audits the public API against
it. This page is the current record; what each release changed is in the
[changelog](../CHANGELOG.md). The policy for changes is in [AGENTS.md](../AGENTS.md).

## What is native

Prompts, validation, routing, hooks, calibration, evaluation, the routing CLI, HTTP, MCP and the
framework integrations are upstream's host code under the `laya_coreml` namespace, with upstream
`cli.py` as `router_cli.py` and the host half of `agent.py` in `runtime.py`. The differences below
come from the exported model and its runtime, not from different decision rules.

- Inference uses Core ML arrays. Logical batches are packed into the graph's fixed batch and
  option capacities; padding rows are removed before upstream decoding. Adaptive bundles hold
  B=1/2/4/16 graphs of the same checkpoint and a bounded shape cache (`shape_cache_size`).
- `agent.cfg["max_len"]` is bounded by the export's context capacity. `predict` truncates at that
  budget and reports it in `usage`; `predict_long` scans with it. A question head that cannot fit,
  too many options, or a per-call budget above the graph's capacity still fails. A 96-token ANE
  graph remains a 96-token graph.
- ANE exports support the sequential option layout only. Parallel-layout checkpoints need a
  matching general export; editing JSON cannot change a graph.
- FP16 Core ML and upstream FP32 differ slightly; the fixture checks probabilities within 0.02,
  token identity and selected labels.
- `device="cpu"` selects CPU and `device="mps"` selects CPU+GPU. `compute_units` also offers CPU+NE
  and ALL. Health and MCP status report `coreml:<compute_units>`; PyTorch and CUDA fields stay
  null. A positive `LAYA_THREADS` fails because Core ML's thread pools cannot be set.
- `backend` is `"coreml"`, `backend_object` is `None`, `dtype_for()` returns the export precision,
  and `set_backend()` raises. TileLang `accelerate()` returns `False` (raises with `strict=True`).
- Decision graphs do not expose encoder embeddings. `embed_fn_from_agent` names missing inputs,
  then raises `NotImplementedError`; pass an external embedder to the shortlist helpers and the
  MCP shortlist tool.
- Base inference imports neither PyTorch, Transformers nor MLX. Temperature fitting and the reward
  helpers use PyTorch through the `calibration` extra.
- The `crewai` and `demo` extras need different Rich majors and cannot share an environment.

## Artifact names, revisions and integrity

Routing metadata uses upstream repository names. The loader maps them to converted artifacts:

| Upstream source | Core ML artifact |
|---|---|
| `convaiinnovations/laya` root | `aac6fef/laya-coreml` |
| `convaiinnovations/laya`, `subfolder="multilingual"` | `aac6fef/laya-multilingual-coreml` |
| `convaiinnovations/laya`, `subfolder="typed-decisions"` | `aac6fef/laya-typed-decisions-coreml` |

The two upstream standalone family repositories map to the same artifacts. Explicit Core ML
repository names and local bundles also work. Weights are not in the wheel.

Source and converted repositories have different histories. `LAYA_REVISION=reviewed` and audited
source SHAs map to a reviewed converted SHA; unsupported source revisions fail instead of selecting
unrelated weights. Explicit Core ML revisions are forwarded unchanged, and `agent.revision` reports
the snapshot actually downloaded. `expected_sha256` verifies paths in the converted bundle before
loading, so use converted digests, not a source `model.safetensors`. The
[artifact audit](../benchmarks/results/official-v041-artifact-audit.json) records the audited
source and converted revisions.

## Not included

These exist upstream and are refused by name here rather than emulated:

| Upstream feature | Here |
|---|---|
| PyTorch/CUDA/TileLang backends, `torch.compile` controls, ONNX (`onnx_path`, `ONNXAgent`, `--onnx` evaluation) | `ValueError` naming official laya |
| Training and fine-tuning CLI | Not shipped |
| vegaml engine: `Agent(vegaml=...)`, `load(vegaml=...)`, `VegaAgent`, `laya.vega`, `laya.video`, `laya.policy` | `vegaml=None`/`False` are accepted; any other value raises `ValueError`. `VegaAgent` is not exported and `vegaml`/`cryptography` are not dependencies |
| Running the heads shipped in `laya.fitted` (0.6.0): `VegaAgent(fitted=...)`, `fitted_routes`, `FittedQuestion.head()` | The module and its data are upstream's, unchanged, as `laya_coreml.fitted`; the catalogue (`names`, `questions`, `describe`) and matching (`match`, `router_match`, `sends_to_vega`) work here. Reading a question with a head needs vegaml's engine, so `FittedQuestion.head()` raises `ImportError` for `vegaml` |
| `laya.Learner`, `laya.Escalator`, `laya.vllm_teacher` and `laya.learn` (vega's continuous learner and its teachers, 0.5.0 and 0.5.2; from 0.5.4 imported from the separately licensed `vegaml-learn` package) | Not exported |
| `laya.policy` manifest hardening (0.5.1): `questions.json` must be hashed, `key_id` must be a string, deeply nested JSON and non-object provenance are refused | `laya.policy` is a vegaml module and is not shipped (see the vegaml row) |
| Router vega lane built by the Router (`Router(vega=True)`, a reader name, or `"auto"` with vegaml installed) | `"auto"` never turns the lane on, so `laya-coreml-serve` and the MCP server have no lane and `LAYA_VEGA_DEFAULT` changes nothing there. `vega=True` raises `ImportError`, so upstream's `router_match` path for a lane on the default reader is unreachable. A reader name routes like upstream (it counts no shipped heads, as upstream) but raises `ImportError` when loaded |
| CPU sliding-window and packed-head fast paths in `DecisionModel`, `LAYA_CUDA_AMP` parsing, CUDA linear weights cast once under autocast (0.7.1) | PyTorch execution details; exported graphs are unchanged |
| `agno<4` | The extra still pins `agno<2`; newer Agno majors were not tested here |

`wants_vega` and the default are upstream's: since 0.6.0 only an explicit `vegaml=` asks for vega,
which this distribution refuses, and `Agent()` / `load()` with no checkpoint named load the English
checkpoint (vega was upstream's default from 0.5.0 to 0.5.13; this package never followed it).

The lane itself is ported: `Router(vega=agent)` accepts an already built agent, for example
official `laya.Agent(vegaml=True)`, and then routes `image=`/`audio=`/`video=`, states past
`vega_over_tokens`, questions with fitted heads, and questions whose shipped head the agent's
`fitted_routes` names for a workflow that `fitted.sends_to_vega` (tool-calling, model-routing,
ai-ops-triage) to it exactly as upstream does, batched or alone. `vega_default` /
`LAYA_VEGA_DEFAULT` and the matching `preload` choice are ported unchanged. Without a lane,
media arguments raise `ValueError`, and `laya-coreml-serve` and `RemoteRouter` refuse media as
upstream.

## Deliberate divergences

These fix defects that upstream v0.7.2 still has, under the policy in [AGENTS.md](../AGENTS.md).
All were first fixed in laya-mlx ([#26](https://github.com/mizorewww/laya-mlx/pull/26),
[#33](https://github.com/mizorewww/laya-mlx/pull/33),
[#48](https://github.com/mizorewww/laya-mlx/pull/48)). Each keeps upstream's public API and is
pinned by its own regression tests.

| Behavior | Upstream v0.7.2 | Core ML | Tests |
|---|---|---|---|
| Long-text window tokens | Decodes and re-encodes each window, which can add tokens and truncate its tail | Window objects reuse their original tokens; plain strings returned by hooks are re-encoded. Attribution still follows upstream's text-equality check | `tests/test_window_embedding_integrity.py` |
| Embedding cache invalidation | In-flight embeddings can repopulate a cleared cache | A generation counter prevents old calls from writing into the new cache | `tests/test_window_embedding_integrity.py` |
| Serial hook timeout (`hooks_concurrent=False`) | The caller releases the lock when a hook times out while the hook is still running, so later serial hooks can overlap it | The worker holds the lock until the hook exits; `hooks_timeout` includes the lock wait, and a hook whose deadline passes while waiting is never invoked | `tests/test_hook_serialization.py` |

When an upstream release fixes one of these, adopt upstream's version and remove the row.
v0.7.2 fixed `Router.predict_batch` grouping: its signature now pairs `_question_schema` with
`_question_key_types`, so question ids and choice labels `1` and `"1"` (or `True` and `"true"`) no
longer share a group. That row is gone and `_question_schema` is upstream's again; upstream's
`test_router_batch.py` cases run unchanged, and `tests/test_batch_key_types.py` stays as a boundary
check. Its former case for key types nested inside `instructions` was dropped: instructions are
rendered with `json.dumps`, so those schemas produce the same prompt and answers.
v0.7.1 fixed the Agno remote routing hints (`_call_remote` takes `task` and `lang_guess`); that row
is gone, upstream's `test_agno.py` cases for it run unchanged, and `tests/test_agno_remote.py` stays
as a boundary check of the same upstream behavior.

## v0.7.1 → v0.7.2 file inventory

`git diff v0.7.1 v0.7.2` (`ea0e4d3c..15546aa3`, 30 non-merge commits) touches 127 files
(28,247 additions, 1,131 deletions). Of those, 7 files are under `laya/` and 6 under `tests/`; the
rest are upstream's Java, .NET, Rust, TypeScript and Go SDKs, `sdk/` fixtures, a workflow,
`docs/`, README, Nix and `pyproject.toml` (version only).

| Upstream file | Port | Scope |
|---|---|---|
| `laya/email.py` | `email.py` | `Begin forwarded message:` is a quote header; a header cuts only below text of the message's own, so a forward or a header-first reply keeps what follows the header (`_HEADER_FIELD`, `_is_quote_header`). |
| `laya/calibrate.py` | `calibrate.py` | `records_from_labeled` returns logits in the caller's option order under `option_order` (`unpermute_probs`). |
| `laya/evals.py` | `evals.py` | `questions_fingerprint` hashes non-string choice keys as ordered pairs; `_chunk_signature` keeps key types when grouping batch chunks; `_label_warnings` in `EvalReport.to_markdown`; a case counts once per distinct tag in tag slices; `_numeric_confidence`. |
| `laya/evals_cli.py` | `evals_cli.py` | `run` warns about unscored labels; a baseline comparison warns when the confidence source (`answer_confidence` / `confidence`) changed. |
| `laya/router.py` | `router.py` | `_question_key_types` joins the batch grouping signature (former divergence; `_question_schema` is upstream's again). |
| `laya/__init__.py` | — | Version string only. |
| `laya/vega.py` | — | vegaml module, not shipped (the vega Router reads a structured state's language value by value). |
| `tests/test_email.py`, `test_evals.py`, `test_router_batch.py` | Run unchanged | Through `tests/test_official_contract.py`. |
| `tests/test_calibrate.py` | — | Not run whole (PyTorch fitting); its new `option_order` assertions are repeated in `tests/test_upstream_072.py`. |
| `tests/test_vega.py` | — | vegaml suite. |
| `tests/test_audit_scope.py` | — | Upstream's CI workflow audit. |

`tests/test_upstream_072.py` pins the ported calibration behavior in the portable suite.
The v0.6.0 → v0.7.1 release warned for unreachable `temperature_by_options` buckets, added
reliability tables, hardened structured answers, tool selection and the remote MCP client, matched
`laya.fitted` labels regardless of case and spacing, and retired in-flight Router builds whose
registration is replaced; `tests/test_upstream_071.py` pins that behavior.
The v0.5.13 → v0.6.0 release made the English encoder the default again, added `laya.fitted`,
`Router(vega_default=...)` and `LAYA_VEGA_DEFAULT`, and routed the `sends_to_vega` workflows to an
attached lane; `tests/test_upstream_060.py` pins that behavior.
The v0.5.12 → v0.5.13 release refused `--batch` combined with media flags in the routing CLI and
let `OptionStabilityHook` read a single answer dict; `tests/test_upstream_0513.py` pins that
behavior.
The v0.5.10 → v0.5.12 release capped `warmup` rows at `max_len`, read configs and calibration files
as `utf-8-sig`, omitted valueless structured answers, decoded RFC 6901 `$ref` escapes, passed
`lang`/`sort_by_length` by signature, reported vega's repo for an explicit `model="vega"`, counted
media flags as CLI answering modes and added `LayaDecision(lang=..., min_confidence=...)`;
`tests/test_upstream_0512.py` pins that behavior.
The v0.5.8 → v0.5.10 releases changed only upstream's README and version strings.
The v0.5.5 → v0.5.8 release ported boolean choice labels, the omission of off-option choice
answers in `laya_coreml/structured.py`, and the open-bind warning in `laya_coreml/serve.py`; its
learner re-export removals change nothing here. `tests/test_upstream_058.py` pins that behavior.
The v0.5.4 → v0.5.5 release changed only upstream's README and version strings.
The v0.5.3 → v0.5.4 release moved `laya.Learner`, `laya.Escalator` and `laya.vllm_teacher` to the
separately licensed `vegaml-learn` package; they are vegaml-only and not shipped, and
`tests/test_upstream_054.py` pins their absence.
The v0.5.2 → v0.5.3 release ported upstream's unaccented and closed-class Spanish and Portuguese
stopwords and the elided Italian `qual` into `laya_coreml/lang.py`; `tests/test_upstream_053.py`
compares the tables with the pinned checkout. Its vegaml label translation and ONNX changes are
not shipped.
The v0.5.1 → v0.5.2 release re-exported vegaml's `laya.Escalator` and `laya.vllm_teacher`, which
are not exported; `tests/test_upstream_052.py` pins their absence.
The v0.5.0 → v0.5.1 release changed only vegaml modules and the `_resolve_log_level` docstring in
`laya/serve.py`; `tests/test_upstream_051.py` pins the resolver.
The v0.4.37 → v0.5.0 release ported `wants_vega` and `load(model_id_or_path=None)`; see the 0.8.0
entry of the [changelog](../CHANGELOG.md).
The v0.4.35 → v0.4.37 releases changed only upstream's README, version strings and packaging.
The v0.4.34 → v0.4.35 release changed only upstream's TypeScript SDK and added two `hooks_api`
export checks, which run unchanged. The v0.4.17 → v0.4.34 host merge is described in the 0.7.0
entry of the [changelog](../CHANGELOG.md).

Changes to upstream's other SDKs, training and research tools, notebooks and deployment files are
outside this package.

## How upstream assertions run

`tests/test_official_contract.py` compares upstream host method ASTs, runs both implementations on
identical inputs and deterministic logits, and runs 35 pinned upstream suites through
`scripts/run_official_test.py`. The AST checks normalize only the two token-preserving expressions
in `_encode_state` and `predict_long`; the rest of both methods remains pinned. The adapter rewrites the `laya` namespace and mock targets;
assertions, expected values and public model names are upstream's. v0.5.1 through v0.7.2 add no
suites run here; v0.5.3's `test_router.py` and v0.7.1's router, router_vega, structured, hooks,
option_stability, evals, agno, tools and mcp_remote cases run in the existing suites, and the
`test_policy.py`, `test_vega.py` (including v0.5.4's learner messages), `test_verify_checkpoints.py`,
v0.6.0's and v0.7.1's `test_fitted.py` and ONNX changes of these releases need vegaml or ONNX.
v0.7.1's `test_runtime_fixes.py` and `test_attention_dynamic_shapes.py` additions are PyTorch-only.
v0.7.2's email, evals and router_batch cases run in the existing suites; its `test_vega.py` cases
need vegaml and its `test_calibrate.py` cases are repeated in `tests/test_upstream_072.py`.

Excluded as backend-specific:

- ONNX assertions in the hooks, hooks API, evals API, structured and confidence suites; `VegaAgent`
  in the hooks API signature loop.
- Six TileLang/PyTorch padding checks in the confidence suite.
- Torch device, thread and status checks in the serve and MCP suites, replaced by Core ML boundary
  tests.
- The training CLI help assertion.
- One `router_vega` test that needs vegaml installed to turn the lane on by itself, and one
  `langchain_native_policy` test that imports `laya.vega`.

Upstream's full calibration, revision-pinning, long-prediction, batch-prediction,
temperature-loading and shortlist suites mix host assertions with Torch or ONNX fixtures and are
not run whole. Their changed host behavior is covered by `tests/test_upstream_0417.py`,
`tests/test_upstream_0434.py` and the native tests. Some upstream assertions read upstream's docs
and examples, so the pinned checkout must be complete.

### Idle-window test adaptation

Upstream's idle-unload fixture uses a 200 ms threshold and expects an observing thread's
`Event.wait(0.1)` to return before the unload. On a busy macOS runner the observer can resume after
the full 200 ms, so the observation fails even when the unload happened on time; the same assertion
failed against unmodified upstream
([run](https://github.com/mizorewww/laya-mlx/actions/runs/39355649931)).

The adapter therefore records inference completion on the worker, and `BlockingRouter.unload`
asserts that at least 0.2 seconds elapsed before it signals `unloaded`. An early unload raises and
also fails the existing bounded wait. All eight batch, cancellation and failure combinations, the
no-overlap assertion and the eventual-unload timeouts remain; there is no retry, skip, xfail,
larger threshold or runtime change. `tests/test_idle_test_adapter.py` drives the transformed
fixture with a controlled clock: unloading at 100 or 199 ms must fail, at 201 ms or later must
pass. The transformer fails if the fixture's expected markers disappear.

## Validation for 0.16.0

Automated port on a macOS runner (Apple silicon), on the release source:

| Check | Result |
|---|---|
| `python -u -X faulthandler -m pytest -q` | 447 passed, including 35 upstream suite wrappers (with v0.7.2's email, evals and router_batch cases), `tests/test_upstream_072.py` and real conversion and inference of tiny models |
| `scripts/audit_public_api.py --package laya_coreml` | 368 surface entries, 0 unclassified differences |
| `ruff check .`, `ruff format --check .` | Passed |
| `python -m build`, `twine check --strict` | Passed for wheel and sdist |

Not re-run for this release: real-bundle validation (`benchmarks.validate`,
`benchmarks.release_validate`) and the clean inference-only wheel smoke test; they run on Apple
hardware after the automated release. Model bundles and exported graphs are unchanged since 0.7.0,
which re-checked the three published adaptive FP16 bundles against the golden fixture (63/63
selected answers, 100 stable calls each). The golden fixture was generated from upstream v0.4.12.
Performance and energy were not re-measured.

## Reproduce

```bash
uv sync --extra convert --extra dev --extra reference --extra serve --extra mcp --extra structured
git clone https://github.com/NandhaKishorM/laya .upstream
git -C .upstream checkout 15546aa3ef325fce31a319b7169f49b3bfb6047e
python scripts/audit_public_api.py --package laya_coreml
python -X faulthandler -m pytest -q
```

Linux runs the portable tests; conversion and inference tests need macOS. Real-bundle checks are
described in [CONTRIBUTING.md](../CONTRIBUTING.md).
