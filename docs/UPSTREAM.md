# Upstream compatibility

Host behavior follows [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya) **v0.5.12**
(`a105ae3e720666d8b75907ce2e77576344829718`). CI checks that commit out into `.upstream`, runs its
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
| vega as the default engine (0.5.0): `Agent()` / `load()` with no checkpoint named, through `_AgentMeta` | `wants_vega` is ported and returns `True` only for an explicit `vegaml=` value, which is refused. With no checkpoint named, `Agent()` and `load()` load the classic checkpoint, as upstream does when vegaml is not installed, without upstream's "vegaml is not installed" warning, whose install hint does not apply here |
| `laya.Learner`, `laya.Escalator`, `laya.vllm_teacher` and `laya.learn` (vega's continuous learner and its teachers, 0.5.0 and 0.5.2; from 0.5.4 imported from the separately licensed `vegaml-learn` package) | Not exported |
| `laya.policy` manifest hardening (0.5.1): `questions.json` must be hashed, `key_id` must be a string, deeply nested JSON and non-object provenance are refused | `laya.policy` is a vegaml module and is not shipped (see the vegaml row) |
| Router vega lane built by the Router (`Router(vega=True)`, a reader name, or `"auto"` with vegaml installed) | `"auto"` never turns the lane on. `vega=True` raises `ImportError`. A reader name routes like upstream but raises `ImportError` when loaded |
| CPU sliding-window and packed-head fast paths in `DecisionModel`, `LAYA_CUDA_AMP` parsing | PyTorch execution details; exported graphs are unchanged |
| `agno<4` | The extra still pins `agno<2`; newer Agno majors were not tested here |

The lane itself is ported: `Router(vega=agent)` accepts an already built agent, for example
official `laya.Agent(vegaml=True)`, and then routes `image=`/`audio=`/`video=`, states past
`vega_over_tokens` and questions with fitted heads to it exactly as upstream does. Without a lane,
media arguments raise `ValueError`, and `laya-coreml-serve` and `RemoteRouter` refuse media as
upstream.

## Deliberate divergences

These fix defects that upstream v0.5.12 still has, under the policy in [AGENTS.md](../AGENTS.md).
All were first fixed in laya-mlx ([#26](https://github.com/mizorewww/laya-mlx/pull/26),
[#33](https://github.com/mizorewww/laya-mlx/pull/33),
[#48](https://github.com/mizorewww/laya-mlx/pull/48)). Each keeps upstream's public API and is
pinned by its own regression tests.

| Behavior | Upstream v0.5.12 | Core ML | Tests |
|---|---|---|---|
| Long-text window tokens | Decodes and re-encodes each window, which can add tokens and truncate its tail | Window objects reuse their original tokens; plain strings returned by hooks are re-encoded. Attribution still follows upstream's text-equality check | `tests/test_window_embedding_integrity.py` |
| Embedding cache invalidation | In-flight embeddings can repopulate a cleared cache | A generation counter prevents old calls from writing into the new cache | `tests/test_window_embedding_integrity.py` |
| Agno remote routing hints | `LayaAgnoRouter` and `LayaAgnoGuardrail` raise `TypeError` before sending a request with `task` or a string `lang_guess` | Forward supplied hints in the JSON body and omit unset hints; non-string remote `lang_guess` is still rejected | `tests/test_agno_remote.py` |
| `Router.predict_batch` grouping | Schemas serialized with `json.dumps`, so key `1` and `"1"` (or `True` and `"true"`) share a group and later requests receive the first request's key types | Grouping signature keeps Python key types and insertion order; equal schemas still share a batch | `tests/test_batch_key_types.py` |
| Serial hook timeout (`hooks_concurrent=False`) | The caller releases the lock when a hook times out while the hook is still running, so later serial hooks can overlap it | The worker holds the lock until the hook exits; `hooks_timeout` includes the lock wait, and a hook whose deadline passes while waiting is never invoked | `tests/test_hook_serialization.py` |

When an upstream release fixes one of these, adopt upstream's version and remove the row.

## v0.5.10 → v0.5.12 file inventory

`git diff v0.5.10 v0.5.12` (`e799f059..a105ae3e`, 137 commits including merges) touches 97 files
(3005 additions, 397 deletions). Of those, 17 files are under `laya/` and 14 under `tests/`; the
rest are upstream's TypeScript, Rust, .NET and Java SDKs, CI, docs and README.

| Upstream file | Port | Scope |
|---|---|---|
| `laya/agent.py` | `runtime.py`, `agent.py`, `ane.py`, `convert.py`, `torch_model.py` | `warmup` caps the row at `max_len` after narrowing markers to `max_len - 2`; `rl_agent_config.json` and `load_calibration` are read as `utf-8-sig`. `load()`'s new ONNX and vega option refusals need no port: every PyTorch, ONNX and `vegaml=` option is already refused here. |
| `laya/router.py` | `router.py` | `_takes_kwarg`; `lang`/`sort_by_length` passed to `system_one`/`predict_batch` only when the signature takes them, with no `TypeError`-text retry; `_repo_for` reports the vega reader for an explicit `model="vega"`/`task="vega"`; a failing usage or confidence-gate step after a prediction now reaches `on_error` and still runs `on_predict_end`. |
| `laya/structured.py` | `structured.py` | Duplicate labels checked before a two-valued boolean enum collapses to a noul; RFC 6901 `~1`/`~0` decoding in local `$ref`s; unions with non-object branches reach the path-qualified rejection; `noul`/`score` answers with no value are omitted. |
| `laya/cli.py` | `router_cli.py` | `--image`/`--audio`/`--video` count as answering modes for the `--explain` and `--min-confidence` guards. |
| `laya/integrations/langchain.py` | `integrations/langchain.py` | `LayaDecision(lang=..., min_confidence=...)`. |
| `laya/evals_cli.py`, `laya/_eval_policy.py` | same names | File paths in error messages are quoted with `'%s'` rather than `%r`. |
| `laya/lang.py`, `laya/email.py`, `laya/serve.py`, `laya/integrations/_errors.py`, `laya/integrations/agno.py` | same names | Docstrings and comments only. |
| `laya/onnx_agent.py`, `laya/vega.py`, `laya/video.py`, `laya/backends/__init__.py` | — | ONNX, vegaml and PyTorch-backend modules, not shipped. |
| `laya/__init__.py` | — | Version bump to 0.5.12. |
| `tests/test_cli.py`, `test_confidence.py`, `test_evals.py`, `test_hooks_api.py`, `test_langchain.py`, `test_router.py`, `test_router_vega.py`, `test_structured.py` | Run unchanged | Through `tests/test_official_contract.py`. |
| `tests/test_compile.py`, `test_temperature_loading.py` | `tests/test_upstream_0512.py` | Their new warmup-ceiling and BOM-config cases are host behavior and are pinned here; the rest of these suites needs PyTorch fixtures. |
| `tests/test_download.py`, `test_vega.py`, `test_tokenizer_cache.py`, `test_verify_checkpoints.py` | — | ONNXAgent, vegaml, Hub symlink cache and upstream's `verify/` tooling, not shipped. |

`tests/test_upstream_0512.py` pins the ported behavior in the portable suite.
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
assertions, expected values and public model names are upstream's. v0.5.1 through v0.5.12 add no
suites run here; v0.5.3's `test_router.py` cases run in the existing `router` suite, and the
`test_policy.py`, `test_vega.py` (including v0.5.4's learner messages) and ONNX changes of these
releases need vegaml or ONNX.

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

## Validation for 0.12.0

Automated port on a macOS runner (Apple silicon), on the release source:

| Check | Result |
|---|---|
| `python -u -X faulthandler -m pytest -q` | 396 passed, including 35 upstream suite wrappers, `tests/test_upstream_0512.py` and real conversion and inference of tiny models |
| `scripts/audit_public_api.py --package laya_coreml` | 352 surface entries, 0 unclassified differences |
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
git -C .upstream checkout a105ae3e720666d8b75907ce2e77576344829718
python scripts/audit_public_api.py --package laya_coreml
python -X faulthandler -m pytest -q
```

Linux runs the portable tests; conversion and inference tests need macOS. Real-bundle checks are
described in [CONTRIBUTING.md](../CONTRIBUTING.md).
