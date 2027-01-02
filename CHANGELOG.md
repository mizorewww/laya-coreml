# Changelog

Each release names the upstream [Laya](https://github.com/NandhaKishorM/laya) revision whose host
behavior it follows. Detailed records live in [docs/](docs/README.md).

## 0.16.0 — 2027-01-02

Follows upstream **v0.7.2** (`15546aa3`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- `clean_email_body` treats `Begin forwarded message:` as a quote header, and a header now cuts
  only below text of the message's own: a forwarded message, or a reply written under the quote
  header, keeps the text that follows the header instead of coming back empty.
- `records_from_labeled` records logits in the order a question's options are written, whatever
  `option_order` showed the model, so temperature fitting pairs them with the right targets.
- `Router.predict_batch` and `evaluate` keep question ids and choice labels `1` and `"1"` (or
  `True` and `"true"`) apart when grouping a batch, and `questions_fingerprint` tells non-string
  choice keys from their string spelling. Ordinary JSON questions keep their old fingerprint.
- `EvalReport.to_markdown` and `laya-coreml-evals run` warn when an accuracy or MAE metric could
  score only some labels of its answer type. Comparing to a baseline warns when the confidence
  field a metric reads (`answer_confidence` or `confidence`) changed between the runs.
- Tag slices count a case once per distinct tag.
- The `Router.predict_batch` grouping divergence is removed: upstream now keeps the key types
  with `_question_key_types`, and `_question_schema` is upstream's again. Three deliberate
  divergences remain.
- Upstream's `laya.vega` and other-SDK changes are not shipped.
- Added `tests/test_upstream_072.py`. The pin, API audit and documentation move to v0.7.2.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.15.0 — 2026-12-29

Follows upstream **v0.7.1** (`ea0e4d3c`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- A `temperature_by_options` key that no question can ask for (for example `"choise:3-5"`) now
  raises a `RuntimeWarning` naming it, when it comes from a checkpoint, a calibration JSON or a
  `lang_temperatures` override. The table still loads unchanged. New
  `common.TEMP_BUCKETS`, `unreachable_temperature_buckets` and
  `warn_unreachable_temperature_buckets`.
- `EvalReport.reliability(dimension=None, bins=15)` and `evals.reliability_table` return
  reliability-diagram rows whose count-weighted gaps add up to the report's `ece`.
- `decide` / `DecisionResult` omit a boolean or score field whose answer holds `null`, a
  non-numeric string, a non-finite or overflowing number, or a non-mapping `probabilities`,
  instead of raising or reading `NaN` as `False`.
- `LayaToolSelector` treats an overflowing or non-finite probability as malformed and uses its
  fallback tool. `RemoteRouter` (MCP remote) no longer follows redirects, and a non-numeric
  `timeout` raises `ValueError`.
- `OptionStabilityHook` reads `option_layout` from `agent.cfg` first, then `agent.config`, then
  `agent.parallel_options`, so it runs rename-only probes on parallel-layout agents.
- `laya_coreml.fitted` matches option labels regardless of letter case and spacing, as
  documented, and re-keys a head's calibration onto the caller's labels.
- `Router.register` and `unregister` retire an in-flight build of the replaced registration:
  callers already waiting for it still get its agent, but it is not cached under the new
  source. An attached vega agent's fitted routes keep routing after it is evicted.
- The Agno remote routing hints divergence is removed: upstream now forwards `task` and
  `lang_guess` in the request body as this package already did. Four deliberate divergences
  remain.
- Upstream's PyTorch changes (linear weights cast once on CUDA, attention projection layout),
  ONNX and `laya.vega` changes are not shipped.
- Added `tests/test_upstream_071.py`; the `router_vega` suite now runs with the same `load` mock
  target as the router suites. The pin, API audit and documentation move to v0.7.1.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.14.0 — 2026-12-10

Follows upstream **v0.6.0** (`a3f64e75`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- `Router(vega_default=None)` and `LAYA_VEGA_DEFAULT`: with a vega lane attached
  (`Router(vega=agent)`), `True` sends all text to it unless `model=` or `task=` names an encoder,
  and `False` keeps all text the encoders can read on them. `preload()` and the MCP server's
  startup preload build the lane when it reads all text. `laya-coreml-serve` and the MCP server
  build no lane, so the variable changes nothing there.
- With an attached official vega agent, a question its `fitted_routes` answers with a shipped head
  of tool-calling, model-routing or ai-ops-triage (`fitted.sends_to_vega`) routes the call to the
  lane, and `route_batch` / `predict_batch` send such a request where it would go alone.
- New `laya_coreml.fitted` module, also reachable lazily from `import laya_coreml`: upstream's catalogue,
  matching and 13 shipped heads (1.4 MB of data, unchanged). Running a head needs vegaml, so
  `FittedQuestion.head()` raises `ImportError` here.
- `wants_vega` and `load()` documentation follow upstream's return to the English encoder as the
  default; behavior here is unchanged, since this package never made vega the default.
- Upstream's `laya.vega` changes (`VegaAgent(fitted=...)`, shipped-head calibration,
  `laya.vega.Router`) need vegaml and are not shipped; `tests/test_fitted.py` needs vegaml and is
  pinned host-side instead.
- Added `tests/test_upstream_060.py`; the pin, API audit and documentation move to v0.6.0. All five
  deliberate divergences remain, since upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.13.0 — 2026-12-08

Follows upstream **v0.5.13** (`f6b464f3`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- `laya-coreml-router` refuses `--batch` combined with `--image`, `--audio` or `--video` (exit 2)
  instead of silently dropping the media flag and, with it, the `--min-confidence` routing
  refusal.
- `OptionStabilityHook` reads a single answer dict in `ctx.results`, the shape an official
  `VegaAgent` hands its end hooks through a `Router(vega=agent)` lane, so its probe answers no
  longer leak to the caller there.
- Upstream's `laya.policy`, `laya.vega`, `verify/` tooling, TypeScript and Java changes are
  outside this package.
- Added `tests/test_upstream_0513.py`; the pin, API audit and documentation move to v0.5.13. Both
  deliberate divergences remain, since upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.12.0 — 2026-12-03

Follows upstream **v0.5.12** (`a105ae3e`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- Structured outputs omit a boolean or score field whose answer carries no value, instead of
  returning `False` or the field's `minimum`. Local `$ref`s decode RFC 6901 escapes (`~1`, `~0`),
  a boolean enum with duplicate labels is refused, and a union with non-object branches is
  rejected by path.
- `Router.predict` and `Router.predict_batch` pass `lang` and `sort_by_length` only to an agent
  whose signature takes them. A `TypeError` raised inside the agent is no longer retried, so the
  agent's own error reaches the caller. If usage aggregation or the confidence gate fails after a
  prediction, `on_error` now runs and `on_predict_end` still runs.
- An explicit `model="vega"` or `task="vega"` route reports the vega reader's repo, not `None`.
- `laya-coreml-router` counts `--image`/`--audio`/`--video` as answering modes: `--explain` is
  refused beside them and `--min-confidence` is accepted.
- `LayaDecision` accepts `lang` and `min_confidence`.
- `warmup(shapes=...)` never submits a row wider than `max_len`. Checkpoint configs and
  calibration files that start with a UTF-8 BOM now load.
- Evaluation CLI errors quote file paths as `'path'`.
- Upstream's ONNX, vegaml, TypeScript, Rust, .NET and Java changes are outside this package.
- Added `tests/test_upstream_0512.py`; the pin, API audit and documentation move to v0.5.12. Both
  deliberate divergences remain, since upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.11.1 — 2026-12-01

Follows upstream **v0.5.10** (`e799f059`). [Compatibility record](docs/UPSTREAM.md).
Host behavior and model bundles are unchanged; no reconversion is needed.

- Upstream v0.5.9 and v0.5.10 change only its README (a continuous-learning note for vega) and
  version strings. No upstream host code or test changed, so nothing is ported.
- The pin, API audit and documentation move to v0.5.10. Both deliberate divergences remain, since
  upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.11.0 — 2026-11-30

Follows upstream **v0.5.8** (`3ae0152e`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- Structured outputs label boolean choice options with their JSON spelling: `{"const": true}`
  now asks for `"true"` instead of `"True"`, and an enum holding both `True` and `"true"` is
  refused as colliding. Answers written as `"True"`/`"False"` no longer match those options.
- `answers_to_json` and `decide` omit a choice answer that names none of the field's options
  (or has no `choice` key) instead of returning the raw label, which could break the schema.
  `decide(..., return_details=True)` still reports its confidence and probabilities.
- `laya-coreml-serve` logs one warning at startup when it binds a non-loopback address without
  `LAYA_API_KEY`. The default bind stays `0.0.0.0`.
- Upstream v0.5.7 removes the `Learner`, `Escalator` and `vllm_teacher` re-exports, which were
  never exported here. Its TypeScript, Rust, C++ and research changes are outside this package.
- Added `tests/test_upstream_058.py`; the pin, API audit (now 352 entries) and documentation move
  to v0.5.8. Both deliberate divergences remain, since upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.10.2 — 2026-11-26

Follows upstream **v0.5.5** (`8f445c62`). [Compatibility record](docs/UPSTREAM.md).
Host behavior and model bundles are unchanged; no reconversion is needed.

- Upstream v0.5.5 changes only its README (the paper citation moves to the top) and version
  strings. No upstream host code or test changed, so nothing is ported.
- The pin, API audit and documentation move to v0.5.5. Both deliberate divergences remain, since
  upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.10.1 — 2026-11-25

Follows upstream **v0.5.4** (`60a6ce91`). [Compatibility record](docs/UPSTREAM.md).
Host behavior and model bundles are unchanged; no reconversion is needed.

- Upstream v0.5.4 now imports `laya.Learner`, `laya.Escalator` and `laya.vllm_teacher` from the
  separately licensed `vegaml-learn` package (free for noncommercial use) instead of vegaml. They
  belong to vega's continuous learner, which is not shipped here, so none is exported and
  `vegaml-learn` is not a dependency. No upstream host code changed.
- Added `tests/test_upstream_054.py`; the pin, API audit and documentation move to v0.5.4. Both
  deliberate divergences remain, since upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.10.0 — 2026-11-23

Follows upstream **v0.5.3** (`abefd7d9`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- Short Spanish and Portuguese messages written without accents (`no puedo entrar a mi cuenta`,
  `como faco para reembolsar?`) are now detected as non-English and route to the multilingual
  model, also when an English header shares the state. This ports upstream's added stopwords,
  including the elided Italian `qual`; English controls such as "MIS report" still route english.
- Upstream's translation of vegaml choice labels back to the caller's labels belongs to the vegaml
  engine, which is not shipped here. Its ONNX export fixes are outside this package.
- Added `tests/test_upstream_053.py`; the pin, API audit and documentation move to v0.5.3. Both
  deliberate divergences remain, since upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.9.1 — 2026-11-21

Follows upstream **v0.5.2** (`e150aa92`). [Compatibility record](docs/UPSTREAM.md).
Host behavior and model bundles are unchanged; no reconversion is needed.

- Upstream v0.5.2 re-exports vegaml's teacher for the continuous learner as `laya.Escalator` and
  a self-hosted teacher as `laya.vllm_teacher`. Like `laya.Learner`, both belong to the vegaml
  engine, which is not shipped here, so neither is exported. No upstream host code changed.
- Added `tests/test_upstream_052.py`; the pin, API audit and documentation move to v0.5.2. Both
  deliberate divergences remain, since upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.9.0 — 2026-11-21

Follows upstream **v0.5.1** (`090c540e`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- `LAYA_LOG_LEVEL` handling is unchanged: names are still stripped and lowercased before they
  reach uvicorn, which matters on uvicorn 0.27–0.44. The resolver's docstring follows upstream.
- Upstream's `laya.policy` manifest hardening and `VegaAgent`'s `questions.json` hashing belong
  to the vegaml engine, which is not shipped here.
- Added `tests/test_upstream_051.py`; the pin, API audit and documentation move to v0.5.1.

## 0.8.0 — 2026-11-19

Follows upstream **v0.5.0** (`182a4eb8`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- `load()` now takes `model_id_or_path=None` like upstream; with no checkpoint named it loads the
  default `convaiinnovations/laya` artifact as before.
- Upstream v0.5.0 makes vegaml's engine (vega) the default for `laya.Agent()` and `laya.load()`
  when vegaml is installed. This distribution ships no vegaml engine, so both keep loading the
  classic checkpoint, which is upstream's own fallback without vegaml. `wants_vega` is ported;
  an explicit `vegaml=` value is still refused.
- Upstream's new `laya.Learner` (vegaml's continuous learner) is not exported here.
- The pin, API audit and compatibility record now name v0.5.0. Both deliberate divergences remain,
  since upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.7.2 — 2026-11-18

Follows upstream **v0.4.37** (`d1282e79`). [Compatibility record](docs/UPSTREAM.md).
Host behavior and model bundles are unchanged; no reconversion is needed.

- Upstream v0.4.36 and v0.4.37 change only upstream's README, version strings and packaging. The
  Python host code and tests are unchanged, so laya-coreml's behavior is the same as 0.7.1.
- The pin, API audit and compatibility record now name v0.4.37. Both deliberate divergences remain,
  since upstream still has those defects.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.7.1 — 2026-11-18

Follows upstream **v0.4.35** (`b1d65695`). [Compatibility record](docs/UPSTREAM.md).
Host behavior and model bundles are unchanged; no reconversion is needed.

- Upstream v0.4.35 adds HTTP routing snapshots to its TypeScript SDK only. The Python host code is
  unchanged, so laya-coreml's behavior is the same as 0.7.0.
- The pin, API audit and compatibility record now name v0.4.35; upstream's two new `hooks_api`
  export checks run unchanged.
- Validation: full test suite, API audit, lint and build checks on macOS. Real-bundle checks were
  not re-run for this release.

## 0.7.0 — 2026-11-16

Follows upstream **v0.4.34** (`80a1da1f`). [Compatibility record](docs/UPSTREAM.md).
Model bundles are unchanged; no reconversion is needed.

- **Routing without inference:** `POST /v1/route` on `laya-coreml-serve`, and `explain` on the MCP
  `laya_route` and `laya_route_batch` tools, return the decision and its language diagnostic.
- **Router vega lane:** `Router(vega=agent)` sends images, audio, video, over-long states and
  questions with fitted heads to an already built vega agent. laya-coreml does not include the
  vegaml engine: `Agent(vegaml=True)`, `load(vegaml=True)` and `Router(vega=True)` raise, and the
  lane is off by default.
- **LangChain:** `LayaRouter(decision_policy="native")` follows an answer's `auto`/`review` route.
  `LayaToolSelector` accepts a per-bucket `min_confidence` map.
- **Stricter validation (may raise where 0.6.1 accepted input):** a non-integer `batch_size`,
  malformed checkpoint source pairs, decisions naming an agent or choice outside the list,
  non-array `anyOf`/`oneOf`, wide integers in calibration bins, and media keys in HTTP bodies.
- **Fixes:** temperatures, confidences and guard values written as integers wider than a double no
  longer crash a load or a decision; BOM-prefixed eval datasets and reports are read;
  `OptionStabilityHook` no longer counts a rename probe identical to the original question;
  an over-nested `LAYA_SHA256_DIGESTS` is a configuration error.
- **Faster:** calibration fitting is vectorized, and routing skips hook dispatch when no hook
  implements `on_route`.
- The server logs one warning per request when a state was truncated.
- Docs and tests: one evergreen `docs/UPSTREAM.md` replaces the per-version migration records;
  local tests that duplicated the pinned upstream suites were removed.
- Validation: full test suite on macOS; the three published adaptive FP16 bundles re-checked
  against the golden fixture (63/63 selected answers, 100 stable calls each). Performance figures
  were not re-measured for this release.

## 0.6.1 — 2026-10-29

- **Fix:** `predict_batch` no longer groups integer or boolean keys with their string equivalents
  (`1` vs `"1"`), which returned the wrong key types for later requests.
- **Fix:** with `hooks_concurrent=False`, a timed-out hook keeps the serialization lock until it
  exits, and a hook whose deadline passes while waiting is never called.
- Both are ported from laya-mlx 0.6.0 and documented as divergences from upstream v0.4.17.
- The compatibility policy now allows documented, tested fixes for upstream defects.

## 0.6.0 — 2026-10-29

Follows upstream **v0.4.17** (`fe9a6c35`).
Model bundles are unchanged; no reconversion is needed.

- **Language routing:** `detect_language(..., explain=True)` and `Router.route(..., explain=True)`
  report why a language was chosen; updated Unicode script lookup and English/Vietnamese detection.
- **Long documents:** answer attribution survives end hooks that reorder results; missing
  answers raise, and replaced or edited answers carry no misleading window attribution.
- **Stricter validation (may raise where 0.5.1 accepted input):** reliability calibration
  precision, malformed integration responses, evaluation cardinality and metric checks, confidence
  overflow and digest paths.
- **HTTP and CLI:** request-body deadlines, batch token budgets, configurable remote User-Agent,
  BOM-aware input files; the native CLI reports read/encoding/JSON errors before loading a model.
- CI gates on the public API audit; the release-validation reference targets v0.4.17.
- Validation: full test suite on Linux and macOS 26; published adaptive FP16 bundles re-checked
  against the golden fixture. Performance figures were not re-measured for this release.

## 0.5.1 — 2026-10-20

Follows upstream **v0.4.12** (`ffc14201`). [Release notes](docs/RELEASE_0_5_1.md) ·
[qualification](docs/QUALIFICATION_0_5_1.md).

- Fixes a native GIL-state crash on macOS 26 when the shape cache admitted new shapes: extra
  execution instances now reuse the base model's compiled artifact.
- Publishes six adaptive bundles (English, multilingual and typed-decisions, FP16 and FP32).

## 0.5.0 — tagged 2026-10-20, not published

Upstream v0.4.12 migration.
The tag failed the macOS release gate and was never uploaded to PyPI; 0.5.1 replaces it.

- Native B=1/2/4/16 adaptive batch bundles, dense sequence buckets and a bounded shape cache.
- Batch, long-text, structured decisions, hooks, calibration, evaluation, HTTP/MCP and integrations
  aligned with v0.4.12.

## 0.4.0 — 2026-10-10

Aligns host behavior with upstream **v0.4.1**.

- `Router()` keeps two models resident and falls back to multilingual; scalar choice labels,
  `option_order`, `predict_batch`, `predict_long`, hooks, calibration and evaluation follow upstream.

## 0.3.0 — 2026-10-10

Ports upstream v0.4.1 runtime features: custom bundle registration, `min_confidence`,
`predict_tournament` and parallel option layout conversion.

## 0.2.0 — 2026-10-02

Syncs upstream `4aa6761`: prompt validation, custom `noul` labels, conversation-tail truncation,
option-collision diagnostics and `answer_confidence`. Publishes the calibration temperature clamp
that PyPI 0.1.0 lacked.

## 0.1.0 — 2026-09-20

First release: Core ML runtime, ANE and Snake bundles, terminal demo and benchmarks.
[Artifacts](docs/RELEASE.md).
