# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). A release is a `<version>` tag
(`.github/workflows/release.yml`); its section here names the menger release it pairs with.

## [0.2.0] - 2026-12-26

Pairs with menger 0.9.2 (DSL manifest 4.2.0, validator result 3.0.0), which is now the minimum:
images built from menger 0.9.1 are refused.

### Fixed

- `/export video nan`, `/export video inf` and `/export image nan` ended the REPL with a
  traceback; they now print the usage. A video longer than menger's 36,000 frames (1500 s) is
  refused before a container starts.
- When the call for an automatic repair fails, the turn says so next to the error it was to fix. A
  timeout is reported as `generation_timeout`, and the model's own question or "unsupported" answer
  to a repair request reaches the user. All of them were dropped, only the first error was shown.
- A scene the validator accepted is no longer lost when the repair of a scene-check finding breaks
  it: the turn falls back to the valid scene and shows the finding as a warning.
- A launcher that attests `scene_vocabulary: off` is refused, as menger's contract asks.
- The `openai` provider sends its output limit as `max_completion_tokens`, which `gpt-5` requires.
  Checked against the request the agent builds, not against the live API.

### Added

- **Prompt caching, token usage and two limits for model calls** (menger-scene-agent#35). The
  system prompt (about 246,000 characters, resent on up to six of a turn's seven calls) is built by
  one `build_system_prompt` for generation and `/ask`, with the manifest compact: 212,975
  characters, nothing dropped. Anthropic gets it as a `cache_control: ephemeral` block; the
  OpenAI-compatible providers and Gemini get a byte-identical prefix for their automatic caching.
  Every adapter reports a call's usage (input, output, cached input, cache writes; read from each
  SDK's own fields), `model-calls.jsonl` records it, and `/usage` shows the session total.
  `MENGER_AGENT_MODEL_TIMEOUT_SECONDS` (default 300 s, decided by the user) is passed to every SDK client, which used to
  keep its own default. `MENGER_AGENT_SESSION_INPUT_TOKENS` (default 20,000,000, decided by the user; cached tokens
  included) refuses the next turn before any model call once the session has used that many.
  The ceiling is checked before each turn and `/ask`, so one turn (up to seven calls) can overshoot
  it. The Anthropic and OpenAI SDKs retry a timed-out call twice, so a call can take about three
  times the timeout; Anthropic's cache lasts 5 minutes. Measured on DeepSeek (368 live eval calls,
  2026-12-11), 97.5 % of the input tokens came from the cache. A test holds the prompt to a budget of
  240,000 characters (`SYSTEM_PROMPT_BUDGET_CHARS`); it has 216,159.
- The REPL tells a cold first frame from an unresponsive window (menger-scene-agent#64). While the
  window is still drawing its first frame (a cold OptiX start takes a minute), a reload prints
  "Render window: still rendering its first frame ..." instead of "has not confirmed the reload",
  and the REPL reports the reload, a failed reload, a scene kind change or a failed frame at the
  prompt when the window says so. This rests on menger's new `first_frame` window event and the
  `sceneSha256` on reload events (menger 8f27e251; contract in `reference/process-result.json`):
  an answer is taken only for the version of the scene the agent just wrote, and a window without
  them (an older menger) keeps the old message. A `frame_failed` carries no scene hash, so it is
  reported as the window's, not tied to one reload.

### Changed

- A reply the agent cannot use (a broken code fence, no scene, an `object` past line 60) gets one
  retry that tells the model what was wrong; it used to end the turn as `generation_failed`
  (menger-scene-agent#57: five turns of the DeepSeek run of 2026-12-11). A turn is now up to seven
  model calls.
- "Stronger caustics" still gets one question, sharper or brighter, but it no longer claims the DSL
  has no caustics brightness: the second option is a higher `Caustics.intensity` (menger#66,
  menger-scene-agent#57).
- **The agent teaches the dimension ladder's vocabulary** (menger-scene-agent#67, grid cell G11 of
  menger-toplevel#98). The generation rules cover `Hypercube(N)` (a "penteract" is `Hypercube(5)`
  and is no longer asked about), `HypercubeSponge` with its level cap per dimension (N=4: 3, N=5: 2,
  N=6: 2, N=7: 1, N=8: 1) and what to answer above it, `PlaneRotation` with the axes x y z w v u t s,
  `Cylinder` as a plinth with an opaque material, and the extrusion's hand-over from a cube. Tests
  keep the names, fields, level caps and axes in step with the manifest. Usability task 8a is the
  exam for it, eight rungs from the cube to a rotated sponge on a plinth (`wScale` and the "NOT
  DONE: penteract" it expected are gone), with a recorded twin; five recorded cases, one per new
  capability, are recorded against the real validator. The exam is not passed yet: its last live
  run (DeepSeek, 2026-12-20) passed 0 of 3. Some of the conditions it failed on were too strict and
  have been corrected; it has not been run again since.
- A metal preset is named only when the colour matches too (lene/menger-scene-agent#66). Every
  metal preset shares Gold's non-colour values, so `Material.metal(Color(0.75f, 0.76f, 0.78f))`
  was called "Gold" in the repair feedback and the change list; it is now "custom material,
  colour (0.75, 0.76, 0.78)" and only Gold's own colour (RGB within 0.02) is "Gold". A
  dielectric ignores the colour (a tinted Glass is still Glass). The agent reads manifest 4.2.0
  (each material preset's `color`, menger#66's pair); the reference manifest is regenerated. The
  recorded case `metal-colour-is-not-named-gold` replays the wood-to-metal change, and a new
  `repair_feedback_excludes` condition keeps the repair feedback free of a name.
- **Breaking: the agent reads validator result 3.0.0** (menger#66). A snapshot's `caustics` and
  `render` are objects with named fields, no longer the DSL case classes' text, which had changed
  with `Caustics.intensity` while no version noticed (the nightly agent-contract run failed on
  `ask-what-stronger-caustics-means`). The change list shows the caustics field by field,
  including the intensity, and the non-default render settings and the ambient from their keys.
  A result of an older major is refused with a message to rebuild the validator image. The
  manifest is unchanged (4.1.0). The recorded cases' validator answers are re-recorded against
  menger's new validator (`--record`, recorded model responses, no model call).
- A glass (or other transparent) `TesseractSponge` from level 2 up no longer gets the warning that
  it renders as chaotic refraction (usability review F55): the 4D sponge no longer draws the
  internal walls the warning was about (menger#202). Menger's agent conventions drop the same
  claim; the reference manifest is regenerated.
- **Breaking for scenes with the old names: the agent follows menger's retired and renamed
  sponges** (menger-scene-agent#68, menger#202). It expects manifest 4.0.0, generates
  `SpongeType.Mesh` (was `VolumeFilling`) and `RecursiveIAS`, and no longer knows
  `SurfaceUnfolding`, `TesseractSpongeType` or the `spongeType` argument of `TesseractSponge` and
  `HypercubeSponge`. The renderer's object types lose "volume": `sponge`, `tesseract-sponge`,
  `n-sponge`; the surface sponges (`sponge-surface`, `tesseract-sponge-surface`, ...) are gone.
  Menger refuses the old names with a message, so a saved scene that uses them has to be edited.
  The reference artifacts are regenerated from menger 3c1deac4.
- **Breaking: the sandbox is attested, not trusted by file name** (menger-scene-agent#58). At every
  start (not only under `--check`) the agent runs `<launcher> --attest` on the validator script
  and the render launcher, and refuses to start unless each prints one JSON line saying
  `docker`, network `none`, root file system `read-only`, with an image and an image digest
  (menger's `contracts/process-result.json`, `launcherAttestation`; needs a menger with
  `--attest`). The launcher's file name is no longer looked at, and the validator script, which
  was not checked at all, is held to the same rule. The images checked are the ones the
  launchers attest. Threat model: a guard against a wrong or stale configuration, not against
  someone who controls the user's shell.
- `MENGER_AGENT_UNSANDBOXED=1` is the one opt-out for running on the host. It covers both
  launchers, warns at every start and is recorded in `session.json`. It replaces
  `MENGER_AGENT_HOST_RENDER=1`, which is now rejected with a hint to the new name.
- `session.json` has a `sandbox` entry: the attestations (with image digests), whether the user
  opted out, and any image whose digest differs from the last session's (a warning, not a refusal).
- A validator or launcher result is read as exactly one JSON document, with no key twice; the rule
  of menger's `consumerRules` (menger#137).

## [0.1.0] - 2026-10-31

First release. Pairs with menger 0.9.1 (DSL manifest 2.0.0, result contract 1.3.0); menger 0.9.0
was released prematurely and is refused by `--check` (the minimum is 0.9.1).

### Changed

- **Breaking: reads DSL manifest 2.0.0** (menger#84, #95). `compileSurface.types` is gone, so a
  scene may import a menger package (`menger.dsl`, `menger.objects`, `menger.video`,
  `menger.common`, and now `menger.spec`) but no single root-package type: `import
  menger.Projection4DSpec` is `import menger.spec.Projection4DSpec`, and the vocabulary's
  `IMPORT_EXACT` is removed. `EXPECTED_MANIFEST_SCHEMA_VERSION` is `2.0.0`; a 1.x manifest is
  refused. The reference manifest and corpus are regenerated from menger: fields may carry a
  `unit` (degrees or radians), `Projection4DSpec` is a scene-composition type, and
  `Caustics.alpha` is `radiusReduction`.
- The drift check of the recorded cases (`python -m evals.recorded --validator ...`, the nightly
  `agent-contract.yml` step) no longer counts the validator result's `schemaVersion` as a changed
  answer: menger's additive bump to 1.3.0 (menger#113) made all 8 cases drift, and the bump
  carries no information about the scene. Compatibility of the version is still checked on
  every real run (`result_problem`). Found by running that step locally before its first
  nightly run: 23 validator calls differed, only in `schemaVersion`.
- The recorded eval case `tesseract-sponge-animation` has the import of `Projection4DSpec` in
  its two stored responses migrated to `menger.spec.Projection4DSpec` (decided by the
  maintainer 2026-10-30 over a live re-record; nothing else in the responses changed). The
  nightly run against menger's real validator is the check that its answers still match.

- Reads validator result schema 1.3.0 (menger#113): `loadError` says why a scene did not load,
  and a compile failure's repair feedback is one `line N: message` per compiler error instead
  of one multi-line message. An older validator image (no `loadError`) behaves as before.

### Security

- The agent no longer follows what the generated scene leaves in `<session>/window/`, the
  directory the window and export containers can write (menger#88). Opening the window logs
  for writing followed a symlink there, so a scene could create or overwrite a host file, for
  example one the user's shell sources, and fill it with the next window's output, which the
  scene controls. Logs are now created fresh, without following symlinks. Window state,
  events, logs and exports are read as regular files only, size-capped; a symlinked `export/`
  gets nothing. The window state must be finite, in-range numbers or it is ignored, and window
  events keep only the contract's kinds.
- Everything the REPL prints goes through `safe_text`: no terminal control or escape
  sequences, and no bidirectional overrides, from model replies, replayed history or window
  events (msa#42).
- The allowlist check now sees references in an interpolated string's `${...}` splices, with
  whitespace or a comment around their dots, and `getClass`/`getClassLoader` called on any
  value (menger#78). It stays advisory; the containers are the barrier.

### Added

- The REPL agent: generate, revise, validate (sandboxed) and render menger DSL scenes, with
  self-repair, semantic readback, consult turns, hand-edit promotion and ticket drafts.
- Model backends: Anthropic, Gemini, DeepSeek, OpenAI, Kimi/Moonshot, any LiteLLM proxy.
- Session provenance: `session.json`, `model-calls.jsonl`, `agent.log`, and a timestamp and
  run identity on every history entry (#31).
- `--check`: does this agent fit the installed menger's launchers and images (#32).
- A replay eval of recorded usability turns in the unit suite (`evals/`, #30). Each case
  holds the validator's answers too, so the replay runs the snapshot and budget checks, and a
  nightly job compares the answers with menger's real validator. `--record` writes them
  (menger#78).
- `scripts/time_validator.py`: the cold-start wall time of the sandboxed validator over the
  reference corpus (p50, p90, max over several passes), checked against the turn-latency
  budget of arc42 §10 P10 (p50 ≤ 5 s, p90 ≤ 10 s per run). Advisory; `--enforce` makes an
  overrun exit 1, for a CI gate once the nightly job's runner is measured (menger#91).
- `/export image [t]` and `/export video [seconds]`; an export asked for in words ("save the
  animation as mp4") gets that hint instead of a model call (#56).
