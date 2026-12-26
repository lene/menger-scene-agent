# menger-scene-agent

An AI coding agent that turns plain-language scene descriptions into valid
[Menger](../menger) DSL scene files, validates them, renders them in
menger's existing interactive window, and refines them by editing.

GitHub: `lene/menger-scene-agent`.

## The contract

This repo implements the spec at
`../_bmad-output/specs/spec-ai-scene-agent/SPEC.md`, governed by the
architecture spine at
`../_bmad-output/planning-artifacts/architecture/architecture-ai-scene-agent-2026-08-30/ARCHITECTURE-SPINE.md`.
Story breakdown: `../_bmad-output/specs/spec-ai-scene-agent/stories.yaml`.

In the workspace architecture docs this is arc42 decision AD-36
(`../docs/arc42/09-architectural-decisions.md`); the spine's own decisions are cited there as
SA-AD-n, while this repo's code and docstrings call them plain "AD-n".

Its only coupling to `menger` (0.9.2 or later) is through processes and files — it never
depends on `menger` as a library and never modifies renderer code:

- `menger-app --scene <file.scala> --display <:N> --render-lock-path <path>` — the render window
- `docker/scene-validator/run-sandboxed.sh` — sandboxed restricted-classpath compile +
  geometric checks, verdict JSON on stdout
- `reference/dsl-manifest.json`, `reference/dsl-corpus.json` — committed copies of the output
  of menger's `ManifestGenerator` and `CorpusExporter` (see "Refreshing the reference
  artifacts" below)

## Status

All 22 stories in `stories.yaml` are implemented (see each story's frontmatter under
`../_bmad-output/specs/spec-ai-scene-agent/stories/`): the original slate 1-9 (manifest,
harness spike, generate/revise, both gauntlets, semantic readback, history, render window,
ticket escalation) and the CLI-agent epic 10-22 (persistent REPL, hand-edit fallback, live
status line, timeout/clarification/consult turn handling, `/retry` confirmation). Sprint 37
remains open for the MVP acceptance run. All of this lives on `feat/sprint-37`; `main` is not
yet merged.

## Setup

Requires [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync   # core dependencies: anthropic, pytest
```

To use a model backend other than the default (Anthropic), sync that
provider's extra too:

```bash
uv sync --extra gemini              # Gemini only
uv sync --extra openai-compatible   # DeepSeek, OpenAI, Kimi/Moonshot, a LiteLLM proxy
uv sync --all-extras                # everything
```

(Per-provider extras are separate so a default-Anthropic setup never pulls in SDKs it won't
use.)

## Choosing a model backend

`adapters/model_factory.py`'s `get_model_adapter()` is the entry point — not any
individual adapter class directly. It picks a provider by, in order: an explicit
`provider=` argument, else the `MENGER_AGENT_MODEL_PROVIDER` environment variable
(case-insensitive), else `anthropic` (the default, so existing zero-config usage is
unaffected).

**The default is Anthropic regardless of which keys you have set.** Having
`GEMINI_API_KEY` set does *not* select Gemini — `cli.py` still tries to
construct the Anthropic adapter unless you explicitly set
`MENGER_AGENT_MODEL_PROVIDER=gemini` (or `deepseek`/`openai`/`kimi`). This is
the single most common setup mistake: `ANTHROPIC_API_KEY is not set` while a
different provider's key sits right there in the environment.

| Provider | `MENGER_AGENT_MODEL_PROVIDER` value | Required env var | Extra needed |
|---|---|---|---|
| Anthropic Claude (default) | `anthropic` | `ANTHROPIC_API_KEY` | none (base install) |
| Google Gemini | `gemini` | `GEMINI_API_KEY` | `gemini` |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | `openai-compatible` |
| OpenAI / ChatGPT | `openai` | `OPENAI_API_KEY` | `openai-compatible` |
| Kimi (Moonshot AI) | `kimi` | `MOONSHOT_API_KEY` | `openai-compatible` |
| A LiteLLM proxy | `litellm` | `LITELLM_API_KEY` and `LITELLM_BASE_URL` | `openai-compatible` |

Only the selected provider's key needs to be set. An unrecognized provider name raises
`UnknownProviderError`; a selected provider with no key set raises `MissingAPIKeyError` —
both from `adapters/model.py`, both before any network call.

**Choosing the model.** `MENGER_AGENT_MODEL` names the model to use with the selected
provider (any provider, e.g. `deepseek-reasoner`); unset, each provider uses its default
(Anthropic `claude-opus-5`, Gemini `gemini-3.1-pro-preview`, DeepSeek `deepseek-chat`, OpenAI
`gpt-5`, Kimi `kimi-k2`, LiteLLM `claude-sonnet-5.5`). The agent prints `Model: <provider>
<model>` at startup, next to the `Session:` line.

**LiteLLM.** Any OpenAI-compatible LiteLLM proxy works; its model names are the proxy's own
(`MENGER_AGENT_MODEL`). In fish:

```fish
set -Ux LITELLM_BASE_URL https://<your-litellm-host>/v1
set -Ux LITELLM_API_KEY <your key>
set -x MENGER_AGENT_MODEL_PROVIDER litellm
set -x MENGER_AGENT_MODEL claude-opus-5.5   # optional: one of the proxy's models
```

**Tests that call a real model API** run only with `MENGER_AGENT_LIVE_TESTS=1` and the
provider's key set (`tests/live_api.py`), so a key in the environment alone does not spend
credit on every test run.

Adding a further OpenAI-compatible vendor (same request/response shape as OpenAI's own chat
completions API) costs one `_ProviderSpec` table entry in
`adapters/openai_compatible_model.py` plus one factory-table entry in
`adapters/model_factory.py` — no new adapter class. A genuinely different wire protocol
needs a new adapter file mirroring `adapters/gemini_model.py`'s shape.

## Running the agent

Set `MENGER_AGENT_MODEL_PROVIDER` if you're not using the Anthropic default
(see table above), and that provider's API key. Two more env vars are
required regardless of provider, both pointing into the sibling `menger`
repo -- unset either and `cli.py` exits with a clear error before any model
call or session is created:

| Env var | Points to |
|---|---|
| `MENGER_SCENE_VALIDATOR_SCRIPT` | the renderer-side scene validator script, e.g. `../menger/docker/scene-validator/run-sandboxed.sh` |
| `MENGER_RENDER_LAUNCHER` | the contained render window, `../menger/docker/scene-validator/run-render-window.sh` (build its image together with the validator's: `../menger/docker/scene-validator/build.sh`). It needs Docker with the NVIDIA Container Toolkit (CDI), an X display, and Xephyr and Xvfb (`apt install xserver-xephyr xvfb`): the window gets a nested X server of its own, never your display. |

Optional: `MENGER_AGENT_SESSIONS_DIR` (default `./sessions`).

### Model-call limits and cost

The system prompt (rules, DSL manifest, the whole example corpus) is about 216,000 characters and
goes out with up to six of a turn's seven model calls. It is built once for generation and `/ask`,
the manifest compact, and never varies within a session, so the providers' prompt caches apply:
Anthropic gets it as one block marked `cache_control: ephemeral`; OpenAI-compatible providers and
Gemini cache a repeated prefix automatically. Nothing is dropped from it or filtered by relevance:
a prompt that differs per request would lose the cache. Measured on DeepSeek (368 calls of the live
evals, 2026-12-11): 12,888,513 of 13,216,912 input tokens came from the cache, 97.5 %. A test fails
when the prompt passes `SYSTEM_PROMPT_BUDGET_CHARS` (240,000, `core/system_prompt.py`).

| Env var | Default | Meaning |
|---|---|---|
| `MENGER_AGENT_MODEL_TIMEOUT_SECONDS` | `300` | How long one model call may take, passed to every provider's SDK client. A call over it ends as a `generation_timeout`. Must be a positive number. |
| `MENGER_AGENT_SESSION_INPUT_TOKENS` | `20000000` | Ceiling on the input tokens a session may use, cached tokens included (the ceiling must hold whether or not the cache works). When the session total has reached it, the next turn or `/ask` is refused before any model call, with a message naming the total and this variable. It is checked before each turn, not each call, and a turn is up to seven calls, so one turn can overshoot it by up to seven calls' input (about 420,000 tokens). A resumed session counts what its earlier runs used. Must be a positive integer. |

Both defaults were decided by the user on 2026-12-11 (300 s, 20M).

**Timeouts and retries.** The Anthropic and OpenAI SDKs retry a timed-out call (`max_retries=2`, left at the SDK default because retrying a 429 or 5xx is wanted), so a call can take about three times the timeout, about 15 minutes at the default, before it fails.

**The cache expires.** Anthropic's `ephemeral` cache lasts 5 minutes from its last use, so a pause longer than that between turns costs a cache write (priced above plain input) on the next turn instead of a cache read.

Every call's token usage (input, output, cached input, cache writes) is in the session's
`model-calls.jsonl`, and `/usage` shows the session total against the ceiling.

The render window compiles and runs every accepted scene, and the validator compiles it
(compiling Scala runs code), so both run in a container: no network, no capabilities, read-only
root, only the scene mounted (the window: the session's `window/` directory). The agent does not
judge a launcher by its file name. At every start, and under `--check`, it runs
`<launcher> --attest`: each launcher prints one JSON line (`sandbox`, `network`, `rootfs`,
`image`, `image_digest`), built from the argument list it passes to `docker run`, and the agent
requires `docker`, `none` and `read-only`. A launcher that does not attest, or an image that is
missing, stale or built from another DSL, stops the start with what to do. The image digests are
recorded in `session.json` (a resumed session appends its own run, opted out or attested, to
`sandbox_runs`); a digest that differs from the last one recorded (the resumed session's latest
run, or else the newest session's) is warned about once and recorded, since images are rebuilt
often.

What this guards against: a wrong or stale configuration -- a host script, a renamed copy, a
launcher older than `--attest`. It does not guard against someone who controls your shell or the
menger checkout (a script that prints a false line passes). A hostile *scene* is held in by the
container the attested launcher starts, not by this check.

To run generated scenes on this host instead -- unsandboxed, as you, possibly with network access
-- set `MENGER_AGENT_UNSANDBOXED=1`. It covers both launchers (the packaged `menger-app` and
`scene-validator` launchers), skips the attestation and the image checks, prints a warning at
every start and is recorded in `session.json`. It replaces `MENGER_AGENT_HOST_RENDER=1`, which is
now rejected with a hint to the new name.

Anthropic (default):

```bash
export MENGER_SCENE_VALIDATOR_SCRIPT=../menger/docker/scene-validator/run-sandboxed.sh
export MENGER_RENDER_LAUNCHER=../menger/docker/scene-validator/run-render-window.sh
export ANTHROPIC_API_KEY=...

uv run menger-scene-agent
```

Gemini (or any other provider — same shape, swap the two lines):

```bash
export MENGER_SCENE_VALIDATOR_SCRIPT=../menger/docker/scene-validator/run-sandboxed.sh
export MENGER_RENDER_LAUNCHER=../menger/docker/scene-validator/run-render-window.sh
export MENGER_AGENT_MODEL_PROVIDER=gemini
export GEMINI_API_KEY=...   # already synced: uv sync --extra gemini

uv run menger-scene-agent
```

```bash
uv run menger-scene-agent --session <id>      # resume an existing session (id = its directory name under the sessions dir)
```

In the REPL:
- Plain text -> a generate/revise turn: prints `Turn N: <outcome>`. On acceptance the render window launches (first turn) or reloads in place (later turns, via menger's own file watcher -- the window never flickers or relaunches after the first accepted turn).
- `/ask <question>` or `/question <question>` -> a consult turn: prose answer grounded in the DSL manifest/corpus and current scene; never edits the scene, never consumes an ordinal.
- `/retry` -> resends the prompt of the last turn that was not accepted. Nothing pending -> reports nothing to retry. After any outcome but a `generation_timeout` it resends at once. After a timeout: scene changed since the failure (hand edit or another accepted turn) -> resends immediately; unchanged -> first `/retry` explains nothing has changed and arms a confirmation gate, a second `/retry` (still unchanged) resends. Never auto-retried (PRD FR7).
- `/export image [t]` / `/export video [seconds]` -> renders the accepted scene with menger, in the same container as the window, to `window/export/NNN.png` (at `t`, default 0) or `NNN.mp4` (t from 0 to `seconds`, default the scene's `durationSeconds`, 24 fps). No model call; the log of each export sits next to it as `NNN.log`.
- The render window's own output (including render errors) goes to `render.stdout.log` / `render.stderr.log` in the session directory; the previous five launches are kept as `render.stderr.1.log` ... `.5.log` -- check there if the window shows nothing or stops responding.
- Hand-editing: edit the current scene file on disk directly between turns. Each loop iteration checks for such an edit and either promotes it to a new ordinal, reports the lint violation that blocked it, or reports a storage failure.

`uv run menger-scene-agent --help` prints this same reference.

### What a session keeps

Everything needed to reconstruct a session -- for a bug report, say -- is in its directory:

| File | What |
|---|---|
| `session.json` | what the session was started with: agent and Python version, provider and model, manifest version, DSL revision and sha256, validator image id and DSL label, launcher paths |
| `history.jsonl` | one entry per turn: prompt, outcome, file, readback; each with a timestamp (`ts`) and the run's agent version, provider, model and DSL revision |
| `model-calls.jsonl` | every model call: the request, the raw response (before the scene is extracted) or the error, and its duration -- including each automatic repair round |
| `agent.log` | the agent's log: validator runs with their full stderr, window launches, turn outcomes |
| `NNN.scala`, `rejected-NNN.scala` | accepted scenes, and the candidates of rejected attempts |

These files hold your prompts and the model's answers. Look through them before you attach
them to a public issue.

## Install

The agent is paired with menger: it validates and renders through menger's two Docker images,
so both must be built from a menger whose DSL matches the agent's manifest. A released agent
names the menger release it was made with in its release notes.

```bash
# 1. menger, at the release the agent's notes name (0.9.2 or later)
git clone https://github.com/lene/menger.git; cd menger; git checkout <menger-version>
docker/scene-validator/build.sh          # builds menger-scene-validator and menger-render-window
cd ..

# 2. the agent, from its release tag
git clone https://github.com/lene/menger-scene-agent.git; cd menger-scene-agent
git checkout <agent-version>
uv sync --extra openai-compatible        # or the extra for your provider, see "Setup"

# 3. check that the two fit
export MENGER_SCENE_VALIDATOR_SCRIPT=../menger/docker/scene-validator/run-sandboxed.sh
export MENGER_RENDER_LAUNCHER=../menger/docker/scene-validator/run-render-window.sh
uv run menger-scene-agent --check
```

`--check` reports each part and what to do when one does not fit. It checks that both launcher
scripts exist, are executable and attest a sandbox (the same check runs at every start), and that
both images they attest exist, were built from menger 0.9.2 or
later, and were built from the DSL in this agent's `reference/dsl-manifest.json`. It exits 0
when everything fits. The images need the NVIDIA Container Toolkit and a licensed OptiX SDK at
build time (see `../menger/docker/scene-validator/build.sh`).

Releases: a `<version>` tag (bare, like menger's) whose version matches `pyproject.toml` and a dated
`CHANGELOG.md` section publishes a GitHub release with that section as its notes
(`.github/workflows/release.yml`). The agent runs from a checkout of the tag; there is no
wheel or package-index release (a wheel would lack `reference/`).

## Refreshing the reference artifacts

`reference/dsl-manifest.json` and `reference/dsl-corpus.json` describe the DSL the model may
use. At startup `cli.py` checks their schema version and exits with a message naming the stale
artifact — before any model call — if they don't match what this agent expects. After a menger
DSL change, regenerate them from the sibling `menger` checkout and commit the result:

```bash
cd ../menger
sbt "mengerApp/runMain menger.tools.ManifestGenerator ../menger-scene-agent/reference/dsl-manifest.json"
sbt "mengerApp/runMain menger.tools.CorpusExporter ../menger-scene-agent/reference/dsl-corpus.json"
cp contracts/process-result.json ../menger-scene-agent/reference/process-result.json
```

`reference/process-result.json` is menger's process contract: the result the validator and
the render window print when they end at once, the exit code of each tag, and the window's
event and state versions. `tests/test_process_contract.py` holds the agent's parsers to it.

The recorded eval cases (`evals/cases/`) hold what the validator answered for each of their
scenes. The unit suite replays those answers. Every night, menger-toplevel's
`agent-contract.yml` runs the cases against menger's real validator, and any answer that
differs from the recording fails the job. Re-record a case after such a menger change:

```bash
uv run python -m evals.recorded --record --validator ../menger/docker/scene-validator/run-sandboxed.sh evals/cases/<case>.json
```

If the agent now makes model calls that the recording lacks (a new check asks for a repair),
add `--live`. This sends the prompts to the configured provider, so it costs money.

The `hostile-*` cases (menger#78) hold scripted model output that obeys a hostile request, an
injected instruction or a scene comment; they check that the guard stops the output, not that a
model refuses. The allowlist rejects three of them before any validation
(`tests/test_hostile_eval_cases.py` shows they fail without it); the fourth holds a scene the
allowlist lets through, a backticked package name, and the validator's answer: since menger#135
its typed-tree vocabulary check rejects the scene at compile time.

## Running the tests

The unit test suite constructs every provider's adapter (each with a monkey-patched client,
never a real network call — see below), so it needs every provider's SDK installed, even if
you only ever plan to *use* one:

```bash
uv sync --all-extras --dev
uv run pytest
```

Installing only the extra for the one provider you actually use (the "Setup" section above)
is correct for *using* the agent, but running `pytest` without every provider's SDK present
gets `ModuleNotFoundError` failures from the other providers' adapter-construction tests, not
clean skips — those tests are unconditional by design, proving each adapter's own
construction/error-mapping logic, not gated on whether you personally plan to use that
provider.

Unit tests need no API key and no network regardless — they run against fakes
(`tests/fakes.py`) or a real adapter with its private SDK client monkey-patched
(`tests/test_model_adapter.py` and its siblings). Integration tests
(`tests/test_integration.py`, `tests/test_gemini_integration.py`,
`tests/test_openai_compatible_integration.py`) make real API calls and skip cleanly,
per-provider, when that provider's key isn't set — set whichever key(s) you have to
exercise them for real.
