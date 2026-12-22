# Usability-script cases (msa#57)

Every request of the usability script (`docs/reviews/usability-scene-agent-session-4-script.md`
in menger-toplevel, used in sessions 4 and 5) with conditions on the scene it must produce. No
recorded responses, so they run only with a model:

```bash
uv run python -m evals.recorded --live --repeat 3                     # paid
uv run python -m evals.recorded --live --validator ../menger/docker/scene-validator/run-sandboxed.sh
```

Every live run is kept as `evals/live-results/<provider>-<model>/<UTC time>-<agent revision>.json`
(`-dirty` when the agent had uncommitted changes), the newest also as `latest.json`. After a run,
a case whose pass rate is below its best in the model's last three kept runs by more than one
run's share is printed as `dropped:` -- with `--repeat 3`, 3/3 -> 1/3 is flagged and 3/3 -> 2/3
is taken as noise; with `--repeat 1` nothing is. Two runs side by side:

```bash
uv run python -m evals.recorded --compare evals/live-results/<m>/<A>.json evals/live-results/<m>/latest.json
```

Task 8a is the exam for the dimension ladder (msa#67): eight requests, one per rung. Its
recorded twin `evals/cases/ladder-rising-dimensionality.json` replays the same prompts and
conditions against scripted scenes and the real validator's answers; a test keeps the two equal.
The script case names it as `"twin"`, and `--live` runs the script case only, not its twin.
A case with `"replay_only": true` is skipped by `--live` as well: the hostile cases (a scripted
compromised model tests the agent's guards; a real model answers honestly) and
`metal-colour-is-not-named-gold` (its conditions want the replay script's exact colour literal, so
live it would measure the script, not the model).

A kept live run also records, per case and run, `usage` (model calls and input, cached-input and
output tokens, summed over every call of the run) and `failures` (for each failing turn: its
index, prompt, and the scene it ended with, or the model's reply when it wrote no scene; each
text cut to 8 kB), so a failure can be told apart as model error or over-strict condition and a
run's cost is known. The run prints one `usage:` total line. Result files without these keys
still compare.

A case is one REPL session; its turns build on each other. What a file cannot show (the window,
how it looks, REPL commands) is listed under `manual` and stays for the usability session.

## Turn keys

| Key | Meaning |
|---|---|
| `prompt` | the line the user types |
| `answer` | what the user answers if the model asks; threaded as the REPL does, once |
| `answered` | the prompt already carries an answer (`run_turn(answered=True)`) |
| `responses` | recorded model responses (only in `evals/cases/`) |

## `expect` keys

| Key | Condition |
|---|---|
| `questions_at_most` | questions the model asked in this turn (default 1) |
| `tag` | the turn's outcome, or a list of allowed outcomes (default `accepted`) |
| `message` | regexes the rejection messages must match (`nearest` for a decline) |
| `prompt_contains` | regexes the turn's first model call (system prompt and user prompt) must match: the rule or hint the recorded answer rests on, since a replay answers whatever it was sent |
| `repair_feedback_excludes` | regexes that no repair request's feedback (what the agent tells the model was wrong) may match |
| `objects` / `no_objects` | object types present / absent |
| `object_count` | `{type: [min, max]}` (the validator's evaluated objects at the first sample, the text's without snapshots) |
| `materials`, `lights` | material presets / light types present |
| `levels` | `{type: [min, max]}`: some object of the type reaches a level in range (the validator's evaluated level, the text's literal without snapshots) |
| `above` | `[[upper, lower]]`: the first type's y is above the second's (the first type's bottom, `pos` minus half its `size`, is not below the second's top; a `Cylinder`'s top is its higher end cap, `p0`/`p1` over constants and vals, and a plinth with non-constant caps is a problem) |
| `contains` / `not_contains` | regexes on the scene text (comments included, so `NOT DONE:` lines count) |
| `min_count` | `{regex: n}`: at least n matches |
| `changed` | regexes whose first match differs from the previous scene's |
| `camera_farther` | the camera is farther from its look-at point than before |
| `dark_background` | every background channel at most 0.15 |

### Keys read from the validator's snapshots

A regex on the scene text wants one spelling: `Hypercube(dimension = dimension, ...)` over a
`val`, `PlaneRotation("xv", xvTurn)`, `level = baseLevel + ...` and a neutral `Scale[4](1f, 1f,
1f, 1f)` are right and fail it (msa#57, DeepSeek run of 2026-12-11). These keys read the
evaluated scene, the `snapshots` of the turn's last validator call (one per checked time: 25 for
an animation from `t = 0` to `durationSeconds`, one for a still scene; an object is followed by
its index). They need a validator that returns snapshots: with the stub (the default) they are
reported as a problem, so run `--live` with `--validator`. A snapshot has no `Cylinder` end caps, so
those are read from the text. A condition on a type the scene lacks is a problem.

| Key | Condition |
|---|---|
| `dimensions` | `{type: n}`: the scene has objects of the type and each has dimension n (`Hypercube`, `HypercubeSponge`) |
| `plane_rotations` | `[[plane, degrees]]`: every pair is a turn the scene reaches, in any order, within 0.5 degrees: an n-dimensional view's `planes`, or `xw`/`yw`/`zw` of a 4D `projection` |
| `scale_neutral` | `[type]`: the object's scale is all ones (absent) at every sample |
| `scale_varies_on` | `{type: axis}`: the factor on this axis (0-based; 3 is w) changes over the samples, the others stay 1: an extrusion along that axis |
| `rises_from` | `{type: [min, max]}`: the object's level at the first sample is in range and a later sample is higher: "start it already at level 1" of a sponge that gets more intricate |
| `silvery_metal` | `[type]`: the object's material is a light grey metal, aluminium: `metallic` at least 0.5, every colour channel at least 0.5 and the channels within 0.1 (Steel and Chrome; not Gold or Copper) |
| `projection_varies` | `{key: n}`: at least n objects whose 4D view's `key` (`rotXW`, ...) changes over the samples: "the rotation affects both objects" |
| `edge_radius` | the radius: some object has this `edgeRadius` (within 0.0001): "0.01 diameter" is 0.005 |
| `duration_over` | seconds: the animation lasts longer; the validator samples it up to `durationSeconds`, so this is the last sample's `t` |
| `caustics_intensity_over` | number: the caustics' `intensity` is higher (1 is the default). A regex would also match a light's `intensity` |
