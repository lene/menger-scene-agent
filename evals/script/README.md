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
| `repair_feedback_excludes` | regexes that no repair request's feedback (what the agent tells the model was wrong) may match |
| `objects` / `no_objects` | object types present / absent |
| `object_count` | `{type: [min, max]}` |
| `materials`, `lights` | material presets / light types present |
| `levels` | `{type: [min, max]}`: some object of the type has a literal level in range |
| `above` | `[[upper, lower]]`: the first type's y is above the second's |
| `contains` / `not_contains` | regexes on the scene text (comments included, so `NOT DONE:` lines count) |
| `min_count` | `{regex: n}`: at least n matches |
| `changed` | regexes whose first match differs from the previous scene's |
| `camera_farther` | the camera is farther from its look-at point than before |
| `dark_background` | every background channel at most 0.15 |
