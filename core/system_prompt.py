"""The one system-prompt builder (msa#35): generation and consult both ground the model in the
same manifest and corpus, so both build their prompt here and only their rules text differs.

The prompt is about 216k characters and resent on up to six of a turn's seven calls, so it is
kept compact (the manifest without indentation) and never varies within a session: everything
that varies per call -- the request, the prior scene, the window state -- is in the user message.
A byte-identical prefix is what lets a provider's prompt cache apply."""

from __future__ import annotations

import json

# The generation prompt grows with every DSL feature (msa#35); tests/test_system_prompt.py fails
# when it passes this. 216,159 characters on 2026-12-20: rules 19,563, manifest 109,697, corpus
# 86,899. Raising it is a deliberate commit that says why.
SYSTEM_PROMPT_BUDGET_CHARS = 240_000


def build_system_prompt(rules: str, manifest: dict, corpus: dict) -> str:
    manifest_json = json.dumps(manifest, separators=(",", ":"))
    examples = "\n\n".join(
        f"# {scene.get('path', scene.get('name', 'example'))}\n{scene.get('source', '')}"
        for scene in corpus.get("scenes", [])
    )
    return (
        f"{rules}\n"
        f"## DSL capability manifest\n```json\n{manifest_json}\n```\n\n"
        f"## Example scene corpus\n{examples}\n"
    )
