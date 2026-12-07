"""Optional LLM narrative agent (Section 4.5). DISABLED in this study; results are Not Measured.

The agent may only return text for the analyst. It is never given access to actions,
and nothing it returns is read by the governance agent. To try it, set
``llm_narrative.enabled: true`` and provide a callable ``client(prompt) -> str``.
"""
from __future__ import annotations

PROMPT = ("You are assisting a fraud analyst. Summarise this case in at most 80 words, using only "
          "the facts in the record. Do not recommend approve or block.\nRecord: {record}")


class NarrativeAgent:
    name = "llm_narrative"

    def __init__(self, client=None, enabled: bool = False):
        self.client, self.enabled = client, enabled

    def narrate(self, record: dict) -> str | None:
        if not self.enabled or self.client is None:
            return None
        return str(self.client(PROMPT.format(record=record)))[:1000]
