"""Stage 2: an LLM 'judge' that reads ALREADY MASKED text and flags remaining identifying spans.

Contract:
- Input: text after stage 1 (contains <OSOBA_1> style tokens, never raw PII that stage 1 caught).
- Output: list of JudgeFinding(text=exact substring of the input, entity_type, reason).
The pipeline verifies each `text` occurs verbatim in the input; anything else is dropped.
- Must raise JudgeError on transport/timeouts/unparseable output; the pipeline applies the
Anonymizer's judge_fallback.

The prompt every LLM-backed judge shares lives in `judge/prompt.py`. The model answers ONLY with
JSON: {"findings":[{"text":"...","type":"PERSON|ORG|LOCATION|OTHER","reason":"..."}]}, and
`judge/parsing.py` drops anything that is not a verbatim quote of the reviewed text.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class JudgeError(RuntimeError):
    """Raised when a judge cannot produce a usable answer."""


@dataclass(frozen=True)
class JudgeFinding:
    """One fragment the judge believes still identifies a person or an organisation.

    The fragment is what the masking missed, so ``repr`` leaves it out, and the reason with it.
    """

    text: str = field(repr=False)
    entity_type: str  # PERSON | ORG | LOCATION | OTHER (OTHER maps to token label INNE)
    reason: str = field(default="", repr=False)


class Judge(ABC):
    """Reviews already-masked text and reports what still identifies someone."""

    name: str = "judge"

    @abstractmethod
    async def review(self, masked_text: str) -> list[JudgeFinding]:
        """Return additional identifying spans. Raise JudgeError on failure."""


def check_settings(**settings: object) -> None:
    """Raise TypeError for a setting of a judge that is not a text, such as a missing variable.

    A model of None made every review fail, and each text went on masked by stage 1 alone. Only the
    setting is named: one of them is a key.
    """
    for name, value in settings.items():
        if not isinstance(value, str):
            unread = ": was the setting it comes from read?" if value is None else ""
            raise TypeError(f"{name} is a str, not {type(value).__name__}{unread}")
