"""Turn ``stt.vocabulary`` into a whisper.cpp initial prompt.

whisper conditions its decoding on the initial prompt as if it were text that
came just before the audio, so a list of the user's own terms makes it spell
them the way the user does ("Tailscale", "LifeOS", "subagents") without adding
words. On 58 of Nathan's own dictations a list of 25 terms taken from his
prompt history cut word errors from 9.1% to 8.2% (see architecture.md).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def vocabulary_prompt(words: Iterable[str]) -> str | None:
    """``"A, B, C."`` from the configured words, or ``None`` when there are none."""
    cleaned = [word.strip() for word in words if isinstance(word, str) and word.strip()]
    if not cleaned:
        return None
    return ", ".join(cleaned) + "."
