"""Answer confidence from token log-probabilities instead of the model's verbalized number."""

from __future__ import annotations

import math
import re
from typing import Any

_OPTION_VALUE = re.compile(r'"option"\s*:\s*"\s*([A-Za-z])')


def option_probability(
    token_logprobs: list[dict[str, Any]] | None,
    chosen: str,
    valid_options: set[str],
) -> float | None:
    """Probability of `chosen` renormalized over the valid option letters.

    Looks at the token that emits the letter in `"option":"X"` and sums the top-k
    alternatives that would emit a different valid letter at the same position.
    Returns None when logprobs are missing or the option token cannot be located.
    """
    if not token_logprobs:
        return None
    tokens = [str(t.get("token", "")) for t in token_logprobs]
    match = _OPTION_VALUE.search("".join(tokens))
    if match is None:
        return None

    target = match.start(1)
    start = 0
    for idx, tok in enumerate(tokens):
        if start <= target < start + len(tok):
            break
        start += len(tok)
    else:
        return None

    prefix = tokens[idx][: target - start]
    valid = {o.upper() for o in valid_options}
    mass: dict[str, float] = {}
    for alt, logprob in (token_logprobs[idx].get("top") or {}).items():
        if not alt.startswith(prefix) or len(alt) <= len(prefix):
            continue
        letter = alt[len(prefix)].upper()
        rest = alt[len(prefix) + 1 :]
        if letter not in valid or (rest and rest[0].isalnum()):
            continue
        mass[letter] = mass.get(letter, 0.0) + math.exp(float(logprob))

    total = sum(mass.values())
    chosen = chosen.strip().upper()
    if total <= 0.0 or chosen not in mass:
        return None
    return mass[chosen] / total
