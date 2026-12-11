"""Answer confidence from token log-probabilities instead of the model's verbalized number."""

import math
import re

# Finds the letter in  "option":"B"  (spaces are allowed around the colon and the quote).
OPTION_PATTERN = re.compile(r'"option"\s*:\s*"\s*([A-Za-z])')


def option_probability(token_logprobs, chosen, valid_options):
    """Probability of `chosen` renormalized over the valid option letters.

    Looks at the token that emits the letter in `"option":"X"` and sums the top-k
    alternatives that would emit a different valid letter at the same position.
    Returns None when logprobs are missing or the option token cannot be located.
    """
    if not token_logprobs:
        return None

    # Rebuild the reply from its tokens and find the character position of the letter.
    tokens = []
    for item in token_logprobs:
        tokens.append(str(item.get("token", "")))
    match = OPTION_PATTERN.search("".join(tokens))
    if match is None:
        return None
    letter_position = match.start(1)

    # Find the token that contains that character, and where that token starts.
    token_index = None
    token_start = 0
    for index, token in enumerate(tokens):
        if token_start <= letter_position < token_start + len(token):
            token_index = index
            break
        token_start += len(token)
    if token_index is None:
        return None

    # A token can hold more than the letter, e.g. '":"B'. An alternative only competes
    # for the same position if it starts with the same text before the letter.
    prefix = tokens[token_index][: letter_position - token_start]

    letters = set()
    for option in valid_options:
        letters.add(option.upper())

    # Add up the probability of each valid letter among the top alternatives.
    probability_of = {}
    alternatives = token_logprobs[token_index].get("top") or {}
    for alternative, logprob in alternatives.items():
        if not alternative.startswith(prefix) or len(alternative) <= len(prefix):
            continue
        letter = alternative[len(prefix)].upper()
        after_letter = alternative[len(prefix) + 1 :]
        if letter not in letters:
            continue
        # Skip words that merely start with a letter, e.g. "Blue".
        if after_letter and after_letter[0].isalnum():
            continue
        probability = math.exp(float(logprob))
        probability_of[letter] = probability_of.get(letter, 0.0) + probability

    total = sum(probability_of.values())
    chosen = chosen.strip().upper()
    if total <= 0.0 or chosen not in probability_of:
        return None
    # The chosen letter's share among the valid letters only.
    return probability_of[chosen] / total
