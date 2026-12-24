"""Takes out the spaces that WikiANN and elNER put around punctuation, as in normal text:
"Παπαδόπουλος , υπουργός ( ΝΔ ) ." becomes "Παπαδόπουλος, υπουργός (ΝΔ)."
"""

import random
import re
from bisect import bisect_left

# The groups are the spaces to take out. LONE_QUOTE has none: it matches the quote itself.
# A space before a closing mark that stands alone: "Αθήνα , " and "( ΝΔ )".
SPACE_BEFORE_CLOSING = re.compile(r"( )(?=(?:[.,;:!?)\]»”%·…]|\.\.\.?)(?: |$))")
# The space after an opening mark that stands alone: "( ΝΔ )" and "« Νέα".
SPACE_AFTER_OPENING = re.compile(r"(?<![^ ])[(\[«“]( )")
# A space between two letters, a hyphen and another space: "Άννα - Μαρία".
SPACES_AROUND_HYPHEN = re.compile(r"(?<=[^\W\d_])( )-( )(?=[^\W\d_])")
# The space after an initial of one or two letters, before a longer word: "Γ. Παππάς".
SPACE_AFTER_INITIAL = re.compile(r"(?<![^\W\d_])[^\W\d_]{1,2}\.( )(?=[^\W\d_]{3})")
# A straight quote that stands alone. It can open or close, so they are paired in order.
LONE_QUOTE = re.compile(r'(?<![^ ])"(?![^ ])')
# Both "Γ.Παππάς" and "Γ. Παππάς" are written, so the tagger sees more of the second.
GLUED_INITIAL_SHARE = 0.25


def shift_spans(spans: list[list], removed: set[int]) -> list[list]:
    """The spans of a text after the characters at these positions are taken out of it."""
    positions = sorted(removed)
    # An offset moves left by the number of characters taken out before it.
    return [
        [start - bisect_left(positions, start), end - bisect_left(positions, end), kind]
        for start, end, kind in spans
    ]


def natural_spacing(record: dict, rng: random.Random) -> dict:
    """The record with normal spacing and its spans moved to match. Hyphens and initials are only
    closed up inside a person's name, initials in GLUED_INITIAL_SHARE of the calls."""
    text = record["text"]
    removed = {match.start(1) for match in SPACE_BEFORE_CLOSING.finditer(text)}
    removed |= {match.start(1) for match in SPACE_AFTER_OPENING.finditer(text)}
    quotes = [match.start() for match in LONE_QUOTE.finditer(text)]
    # With an odd number there's no telling which ones open, so all keep their spaces.
    if len(quotes) % 2 == 0:
        removed |= {opening + 1 for opening in quotes[::2]}
        removed |= {closing - 1 for closing in quotes[1::2]}
    glue_initials = rng.random() < GLUED_INITIAL_SHARE
    for start, end, _ in record["spans"]:
        for match in SPACES_AROUND_HYPHEN.finditer(text, start, end):
            removed |= {match.start(1), match.start(2)}
        if glue_initials:
            removed |= {match.start(1) for match in SPACE_AFTER_INITIAL.finditer(text, start, end)}
    moved = {
        key: shift_spans(record[key], removed) for key in ("spans", "places_and_organisations")
    }
    spaced = "".join(character for index, character in enumerate(text) if index not in removed)
    return {**record, "text": spaced, **moved}
