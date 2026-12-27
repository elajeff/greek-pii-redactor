"""Replaces personal data with placeholders like [PERSON_1] and puts it back in an LLM's reply.

The known cases where restore gets the Greek wrong are in docs/restore.md.
"""

import html
import math
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterator
from itertools import product
from typing import NamedTuple

from greek_pii_redactor.inflect import (
    accent_candidates,
    accent_on_second_to_last,
    drop_tonos_and_unseen_diaeresis,
    ends_like_no_greek_surname,
    gender_of,
    inflect_name,
    is_foreign_name,
    is_listed,
    is_titled_first_name,
    needs_accent,
    nominative,
    strip_accents,
)
from greek_pii_redactor.names import Names
from greek_pii_redactor.rules import EMAIL_AT, Span, find_ids, merge_names, to_ascii

KINDS = ("PERSON", "AFM", "AMKA", "IBAN", "PHONE", "EMAIL")
PLACEHOLDER_PATTERN = re.compile(rf"\[({'|'.join(KINDS)})_\d+\]")
# An LLM sometimes drops the brackets (`| PERSON_1 |` in a markdown table), so restore also
# takes a bare KIND_N as a whole word. Redact still refuses only the bracketed form: restore
# writes placeholders back bare, and a chat sends them again in the next turn. A `]` is taken
# only after a `[`, so the brackets of link text like `[Γράψε στον PERSON_1](...)` stay.
REPLY_PLACEHOLDER_PATTERN = re.compile(rf"(\[)?\b(({'|'.join(KINDS)})_\d+)\b(?(1)\])")
KIND_STARTS = "|".join(kind[:end] for kind in KINDS for end in range(1, len(kind) + 1))
# The end of a text that may still become a placeholder, or one with a longer number. Matches
# the empty string at the end when there is none.
PLACEHOLDER_START_PATTERN = re.compile(rf"\[?(?:\b(?:{KIND_STARTS}|(?:{'|'.join(KINDS)})_\d*))?\Z")

# A one-letter stem would join unrelated names; Ζωή/Ζωής and Άρης/Άρη have two.
MIN_STEM = 2
# Restore inflects every accent reading of a name, around 1 ms each with a names dir, so this
# keeps it to a fraction of a second. Four unaccented tokens of three or more syllables that
# aren't in the name lists give 81.
MAX_ACCENT_READINGS = 150
# Case endings of one declension, normalised. Endings only match inside one group, so names with
# the same stem but different declensions (Νίκος, Νίκη, Νίκου/Νίκης) stay separate people.
ENDING_GROUPS = [
    {"οσ", "ου", "ο", "ε"},
    {"ησ", "η"},
    {"ασ", "α"},
    {"ωσ", "ω"},
]
ENDINGS_LONGEST_FIRST = sorted(set().union(*ENDING_GROUPS), key=len, reverse=True)

# Article -> (case, gender), None for a plural article, which has no gender.
ARTICLES = {
    "ο": ("nominative", "M"),
    "η": ("nominative", "F"),
    "οι": ("nominative", None),
    "ένας": ("nominative", "M"),
    "τον": ("accusative", "M"),
    "την": ("accusative", "F"),
    "τη": ("accusative", "F"),
    "στον": ("accusative", "M"),
    "στην": ("accusative", "F"),
    "στη": ("accusative", "F"),
    "τους": ("accusative", None),
    "τις": ("accusative", None),
    "του": ("genitive", "M"),
    "της": ("genitive", "F"),
    "των": ("genitive", None),
    "ενός": ("genitive", "M"),
}
# Title -> (case, gender). κυρία is also the accusative and vocative; a woman's name is the same
# in all three.
TITLES = {
    "κύριος": ("nominative", "M"),
    "κυρία": ("nominative", "F"),
    "κυρίου": ("genitive", "M"),
    "κυρίας": ("genitive", "F"),
    "κύριο": ("accusative", "M"),
    "κύριε": ("vocative", "M"),
}
# Greeting -> gender, None when the word has none. A name after one is a vocative.
GREETINGS = {
    "αγαπητέ": "M",
    "αγαπητή": "F",
    "καλημέρα": None,
    "καλησπέρα": None,
    "καλημέρα σας": None,
    "καλησπέρα σας": None,
    "γεια σου": None,
    "γεια σας": None,
}
# Abbreviated titles that can stand between an article or greeting and the name: κ. is κύριος or
# κυρία in any case, κα is κυρία and κας is κυρίας. Lowercase only: a capital Κ. before a surname
# is usually a first-name initial (Κ. Παπαδόπουλος).
TITLE_ABBREVIATIONS = ("κ.", "κα", "κα.", "κας")
ABBREVIATION_WORDS = "|".join(re.escape(abbreviation) for abbreviation in TITLE_ABBREVIATIONS)
# A greeting may be followed by a comma before the name: "Καλημέρα, [PERSON_1]".
GREETING_WORDS = "|".join(greeting.replace(" ", r"\s+") for greeting in GREETINGS)
WORD_BEFORE = re.compile(
    rf"(?:\b({GREETING_WORDS}),?|(\w+))\s+(?-i:({ABBREVIATION_WORDS})\s*)?$", re.IGNORECASE
)
LONGEST_GREETING = max(len(greeting.split()) for greeting in GREETINGS)

# Placeholder -> the forms seen in the input, each as {"text": ...}. A PERSON form also has
# "article", the lowercase word before it, followed by an abbreviated title if one was between
# them ("του κ."). Plain dicts and lists, so json.dumps works.
Placeholders = dict[str, list[dict[str, str]]]


class Context(NamedTuple):
    """What the word before a name asks for."""

    case: str
    gender: str | None
    after_title: bool


def normalise(name: str) -> str:
    return strip_accents(name).lower().replace("ς", "σ")


def split_ending(token: str) -> tuple[str, str]:
    for ending in ENDINGS_LONGEST_FIRST:
        if token.endswith(ending):
            return token[: -len(ending)], ending
    return token, ""


def tokens_match(first: str, second: str) -> bool:
    if first == second:
        return True
    first_stem, first_ending = split_ending(first)
    second_stem, second_ending = split_ending(second)
    return (
        first_stem == second_stem
        and len(first_stem) >= MIN_STEM
        and any({first_ending, second_ending} <= group for group in ENDING_GROUPS)
    )


def same_person(first: str, second: str) -> bool:
    first_tokens, second_tokens = normalise(first).split(), normalise(second).split()
    return len(first_tokens) == len(second_tokens) and all(
        tokens_match(a, b) for a, b in zip(first_tokens, second_tokens, strict=True)
    )


def id_key(kind: str, surface: str) -> str:
    """The ID read the way find_ids reads it, so two spellings of one ID get the same key."""
    if kind == "EMAIL":
        return re.sub(EMAIL_AT, "@", to_ascii(surface)).lower()
    key = to_ascii(surface).replace(" ", "").replace("-", "").upper()
    if kind == "PHONE":
        # +30 and 0030 are the only country codes PHONE_PATTERN takes. Brackets and dots go too,
        # so (210) 1234567 and 210.123.4567 read as 2101234567.
        return re.sub(r"[().]", "", key).removeprefix("+30").removeprefix("0030")
    return key


def word_before(text: str, position: int) -> str:
    # The search starts as many words back as the longest greeting has, plus one for an
    # abbreviated title, so it doesn't read the whole text before every name. It starts at the
    # start of a word, or the cut tail of one would match as a word. isalnum() or "_" is what \w
    # matches, and is faster than a regex per char.
    start = position
    for _ in range(LONGEST_GREETING + 1):
        while start > 0 and not (text[start - 1].isalnum() or text[start - 1] == "_"):
            start -= 1
        while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
            start -= 1
    match = WORD_BEFORE.search(text, start, position)
    if match is None:
        return ""
    words = " ".join(filter(None, match.groups())).lower()
    return " ".join(words.split())


def read_context(word: str) -> Context | None:
    # «του κ.»: the word before the abbreviation sets the case, and the name is after a title.
    before, _, last = word.rpartition(" ")
    if last in TITLE_ABBREVIATIONS:
        context = read_context(before)
        return context._replace(after_title=True) if context else None
    if word in ARTICLES:
        return Context(*ARTICLES[word], after_title=False)
    if word in TITLES:
        return Context(*TITLES[word], after_title=True)
    if word in GREETINGS:
        return Context("vocative", GREETINGS[word], after_title=False)
    return None


def separating_gender(word: str) -> str | None:
    """The gender the word before a name gives for telling two people with one surname apart. A
    bare του or της gives none: it can be a possessive («η σύζυγός του Μαρία Παπαδοπούλου»)."""
    context = read_context(word)
    if context is None or (context.case == "genitive" and word not in TITLES):
        return None
    return context.gender


def names_outside_ids(text: str, names: list[Span], ids: list[Span]) -> list[Span]:
    # IDs keep their own placeholder. The parts of a name outside them still need redaction.
    uncovered = []
    for name in names:
        index = bisect_right(ids, name.start, key=lambda span: span.end)
        if index == len(ids) or ids[index].start >= name.end:
            uncovered.append(name)
            continue

        start = name.start
        gaps = []
        while index < len(ids) and ids[index].start < name.end:
            identifier = ids[index]
            if start < identifier.start:
                gaps.append((start, identifier.start))
            start = identifier.end
            index += 1
        if start < name.end:
            gaps.append((start, name.end))

        for start, end in gaps:
            fragment = text[start:end]
            if fragment.strip():
                left = start + len(fragment) - len(fragment.lstrip())
                right = start + len(fragment.rstrip())
                uncovered.append(Span(left, right, "PERSON"))
    return uncovered


def spans_to_hide(text: str, detect_names: Callable[[str], list[Span]] | None) -> list[Span]:
    """The ID and name spans redact replaces, in text order. None of them overlap."""
    ids = find_ids(text)
    detected = detect_names(text) if detect_names else []
    # Merge overlapping name spans before trimming so neither detection can expose a fragment.
    names = names_outside_ids(text, merge_names(detected), ids)
    return sorted(ids + names)


class Redactor:
    """Keep one set of placeholders for all text in a request."""

    def __init__(
        self,
        detect_names: Callable[[str], list[Span]] | None,
        placeholders: Placeholders | None = None,
    ) -> None:
        self._detect_names = detect_names
        self.placeholders = {} if placeholders is None else placeholders
        # IDs are looked up by key, so thousands of them aren't each compared to all the others. A
        # name has no lookup key because same_person compares stems.
        self._people: list[str] = []
        self._ids_by_key: dict[tuple[str, str], str] = {}
        self._last_numbers = dict.fromkeys(KINDS, 0)
        for known, forms in self.placeholders.items():
            kind, number = known.strip("[]").split("_")
            # Not a count: the caller may have dropped some of an earlier call's placeholders.
            self._last_numbers[kind] = max(self._last_numbers[kind], int(number))
            if kind == "PERSON":
                self._people.append(known)
            else:
                self._ids_by_key[kind, id_key(kind, forms[0]["text"])] = known

    def redact(self, text: str) -> str:
        if PLACEHOLDER_PATTERN.search(text):
            raise ValueError("text already contains a placeholder such as [PERSON_1]")
        pieces: list[str] = []
        position = 0
        for span in spans_to_hide(text, self._detect_names):
            surface = text[span.start : span.end]
            form = {"text": surface}
            if span.kind == "PERSON":
                form["article"] = word_before(text, span.start)
                gender = separating_gender(form["article"])
                # A woman's surname can be a case of the man's (Παπαδοπούλου, Παπαδάκη, Παππά). When
                # the word before the name and the word before a seen form give different genders,
                # they are two people: ο Παπαδόπουλος, η Παπαδοπούλου.
                placeholder = next(
                    (
                        known
                        for known in self._people
                        if same_person(self.placeholders[known][0]["text"], surface)
                        and (
                            gender is None
                            or all(
                                separating_gender(seen["article"]) in (None, gender)
                                for seen in self.placeholders[known]
                            )
                        )
                    ),
                    None,
                )
            else:
                key = (span.kind, id_key(span.kind, surface))
                placeholder = self._ids_by_key.get(key)
            if placeholder is None:
                self._last_numbers[span.kind] += 1
                placeholder = f"[{span.kind}_{self._last_numbers[span.kind]}]"
                self.placeholders[placeholder] = []
                if span.kind == "PERSON":
                    self._people.append(placeholder)
                else:
                    self._ids_by_key[key] = placeholder
            if form not in self.placeholders[placeholder]:
                self.placeholders[placeholder].append(form)
            pieces += [text[position : span.start], placeholder]
            position = span.end
        pieces.append(text[position:])
        return "".join(pieces)


def redact(
    text: str,
    detect_names: Callable[[str], list[Span]] | None = None,
    placeholders: Placeholders | None = None,
) -> tuple[str, Placeholders]:
    """Raises ValueError if the text already contains a placeholder, which restore would replace.

    Pass the placeholders of an earlier call to share them: the same person or ID gets the same
    placeholder and new ones continue the numbering. They are extended in place and returned.
    """
    redactor = Redactor(detect_names, placeholders)
    return redactor.redact(text), redactor.placeholders


def accent_readings(name: str, guess_accents: bool) -> list[str]:
    """The name in lowercase where it was in capitals, because the ending rules match lowercase.
    With guess_accents, once for each accent its unaccented tokens can have, unless that is more
    than MAX_ACCENT_READINGS: then unlisted tokens are read as written."""
    # NFC, because upper() writes ΐ as Ι with two combining marks, lower() keeps the marks
    # separate, and the rules only know the single character ΐ.
    tokens = [
        unicodedata.normalize("NFC", token.lower()) if token.isupper() else token
        for token in name.split()
    ]
    if not guess_accents:
        return [" ".join(tokens)]
    candidates = [accent_candidates(token) for token in tokens]
    if math.prod(map(len, candidates)) > MAX_ACCENT_READINGS:
        # Too many to try: an unlisted token is read as written, a listed one keeps its accents.
        candidates = [
            accents if is_listed(token) else [token]
            for token, accents in zip(tokens, candidates, strict=True)
        ]
    return [" ".join(reading) for reading in product(*candidates)]


def fits_foreign_rule(seen: str, nominative_name: str) -> bool:
    """Whether every unaccented, unlisted token of the seen name that ends in -ος in the nominative
    has the accent on its second to last syllable."""
    return all(
        not needs_accent(seen_token)
        or is_listed(seen_token)
        or not strip_accents(token).endswith("ος")
        or accent_on_second_to_last(token)
        for seen_token, token in zip(seen.split(), nominative_name.split(), strict=True)
    )


def written_style(token: str) -> Callable[[str], str]:
    return next(
        (style for style in (str.upper, str.lower, str.title) if style(token) == token), str
    )


def read_after_title(
    name: str, gender: str, case: str, read_back: Callable[[str, str, str, bool], str | None]
) -> str | None:
    """The nominative of a lone token seen after a title: read as a first name if that gives one
    by is_titled_first_name, else as a surname."""
    # A man's genitive in -ου or -ους is left to the surname reading: it is often a surname that
    # never changes (Γεωργίου, Χαραλάμπους).
    plain = strip_accents(name).lower()
    if not (gender == "M" and case == "genitive" and plain.endswith(("ου", "ους"))):
        first_name = read_back(name, gender, case, False)
        if first_name and is_titled_first_name(first_name, gender):
            return first_name
    return read_back(name, gender, case, True)


def nominative_candidates(
    forms: list[dict[str, str]],
    contexts: list[Context | None],
    gender: str | None,
    guess_accents: bool,
    names: Names | None,
) -> Iterator[tuple[str, list[str]]]:
    """For each seen form that can give a nominative: its text and the nominative of each accent
    reading."""
    read_back = names.nominative if names else nominative
    for form, context in zip(forms, contexts, strict=True):
        # No word right before the name (start of the text, or any punctuation) is taken as a
        # nominative.
        if form["article"] == "" or (context and context.case == "nominative"):
            yield form["text"], accent_readings(form["text"], guess_accents)
    if gender:
        for form, context in zip(forms, contexts, strict=True):
            if context and context.case != "nominative":
                tokens = form["text"].split()
                # A man's name with both ends foreign (Χάρι Κέρι) is its own nominative.
                if (
                    gender == "M"
                    and is_foreign_name(form["text"])
                    and ends_like_no_greek_surname(tokens[0])
                ):
                    yield form["text"], accent_readings(form["text"], guess_accents)
                    continue
                lone_after_title = context.after_title and len(tokens) == 1
                found = [
                    read_after_title(reading, gender, context.case, read_back)
                    if lone_after_title
                    else read_back(reading, gender, context.case, False)
                    for reading in accent_readings(form["text"], guess_accents)
                ]
                if found and all(found):
                    yield form["text"], found
    # After any other word (καθηγητής, και) the case is unknown. The name is taken as a nominative
    # only if its first token ends like one: in -ς for a man, not in -ς for a woman.
    for form, context in zip(forms, contexts, strict=True):
        form_gender = gender or gender_of(form["text"])
        if form["article"] and context is None and form_gender:
            # lower() also gives ς for a final capital Σ.
            ends_in_sigma = form["text"].split()[0].lower().endswith("ς")
            if ends_in_sigma == (form_gender == "M"):
                yield form["text"], accent_readings(form["text"], guess_accents)


def skip_shorter(
    candidates: Iterator[tuple[str, list[str]]],
) -> Iterator[tuple[str, list[str]]]:
    # A form with fewer tokens than one before it, such as a lone surname, would drop the first
    # name.
    longest_tried = 0
    for seen, readings in candidates:
        if len(seen.split()) < longest_tried:
            continue
        longest_tried = len(seen.split())
        yield seen, readings


def agreed_form(
    seen: str,
    readings: list[str],
    case: str,
    gender: str | None,
    after_title: bool,
    inflect: Callable[[str, str, str, bool], str],
) -> str | None:
    """The name in the case, written the way it was seen, if every reading gives the same text."""
    derived = set()
    for nominative_name in readings:
        name_gender = gender or gender_of(nominative_name)
        lone_surname = (
            after_title
            and len(nominative_name.split()) == 1
            and not is_titled_first_name(nominative_name, name_gender)
        )
        if name_gender == "M" and is_foreign_name(nominative_name):
            inflected = nominative_name
        else:
            inflected = name_gender and inflect(nominative_name, name_gender, case, lone_surname)
        if not inflected:
            return None
        tokens = inflected.split()
        for i, seen_token in enumerate(seen.split()):
            if needs_accent(seen_token):
                tokens[i] = written_style(seen_token)(
                    drop_tonos_and_unseen_diaeresis(tokens[i], seen_token)
                )
            elif seen_token.isupper():
                tokens[i] = tokens[i].upper()
        derived.add(" ".join(tokens))
    return derived.pop() if len(derived) == 1 else None


def derive_form(
    forms: list[dict[str, str]], case: str, reply_gender: str | None, names: Names | None
) -> str | None:
    contexts = [read_context(form["article"]) for form in forms]
    gender = next(
        (context.gender for context in contexts if context and context.gender), reply_gender
    )
    # A single token can be a surname only if the input had it after a title; a title in the reply
    # sets the case and gender, not the kind of name.
    after_title = any(context and context.after_title for context in contexts)
    inflect = names.inflect_name if names else inflect_name
    # Three tries, each only if the one before found nothing. First every accent the name could
    # have, and the text is used only if all give the same. Over MAX_ACCENT_READINGS, unlisted
    # tokens are read as written.
    candidates = nominative_candidates(forms, contexts, gender, True, names)
    for seen, readings in skip_shorter(candidates):
        form = agreed_form(seen, readings, case, gender, after_title, inflect)
        if form is not None:
            return form

    # Then, for a vocative, the accent a foreign name in -ος usually has, which gives -ο. This
    # always uses the plain rules, even with a names dir: it is the rule for foreign names.
    if case == "vocative":
        candidates = nominative_candidates(forms, contexts, gender, True, names)
        for seen, readings in skip_shorter(candidates):
            fitting = [name for name in readings if fits_foreign_rule(seen, name)]
            # Nothing filtered out means the first try already tried these readings.
            if len(fitting) == len(readings):
                continue
            form = agreed_form(seen, fitting, case, gender, after_title, inflect_name)
            if form is not None:
                return form

    # Last the name as written, with capitals lowercased, but not a listed name whose accents
    # disagree: that stays as seen.
    candidates = nominative_candidates(forms, contexts, gender, False, names)
    for seen, readings in skip_shorter(candidates):
        if any(
            needs_accent(token) and is_listed(token) and len(accent_candidates(token)) > 1
            for token in seen.split()
        ):
            continue
        form = agreed_form(seen, readings, case, gender, after_title, inflect)
        if form is not None:
            return form
    return None


def pick_form(forms: list[dict[str, str]], word: str, names: Names | None) -> str:
    context = read_context(word)
    if context is None:
        return forms[0]["text"]
    for form in forms:
        seen = read_context(form["article"])
        if seen and seen.case == context.case:
            return form["text"]
    return derive_form(forms, context.case, context.gender, names) or forms[0]["text"]


def has_marker(text: str) -> bool:
    # Entities are decoded, as markdown and HTML decode them in URLs. The text is checked in
    # two views: `\` as `/`, as browsers read it in a URL, and `\` dropped, as markdown drops
    # it before punctuation (`http\:x.gr` is `http:x.gr`). `http:x.gr` with no slashes still
    # loads from x.gr on an https page, and `https:x.gr` on an http one.
    decoded = html.unescape(text).lower()
    return any(
        marker in view
        for view in (decoded.replace("\\", "/"), decoded.replace("\\", ""))
        for marker in ("//", "www.", "](", "<", "http:", "https:")
    )


class Restorer:
    """Restores one reply that arrives in pieces. All that feed and finish return, joined, is what
    restore gives for the whole reply."""

    def __init__(self, placeholders: Placeholders, names: Names | None = None) -> None:
        self._placeholders = placeholders
        self._names = names
        self._reply = ""
        self._returned = 0  # how much of the reply feed has given back
        # A line is read once, a piece per placeholder, not again from its start for each one. A
        # piece starts at the placeholder before it, so a `](` made of its `]` is in the piece.
        self._piece_start = 0
        self._line_in_url = False
        self._after_tag = False

    def feed(self, text: str) -> str:
        """Takes the next piece. The end of the reply so far is held back while it may still
        become a placeholder."""
        self._reply += text
        held = PLACEHOLDER_START_PATTERN.search(self._reply, self._returned)
        return self._restore_up_to(held.start())

    def finish(self) -> str:
        return self._restore_up_to(len(self._reply))

    def _restore_up_to(self, end: int) -> str:
        restored = []
        for match in REPLY_PLACEHOLDER_PATTERN.finditer(self._reply, self._returned, end):
            restored += [self._reply[self._returned : match.start()], self._original(match)]
            self._returned = match.end()
        restored.append(self._reply[self._returned : end])
        self._returned = end
        return "".join(restored)

    def _original(self, match: re.Match[str]) -> str:
        # A tag can span lines, and browsers drop line breaks from a URL. Where a tag, comment or
        # raw text ends is easy to get wrong, so no placeholder after the first `<` followed by an
        # ASCII letter, `!`, `?` or `/` is restored. That letter can be the placeholder's own
        # first one, as in `<PERSON_1`.
        self._after_tag = self._after_tag or bool(
            re.search("<[a-zA-Z!?/]", self._reply[self._piece_start : match.start() + 1])
        )
        # A chat UI can load the images it renders, so a value restored into a URL is sent to
        # that site. Anything earlier on the line that may start a URL or a tag blocks it. The
        # piece ends where this placeholder starts, so an entity cut there is decoded as cut.
        piece = self._reply[self._piece_start : match.start()]
        newline = piece.rfind("\n")
        if newline >= 0:
            piece = piece[newline + 1 :]
            self._line_in_url = False
        self._line_in_url = self._line_in_url or has_marker(piece)
        self._piece_start = match.start()
        forms = self._placeholders.get(f"[{match.group(2)}]")
        if forms is None or self._line_in_url or self._after_tag:
            # Brackets off, so the next turn of a chat does not trip redact's placeholder check.
            return match.group(2)
        if match.group(3) == "PERSON":
            return pick_form(forms, word_before(self._reply, match.start()), self._names)
        return forms[0]["text"]


def restore(reply: str, placeholders: Placeholders, names: Names | None = None) -> str:
    restorer = Restorer(placeholders, names)
    return restorer.feed(reply) + restorer.finish()
