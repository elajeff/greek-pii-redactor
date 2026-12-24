"""Seeded training passages from real Diavgeia decisions, with made-up names in them.

Made-up forms don't have the broken lines, spacing and layouts that pdftotext gives on a real
decision, so these passages keep the text around the names as it is. diavgeia_passages.json holds
187 decisions, where each passage starts and ends in the text and which words belong to a name,
with no text in it. eval/download_diavgeia.py fetches the texts.

A new name has the shape of the old one: capitals, initials and short forms stay, and the gender
and the grammatical case too when the ending or the first name tells them. Phones, long
numbers, ADA codes and the names in e-mail addresses are redrawn. A passage with names is used
COPIES times, with other names each time.

Output is one JSON object per line, like the records of make_synthetic.py. Run:
    python eval/download_diavgeia.py --set train/diavgeia_passages.json --out data/diavgeia_train
    python train/make_passages.py
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from functools import cache
from pathlib import Path

from faker.providers.person import el_GR

from greek_pii_redactor.inflect import FEMALE_FIRST_ENDINGS, MALE_ENDINGS, inflect_name

sys.path.insert(0, str(Path(__file__).parent.parent))
from eval.make_synthetic import first_names, latin_letters, surnames
from train.make_forms import in_capitals

SET_PATH = Path(__file__).with_name("diavgeia_passages.json")
SEED = 34
COPIES = 4

# Before a father's or a husband's name. The last one is in Latin letters, as some PDFs give it.
ARTICLE = r"\b(?:του|της|ΤΟΥ|ΤΗΣ|TOY)\b"
# What can stand between two words of one name: spaces, dots, hyphens, slashes, brackets, articles.
INSIDE_NAME = re.compile(rf"(?:[^\S\n]|[.\-–/()]|{ARTICLE})*")
SPACED_DASH = re.compile(r"\s[-–]\s")
LONG_WORD = 4  # letters; shorter ones are mostly initials, short forms and articles

CASES = ("nominative", "genitive", "accusative")
NO_FIRST_NAME = ("F", "nominative")  # a woman's surname has no cases, so no ending can be wrong
INDECLINABLE_NAMES = ("ΕΜΜΑΝΟΥΗΛ", "ΜΙΧΑΗΛ", "ΙΩΣΗΦ", "ΔΑΝΙΗΛ", "ΓΑΒΡΙΗΛ", "ΡΑΦΑΗΛ")
# The two parts of first names written like "ΚΩΝ/ΝΟΣ". They stay as they are.
SLASHED_STARTS = ("ΚΩΝ", "ΧΡ", "ΠΑΝ")
SLASHED_ENDS = ("ΝΟΣ", "ΝΟ", "ΝΑ", "ΝΟΥ")
GREEK_INITIALS = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΠΡΣΤΦΧ"
LATIN_INITIALS = "ABDEGIKMNPST"
SHORT_FORM_LENGTH = 5  # letters at most, as in "ΓΕΩΡΓ."

DIGITS = "0123456789"
GREEK_CAPITALS = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
INCREMENT_SIGN = "\u2206"  # some PDFs give it for Δ
CODE_LETTER = f"Α-Ω{INCREMENT_SIGN}\u2126"  # some PDFs give the ohm sign for Ω
# A letter before the hyphen, so "129087-ΚΑΤΑΚΥΡΩΣΗ" isn't one, and a digit anywhere, so a double
# surname isn't either. No word boundaries: some codes are glued to the text next to them.
ADA_CODE = re.compile(
    rf"(?=\d*[{CODE_LETTER}])(?=[{CODE_LETTER}\d-]*\d)[{CODE_LETTER}\d]{{6,12}}-[{CODE_LETTER}\d]{{3}}"
)
# Ten digits in any groups, such as "210 123.4567". The / and : keep dates with a time out.
GROUPED_PHONE = re.compile(r"(?<![\d/])(?=2|69)\d(?:[ .\-]?\d){9}(?![\d:])")
LONG_NUMBER = re.compile(r"\d{5,}")
# The part before the @, and the domain after it unless it's a public body's.
EMAIL_NAME = re.compile(r"[\w.\-]+(?=(?:@|\(at\)))|(?<=@)(?!\S*gov)[\w\-]+(?=\.)")

Position = tuple[int, int]  # start and end of a word in the text


@cache
def first_name_forms() -> dict[str, list[tuple[str, str]]]:
    """The genders and cases that each form of Faker's first names can be, by the form in
    capitals: "ΙΩΑΝΝΗ" is a masculine genitive or accusative."""
    forms: dict[str, list[tuple[str, str]]] = {
        name: [("M", case) for case in CASES] for name in INDECLINABLE_NAMES
    }
    for gender, names, endings in (
        ("M", el_GR.Provider.first_names_male, MALE_ENDINGS),
        ("F", el_GR.Provider.first_names_female, FEMALE_FIRST_ENDINGS),
    ):
        for name in names:
            if not name.endswith(tuple(endings)):
                continue
            for case in CASES:
                form = in_capitals(inflect_name(name, gender, case, surname_only=False))
                readings = forms.setdefault(form, [])
                if (gender, case) not in readings:
                    readings.append((gender, case))
    return forms


def join_words(text: str, words: list[Position]) -> list[list[Position]]:
    """The words of each name: "ΠΑΠΠΑΣ ΝΙΚΟΣ ΤΟΥ ΙΩΑΝΝΗ" is one name, but a comma, a line break or
    a dash with spaces around it starts a new one."""
    names: list[list[Position]] = []
    for word in words:
        between = text[names[-1][-1][1] : word[0]] if names else ""
        if names and INSIDE_NAME.fullmatch(between) and not SPACED_DASH.search(between):
            names[-1].append(word)
        else:
            names.append([word])
    return [person for name in names for person in split_people(text, name)]


def split_people(text: str, name: list[Position]) -> list[list[Position]]:
    """Several people with only spaces between them, as in a line of signatures, two words each:
    "ΠΑΠΠΑΣ ΝΙΚΟΣ ΡΗΓΑ ΑΝΝΑ". Anything else comes back as the one name it is."""
    if re.search(ARTICLE, text[name[0][0] : name[-1][1]]):
        return [name]
    parts: list[list[Position]] = []  # split at the spaces, so "ΚΩΝ/ΝΟΣ" is one part
    for word in name:
        if parts and not re.search(r"\s", text[parts[-1][-1][1] : word[0]]):
            parts[-1].append(word)
        else:
            parts.append([word])
    if len(parts) < 4 or len(parts) % 2 == 1:
        return [name]
    for part in parts:
        start, end = part[0]
        if end - start < LONG_WORD and "/" not in text[start : part[-1][1]]:
            return [name]
    return [parts[index] + parts[index + 1] for index in range(0, len(parts), 2)]


def count_readings(plain_words: list[str]) -> Counter[tuple[str, str]]:
    """How many first names of a name can be each gender and case. "ΠΑΠΠΑ ΝΙΚΟΥ" counts one
    masculine genitive."""
    likely: Counter[tuple[str, str]] = Counter()
    for plain in plain_words:
        if len(plain) >= LONG_WORD:
            # max() takes the first of equal counts, so with the genitive first "ΙΩΑΝΝΗ" is taken
            # as one and not as an accusative.
            readings = first_name_forms().get(plain, [])
            likely.update(sorted(readings, key=lambda reading: reading[1] != "genitive"))
    return likely


def gender_and_case(plain: str, likely: Counter[tuple[str, str]]) -> tuple[str, str]:
    """The gender and case of a word in capitals. likely counts the genders and cases that the
    first names around it can be, since "ΠΑΠΠΑ" alone can be a man or a woman."""
    if plain in first_name_forms():
        return max(first_name_forms()[plain], key=lambda reading: likely[reading])
    gender, case = max(likely, key=lambda reading: likely[reading], default=NO_FIRST_NAME)
    if gender == "F" and plain.endswith("Σ"):  # no woman's surname ends in it
        return "M", "nominative"
    if (gender, case) == ("M", "nominative") and not plain.endswith("Σ"):
        return "M", "genitive"
    return gender, case


def new_word(
    plain: str, *, before_dot: bool, is_first: bool, likely: Counter, rng: random.Random
) -> str:
    """A made-up word for one word of a name in capitals: an initial for an initial, the start of
    a first name for a short form, a first name for a first name and a surname for the rest."""
    in_latin = plain.isascii()
    if len(plain) == 1:
        return rng.choice(LATIN_INITIALS if in_latin else GREEK_INITIALS)
    is_first_name = plain in first_name_forms()
    is_short = len(plain) < LONG_WORD or (before_dot and len(plain) <= SHORT_FORM_LENGTH)
    if is_short and not is_first_name:
        return rng.choice(first_names("train", True, "M"))[: len(plain)]
    if in_latin:
        gender = rng.choice("MF")
        pool = first_names if is_first else surnames
        return latin_letters(rng.choice(pool("train", True, gender))).title()
    gender, case = gender_and_case(plain, likely)
    pool = first_names if is_first_name else surnames
    name = rng.choice(pool("train", True, gender))
    return inflect_name(name, gender, case, surname_only=not is_first_name)


def swap_names(text: str, words: list[Position], rng: random.Random) -> tuple[str, list[list]]:
    """The text with a made-up name for each name in it, and the spans of the new names. words
    are the positions of the words that belong to a name."""
    new_text = ""
    spans = []
    copied = 0
    new_words: dict[str, str] = {}  # so a word that comes back gets the same new one
    for name in join_words(text, words):
        plain_words = [
            in_capitals(text[start:end].replace(INCREMENT_SIGN, "Δ")) for start, end in name
        ]
        likely = count_readings(plain_words)
        new_text += text[copied : name[0][0]]
        copied = name[0][0]
        name_start = len(new_text)
        for index, (start, end) in enumerate(name):
            word, plain = text[start:end], plain_words[index]
            before, after = text[start - 1 : start], text[end : end + 1]
            in_slashed_name = (after == "/" and plain in SLASHED_STARTS) or (
                before == "/" and plain in SLASHED_ENDS
            )
            if plain in new_words:
                new = new_words[plain]
            elif in_slashed_name:
                new = word
            else:
                new = new_word(
                    plain, before_dot=after == ".", is_first=index == 0, likely=likely, rng=rng
                )
                if len(plain) > 1:
                    new_words[plain] = new
            new_text += text[copied:start] + (in_capitals(new) if word.isupper() else new)
            copied = end
        spans.append([name_start, len(new_text), "PERSON"])
    return new_text + text[copied:], spans


def redraw_code(code: str, rng: random.Random) -> str:
    """Other digits and letters in the same places: "12ΑΒ3Γ4-ΔΕ5" can become "90ΖΗ1Θ7-ΚΛ2"."""
    redrawn = ""
    for character in code:
        if character.isdigit():
            redrawn += rng.choice(DIGITS)
        elif character in " .-":
            redrawn += character
        else:
            redrawn += rng.choice(GREEK_CAPITALS)
    return redrawn


def redraw_email_name(email_name: str, rng: random.Random) -> str:
    """A made-up surname, cut or repeated to the same length, with the dots and dashes where they
    were: "n.pappas" can become "r.gasrig"."""
    surname = latin_letters(rng.choice(surnames("train", True, "M")))
    return "".join(
        character if character in ".-_" else surname[index % len(surname)]
        for index, character in enumerate(email_name)
    )


def redraw_ids(text: str, spans: list[list], rng: random.Random) -> str:
    """New ADA codes, phones, long numbers and e-mail names, outside the spans. Each has the length
    of the old one, so the spans stay right."""
    for pattern, redraw in (
        (ADA_CODE, redraw_code),
        (GROUPED_PHONE, redraw_code),
        (LONG_NUMBER, redraw_code),
        (EMAIL_NAME, redraw_email_name),
    ):
        for match in pattern.finditer(text):
            start, end = match.span()
            if not any(start < name_end and name_start < end for name_start, name_end, _ in spans):
                text = text[:start] + redraw(match[0], rng) + text[end:]
    return text


def passage_records(text: str, words: list[Position], rng: random.Random) -> list[dict]:
    records = []
    for _ in range(COPIES if words else 1):
        swapped, spans = swap_names(text, words, rng)
        swapped = redraw_ids(swapped, spans, rng)
        records.append({"text": swapped, "spans": spans, "language": "el"})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docs", type=Path, default=Path("data/diavgeia_train/txt"))
    parser.add_argument("--out", type=Path, default=Path("data/passages_train.jsonl"))
    args = parser.parse_args()
    rng = random.Random(SEED)
    records = []
    for document in json.loads(SET_PATH.read_text(encoding="utf-8")):
        text_path = args.docs / f"{document['id']}.txt"
        if not text_path.is_file():
            raise SystemExit(
                f"{text_path} not found. Create it with: python eval/download_diavgeia.py "
                f"--set train/diavgeia_passages.json --out {args.docs.parent.as_posix()}"
            )
        text = text_path.read_text(encoding="utf-8")
        for passage in document["passages"]:
            first, last = passage["start"], passage["end"]
            words = [(start - first, end - first) for start, end in passage["name_words"]]
            records += passage_records(text[first:last], words, rng)
    with args.out.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
