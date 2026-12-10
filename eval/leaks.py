"""Counts how much of each labelled name or ID is still visible after redaction.

evaluate.py scores exact span matches. This script asks whether any part of a labelled span would
still reach the LLM: it takes the spans Redactor.redact replaces (spans_to_hide) and looks at
each gold span's letters and digits only, so the space between a first name and a surname hidden
as two names is not a leak. A gold span is
- hidden when all of its letters and digits are inside redacted spans,
- a partial leak when some are,
- a full leak when none are.
The leak rate is (partial + full) / gold. Redacted spans that overlap no gold span are counted
per kind as "hidden outside gold spans". The gold labels miss some names, so that count includes
real names as well as words hidden by mistake. Every leak is printed with the characters left
visible.

Datasets: Universal NER Greek (the whole file), the same file with its text lowercased, and the
synthetic test file. Then for Universal NER, the Greek sentences of the synthetic test file,
WikiANN validation and elNER validation, the text as it is and these copies, made with
VARIANT_SEED:
- no accents: the whole text without tonos and dialytika,
- caps without accents: the same, in capitals,
- one typo per name: two neighbouring letters swapped, one dropped or one doubled, in one word of
  each name, never the word's first letter,
- look-alike letters: one Greek letter of each name swapped for the Latin one that looks the same.
A copy counts only the names it changed, in the sentences where it changed one, so the names it
left alone show up as hidden outside gold spans. A sentence whose length the accent or caps
change would move the spans, so it is skipped and counted. Typos and look-alike letters go
into names only.
Repeated names: every sentence with a name gets one sentence added that repeats its first
labelled name as written. The script counts how often that second mention leaks, and how often it
leaks while the first one is hidden. The same counts are printed for names the files already
repeat word for word (the same name text twice in one sentence).
ID formats: copies of the whole synthetic test file, each with the IDs of one kind written
another way, counting only the IDs it changed: ΑΦΜ as 291 417 771 and 291.417.771, ΑΜΚΑ as
110298 31705, IBAN in lowercase and with hyphens between the groups, phones as 210.123.4567 and
(+30) 210 1234567, landlines also as (210) 1234567 and +30 (210) 1234567, emails with [at] for @.
ΑΦΜ, ΑΜΚΑ, IBAN and phones also get a copy with two different neighbouring digits swapped (a
typo) and one with a 0 written as the letter O (scan noise), with VARIANT_SEED.

Without --model-dir only the rules run, so only IDs are hidden and the leaks aren't listed.

Setup: pip install -e ".[eval,tagger]" and download the tagger with
    hf download elajeff/greek-pii-redactor-ner --local-dir <weights dir outside the repo>
or, for the 8-bit copy, pip install -e ".[eval,onnx]" and
    hf download elajeff/greek-pii-redactor-ner-onnx --local-dir <weights dir outside the repo>
then create the data (in --data-dir, default data/) with
    python eval/make_synthetic.py --seed 7 --split test --count 2000
    python eval/download_ner.py
Run:
    python eval/leaks.py --model-dir <weights dir>
"""

import argparse
import random
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable
from itertools import groupby
from pathlib import Path

from make_synthetic import LANDLINE_DIGITS, LANDLINE_PREFIX, PHONE_GROUP
from records import (
    ELNER_VALIDATION,
    MODEL_DIR_HELP,
    SYNTHETIC_TEST,
    UNER_ALL,
    WIKIANN_VALIDATION,
    load_records,
    require_model_dir,
)

from greek_pii_redactor.inflect import strip_accents
from greek_pii_redactor.redact import KINDS, spans_to_hide
from greek_pii_redactor.rules import Span

TABLE_HEADER = f"{'kind':<8}{'gold':>7}{'hidden':>8}{'partial':>9}{'full':>6}{'leak rate':>11}"
VARIANT_SEED = 0  # fixed, so every run edits the same letters
# Shorter words in the labelled names are mostly initials, articles and particles (Γ, του, van).
TYPO_WORD = re.compile(r"[^\W\d_]{4,}")
LOOK_ALIKES = {"Α": "A", "Ο": "O", "Ε": "E", "Ρ": "P", "ο": "o"}
REPEAT_FRAMES = ("Υπογραφή: {name}.", "Κοινοποίηση: {name}.", "Στοιχεία επικοινωνίας: {name}.")
PHONE_DIGITS = len(LANDLINE_PREFIX) + LANDLINE_DIGITS  # without +30 or 0030
AREA_CODE_DIGITS = 3  # as in 210, Athens
COUNTRY_CODE = re.compile(r"(?:(?:\+30|0030)[ -]?)?")

# (text, first mention, second mention of the same name)
Repeat = tuple[str, tuple[int, int], tuple[int, int]]


def hidden_characters(text: str, redacted: list[Span]) -> bytearray:
    hidden = bytearray(len(text))
    for span in redacted:
        hidden[span.start : span.end] = b"\x01" * (span.end - span.start)
    return hidden


def leak_outcome(text: str, hidden: bytearray, start: int, end: int) -> str:
    flags = [hidden[i] for i in range(start, end) if text[i].isalnum()]
    if all(flags):
        return "hidden"
    return "partial" if any(flags) else "full"


def count_leaks(
    records: list[dict], detect_names: Callable[[str], list[Span]] | None
) -> tuple[dict[str, Counter], Counter, list[tuple[str, str]]]:
    """Returns the counts per gold kind, the redacted spans outside gold spans per kind, and
    (gold text, visible characters) for every leak."""
    counts: dict[str, Counter] = {}
    outside_gold: Counter = Counter()
    leaks = []
    for record in records:
        text = record["text"]
        redacted = spans_to_hide(text, detect_names)
        hidden = hidden_characters(text, redacted)
        for start, end, kind in record["spans"]:
            outcome = leak_outcome(text, hidden, start, end)
            if outcome != "hidden":
                pieces = [
                    "".join(text[i] for i in run).strip()
                    for is_hidden, run in groupby(range(start, end), key=lambda i: hidden[i])
                    if not is_hidden
                ]
                visible = " … ".join(piece for piece in pieces if piece)
                leaks.append((text[start:end], visible))
            counts.setdefault(kind, Counter())[outcome] += 1
        for span in redacted:
            if not any(start < span.end and span.start < end for start, end, _ in record["spans"]):
                outside_gold[span.kind] += 1
    return counts, outside_gold, leaks


def count_repeats(
    repeats: list[Repeat], detect_names: Callable[[str], list[Span]] | None
) -> tuple[Counter, list[tuple[str, bool]]]:
    """Counts how each second mention came out, how many first mentions were hidden and how many
    second mentions leaked after a hidden first one. Also returns every leaked second mention,
    with whether its first mention was hidden."""
    counts: Counter = Counter()
    leaked = []
    for text, first, second in repeats:
        hidden = hidden_characters(text, spans_to_hide(text, detect_names))
        outcome = leak_outcome(text, hidden, *second)
        first_hidden = leak_outcome(text, hidden, *first) == "hidden"
        counts[outcome] += 1
        counts["first hidden"] += first_hidden
        if outcome != "hidden":
            leaked.append((text[second[0] : second[1]], first_hidden))
            counts["leaked after hidden"] += first_hidden
    return counts, leaked


def without_accents(text: str) -> str:
    return unicodedata.normalize("NFC", strip_accents(text))


def caps_without_accents(text: str) -> str:
    return without_accents(text).upper()


def rewrite_texts(
    records: list[dict], rewrite: Callable[[str], str]
) -> tuple[list[tuple[dict, dict]], int]:
    """(record, rewritten record) for every record whose length the rewrite keeps, and how many
    it skipped."""
    pairs = []
    for record in records:
        text = rewrite(record["text"])
        if len(text) == len(record["text"]):
            pairs.append((record, {**record, "text": text}))
    return pairs, len(records) - len(pairs)


def add_typo(name: str, rng: random.Random) -> str:
    words = list(TYPO_WORD.finditer(name))
    if not words:
        return name
    word = rng.choice(words)
    edit = rng.choice(("swap", "drop", "double"))
    if edit == "swap":
        i = rng.randrange(word.start() + 1, word.end() - 1)
        return name[:i] + name[i + 1] + name[i] + name[i + 2 :]
    i = rng.randrange(word.start() + 1, word.end())
    if edit == "drop":
        return name[:i] + name[i + 1 :]
    return name[:i] + name[i] + name[i:]


def swap_look_alike(name: str, rng: random.Random) -> str:
    positions = [i for i, letter in enumerate(name) if letter in LOOK_ALIKES]
    if not positions:
        return name
    i = rng.choice(positions)
    return name[:i] + LOOK_ALIKES[name[i]] + name[i + 1 :]


def swap_neighbour_digits(id_text: str, rng: random.Random) -> str:
    positions = [
        i
        for i in range(len(id_text) - 1)
        if id_text[i].isdigit() and id_text[i + 1].isdigit() and id_text[i] != id_text[i + 1]
    ]
    if not positions:
        return id_text
    i = rng.choice(positions)
    return id_text[:i] + id_text[i + 1] + id_text[i] + id_text[i + 2 :]


def zero_as_letter_o(id_text: str, rng: random.Random) -> str:
    positions = [i for i, char in enumerate(id_text) if char == "0"]
    if not positions:
        return id_text
    i = rng.choice(positions)
    return id_text[:i] + "O" + id_text[i + 1 :]


def national_number(phone: str) -> str:
    return re.sub(r"\D", "", phone)[-PHONE_DIGITS:]


def phone_with_dots(phone: str) -> str:
    number = national_number(phone)
    groups = [
        number[:PHONE_GROUP],
        number[PHONE_GROUP : 2 * PHONE_GROUP],
        number[2 * PHONE_GROUP :],
    ]
    return ".".join(groups)


def country_code_in_brackets(phone: str) -> str:
    number = national_number(phone)
    return f"(+30) {number[:PHONE_GROUP]} {number[PHONE_GROUP:]}"


def area_code_in_brackets(phone: str, country_code: str) -> str:
    """A landline as (210) 1234567 after country_code; a mobile has no area code, so it stays."""
    number = national_number(phone)
    if not number.startswith(LANDLINE_PREFIX):
        return phone
    return f"{country_code}({number[:AREA_CODE_DIGITS]}) {number[AREA_CODE_DIGITS:]}"


def edit_after_country_code(
    phone: str, edit: Callable[[str, random.Random], str], rng: random.Random
) -> str:
    """edit applied to the number only, so a typo or an O never lands in +30 or 0030."""
    country_code = COUNTRY_CODE.match(phone).group()
    return country_code + edit(phone[len(country_code) :], rng)


def hyphenated_iban(iban: str) -> str:
    compact = iban.replace(" ", "")
    return "-".join(compact[i : i + 4] for i in range(0, len(compact), 4))


# (kind, copy, edit) for the ID copies of the synthetic test file.
ID_COPIES = [
    ("AFM", "3-3-3 with spaces", lambda afm, _: f"{afm[:3]} {afm[3:6]} {afm[6:]}"),
    ("AFM", "3-3-3 with dots", lambda afm, _: f"{afm[:3]}.{afm[3:6]}.{afm[6:]}"),
    ("AFM", "one digit typo", swap_neighbour_digits),
    ("AFM", "one 0 as letter O", zero_as_letter_o),
    ("AMKA", "6 + 5 with a space", lambda amka, _: f"{amka[:6]} {amka[6:]}"),
    ("AMKA", "one digit typo", swap_neighbour_digits),
    ("AMKA", "one 0 as letter O", zero_as_letter_o),
    ("IBAN", "lowercase", lambda iban, _: iban.lower()),
    ("IBAN", "hyphens between groups", lambda iban, _: hyphenated_iban(iban)),
    ("IBAN", "one digit typo", swap_neighbour_digits),
    ("IBAN", "one 0 as letter O", zero_as_letter_o),
    ("PHONE", "3.3.4 with dots", lambda phone, _: phone_with_dots(phone)),
    ("PHONE", "(+30) in brackets", lambda phone, _: country_code_in_brackets(phone)),
    ("PHONE", "area code in brackets", lambda phone, _: area_code_in_brackets(phone, "")),
    ("PHONE", "+30, area code in brackets", lambda phone, _: area_code_in_brackets(phone, "+30 ")),
    (
        "PHONE",
        "one digit typo",
        lambda phone, rng: edit_after_country_code(phone, swap_neighbour_digits, rng),
    ),
    (
        "PHONE",
        "one 0 as letter O",
        lambda phone, rng: edit_after_country_code(phone, zero_as_letter_o, rng),
    ),
    ("EMAIL", "[at] for @", lambda email, _: email.replace("@", "[at]")),
]


def edit_spans(
    record: dict, edit_kind: str, edit: Callable[[str, random.Random], str], rng: random.Random
) -> tuple[dict, dict]:
    """(record, edited record): edit applied to each edit_kind span, all spans moved to match."""
    text = record["text"]
    pieces = []
    moved = []
    copied = shift = 0
    for start, end, kind in sorted(record["spans"]):
        old = text[start:end]
        new = edit(old, rng) if kind == edit_kind else old
        pieces += [text[copied:start], new]
        moved.append((start + shift, start + shift + len(new), kind, new))
        shift += len(new) - len(old)
        copied = end
    pieces.append(text[copied:])
    edited = "".join(pieces)
    assert all(edited[start:end] == new for start, end, _, new in moved), record
    spans = [[start, end, kind] for start, end, kind, _ in moved]
    return record, {"text": edited, "spans": spans}


def changed_spans_only(pairs: list[tuple[dict, dict]], changed_kind: str) -> list[dict]:
    """The edited records that have a changed span of changed_kind, with their spans of other
    kinds and only the changed ones of changed_kind as gold spans."""
    kept = []
    for record, edited in pairs:
        spans = [
            new
            for old, new in zip(sorted(record["spans"]), sorted(edited["spans"]), strict=True)
            if new[2] != changed_kind
            or edited["text"][new[0] : new[1]] != record["text"][old[0] : old[1]]
        ]
        if any(kind == changed_kind for _, _, kind in spans):
            kept.append({**edited, "spans": spans})
    return kept


def repeat_first_labelled_name(record: dict, rng: random.Random) -> Repeat:
    start, end = min((start, end) for start, end, kind in record["spans"] if kind == "PERSON")
    name = record["text"][start:end]
    frame = rng.choice(REPEAT_FRAMES)
    text = f"{record['text']} {frame.format(name=name)}"
    second = len(record["text"]) + 1 + frame.index("{name}")
    assert text[second : second + len(name)] == name, (text, name)
    return text, (start, end), (second, second + len(name))


def real_repeats(records: list[dict]) -> list[Repeat]:
    repeats = []
    for record in records:
        first_mentions: dict[str, tuple[int, int]] = {}
        for start, end, kind in sorted(record["spans"]):
            if kind != "PERSON":
                continue
            name = record["text"][start:end]
            if name in first_mentions:
                repeats.append((record["text"], first_mentions[name], (start, end)))
            else:
                first_mentions[name] = (start, end)
    return repeats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, help=MODEL_DIR_HELP)
    args = parser.parse_args()
    # Redirected output on Windows is cp1252, which cannot print the Greek leaks.
    sys.stdout.reconfigure(encoding="utf-8")
    if args.model_dir:
        require_model_dir(args.model_dir)

    uner = load_records(args.data_dir, *UNER_ALL)
    synthetic = load_records(args.data_dir, *SYNTHETIC_TEST)
    synthetic_greek = [record for record in synthetic if record["language"] == "el"]
    # lower() keeps the length of every text in this file, so the spans still fit.
    lowercased = [{**record, "text": record["text"].lower()} for record in uner]
    datasets = []
    repeats = []
    for file_name, records in (
        (UNER_ALL[0], uner),
        (f"{SYNTHETIC_TEST[0]} Greek", synthetic_greek),
        (WIKIANN_VALIDATION[0], load_records(args.data_dir, *WIKIANN_VALIDATION)),
        (ELNER_VALIDATION[0], load_records(args.data_dir, *ELNER_VALIDATION)),
    ):
        datasets.append((file_name, records))
        for variant, rewrite in (
            ("no accents", without_accents),
            ("caps without accents", caps_without_accents),
        ):
            pairs, skipped = rewrite_texts(records, rewrite)
            label = f"{file_name} {variant} ({skipped} skipped, length changed)"
            datasets.append((label, changed_spans_only(pairs, "PERSON")))
        for variant, edit in (
            ("one typo per name", add_typo),
            ("look-alike letters", swap_look_alike),
        ):
            rng = random.Random(VARIANT_SEED)
            pairs = [edit_spans(record, "PERSON", edit, rng) for record in records]
            datasets.append((f"{file_name} {variant}", changed_spans_only(pairs, "PERSON")))
        rng = random.Random(VARIANT_SEED)
        repeated = [
            repeat_first_labelled_name(record, rng)
            for record in records
            if any(kind == "PERSON" for _, _, kind in record["spans"])
        ]
        repeats.append((f"{file_name} first labelled name repeated", repeated))
        repeats.append((f"{file_name} names the file repeats", real_repeats(records)))
    datasets += [(f"{UNER_ALL[0]} lowercased", lowercased), (SYNTHETIC_TEST[0], synthetic)]
    for kind, variant, edit in ID_COPIES:
        rng = random.Random(VARIANT_SEED)
        pairs = [edit_spans(record, kind, edit, rng) for record in synthetic]
        datasets.append((f"{SYNTHETIC_TEST[0]} {kind} {variant}", changed_spans_only(pairs, kind)))

    detect_names = None
    if args.model_dir:
        # Imported here so the rules-only run works without torch and transformers installed.
        from greek_pii_redactor.tagger import load_tagger

        detect_names = load_tagger(args.model_dir)
    print(f"Names: {args.model_dir or 'none, rules only'}")
    for label, records in datasets:
        counts, outside_gold, leaks = count_leaks(records, detect_names)
        print(f"\n{label}: {len(records)} sentences")
        print(TABLE_HEADER)
        for kind in KINDS:
            if kind in counts:
                gold = counts[kind].total()
                leaked = counts[kind]["partial"] + counts[kind]["full"]
                print(
                    f"{kind:<8}{gold:>7}{counts[kind]['hidden']:>8}{counts[kind]['partial']:>9}"
                    f"{counts[kind]['full']:>6}{leaked / gold:>11.3f}"
                )
        outside_counts = ", ".join(f"{kind} {outside_gold[kind]}" for kind in KINDS)
        print(f"Hidden outside gold spans: {outside_counts}")
        if detect_names:
            print(f"Leaks ({len(leaks)}), gold text -> visible characters:")
            for gold_text, visible in leaks:
                print(f"  {gold_text} -> {visible}")
    for label, file_repeats in repeats:
        counts, leaked = count_repeats(file_repeats, detect_names)
        print(f"\n{label}: {len(file_repeats)} second mentions")
        print(
            f"hidden {counts['hidden']}, partial {counts['partial']}, full {counts['full']}; "
            f"leaked after a hidden first mention: {counts['leaked after hidden']} of "
            f"{counts['first hidden']}"
        )
        if detect_names:
            for name, first_hidden in leaked:
                print(f"  {name}{' (first mention hidden)' if first_hidden else ''}")


if __name__ == "__main__":
    main()
