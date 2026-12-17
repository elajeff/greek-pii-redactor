"""Seeded synthetic Greek and English sentences with labelled personal data.

Every ID is generated forwards (random digits, then the check digit), separately from the
validators in rules.py, so the test data does not depend on the code it tests. All people and
numbers are invented.

Train and test split the name pools by sorted-index parity over name stems, shared by first names
and surnames of both genders, and use separate hand-written template lists. A stem sits in one
split only, so no name token is used in both (the male genitive Ρωμαίου is also the female
nominative, which is why stems are compared). Only names the ending rules can inflect are used.

The genitive moves the accent (Παπαδοπούλου), which Wiktionary lists as the more formal form;
the unmoved Παπαδόπουλου is also used in everyday text and is not generated.

Record format, one JSON object per line:
{"text": ..., "spans": [[start, end, kind], ...], "language": "el" or "en"}
with character offsets, end exclusive.
"""

import argparse
import json
import random
import re
from dataclasses import dataclass
from datetime import date
from functools import cache
from pathlib import Path

from faker.providers.person import el_GR, en_US

from greek_pii_redactor.inflect import (
    EXCLUDED_NAMES,
    FEMALE_FIRST_ENDINGS,
    MALE_ENDINGS,
    inflect_name,
    strip_accents,
)

SPLIT_PARITY = {"train": 0, "test": 1}
GREEK_SHARE = 0.75  # the tool targets Greek text first, so most records are Greek
MOBILE_SHARE = 0.6  # mobiles are the more common number in forms and messages
COMPACT_IBAN_SHARE = 0.5  # IBANs appear both with and without spaces
EMAIL_NUMBER_SHARE = 0.3  # many addresses carry a number to stay unique
EMAIL_NUMBER_DIGITS = 2
AFM_BODY_DIGITS = 8  # the ninth digit is the check digit
AMKA_SERIAL_DIGITS = 4  # after DDMMYY; the eleventh digit is the check digit
MOBILE_PREFIX, MOBILE_DIGITS = "69", 8
LANDLINE_DIGITS = 10  # area code and subscriber number
# Athens; Thessaloniki, Larissa, Kavala, Patras, Tripoli, Heraklion; Rhodes, Serres, Volos, Kozani,
# Ioannina, Corfu, Kalamata, Chania. Codes 2 + NDC from the EETT numbering plan, each written with
# the 0 after it, as in (210) 1234567. No code is the start of another.
AREA_CODES = [
    "210",
    "2310",
    "2410",
    "2510",
    "2610",
    "2710",
    "2810",
    "22410",
    "23210",
    "24210",
    "24610",
    "26510",
    "26610",
    "27210",
    "28210",
]
PHONE_GROUP = 3  # separators split a number into 3-3-rest digits

ARTICLES = {
    ("M", "nominative"): "ο",
    ("M", "genitive"): "του",
    ("M", "accusative"): "τον",
    ("F", "nominative"): "η",
    ("F", "genitive"): "της",
    ("F", "accusative"): "την",
}

# Written Greek keeps the -ν of the feminine accusative article only before a vowel, κ π τ ξ ψ
# or μπ ντ γκ τσ τζ; before other consonants it is «τη». «τον» always keeps it, or it reads as «το».
KEEPS_FINAL_N = re.compile(r"[αεηιουωάέήίόύώϊϋΐΰκπτξψ]|μπ|ντ|γκ|τσ|τζ", re.IGNORECASE)


def article(gender: str, case: str, next_word: str) -> str:
    if (gender, case) == ("F", "accusative") and not KEEPS_FINAL_N.match(next_word):
        return "τη"
    return ARTICLES[gender, case]


# Placeholders: {PERSON:case} for Greek (adds the article), {PERSON} for English, {AFM} etc.
# {FIRST:vocative} and {SURNAME:vocative} are the first name or surname alone, {ADDRESS} is
# "Αγαπητέ κύριε" or "Αγαπητή κυρία" by the person's gender.
TEMPLATES = {
    "train": {
        "greek": [
            "Η αίτηση {PERSON:genitive} καταχωρήθηκε με ΑΦΜ {AFM}.",
            "Καλημέρα, {PERSON:vocative}. Ο ΑΜΚΑ σας είναι {AMKA} και το τηλέφωνό σας {PHONE}.",
            "Σύμφωνα με το αρχείο, {PERSON:nominative} έστειλε τα έγγραφα στο {EMAIL}.",
            "Η εφορία ειδοποίησε {PERSON:accusative} για την επιστροφή φόρου στο IBAN {IBAN}.",
            "{ADDRESS} {SURNAME:vocative}, η δήλωσή σας με ΑΦΜ {AFM} εγκρίθηκε.",
            "{FIRST:vocative}, σου έστειλα το αρχείο. Γράψε μου στο {EMAIL}.",
        ],
        "english": [
            "Please update the record for {PERSON}: tax ID {AFM}, phone {PHONE}.",
            "Patient {PERSON} has social security number {AMKA}. Reply to {EMAIL}.",
            "Invoice sent to {PERSON}, payable to {IBAN}.",
        ],
    },
    "test": {
        "greek": [
            "Το ραντεβού {PERSON:genitive} έχει οριστεί για Τρίτη. ΑΜΚΑ {AMKA}, τηλ. {PHONE}.",
            "Είδα {PERSON:accusative} χθες στο ιατρείο. Στείλτε τα αποτελέσματα στο {EMAIL}.",
            "Σύμφωνα με την τράπεζα, {PERSON:nominative} έχει λογαριασμό {IBAN} και ΑΦΜ {AFM}.",
            "Καλησπέρα, {PERSON:vocative}. Θα σας καλέσουμε στο {PHONE}.",
            "{ADDRESS} {SURNAME:vocative}, ο λογαριασμός {IBAN} είναι ενεργός.",
            "{FIRST:vocative}, πάρε με στο {PHONE} όταν μπορείς.",
        ],
        "english": [
            "Please call {PERSON} on {PHONE} about the claim, tax ID {AFM}.",
            "Refund for {PERSON}, social security number {AMKA}, to {IBAN}. Contact {EMAIL}.",
        ],
    },
}

ADDRESS_FORMS = {"M": "Αγαπητέ κύριε", "F": "Αγαπητή κυρία"}
SLOT = re.compile(r"\{(\w+)(?::(\w+))?\}")

GREEK_TO_LATIN = {
    "α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "i", "θ": "th",
    "ι": "i", "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "x", "ο": "o", "π": "p",
    "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "υ": "y", "φ": "f", "χ": "ch", "ψ": "ps",
    "ω": "o",
}  # fmt: skip
EMAIL_DOMAINS = ["example.gr", "example.com", "mail.example.org"]
GR_IBAN_PREFIX_DIGITS = "1627"  # G=16, R=27 as in the IBAN check-digit rule
IBAN_BODY_DIGITS = 23
IBAN_MODULUS = 97
BIRTH_RANGE = (date(1930, 1, 1), date(2020, 12, 31))


@dataclass
class Person:
    gender: str  # "M" or "F"
    first: str
    surname: str
    greek: bool

    def first_form(self, case: str) -> str:
        if not self.greek:
            return self.first
        return inflect_name(self.first, self.gender, case, surname_only=False)

    def surname_form(self, case: str) -> str:
        if not self.greek:
            return self.surname
        return inflect_name(self.surname, self.gender, case, surname_only=True)

    def name(self, case: str) -> str:
        if not self.greek:
            return f"{self.first} {self.surname}"
        return inflect_name(f"{self.first} {self.surname}", self.gender, case, surname_only=False)


def stem(name: str) -> str:
    return re.sub(r"(ος|ης|ας|ου|η|α|ο)$", "", strip_accents(name))


@cache
def split_stems(split: str, greek: bool) -> set[str]:
    """Stems of every first name and surname of a language that belong to this split."""
    provider = el_GR.Provider if greek else en_US.Provider
    last_names = (
        provider.last_names_male + provider.last_names_female if greek else provider.last_names
    )
    names = [*provider.first_names_male, *provider.first_names_female, *last_names]
    return set(sorted({stem(name) for name in names})[SPLIT_PARITY[split] :: 2])


@cache
def first_names(split: str, greek: bool, gender: str) -> list[str]:
    provider = el_GR.Provider if greek else en_US.Provider
    names = provider.first_names_male if gender == "M" else provider.first_names_female
    endings = MALE_ENDINGS if gender == "M" else FEMALE_FIRST_ENDINGS
    return [
        name
        for name in names
        if stem(name) in split_stems(split, greek)
        and (not greek or (name.endswith(tuple(endings)) and name not in EXCLUDED_NAMES))
    ]


@cache
def surnames(split: str, greek: bool, gender: str) -> list[str]:
    if not greek:
        return [n for n in en_US.Provider.last_names if stem(n) in split_stems(split, False)]
    names = el_GR.Provider.last_names_male if gender == "M" else el_GR.Provider.last_names_female
    # Female surnames never inflect, so only male ones need a matching ending.
    return [
        name
        for name in names
        if stem(name) in split_stems(split, True)
        and (gender == "F" or name.endswith(tuple(MALE_ENDINGS)))
        and name not in EXCLUDED_NAMES
    ]


def latin_letters(name: str) -> str:
    stripped = strip_accents(name.lower())
    latin = "".join(GREEK_TO_LATIN.get(c, c) for c in stripped.replace("ου", "ou"))
    return "".join(c for c in latin if c.isascii() and c.isalnum())


def digits(rng: random.Random, count: int) -> str:
    return "".join(str(rng.randrange(10)) for _ in range(count))


def make_afm(rng: random.Random) -> str:
    body = digits(rng, AFM_BODY_DIGITS)
    powers = range(AFM_BODY_DIGITS, 0, -1)
    weighted = sum(int(d) * 2**power for d, power in zip(body, powers, strict=True))
    return body + str(weighted % 11 % 10)


def make_amka(rng: random.Random) -> str:
    birth = date.fromordinal(rng.randint(BIRTH_RANGE[0].toordinal(), BIRTH_RANGE[1].toordinal()))
    body = birth.strftime("%d%m%y") + digits(rng, AMKA_SERIAL_DIGITS)
    total = 0
    for position, char in enumerate(reversed(body)):
        digit = int(char)
        if position % 2 == 0:  # the check digit will sit to the right of the last body digit
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return body + str((10 - total % 10) % 10)


def make_iban(rng: random.Random) -> str:
    body = digits(rng, IBAN_BODY_DIGITS)
    check = IBAN_MODULUS + 1 - int(body + GR_IBAN_PREFIX_DIGITS + "00") % IBAN_MODULUS
    compact = f"GR{check:02d}{body}"
    if rng.random() < COMPACT_IBAN_SHARE:
        return compact
    return " ".join(compact[i : i + 4] for i in range(0, len(compact), 4))


def make_phone(rng: random.Random, area_rng: random.Random) -> str:
    if rng.random() < MOBILE_SHARE:
        number = MOBILE_PREFIX + digits(rng, MOBILE_DIGITS)
    else:
        # rng still draws 9 digits, so later draws don't move; keep those that fit after the code.
        number = (area_rng.choice(AREA_CODES) + digits(rng, LANDLINE_DIGITS - 1))[:LANDLINE_DIGITS]
    separator = rng.choice(["", " ", "-"])
    if separator:
        groups = [
            number[:PHONE_GROUP],
            number[PHONE_GROUP : 2 * PHONE_GROUP],
            number[2 * PHONE_GROUP :],
        ]
        number = separator.join(groups)
    prefix = rng.choice(["", "+30", "0030"])
    return prefix + (separator if prefix else "") + number


def make_email(rng: random.Random, person: Person) -> str:
    first, surname = latin_letters(person.first), latin_letters(person.surname)
    local = rng.choice([f"{first}.{surname}", f"{first[0]}.{surname}", f"{first}{surname}"])
    if rng.random() < EMAIL_NUMBER_SHARE:
        local += digits(rng, EMAIL_NUMBER_DIGITS)
    return f"{local}@{rng.choice(EMAIL_DOMAINS)}"


def pick_person(rng: random.Random, split: str, greek: bool) -> Person:
    gender = rng.choice(["M", "F"])
    first = rng.choice(first_names(split, greek, gender))
    return Person(gender, first, rng.choice(surnames(split, greek, gender)), greek)


def make_record(rng: random.Random, area_rng: random.Random, split: str) -> dict:
    greek = rng.random() < GREEK_SHARE
    template = rng.choice(TEMPLATES[split]["greek" if greek else "english"])
    person = pick_person(rng, split, greek)
    id_makers = {"AFM": make_afm, "AMKA": make_amka, "IBAN": make_iban}

    text = ""
    spans = []
    cursor = 0
    for slot in SLOT.finditer(template):
        text += template[cursor : slot.start()]
        cursor = slot.end()
        kind, case = slot.groups()
        if kind == "ADDRESS":
            text += ADDRESS_FORMS[person.gender]
            continue
        if kind == "PERSON":
            surface = person.name(case or "nominative")
            if greek and case != "vocative":
                text += article(person.gender, case, surface) + " "
        elif kind == "FIRST":
            surface = person.first_form(case)
        elif kind == "SURNAME":
            surface = person.surname_form(case)
        elif kind == "EMAIL":
            surface = make_email(rng, person)
        elif kind == "PHONE":
            surface = make_phone(rng, area_rng)
        else:
            surface = id_makers[kind](rng)
        if kind in ("FIRST", "SURNAME"):
            kind = "PERSON"
        spans.append([len(text), len(text) + len(surface), kind])
        text += surface
    text += template[cursor:]
    return {"text": text, "spans": spans, "language": "el" if greek else "en"}


def generate(seed: int, split: str, count: int) -> list[dict]:
    rng = random.Random(seed)
    # Its own stream, so the area codes take no draws from rng.
    area_rng = random.Random(f"area codes {seed}")
    return [make_record(rng, area_rng, split) for _ in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=SPLIT_PARITY, default="train")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("data") / f"synthetic_{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as file:
        for record in generate(args.seed, args.split, args.count):
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
