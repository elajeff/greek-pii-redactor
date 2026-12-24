"""Seeded made-up Greek forms, tables, address lines and signatures with labelled names.

Decisions are full of these, and they look nothing like the sentences of the other training sets.
Only people's names are labelled, also when they're part of a company name. Job titles, field
labels, legal forms (ΟΕ, ΑΕ), "ΣΙΑ", organisations, streets and churches are not.

Two sets are mixed. The simple forms have one thing per line, like a title and a name under it.
The detailed ones add company names, streets, tables and lists, with the uneven spacing of text
taken out of a PDF. All names are invented. Apart from the nicknames they come from the train half
of the pools in make_synthetic.py.
The weights next to each choice are set by hand: common layouts more often, rare ones a few times.

The word lists come from download_form_words.py. A hash splits each list in two and only one half
is used, so the other half stays unseen, for testing.

Output is one JSON object per line, like the records of make_synthetic.py. Run:
    python train/make_forms.py
"""

import argparse
import hashlib
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from faker.providers.person import el_GR

from greek_pii_redactor.inflect import strip_accents

sys.path.insert(0, str(Path(__file__).parent.parent))
from eval.make_synthetic import (
    Person,
    digits,
    first_names,
    latin_letters,
    make_afm,
    make_phone,
    pick_person,
)
from train.spacing import shift_spans

SEED = 32
SIMPLE_COUNT = 3500
DETAILED_COUNT = 3000
CAPITALS_SHARE = 0.6  # forms are mostly in capitals
TIGHT_SHARE = 0.35  # forms that drop most of the spaces after initials and list numbers
MIXED_LETTERS_SHARE = 0.06  # some PDFs give Latin letters or symbols for Greek ones
MAX_LABEL_LENGTH = 60  # characters, so a label still looks like one line of a form

# Typed with a Latin first letter in the Diavgeia list.
TITLE_TYPOS = {
    "Aναπληρωτής υπεύθυνος μονάδας": "Αναπληρωτής υπεύθυνος μονάδας",
    "Tαμίας": "Ταμίας",
    "Αναπληρωτής Tμηματάρχης": "Αναπληρωτής Τμηματάρχης",
}
# Positions that aren't a title, like "Με εξουσιοδότηση", or have it in another case or misspelled.
NOT_TITLES = ("Με ", "(", "Γραμματέα ", "Προϊσταμένος")
TITLE_ARTICLES = {"M": "Ο ", "F": "Η ", None: ""}

NAME_LABELS = [
    "Ονοματεπώνυμο", "Δικαιούχος", "Συμβαλλόμενος", "Επιστημονικά Υπεύθυνος", "Πληροφορίες",
]  # fmt: skip
SIGNATURE_LINES = [
    "Ο ΛΑΒΩΝ", "Ο ΤΑΜΙΑΣ", "Ο ΣΥΝΤΑΞΑΣ", "Ο/Η ΣΥΝΤΑΞΑΣ", "ΟΙ ΣΥΜΒΑΛΛΟΜΕΝΟΙ",
    "ΤΑ ΣΥΜΒΑΛΛΟΜΕΝΑ ΜΕΡΗ", "ΤΑ ΜΕΛΗ", "Ακριβές αντίγραφο", "Με εντολή Δημάρχου",
]  # fmt: skip
HEADINGS = [
    "ΕΛΛΗΝΙΚΗ ΔΗΜΟΚΡΑΤΙΑ", "ΧΡΗΜΑΤΙΚΟ ΕΝΤΑΛΜΑ ΠΛΗΡΩΜΗΣ", "ΑΠΟΦΑΣΗ", "ΑΠΟΦΑΣΙΖΕΙ", "ΑΠΟΦΑΣΙΖΟΥΜΕ",
    "ΑΝΑΡΤΗΤΕΑ ΣΤΟ ΔΙΑΔΙΚΤΥΟ", "Έχοντας υπόψη", "ΚΑΤΑΣΤΑΣΗ ΠΛΗΡΩΜΗΣ", "ΦΥΛΛΟ ΕΚΚΑΘΑΡΙΣΗΣ ΔΑΠΑΝΗΣ",
    "ΠΕΡΙΛΗΨΗ ΑΠΟΦΑΣΗΣ", "Πίνακας Αποδεκτών", "ΣΤΟΙΧΕΙΑ ΕΝΤΑΛΜΑΤΟΣ",
]  # fmt: skip
TABLE_HEADINGS = [
    ["Α/Α", "Ονοματεπώνυμο", "ΑΦΜ", "Ποσό"],
    ["Α/Α", "ΕΠΩΝΥΜΟ ΟΝΟΜΑ", "ΚΛΑΔΟΣ", "ΒΑΘΜΟΣ"],
    ["ΗΜΕΡΟΜΗΝΙΑ", "ΠΕΡΙΓΡΑΦΗ", "ΔΙΚΑΙΟΥΧΟΣ", "ΚΟΣΤΟΣ"],
    [],
]
EVENTS = ["Συναυλία", "Μουσική εκδήλωση", "Παράσταση", "Διάλεξη", "Σεμινάριο"]
OFFICES = [
    "Σχολή", "Δ/νση Ανθρώπινου Δυναμικού", "Τμήμα Μισθοδοσίας", "Δ/νση Τεχνικών Υπηρεσιών",
    "Γραφείο Προμηθειών", "Τμήμα Λογιστηρίου", "Γραφείο Γραμματείας", "Τμήμα Προσωπικού",
]  # fmt: skip
# Short codes with dots or capitals that aren't initials: staff grades, budget lines, tax offices.
CODES = [
    "ΠΕ", "ΤΕ", "ΔΕ", "ΥΕ", "ΠΕ1/Α'", "ΔΕ/Β'", "Μ.Κ. 14", "Μ.Κ.1", "Κ.Α. 10.6117.0001",
    "Κ.Α.02.6262", "Α.Μ. 4471", "Ο.Τ. 87", "Ν.Π.Δ.Δ.", "Δ.Ο.Υ. Α'", "Φ.Π.Α. 24%", "Α.Α.Υ.: 84",
    "Κ.Χ. 12",
]  # fmt: skip

LEGAL_FORMS = [
    "ΟΕ", "Ο.Ε.", "ΕΕ", "Ε.Ε.", "ΑΕ", "Α.Ε.", "ΕΠΕ", "Ε.Π.Ε.", "ΙΚΕ", "Ι.Κ.Ε.", "ΜΟΝΟΠΡΟΣΩΠΗ ΙΚΕ",
    "ΜΟΝ. ΕΠΕ", "Α.Ε.Β.Ε.", "ΑΤΕ",
]  # fmt: skip
TRADES = [
    "ΤΕΧΝΙΚΗ", "ΕΜΠΟΡΙΚΗ", "ΦΑΡΜΑΚΕΥΤΙΚΗ", "ΟΙΚΟΔΟΜΙΚΗ", "ΜΕΤΑΦΟΡΙΚΗ", "ΠΛΗΡΟΦΟΡΙΚΗ",
    "ΙΑΤΡΙΚΑ ΕΙΔΗ", "ΓΕΝΙΚΟ ΕΜΠΟΡΙΟ", "ΕΚΔΟΤΙΚΗ", "ΚΑΤΑΣΚΕΥΑΣΤΙΚΗ", "ΞΕΝΟΔΟΧΕΙΑΚΗ", "ΕΝΕΡΓΕΙΑΚΗ",
    "ΑΣΦΑΛΙΣΤΙΚΗ", "ΕΡΓΟΛΗΠΤΙΚΗ", "ΓΕΩΡΓΙΚΑ ΜΗΧΑΝΗΜΑΤΑ", "ΑΝΤΑΛΛΑΚΤΙΚΑ ΑΥΤΟΚΙΝΗΤΩΝ", "ΤΥΠΟΓΡΑΦΕΙΟ",
    "ΣΥΣΤΗΜΑΤΑ ΑΣΦΑΛΕΙΑΣ",
]  # fmt: skip
REGIONS = ["ΚΡΗΤΗΣ", "ΒΟΡΕΙΟΥ ΕΛΛΑΔΟΣ", "ΑΙΓΑΙΟΥ", "ΗΠΕΙΡΟΥ", "ΘΕΣΣΑΛΙΑΣ", "ΠΕΛΟΠΟΝΝΗΣΟΥ"]
BRAND_SYLLABLES = [
    "ME", "TRO", "LA", "BI", "NE", "TE", "KO", "RA", "SO", "VI", "DA", "PO", "LU", "MA", "XE",
    "NO", "FI", "GE", "STA", "CRE",
]  # fmt: skip
BRAND_ENDINGS = [
    "LAB", "TECH", "MED", "NET", "CARE", "LINE", "PLAST", "HELLAS", "SOFT", "TEC",
]  # fmt: skip

NICKNAMES = {
    "Κωνσταντίνος": "Κώστας", "Βασιλική": "Βίκυ", "Εμμανουήλ": "Μανόλης", "Ευστράτιος": "Στράτης",
    "Γεώργιος": "Γιώργος", "Ιωάννης": "Γιάννης", "Δημήτριος": "Δημήτρης", "Νικόλαος": "Νίκος",
    "Αικατερίνη": "Κατερίνα", "Χαράλαμπος": "Μπάμπης", "Παναγιώτης": "Τάκης",
    "Αθανάσιος": "Θανάσης", "Ευάγγελος": "Βαγγέλης", "Ελένη": "Λένα",
}  # fmt: skip
SLASHED_NAMES = {
    "Κωνσταντίνος": "Κων/νος", "Κωνσταντίνα": "Κων/να", "Παναγιώτης": "Παν/της",
    "Αικατερίνη": "Αικ/νη",
}  # fmt: skip

LATIN_LOOKALIKES = dict(zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ", "ABEZHIKMNOPTYX", strict=True))
SYMBOL_LOOKALIKES = {"Δ": "\u2206", "Ω": "\u2126"}  # the increment and ohm signs

# The space after a list number or a short form of a name, before a word: "1. Παππάς", "Ν. Παππάς".
SPACE_AFTER_DOT = re.compile(r"(?<![^\s,])(?:\d{1,2}|[^\W\d_]{1,3})\.( )(?=[^\W\d_]{3})")
SPACE_AFTER_COLON = re.compile(r":( )")


@dataclass
class WordLists:
    titles: list[tuple[str | None, str]]  # gender ("M", "F" or None if it isn't known) and title
    organizations: list[str]
    goods: list[str]
    places: list[str]


class Form:
    """A form being written: its text so far and where the names in it are."""

    def __init__(
        self, rng: random.Random, words: WordLists, *, capitals: bool, tight: bool = False
    ) -> None:
        self.rng = rng
        self.words = words
        self.capitals = capitals
        self.tight = tight
        self.text = ""
        self.spans: list[list] = []

    def cased(self, text: str) -> str:
        return in_capitals(text) if self.capitals else text

    def add(self, text: str) -> None:
        self.text += text

    def add_name(self, name: str) -> None:
        self.add_name_as_is(self.cased(name))

    def add_name_as_is(self, name: str) -> None:
        self.spans.append([len(self.text), len(self.text) + len(name), "PERSON"])
        self.text += name

    def dot_space(self) -> str:
        """What follows the dot of an initial or a list number. A tight form mostly has nothing."""
        return "" if self.tight and self.rng.random() < 0.75 else " "

    def record(self) -> dict:
        return {"text": self.text.rstrip(), "spans": self.spans, "language": "el"}


def in_capitals(text: str) -> str:
    return strip_accents(text).upper()


def weighted(rng: random.Random, weights: dict[str, int]) -> str:
    return rng.choices(list(weights), weights.values())[0]


def made_up_person(rng: random.Random, gender: str | None = None) -> Person:
    """A man for "M", a woman for "F", either for None."""
    while True:
        person = pick_person(rng, "train", greek=True)
        if gender in (None, person.gender):
            return person


# The simple forms. With named False a form has no name, so the tagger also sees titles and labels
# with no person near them.


def simple_name(rng: random.Random) -> str:
    """A name in one of five layouts, such as "Νίκος Παππάς" and "Παππάς Ιωά. Νίκος"."""
    person = made_up_person(rng)
    father = made_up_person(rng, "M")
    first, surname = person.first, person.surname
    layouts = {
        f"{first} {surname}": 40,
        f"{surname} {first}": 35,
        f"{surname} {father.first[:3]}. {first}": 10,
        f"{first[0]}. {surname}": 8,
        f"{surname} {first} του {father.first_form('genitive')}": 7,
    }
    return weighted(rng, layouts)


def job_title(form: Form, *, with_article: bool) -> str:
    """A title from the word lists: "Ο Ταμίας", or "Ταμίας" without the article."""
    gender, title = form.rng.choice(form.words.titles)
    title = title[0].upper() + title[1:]
    return form.cased(TITLE_ARTICLES[gender] + title if with_article else title)


def simple_signature(form: Form, named: bool, newline: str) -> None:
    """A title and a name under it: "Ο Ταμίας", "Νίκος Παππάς"."""
    rng = form.rng
    if rng.random() < 0.4:
        form.add(rng.choice(HEADINGS) + newline)
    if rng.random() < 0.3:
        form.add(rng.choice(SIGNATURE_LINES) + newline)
    else:
        form.add(job_title(form, with_article=True) + newline)
    if named:
        form.add_name(simple_name(rng))
    elif rng.random() < 0.5:
        form.add(form.cased(rng.choice(form.words.places)))
    else:
        form.add(rng.choice(form.words.organizations))


def signature_columns(form: Form, named: bool, newline: str) -> None:
    """Two or three signatures side by side, which pdftotext gives as all the titles and then all
    the names: "Ο Ταμίας", "Ο Δήμαρχος", "Νίκος Παππάς", "Παππά Άννα"."""
    rng = form.rng
    count = rng.choice([2, 3])
    titles = [
        job_title(form, with_article=True) if rng.random() < 0.7 else rng.choice(SIGNATURE_LINES)
        for _ in range(count)
    ]
    form.add(newline.join(titles))
    if named:
        for _ in range(count):
            form.add(newline)
            form.add_name(simple_name(rng))


def fields(form: Form, named: bool, newline: str) -> None:
    """Two to four labelled fields: "Δικαιούχος: Νίκος Παππάς", "ΑΦΜ: 012345678"."""
    rng = form.rng
    for _ in range(rng.choice([2, 3, 4])):
        kind = weighted(
            rng,
            {
                "name": 25,
                "name parts": 10,
                "job": 15,
                "goods": 15,
                "tax number": 10,
                "amount": 10,
                "address": 15,
            },
        )
        if kind == "name":
            name_field(form, named)
        elif kind == "name parts":
            name_parts(form, named, newline)
        elif kind == "job":
            form.add(form.cased("Ειδικότητα") + ": " + job_title(form, with_article=False))
        elif kind == "goods":
            form.add(form.cased("Περιγραφή: " + rng.choice(form.words.goods)))
        elif kind == "tax number":
            form.add("ΑΦΜ: " + make_afm(rng))
        elif kind == "amount":
            form.add(form.cased("Ποσό") + f": {rng.randint(1, 9999)},{digits(rng, 2)} €")
        else:
            form.add(form.cased("Ταχ. Δ/νση: " + rng.choice(form.words.places)))
        form.add(newline)


def name_field(form: Form, named: bool) -> None:
    """A label and a name: "Δικαιούχος: Νίκος Παππάς". A payee or a contractor can also be an
    organisation."""
    label = form.rng.choice(NAME_LABELS)
    form.add(form.cased(label) + ": ")
    if named:
        form.add_name(simple_name(form.rng))
    elif label in ("Δικαιούχος", "Συμβαλλόμενος"):
        form.add(form.rng.choice(form.words.organizations))


def name_parts(form: Form, named: bool, newline: str) -> None:
    """A name on three lines: "Επώνυμο: Παππάς", "Όνομα: Νίκος", "Πατρώνυμο: Ιωάννης"."""
    person = made_up_person(form.rng)
    father = form.rng.choice(first_names("train", True, "M"))
    form.add(form.cased("Επώνυμο") + ": ")
    if named:
        form.add_name(person.surname)
    form.add(newline + form.cased("Όνομα") + ": ")
    if named:
        form.add_name(person.first)
    form.add(newline + form.cased("Πατρώνυμο") + ": ")
    if named:
        form.add_name(father)


def numbered_members(form: Form, named: bool, newline: str) -> None:
    """Two to four numbered lines: "1. Νίκος Παππάς, Ταμίας"."""
    rng = form.rng
    for number in range(1, rng.choice([3, 4, 5])):
        form.add(f"{number}. ")
        if named:
            form.add_name(simple_name(rng))
            form.add(", ")
        form.add(job_title(form, with_article=False) + newline)


def letterhead(form: Form, named: bool, newline: str) -> None:
    """The top of a decision, never with a name: "ΕΛΛΗΝΙΚΗ ΔΗΜΟΚΡΑΤΙΑ", "ΥΠΟΥΡΓΕΙΟ ΥΓΕΙΑΣ",
    "ΔΗΜΟΣ ΚΟΖΑΝΗΣ", "ΑΠΟΦΑΣΗ"."""
    rng = form.rng
    form.add(rng.choice(HEADINGS) + newline)
    form.add(rng.choice(form.words.organizations) + newline)
    form.add(form.cased(rng.choice(form.words.places)) + newline)
    if rng.random() < 0.5:
        form.add(job_title(form, with_article=True))
    else:
        form.add(rng.choice(HEADINGS))


def priced_items(form: Form, named: bool, newline: str) -> None:
    """Two or three goods with quantity and price: "1 09132000-3 - Βενζίνη 20 145,30"."""
    rng = form.rng
    for number in range(1, rng.choice([3, 4])):
        goods = form.cased(rng.choice(form.words.goods))
        quantity = rng.randint(1, 99)
        form.add(f"{number} {goods} {quantity} {rng.randint(1, 999)},{digits(rng, 2)}{newline}")
    if named:
        form.add(rng.choice(SIGNATURE_LINES) + newline)
        form.add_name(simple_name(rng))


# The signature and the fields are there twice, so they come up twice as often.
SIMPLE_KINDS = [
    simple_signature,
    simple_signature,
    signature_columns,
    fields,
    fields,
    numbered_members,
    letterhead,
    priced_items,
]


def simple_record(rng: random.Random, words: WordLists) -> dict:
    form = Form(rng, words, capitals=rng.random() < CAPITALS_SHARE)
    named = rng.random() < 0.6
    newline = rng.choice(["\n", "\n\n"])
    write_kind = rng.choice(SIMPLE_KINDS)
    write_kind(form, named, newline)
    record = form.record()
    return close_up(record, rng) if rng.random() < TIGHT_SHARE else record


def close_up(record: dict, rng: random.Random) -> dict:
    """The record without most of the spaces after list numbers, initials and colons: "1. Παππάς"
    becomes "1.Παππάς" and "Ποσό: 12" becomes "Ποσό:12"."""
    text = record["text"]
    spaces = [match.start(1) for match in SPACE_AFTER_DOT.finditer(text)]
    spaces += [match.start(1) for match in SPACE_AFTER_COLON.finditer(text)]
    removed = {space for space in spaces if rng.random() < 0.8}
    closed_up = "".join(letter for index, letter in enumerate(text) if index not in removed)
    return {**record, "text": closed_up, "spans": shift_spans(record["spans"], removed)}


# The detailed forms.


def detailed_name(form: Form, person: Person) -> str:
    """A name in one of six layouts, such as "Κων/νος Παππάς" and "Παππάς Ιωά.Νίκος". Some women
    have two surnames: "Άννα Παππά-Ρήγα"."""
    rng = form.rng
    layout = weighted(
        rng,
        {
            "first surname": 30,
            "surname first": 30,
            "initial surname": 15,
            "surname initial": 7,
            "surname father first": 8,
            "surname first of father": 10,
        },
    )
    first, surname = person.first, person.surname
    if first in SLASHED_NAMES and rng.random() < 0.6:
        first = SLASHED_NAMES[first]
    if rng.random() < 0.07 and person.gender == "F":
        surname += "-" + made_up_person(rng, "F").surname
    if layout == "first surname":
        return f"{first} {surname}"
    if layout == "surname first":
        return f"{surname} {first}"
    if layout == "initial surname":
        letters = rng.choice([1, 1, 1, 1, 3, 4])
        return f"{person.first[:letters]}.{form.dot_space()}{surname}"
    if layout == "surname initial":
        return f"{surname} {person.first[0]}."
    father = made_up_person(rng, "M")
    if layout == "surname father first":
        return f"{surname} {father.first[:3]}.{form.dot_space()}{first}"
    return f"{surname} {first} του {father.first_form('genitive')}"


def latin_name(rng: random.Random, person: Person) -> str:
    """A name in Latin letters: "NIKOS PAPPAS" or "Pappas Nikos"."""
    first = latin_letters(person.first).title()
    surname = latin_letters(person.surname).title()
    name = rng.choice([f"{first} {surname}", f"{surname} {first}"])
    return name.upper() if rng.random() < 0.75 else name


def amount(rng: random.Random) -> str:
    """Such as "12.345,67 €" and "145,30"."""
    thousands = f"{rng.randint(1, 99)}.{digits(rng, 3)},{digits(rng, 2)}"
    hundreds = f"{rng.randint(10, 999)},{digits(rng, 2)}"
    return rng.choice([thousands, hundreds]) + rng.choice(["", " €", "€"])


def date_2026(rng: random.Random) -> str:
    """Such as "7/3/2026" and "17-03-2026"."""
    if rng.random() < 0.8:
        return f"{rng.randint(1, 28)}/{rng.randint(1, 12)}/2026"
    return f"{rng.randint(10, 28)}-0{rng.randint(1, 9)}-2026"


def brand(rng: random.Random) -> str:
    """A made-up company name in Latin letters: "METROLAB"."""
    syllables = [rng.choice(BRAND_SYLLABLES) for _ in range(rng.choice([1, 2, 2]))]
    return "".join(syllables) + rng.choice(BRAND_ENDINGS)


def add_company(form: Form) -> None:
    """One company, most often in capitals: "ΠΑΠΠΑΣ ΝΙΚΟΣ & ΣΙΑ ΟΕ". Only the people in it are
    labelled."""
    rng = form.rng
    layout = weighted(
        rng,
        {
            "person and partners": 25,
            "brothers": 8,
            "sons": 7,
            "two people": 15,
            "person": 10,
            "brand and person": 7,
            "trade and person": 8,
            "brand": 10,
            "trade and region": 10,
        },
    )
    form_capitals = form.capitals
    form.capitals = rng.random() < 0.85
    legal_form = rng.choice(LEGAL_FORMS)
    founder = made_up_person(rng, "M")
    ampersand = rng.choice([" & ", " & ", " ΚΑΙ ", " και "])
    first, surname = founder.first, founder.surname
    initial = first[0]
    if layout == "person and partners":  # ΠΑΠΠΑΣ ΝΙΚΟΣ & ΣΙΑ ΟΕ
        names = [
            f"{first} {surname}",
            f"{surname} {first}",
            f"{initial}.{form.dot_space()}{surname}",
            f"{surname} {first[:4]}.",
            surname,
        ]
        form.add_name(rng.choice(names))
        form.add(ampersand + "ΣΙΑ")
    elif layout == "brothers":  # ΑΦΟΙ Ν. ΠΑΠΠΑ ΟΕ
        form.add(form.cased("Αφοί "))
        initials = rng.choice(["", f"{initial}.{form.dot_space()}"])
        form.add_name(initials + founder.surname_form("genitive"))
    elif layout == "sons":  # ΥΙΟΙ ΝΙΚ. ΠΑΠΠΑ ΟΕ
        form.add(form.cased("Υιοί "))
        form.add_name(f"{first[:3]}.{form.dot_space()}{founder.surname_form('genitive')}")
    elif layout == "two people":  # Ν ΠΑΠΠΑΣ - ΡΗΓΑΣ Ι. ΟΕ
        form.add_name(rng.choice([surname, f"{initial} {surname}", f"{surname} {initial}"]))
        form.add(rng.choice([" - ", " – ", "-", ampersand]))
        partner = made_up_person(rng, "M")
        second, second_initial = partner.surname, partner.first[0]
        names = [second, f"{second_initial} {second}", f"{second} {second_initial}."]
        form.add_name(rng.choice(names))
    elif layout == "person":  # ΠΑΠΠΑΣ Ν. ΙΚΕ
        names = [f"{surname} {first}", f"{first} {surname}", f"{surname} {initial}."]
        form.add_name(rng.choice(names))
    elif layout == "brand and person":  # METROLAB Ν ΠΑΠΠΑΣ ΕΠΕ
        form.add(brand(rng) + " ")
        names = [f"{initial} {surname}", f"{initial}.{form.dot_space()}{surname}", surname]
        form.add_name(rng.choice(names))
    elif layout == "trade and person":  # ΤΕΧΝΙΚΗ - ΠΑΠΠΑΣ ΑΤΕ
        form.add(rng.choice(TRADES) + rng.choice([" ", " - "]))
        form.add_name(surname)
    elif layout == "brand":  # METROLAB ΕΜΠΟΡΙΚΗ ΑΕ
        form.add(brand(rng) + rng.choice(["", " " + rng.choice(TRADES)]))
    else:  # ΤΕΧΝΙΚΗ ΚΡΗΤΗΣ ΑΕ
        form.add(rng.choice(TRADES) + " " + rng.choice(REGIONS))
    form.add(" " + legal_form)
    form.capitals = form_capitals


def street(form: Form) -> str:
    """A street and number, never labelled as a name: "Ν. Παππά 12", "Αγίου Νικολάου 5" or
    "Πλατεία Γεωργίου 3"."""
    rng = form.rng
    person = made_up_person(rng)
    surname = person.surname_form("genitive")
    first = person.first_form("genitive")
    kind = weighted(rng, {"person": 60, "saint": 25, "king or square": 15})
    if kind == "person":
        names = [
            surname,
            surname,
            f"{first} {surname}",
            f"{person.first[0]}.{form.dot_space()}{surname}",
            f"{person.first[:3]}. {surname}",
        ]
        return f"{rng.choice(names)} {rng.randint(1, 150)}"
    if kind == "saint":
        saint = made_up_person(rng)
        saint_title = rng.choice(["Αγίου " if saint.gender == "M" else "Αγίας ", "Αγ. ", "Αγ."])
        return f"{saint_title}{saint.first_form('genitive')} {rng.randint(1, 90)}"
    return f"{rng.choice(['Βασιλέως ', 'Πλατεία '])}{first} {rng.randint(1, 40)}"


def company_lines(form: Form) -> None:
    """A company with its tax number: "Δικαιούχος: ΠΑΠΠΑΣ & ΣΙΑ ΟΕ", "ΑΦΜ: 812345678". It's one of
    a labelled line, a sentence, a numbered list and the bidders of a tender."""
    rng = form.rng
    layout = weighted(rng, {"labelled": 30, "sentence": 25, "list": 25, "bidders": 20})
    tax_number = "8" + digits(rng, 8)
    if layout == "labelled":
        labels = ["Δικαιούχος", "Προμηθευτής", "Επωνυμία", "Ανάδοχος", "Επωνυμία Δικαιούχου"]
        form.add(form.cased(rng.choice(labels)) + rng.choice([": ", " : ", ":", " ", "\n"]))
        add_company(form)
        form.add(rng.choice(["\n", " "]) + "ΑΦΜ" + rng.choice([" ", ": ", ":"]) + tax_number)
        if rng.random() < 0.6:
            form.add("\n" + form.cased("Διεύθυνση: " + street(form)))
    elif layout == "sentence":
        openings = [
            "Αναθέτουμε απευθείας στην εταιρεία ",
            "Την ανάθεση στην εταιρεία με την επωνυμία ",
            "Την πληρωμή του προμηθευτή ",
        ]
        form.add(rng.choice(openings) + "«")
        add_company(form)
        endings = [
            " την προμήθεια των ειδών",
            " το ποσό των " + amount(rng),
            ", με έδρα οδός " + street(form),
        ]
        form.add("» με ΑΦΜ " + tax_number + rng.choice(endings) + ".")
    elif layout == "list":
        for number in range(1, rng.choice([3, 4, 5])):
            if rng.random() < 0.7:
                form.add(str(number) + rng.choice([".", " ", ". "]))
            if rng.random() < 0.8:
                add_company(form)
            else:
                form.add_name(detailed_name(form, made_up_person(rng)))
            form.add(rng.choice([" ", "\n"]))
            form.add(rng.choice([tax_number, amount(rng), tax_number + " " + amount(rng)]) + "\n")
    else:
        form.add(rng.choice(["Προσφορές υπέβαλαν οι εταιρείες: ", "Προσκλήθηκαν οι: "]))
        add_company(form)
        form.add(rng.choice([", ", ",", " και "]))
        add_company(form)
        form.add(rng.choice([", ", ","]))
        add_company(form)
        form.add(".")


def address_lines(form: Form) -> None:
    """One to three entries with a street, a church or a contact:
    "Οδός: Ν. Παππά 12, Τ.Κ. 501 00"."""
    rng = form.rng
    for _ in range(rng.choice([1, 2, 3])):
        kind = weighted(rng, {"address": 50, "road works": 20, "church": 15, "contact": 15})
        if kind == "address":
            label = rng.choice(["Ταχ. Δ/νση", "Διεύθυνση", "Οδός", "Έδρα", "Δ/νση"])
            form.add(form.cased(label) + rng.choice([": ", " : ", ":"]))
            form.add(form.cased(street(form)) + rng.choice([", Τ.Κ. ", "\nΤ.Κ. ", " - "]))
            form.add(digits(rng, 3) + " " + digits(rng, 2))
            form.add(rng.choice([" " + form.cased(rng.choice(form.words.places)), ""]))
        elif kind == "road works":
            openings = [
                "Εργασίες συντήρησης στην οδό ",
                "Κλαδοκοπές επί των οδών ",
                "Στάθμευση στη συμβολή των οδών ",
            ]
            form.add(rng.choice(openings) + street(form) + " και ")
            street_name, _, _ = street(form).rpartition(" ")  # the number goes
            form.add(street_name)
        elif kind == "church":
            saint = made_up_person(rng)
            church = "Ιερός Ναός Αγίου " if saint.gender == "M" else "Ιερός Ναός Αγίας "
            place = rng.choice(form.words.places)
            form.add(form.cased(church + saint.first_form("genitive") + " " + place))
        else:
            form.add(rng.choice(["Πληροφορίες", "ΠΛΗΡΟΦΟΡΙΕΣ", "Πληρ."]))
            form.add(rng.choice([": ", ":", " :"]))
            form.add_name(detailed_name(form, made_up_person(rng)))
            form.add("\n" + rng.choice(["Τηλ.", "ΤΗΛ", "Τηλέφωνο"]) + ": " + make_phone(rng, rng))
        form.add("\n")


def digital_signature(form: Form) -> None:
    """The stamp of a signed PDF: "Digitally signed by NIKOS PAPPAS Date: 2026.03.17 12:30:45 EET",
    sometimes with a title and a name under it."""
    rng = form.rng
    separator = rng.choice([" ", "\n"])
    agency = "INFORMATICS DEVELOPMENT AGENCY"
    if rng.random() < 0.3:
        form.add(rng.choice([agency, "INFORMATICS\nDEVELOPMEN\nT AGENCY"]) + "\n")
    form.add("Digitally signed by" + separator)
    if rng.random() < 0.25:
        form.add(rng.choice([agency, "MUNICIPALITY SEAL", "GENERAL SECRETARIAT"]))
    else:
        form.add_name_as_is(latin_name(rng, made_up_person(rng)))
    date = f"2026.0{rng.randint(1, 9)}.{rng.randint(10, 28)}"
    form.add(f"{separator}Date: {date}" + rng.choice([" ", "\n"]))
    form.add(f"{rng.randint(10, 18)}:{rng.randint(10, 59)}:{rng.randint(10, 59)}")
    form.add(rng.choice([" EET", " +03'00'", "\n+02'00'"]))
    if rng.random() < 0.5:
        ada = "".join(rng.choice("ΑΒΓΔ469ΨΩΞ") for _ in range(10)) + "-" + digits(rng, 3)
        form.add(rng.choice(["\nReason:\nLocation: Athens", "\nΑΔΑ: " + ada]))
    if rng.random() < 0.4:
        gender, title = rng.choice(form.words.titles)
        form.add("\n" + form.cased(TITLE_ARTICLES[gender] + title) + "\n")
        form.add_name(detailed_name(form, made_up_person(rng)))


def table(form: Form) -> None:
    """Rows with a number, a name and other cells: "1. Παππάς Νίκος 012345678 145,30 €". The names
    are drawn from three people, and in many tables one person has every row."""
    rng = form.rng
    separator = rng.choice([" ", " ", "\n", "\n", " | "])
    people = [made_up_person(rng) for _ in range(3)]
    one_person = rng.random() < 0.45
    names = [
        detailed_name(form, person) if rng.random() < 0.85 else latin_name(rng, person)
        for person in people
    ]
    heading = rng.choice(TABLE_HEADINGS)
    if heading:
        form.add(separator.join(heading) + "\n")
    with_event = rng.random() < 0.35
    for number in range(1, rng.choice([3, 4, 5])):
        name = names[0] if one_person else rng.choice(names)
        form.add(rng.choice([f"{number}", f"{number}.", f"{number})"]))
        if with_event:
            event = rng.choice(EVENTS) + rng.choice([" με τον/την", " -", ":", ""])
            form.add(separator + form.cased(event) + separator)
        elif not (form.tight and separator == " "):
            form.add(separator)
        form.add_name(name)
        for _ in range(rng.choice([1, 2, 3])):
            cells = [
                make_afm(rng),
                amount(rng),
                date_2026(rng),
                rng.choice(CODES),
                form.cased(rng.choice(form.words.places)),
            ]
            form.add(separator + rng.choice(cells))
        form.add("\n")


def comma(form: Form) -> str:
    return form.rng.choice([",", ", ", ",, ", " ,"]) if form.tight else ", "


def names_in_a_line(form: Form) -> None:
    """Several names one after the other, in one of the four ways below."""
    layout = weighted(
        form.rng, {"offices": 35, "committee": 30, "attendance": 15, "initials only": 20}
    )
    count = form.rng.choice([2, 3, 4, 5])
    if layout == "offices":
        office_lines(form)
    elif layout == "committee":
        committee(form, count)
    elif layout == "attendance":
        attendance(form, count)
    else:
        initials_only(form)


def office_lines(form: Form) -> None:
    """Offices with their staff in the genitive: "1. Σχολή (Ν. Παππά, Ι. Ρήγα)"."""
    rng = form.rng
    form.capitals = False
    for number in range(1, rng.choice([2, 3, 4])):
        form.add(f"{number}.{form.dot_space()}{rng.choice(OFFICES)} (")
        for index in range(rng.choice([1, 2, 3])):
            person = made_up_person(rng)
            if index > 0:
                form.add(comma(form))
            letters = rng.choice([1, 1, 2])
            surname = person.surname_form("genitive")
            form.add_name(f"{person.first[:letters]}.{form.dot_space()}{surname}")
        form.add(")\n")


def committee(form: Form, count: int) -> None:
    """Numbered people in one sentence: "Παρόντες: 1) Νίκος Παππάς, 2) Άννα Ρήγα"."""
    rng = form.rng
    case = rng.choice(["accusative", "nominative"])
    mark = rng.choice([")", "."])
    if case == "accusative":
        form.add("Ορίζουμε ως μέλη της επιτροπής τους: ")
    else:
        form.add(rng.choice(["Παρόντες: ", "Τακτικά μέλη: ", "Απόντες ήταν οι "]))
    for number in range(1, count + 1):
        person = made_up_person(rng)
        if number > 1:
            form.add(comma(form))
        form.add(f"{number}{mark}{form.dot_space()}")
        form.add_name(f"{person.first_form(case)} {person.surname_form(case)}")


def attendance(form: Form, count: int) -> None:
    """People with nicknames: "ΠΑΡΟΝΤΕΣ: Παππάς Κωνσταντίνος (Κώστας), Ρήγα Άννα"."""
    rng = form.rng
    form.add(rng.choice(["ΠΑΡΟΝΤΕΣ: ", "ΜΕΛΗ: "]))
    for index in range(count):
        person = made_up_person(rng)
        if index > 0:
            form.add(comma(form))
        form.add_name(f"{person.surname} {person.first}")
        if person.first in NICKNAMES and rng.random() < 0.8:
            form.add(" (")
            form.add_name(NICKNAMES[person.first])
            form.add(")")


def initials_only(form: Form) -> None:
    """A patient or an employee by initials: "Την αίτηση του/της Ν. Π. με αρ. πρωτ. 4471."."""
    rng = form.rng
    person = made_up_person(rng)
    initials = f"{person.first[0]}.{form.dot_space()}{person.surname[0]}."
    openings = [
        "Εγκρίνουμε τη δαπάνη για τον/την ασθενή ",
        "Τη χορήγηση άδειας στον/στην υπάλληλο ",
        "Την αίτηση του/της ",
    ]
    form.add(rng.choice(openings))
    form.add_name(in_capitals(initials))
    details = [" με αρ. πρωτ. " + digits(rng, 4), " ως προς το ποσό των " + amount(rng), ""]
    form.add(rng.choice(details))
    form.add(rng.choice([f", σύμφωνα με τον {rng.choice(CODES)}", ""]) + ".")


def code_lines(form: Form) -> None:
    """Codes, goods and file numbers with no name in them: "Κ.Α.02.6262", "12-34-5678 ΔΗΜΟΣ
    ΚΟΖΑΝΗΣ". Some are signed below."""
    rng = form.rng
    for index in range(rng.choice([2, 3, 4])):
        lines = [
            rng.choice(CODES),
            form.cased(rng.choice(form.words.goods)),
            f"{index + 1} {form.cased(rng.choice(form.words.goods))} {amount(rng)}",
            f"{digits(rng, 2)}-{digits(rng, 2)}-{digits(rng, 4)} "
            + form.cased(rng.choice(form.words.organizations)),
        ]
        form.add(rng.choice(lines) + rng.choice([" ", "\n"]))
    if rng.random() < 0.35:
        form.add("\n" + rng.choice(SIGNATURE_LINES) + "\n")
        form.add_name(detailed_name(form, made_up_person(rng)))


DETAILED_KINDS = {
    company_lines: 27,
    table: 27,
    names_in_a_line: 18,
    address_lines: 13,
    digital_signature: 8,
    code_lines: 7,
}


def detailed_record(rng: random.Random, words: WordLists) -> dict:
    write_kind = rng.choices(list(DETAILED_KINDS), DETAILED_KINDS.values())[0]
    tight = rng.random() < TIGHT_SHARE
    form = Form(rng, words, capitals=rng.random() < CAPITALS_SHARE, tight=tight)
    write_kind(form)
    return form.record()


def mix_letters(text: str, rng: random.Random) -> str:
    """Writes some letters with a character that looks the same: half of the Α, Β, Ε and so on in
    Latin, some Δ and Ω as math and unit symbols."""
    mixed = ""
    for letter in text:
        if rng.random() < 0.5:
            mixed += LATIN_LOOKALIKES.get(letter, letter)
        elif letter in SYMBOL_LOOKALIKES and rng.random() < 0.4:
            mixed += SYMBOL_LOOKALIKES[letter]
        else:
            mixed += letter
    return mixed


def generate(words: WordLists, simple_count: int, detailed_count: int) -> list[dict]:
    rng = random.Random(SEED)
    records = [simple_record(rng, words) for _ in range(simple_count)]
    records += [detailed_record(rng, words) for _ in range(detailed_count)]
    for record in records:
        if rng.random() < MIXED_LETTERS_SHARE:
            record["text"] = mix_letters(record["text"], rng)
    rng.shuffle(records)
    return records


def in_train_half(text: str) -> bool:
    """A hash decides, so a label stays in its half when the lists change."""
    return hashlib.sha256(text.encode()).digest()[0] % 2 == 0


def position_titles(positions: list[str]) -> list[tuple[str | None, str]]:
    """Job titles of the public sector. All count as masculine, though a few aren't, such as
    "Προεδρεύουσα"."""
    titles = [TITLE_TYPOS.get(position, position) for position in positions]
    return [
        ("M", title)
        for title in titles
        if not title.startswith(NOT_TITLES) and not re.search("[/A-Za-z]", title)
    ]


def occupation_titles(occupations: list[str]) -> list[tuple[str | None, str]]:
    """ESCO occupations. "βοηθός νοσηλευτής/βοηθός νοσηλεύτρια" gives a masculine and a feminine
    title. A title with one form has no known gender."""
    titles: list[tuple[str | None, str]] = []
    for occupation in occupations:
        title = re.sub(r"\s*\([^)]*\)", "", occupation)
        if re.search("[A-Za-z]", title) or title.count("/") > 1:
            continue
        masculine, slash, feminine = title.partition("/")
        if not slash:
            titles.append((None, title))
        # In "στέλεχος αθλητικού σωματείου/οργανισμού" the second part is shorter, so it isn't the
        # feminine title.
        elif len(feminine.split()) >= len(masculine.split()):
            titles += [("M", masculine.strip()), ("F", feminine.strip())]
    return titles


def train_words(labels: dict[str, list[str]]) -> WordLists:
    """The train half of the lists of download_form_words.py, without the labels that don't fit a
    form."""
    titles = position_titles(labels["positions"]) + occupation_titles(labels["occupations"])
    first_names_in_capitals = {in_capitals(name) for name in el_GR.Provider.first_names}
    return WordLists(
        # The first letters decide, so most pairs like "νοσηλευτής" and "νοσηλεύτρια" land in the
        # same half.
        # Sorted as text because None can't be compared with "M".
        titles=[
            (gender, title)
            for gender, title in sorted(set(titles), key=str)
            if in_train_half(re.sub(r"\W", "", title)[:5])
        ],
        # Bodies with a quoted name or a first name can be named after a person, who isn't labelled.
        # First names in the genitive aren't caught.
        organizations=[
            organization
            for organization in labels["organizations"]
            if in_train_half(organization)
            and len(organization) <= MAX_LABEL_LENGTH
            and not re.search("[«»\"'‘’]", organization)
            and first_names_in_capitals.isdisjoint(re.findall("[Α-Ω]+", organization))
        ],
        goods=[
            goods
            for goods in labels["goods"]
            if in_train_half(goods) and len(goods) <= MAX_LABEL_LENGTH
        ],
        places=[place for place in labels["places"] if in_train_half(place)],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--words", type=Path, default=Path("data/form_words/labels.json"))
    parser.add_argument("--out", type=Path, default=Path("data/forms_train.jsonl"))
    args = parser.parse_args()
    if not args.words.is_file():
        raise SystemExit(
            f"{args.words} not found. Create it with: python train/download_form_words.py"
        )
    words = train_words(json.loads(args.words.read_text(encoding="utf-8")))
    with args.out.open("w", encoding="utf-8", newline="\n") as file:
        for record in generate(words, SIMPLE_COUNT, DETAILED_COUNT):
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
