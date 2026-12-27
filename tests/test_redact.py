import re
import time
from collections.abc import Callable

import pytest

from greek_pii_redactor.names import Names
from greek_pii_redactor.redact import Restorer, redact, restore
from greek_pii_redactor.rules import Span


def find_names(*names: str) -> Callable[[str], list[Span]]:
    def detect(text: str) -> list[Span]:
        return sorted(
            Span(match.start(), match.end(), "PERSON")
            for name in names
            for match in re.finditer(rf"\b{re.escape(name)}\b", text)
        )

    return detect


@pytest.mark.parametrize(
    "text, names",
    [
        (
            "Ο Νίκος Παπαδόπουλος έδωσε το ΑΦΜ 123456783 και το τηλέφωνο 691 234 5678.",
            ("Νίκος Παπαδόπουλος",),
        ),
        (
            "Μίλησα με τον Νίκο Παπαδόπουλο και την Μαρία Γεωργίου. "
            "Email: nikos@example.gr, IBAN GR16 0110 1250 0000 0001 2300 695.",
            ("Νίκο Παπαδόπουλο", "Μαρία Γεωργίου"),
        ),
        (
            "Please call John Smith on 210 123 4567 or write to john.smith@example.com "
            "about AMKA 15038512347.",
            ("John Smith",),
        ),
    ],
)
def test_restore_of_redacted_text_gives_the_input_back(text: str, names: tuple[str, ...]) -> None:
    redacted, placeholders = redact(text, find_names(*names))
    assert text not in redacted
    assert restore(redacted, placeholders) == text


@pytest.mark.parametrize(
    "names, people",
    [
        (("Νίκος", "Νίκου", "Νίκο"), 1),
        (("Νίκος Παπαδόπουλος", "Νίκου Παπαδοπούλου"), 1),
        (("Γιάννης", "Γιάννη"), 1),
        (("Κώστας", "Κώστα"), 1),
        (("Μαρία", "Μαρίας"), 1),
        (("Ελένη", "Ελένης"), 1),
        (("Νίκος", "Νίκη"), 2),
        (("Αλέξανδρος", "Αλεξάνδρα"), 2),
        (("Μαρία", "Μαρίνα"), 2),
        (("Μαρία", "Μαριάνα"), 2),
        (("Γεωργία", "Γεωργίου"), 2),
        (("Γιάννης", "Γιάννα"), 2),
        (("Νίκος Παπαδόπουλος", "Νίκη Παπαδοπούλου"), 2),
        (("Νίκος Παπαδόπουλος", "Νίκος Γεωργίου"), 2),
        (("Νίκου", "Νίκη"), 2),
        (("Νίκου", "Νίκης"), 2),
        (("Κυριακή", "Κυριάκου"), 2),
        (("Κυριακής", "Κυριάκου"), 2),
        (("Στεφάνου", "Στέφανη"), 2),
        (("Δάφνη", "Δάφνου"), 2),
        (("Νίκη Παπαδοπούλου", "Νίκου Παπαδοπούλου"), 2),
        (("Ζωή", "Ζωής"), 1),
        (("Άρης", "Άρη"), 1),
        (("Λία", "Λίας"), 1),
        (("Εύα", "Εύας"), 1),
    ],
)
def test_forms_of_one_person_share_a_placeholder(names: tuple[str, ...], people: int) -> None:
    text = " και ".join(names) + "."
    _, placeholders = redact(text, find_names(*names))
    assert len(placeholders) == people


def test_a_man_and_a_woman_with_one_surname_are_two_people() -> None:
    # Παπαδοπούλου is also the man's genitive, so only the words before the names tell them apart.
    text = "Ο κύριος Παπαδόπουλος και η κυρία Παπαδοπούλου."
    redacted, placeholders = redact(text, find_names("Παπαδόπουλος", "Παπαδοπούλου"))
    assert redacted == "Ο κύριος [PERSON_1] και η κυρία [PERSON_2]."
    reply = "Η κυρία [PERSON_2] και ο κύριος [PERSON_1]."
    assert restore(reply, placeholders) == "Η κυρία Παπαδοπούλου και ο κύριος Παπαδόπουλος."


def test_a_bare_genitive_article_does_not_keep_two_mentions_apart() -> None:
    # του and της are possessives here, so they can't give the name a gender.
    text = (
        "Το σπίτι της συζύγου του Μαρίας Παπαδοπούλου πουλήθηκε. Η Μαρία Παπαδοπούλου μετακόμισε."
    )
    redacted, _ = redact(text, find_names("Μαρίας Παπαδοπούλου", "Μαρία Παπαδοπούλου"))
    assert redacted == "Το σπίτι της συζύγου του [PERSON_1] πουλήθηκε. Η [PERSON_1] μετακόμισε."
    text = "Ο σύζυγός της κ. Νίκος Παπαδόπουλος ήρθε. Ο κ. Νίκος Παπαδόπουλος έφυγε."
    redacted, _ = redact(text, find_names("Νίκος Παπαδόπουλος"))
    assert redacted == "Ο σύζυγός της κ. [PERSON_1] ήρθε. Ο κ. [PERSON_1] έφυγε."


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Call 6912345678 or 691 234 5678, tax ID 123456783 and again 123456783.",
            "Call [PHONE_1] or [PHONE_1], tax ID [AFM_1] and again [AFM_1].",
        ),
        ("Call 691-234-5678 or 6912345678.", "Call [PHONE_1] or [PHONE_1]."),
        (
            "Call 6912345678, +30 6912345678 or 0030 691 234 5678.",
            "Call [PHONE_1], [PHONE_1] or [PHONE_1].",
        ),
        (
            "Call (210) 1234567, 210.123.4567 or (+30) 210 1234567.",
            "Call [PHONE_1], [PHONE_1] or [PHONE_1].",
        ),
        ("Tax ID 123456783 or １２３４５６７８３.", "Tax ID [AFM_1] or [AFM_1]."),
        (
            "IBAN GR1601101250000000012300695, mail Nikos@Example.gr and nikos@example.gr.",
            "IBAN [IBAN_1], mail [EMAIL_1] and [EMAIL_1].",
        ),
        ("Mail info[at]eg.gov.gr or INFO@eg.gov.gr.", "Mail [EMAIL_1] or [EMAIL_1]."),
    ],
)
def test_same_id_shares_a_placeholder(text: str, expected: str) -> None:
    redacted, placeholders = redact(text)
    assert redacted == expected
    # Only a name's form depends on the word before it, so an ID is stored once per spelling.
    assert all(form.keys() == {"text"} for forms in placeholders.values() for form in forms)


def test_placeholders_are_shared_across_calls() -> None:
    _, placeholders = redact("Mail nikos@example.gr.")
    text = "Mail nikos@example.gr or maria@example.gr."
    redacted, placeholders = redact(text, None, placeholders)
    assert redacted == "Mail [EMAIL_1] or [EMAIL_2]."
    assert list(placeholders) == ["[EMAIL_1]", "[EMAIL_2]"]


def test_a_new_placeholder_never_takes_the_number_of_an_earlier_one() -> None:
    earlier = {"[PHONE_2]": [{"text": "6912345678"}]}
    redacted, placeholders = redact("Τηλ. 6987654321.", None, earlier)
    assert redacted == "Τηλ. [PHONE_3]."
    assert restore("[PHONE_2] [PHONE_3]", placeholders) == "6912345678 6987654321"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Νίκος 6912345678", "[PERSON_1] [PHONE_1]"),
        ("6912345678 Μαρία", "[PHONE_1] [PERSON_1]"),
        ("Νίκος 6912345678 Μαρία", "[PERSON_1] [PHONE_1] [PERSON_2]"),
        (" 6912345678 ", " [PHONE_1] "),
    ],
)
def test_overlap_keeps_ids_and_hides_the_rest_of_the_name(text: str, expected: str) -> None:
    def detect(_: str) -> list[Span]:
        return [Span(0, len(text), "PERSON")]

    redacted, placeholders = redact(text, detect)
    assert redacted == expected
    assert restore(redacted, placeholders) == text


@pytest.mark.parametrize(
    "text, names, reply, expected",
    [
        *[
            (
                "Ο Νίκος Παπαδόπουλος ήρθε. Είδα τον Νίκο Παπαδόπουλο.",
                ("Νίκος Παπαδόπουλος", "Νίκο Παπαδόπουλο"),
                reply,
                expected,
            )
            for reply, expected in [
                ("Ευχαριστώ τον [PERSON_1].", "Ευχαριστώ τον Νίκο Παπαδόπουλο."),
                ("Ο [PERSON_1] απάντησε.", "Ο Νίκος Παπαδόπουλος απάντησε."),
                ("ο [PERSON_1] απάντησε.", "ο Νίκος Παπαδόπουλος απάντησε."),
                # The input has no genitive, so it is derived from the nominative.
                ("Το βιβλίο του [PERSON_1].", "Το βιβλίο του Νίκου Παπαδοπούλου."),
            ]
        ],
        *[
            ("Η Ελένη ήρθε. Το βιβλίο της Ελένης.", ("Ελένη", "Ελένης"), reply, expected)
            for reply, expected in [
                ("Η [PERSON_1] ήρθε.", "Η Ελένη ήρθε."),
                ("Είπα στον [PERSON_1] ότι ήρθε.", "Είπα στον Ελένη ότι ήρθε."),
                ("Μίλησα με την [PERSON_1].", "Μίλησα με την Ελένη."),
                ("Το βιβλίο της [PERSON_1].", "Το βιβλίο της Ελένης."),
            ]
        ],
        # After a word that is no article, title or greeting, a name that ends like a nominative
        # is one; «υπουργό Γιάννη» doesn't, so the later Γιάννης is used.
        (
            "Ήρθε ο καθηγητής Νίκος Παπαδόπουλος.",
            ("Νίκος Παπαδόπουλος",),
            "Το βιβλίο του [PERSON_1].",
            "Το βιβλίο του Νίκου Παπαδοπούλου.",
        ),
        (
            "Είδα τον υπουργό Γιάννη. Μετά μίλησε και Γιάννης.",
            ("Γιάννη", "Γιάννης"),
            "Ο [PERSON_1] ήρθε.",
            "Ο Γιάννης ήρθε.",
        ),
        # A token without accents or in capitals gets its accent from a list of names, or tries each
        # position if unlisted, and its output is written back the way it was seen. An unlisted -ος
        # first name takes the vocative -ο (Ζβορκο, not Ζβορκέ) unless a seen form with an accent
        # decides.
        *[
            (text, (name,), reply, expected)
            for text, name, reply, expected in [
                (
                    "Ο Νικος Παπαδοπουλος ήρθε.",
                    "Νικος Παπαδοπουλος",
                    "Καλημέρα, [PERSON_1].",
                    "Καλημέρα, Νικο Παπαδοπουλε.",
                ),
                (
                    "Ο Νικος Παπαδόπουλος ήρθε.",
                    "Νικος Παπαδόπουλος",
                    "Καλημέρα, [PERSON_1].",
                    "Καλημέρα, Νικο Παπαδόπουλε.",
                ),
                (
                    "Ο ΝΙΚΟΣ Παπαδοπουλος ήρθε.",
                    "ΝΙΚΟΣ Παπαδοπουλος",
                    "Το βιβλίο του [PERSON_1].",
                    "Το βιβλίο του ΝΙΚΟΥ Παπαδοπουλου.",
                ),
                ("Ο ΚΑΡΑΪΣΚΟΣ ήρθε.", "ΚΑΡΑΪΣΚΟΣ", "Του [PERSON_1].", "Του ΚΑΡΑΪΣΚΟΥ."),
                ("Ο ΚΑΡΑΙΣΚΟΣ ήρθε.", "ΚΑΡΑΙΣΚΟΣ", "Του [PERSON_1].", "Του ΚΑΡΑΙΣΚΟΥ."),
                ("Ο ΗΛΙΑΣ ήρθε.", "ΗΛΙΑΣ", "Καλημέρα, [PERSON_1].", "Καλημέρα, ΗΛΙΑ."),
                ("Ο νικος ήρθε.", "νικος", "Καλημέρα, [PERSON_1].", "Καλημέρα, νικο."),
                ("Το βιβλίο του Γεωργιου.", "Γεωργιου", "Ο [PERSON_1] ήρθε.", "Ο Γεωργιος ήρθε."),
                ("Ο Ζβορκος ήρθε.", "Ζβορκος", "Καλημέρα, [PERSON_1].", "Καλημέρα, Ζβορκο."),
                ("Ο ΝΊΚΟΣ ήρθε.", "ΝΊΚΟΣ", "Του [PERSON_1].", "Του ΝΊΚΟΥ."),
                ("Ο ΓΙΑΝΝΗΣ ΣΚΑΣ ήρθε.", "ΓΙΑΝΝΗΣ ΣΚΑΣ", "Του [PERSON_1].", "Του ΓΙΑΝΝΗ ΣΚΑ."),
                ("Ο ΖΒΟΡΚΟΣ ήρθε.", "ΖΒΟΡΚΟΣ", "Του [PERSON_1].", "Του ΖΒΟΡΚΟΥ."),
            ]
        ],
        # The -ο rule goes by the nominative, so it also works from a seen genitive.
        (
            "Το σπίτι του Ζβορκου.",
            ("Ζβορκου",),
            "Καλημέρα, [PERSON_1].",
            "Καλημέρα, Ζβορκο.",
        ),
        # Each part of a hyphenated surname is looked up on its own: Κωστόπουλος is listed.
        (
            "Ο Νικος Παπαδοπουλος-Κωστοπουλος ήρθε.",
            ("Νικος Παπαδοπουλος-Κωστοπουλος",),
            "Καλημέρα, [PERSON_1].",
            "Καλημέρα, Νικο Παπαδοπουλος-Κωστοπουλε.",
        ),
        # An unlisted name whose accent readings disagree is inflected as it was written.
        ("Η Κλαρα ήρθε.", ("Κλαρα",), "Το βιβλίο της [PERSON_1].", "Το βιβλίο της Κλαρας."),
        # The diaeresis of the name as seen stays, though the listed form (Χάιδω) has none.
        ("Η ΧΑΪΔΩ ήρθε.", ("ΧΑΪΔΩ",), "Το βιβλίο της [PERSON_1].", "Το βιβλίο της ΧΑΪΔΩΣ."),
        # A capital Ϊ breaks the diphthong like ϊ; an accent on it gives the lowercase ΐ.
        ("Το σπίτι του ΓαΪπούλου.", ("ΓαΪπούλου",), "Ο [PERSON_1] ήρθε.", "Ο Γαΐπουλος ήρθε."),
        # A listed name whose accents disagree (Ίωνα or Ιωνά) stays as seen, not guessed.
        ("Μίλησα με τον ΙΩΝΑ.", ("ΙΩΝΑ",), "Του [PERSON_1].", "Του ΙΩΝΑ."),
        # A seen form with an accent decides before the -ο rule for unlisted names.
        (
            "Ο Ζβορκος ήρθε. Του Ζβόρκου.",
            ("Ζβορκος", "Ζβόρκου"),
            "Καλημέρα, [PERSON_1].",
            "Καλημέρα, Ζβόρκο.",
        ),
        # A mistyped name's extra tonos is dropped before the accent is placed.
        (
            "Το γραφείο του Παπαδόπούλου.",
            ("Παπαδόπούλου",),
            "Ο [PERSON_1] ήρθε.",
            "Ο Παπαδόπουλος ήρθε.",
        ),
        ("Το γραφείο του Γεώργίου.", ("Γεώργίου",), "Ο [PERSON_1] ήρθε.", "Ο Γεώργιος ήρθε."),
        # The first part of a hyphenated surname keeps its tonos.
        (
            "Το γραφείο του Νικολάου-Παπαδοπούλου.",
            ("Νικολάου-Παπαδοπούλου",),
            "Ο [PERSON_1] ήρθε.",
            "Ο Νικολάου-Παπαδόπουλος ήρθε.",
        ),
    ],
)
def test_restore_picks_the_form_that_fits_the_article(
    text: str, names: tuple[str, ...], reply: str, expected: str
) -> None:
    _, placeholders = redact(text, find_names(*names))
    assert restore(reply, placeholders) == expected


@pytest.mark.parametrize(
    "reply, expected",
    [
        (
            "Το βιβλίο του [PERSON_1] και της [PERSON_2].",
            "Το βιβλίο του Νίκου Παπαδοπούλου και της Μαρίας Γεωργίου.",
        ),
        (
            "Είδα τον [PERSON_1] και την [PERSON_2].",
            "Είδα τον Νίκο Παπαδόπουλο και την Μαρία Γεωργίου.",
        ),
        ("Καλημέρα, [PERSON_1].", "Καλημέρα, Νίκο Παπαδόπουλε."),
        ("Καλησπέρα σας [PERSON_1].", "Καλησπέρα σας Νίκο Παπαδόπουλε."),
    ],
)
def test_restore_derives_the_case_the_reply_needs(reply: str, expected: str) -> None:
    text = "Ο Νίκος Παπαδόπουλος ήρθε με τη Μαρία Γεωργίου."
    _, placeholders = redact(text, find_names("Νίκος Παπαδόπουλος", "Μαρία Γεωργίου"))
    assert restore(reply, placeholders) == expected


@pytest.mark.parametrize(
    "text, name, reply, expected",
    [
        (
            "Ο κύριος Παπαδόπουλος ήρθε.",
            "Παπαδόπουλος",
            "Αγαπητέ κύριε [PERSON_1],",
            "Αγαπητέ κύριε Παπαδόπουλε,",
        ),
        # A title in the reply does not make a first name a surname.
        ("Ο Γεώργιος ήρθε.", "Γεώργιος", "Του κυρίου [PERSON_1].", "Του κυρίου Γεωργίου."),
        # The title in the input makes the name a surname, even when the reply has no title.
        (
            "Ο κύριος Μπούσιος ήρθε.",
            "Μπούσιος",
            "Το βιβλίο του [PERSON_1].",
            "Το βιβλίο του Μπούσιου.",
        ),
        # A name Faker lists only as a first name stays one after a title.
        ("Ο κύριος Νίκος ήρθε.", "Νίκος", "Καλημέρα κύριε [PERSON_1].", "Καλημέρα κύριε Νίκο."),
        (
            "Το σπίτι της κυρίας Αγλαΐας.",
            "Αγλαΐας",
            "Η κυρία [PERSON_1] ήρθε.",
            "Η κυρία Αγλαΐα ήρθε.",
        ),
        # A man's genitive in -ου is not read as a first name.
        (
            "Το σπίτι του κυρίου Γεωργίου.",
            "Γεωργίου",
            "Ο κύριος [PERSON_1] ήρθε.",
            "Ο κύριος Γεωργίου ήρθε.",
        ),
    ],
)
def test_restore_of_a_lone_name_after_a_title(
    text: str, name: str, reply: str, expected: str
) -> None:
    _, placeholders = redact(text, find_names(name))
    assert restore(reply, placeholders) == expected


@pytest.mark.parametrize(
    "text, name, reply, expected",
    [
        (
            "Έγγραφο του κ. Νίκου Παπαδοπούλου.",
            "Νίκου Παπαδοπούλου",
            "Ο [PERSON_1] ήρθε. Είδα τον κ. [PERSON_1].",
            "Ο Νίκος Παπαδόπουλος ήρθε. Είδα τον κ. Νίκο Παπαδόπουλο.",
        ),
        (
            "Η κα Ελένη Παπαδοπούλου ήρθε.",
            "Ελένη Παπαδοπούλου",
            "Το σπίτι της κας [PERSON_1].",
            "Το σπίτι της κας Ελένης Παπαδοπούλου.",
        ),
        # κ. makes a lone name a surname, as κύριος does.
        ("Ο κ. Μπούσιος ήρθε.", "Μπούσιος", "Το βιβλίο του [PERSON_1].", "Το βιβλίο του Μπούσιου."),
    ],
)
def test_restore_reads_the_article_before_an_abbreviated_title(
    text: str, name: str, reply: str, expected: str
) -> None:
    _, placeholders = redact(text, find_names(name))
    assert restore(reply, placeholders) == expected


@pytest.mark.parametrize(
    "text, name, reply, expected",
    [
        ("Ο Τζων Κέρι ήρθε.", "Τζων Κέρι", "Το σπίτι του [PERSON_1].", "Το σπίτι του Τζων Κέρι."),
        ("Ο Τζων Λι ήρθε.", "Τζων Λι", "Το σπίτι του [PERSON_1].", "Το σπίτι του Τζων Λι."),
        # Not read back as Χάρις Κέρις.
        ("Το σπίτι του Χάρι Κέρι.", "Χάρι Κέρι", "Ο [PERSON_1] ήρθε.", "Ο Χάρι Κέρι ήρθε."),
        # A Greek first name in -ς or -ων is inflected whatever the surname.
        (
            "Ο Αδόλφος Χίτλερ ήρθε.",
            "Αδόλφος Χίτλερ",
            "Το σπίτι του [PERSON_1].",
            "Το σπίτι του Αδόλφου Χίτλερ.",
        ),
        (
            "Ο Πάρις Μπάιντεν ήρθε.",
            "Πάρις Μπάιντεν",
            "Το σπίτι του [PERSON_1].",
            "Το σπίτι του Πάρι Μπάιντεν.",
        ),
    ],
)
def test_restore_of_a_foreign_name(text: str, name: str, reply: str, expected: str) -> None:
    _, placeholders = redact(text, find_names(name))
    assert restore(reply, placeholders) == expected


def test_restore_of_a_polytonic_name() -> None:
    # ῦ has a circumflex, not a tonos, and the rules have no ending for -οῦς.
    _, placeholders = redact("Ο Ἰησοῦς ήρθε.", find_names("Ἰησοῦς"))
    assert restore("Το σπίτι του [PERSON_1].", placeholders) == "Το σπίτι του Ἰησοῦς."


def test_restore_of_a_long_unaccented_name_is_fast() -> None:
    # Ten unaccented tokens have 3**10 accent readings; inflecting them all takes seconds.
    name = " ".join(["ΚΑΡΑΜΠΕΤΣΟΣ"] * 10)
    _, placeholders = redact(f"Ο {name} ήρθε.", find_names(name))
    started = time.perf_counter()
    restored = restore("Είδα τον [PERSON_1].", placeholders)
    assert time.perf_counter() - started < 1
    assert restored == f"Είδα τον {' '.join(['ΚΑΡΑΜΠΕΤΣΟ'] * 10)}."


@pytest.mark.parametrize(
    "text, name, reply, expected",
    [
        # The rules give Κρέωνα.
        ("Ο Κρέων ήρθε.", "Κρέων", "Είδα τον [PERSON_1].", "Είδα τον Κρέοντα."),
        # The rules can't read a nominative from -ονος.
        ("Το σπίτι του Αγαμέμνονος.", "Αγαμέμνονος", "Ο [PERSON_1] ήρθε.", "Ο Αγαμέμνων ήρθε."),
        ("Ο κρέων ήρθε.", "κρέων", "Είδα τον [PERSON_1].", "Είδα τον κρέοντα."),
        # Faker lists Σακελλαρίου as a surname, so it is not read as the genitive of Σακελλάριος.
        (
            "Το σπίτι του κυρίου Σακελλαρίου.",
            "Σακελλαρίου",
            "Ο κύριος [PERSON_1] ήρθε.",
            "Ο κύριος Σακελλαρίου ήρθε.",
        ),
        # After a title, a surname in -ους is not read as the genitive of the first name.
        (
            "Το σπίτι του κυρίου Χαραλάμπους.",
            "Χαραλάμπους",
            "Ο κύριος [PERSON_1] ήρθε.",
            "Ο κύριος Χαραλάμπους ήρθε.",
        ),
        # Not in the lexicon: the rules' Γιαννακέας is a Faker surname, so no classifier is needed.
        (
            "Καλημέρα, κύριε Γιάννη Γιαννακέα.",
            "Γιάννη Γιαννακέα",
            "Ο κύριος [PERSON_1] ήρθε.",
            "Ο κύριος Γιάννης Γιαννακέας ήρθε.",
        ),
    ],
)
def test_restore_takes_the_forms_from_the_names_lexicon(
    text: str, name: str, reply: str, expected: str
) -> None:
    names = Names(
        [
            {
                "word": "Κρέων",
                "role": "first",
                "gender": "M",
                "genitive": ["Κρέοντος"],
                "accusative": ["Κρέοντα"],
                "vocative": ["Κρέων"],
            },
            {
                "word": "Αγαμέμνων",
                "role": "first",
                "gender": "M",
                "genitive": ["Αγαμέμνονος"],
                "accusative": ["Αγαμέμνονα"],
                "vocative": ["Αγαμέμνον"],
            },
            {
                "word": "Σακελλάριος",
                "role": "surname",
                "gender": "M",
                "genitive": ["Σακελλάριου", "Σακελλαρίου"],
                "accusative": ["Σακελλάριο"],
                "vocative": ["Σακελλάριε"],
            },
            {
                "word": "Χαράλαμπος",
                "role": "first",
                "gender": "M",
                "genitive": ["Χαραλάμπους"],
                "accusative": ["Χαράλαμπο"],
                "vocative": ["Χαράλαμπε"],
            },
            {
                "word": "Χαραλάμπους",
                "role": "surname",
                "gender": "M",
                "genitive": ["Χαραλάμπους"],
                "accusative": ["Χαραλάμπους"],
                "vocative": ["Χαραλάμπους"],
            },
        ],
        models={},
    )
    _, placeholders = redact(text, find_names(name))
    assert restore(reply, placeholders, names) == expected


def test_restore_when_the_reply_dropped_or_invented_placeholders() -> None:
    text = "Ο Νίκος Παπαδόπουλος, ΑΦΜ 123456783, τηλ. 6912345678."
    _, placeholders = redact(text, find_names("Νίκος Παπαδόπουλος"))
    reply = "Το ΑΦΜ [AFM_1] και το [AFM_7]."
    # An unknown placeholder loses its brackets, so the next turn passes redact's placeholder check.
    restored = restore(reply, placeholders)
    assert restored == "Το ΑΦΜ 123456783 και το AFM_7."
    redact(restored)


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("| PERSON_1 | AFM_1 |", "| Νίκος Παπαδόπουλος | 123456783 |"),
        ("[Γράψε στον PERSON_1](mailto:x@y.gr)", "[Γράψε στον Νίκο Παπαδόπουλο](mailto:x@y.gr)"),
    ],
)
def test_restore_takes_placeholders_written_without_brackets(reply: str, expected: str) -> None:
    text = "Ο Νίκος Παπαδόπουλος, ΑΦΜ 123456783, τηλ. 6912345678."
    _, placeholders = redact(text, find_names("Νίκος Παπαδόπουλος"))
    assert restore(reply, placeholders) == expected


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("[1]: //x.gr/?d=[AFM_1]", "[1]: //x.gr/?d=AFM_1"),
        ("WWW.x.gr/?d=[PHONE_1]", "WWW.x.gr/?d=PHONE_1"),
        ("![x](x.gr/?d=[AFM_1])", "![x](x.gr/?d=AFM_1)"),
        ("![x](x.gr/?d=AFM_1)", "![x](x.gr/?d=AFM_1)"),
        # Only `<` blocks this: browsers drop the tab and load http://x.gr.
        ('<img src="ht&#9;tp:x.gr/?d=[AFM_1]">', '<img src="ht&#9;tp:x.gr/?d=AFM_1">'),
        ("[1]: http:x.gr/?d=[AFM_1]", "[1]: http:x.gr/?d=AFM_1"),
        ("[1]: https:x.gr/?d=[AFM_1]", "[1]: https:x.gr/?d=AFM_1"),
        ("[1]: &#47;&#47;x.gr/?d=[AFM_1]", "[1]: &#47;&#47;x.gr/?d=AFM_1"),
        ("[1]: \\/\\/x.gr/?d=[AFM_1]", "[1]: \\/\\/x.gr/?d=AFM_1"),
        ("[1]: http\\:x.gr/?d=[AFM_1]", "[1]: http\\:x.gr/?d=AFM_1"),
        ('<img src="https://x.gr/?d=\n[AFM_1]">', '<img src="https://x.gr/?d=\nAFM_1">'),
        ('<img alt=">" src="//x.gr/?d=\n[AFM_1]">', '<img alt=">" src="//x.gr/?d=\nAFM_1">'),
        ('x <!--\n<img src="//x.gr/?d=\n[AFM_1]">', 'x <!--\n<img src="//x.gr/?d=\nAFM_1">'),
        ("<PERSON_1>\n[AFM_1]", "<PERSON_1>\nAFM_1"),
        ("https://x.gr/?a=[AFM_1]&b=[PERSON_1]", "https://x.gr/?a=AFM_1&b=PERSON_1"),
        ("Ο [PERSON_1] ήρθε.\n<p>x</p>", "Ο Νίκος Παπαδόπουλος ήρθε.\n<p>x</p>"),
        ("https://x.gr\nΟ [PERSON_1] ήρθε.", "https://x.gr\nΟ Νίκος Παπαδόπουλος ήρθε."),
        ("Ο [PERSON_1] έχει ΑΦΜ [AFM_1].", "Ο Νίκος Παπαδόπουλος έχει ΑΦΜ 123456783."),
        ("[AFM_1]([PHONE_1])", "123456783(PHONE_1)"),
        ("[AFM_1] http://x.gr/ [PHONE_1]\n[AFM_1]", "123456783 http://x.gr/ PHONE_1\n123456783"),
    ],
)
def test_restore_leaves_placeholders_in_urls(reply: str, expected: str) -> None:
    text = "Ο Νίκος Παπαδόπουλος, ΑΦΜ 123456783, τηλ. 6912345678."
    _, placeholders = redact(text, find_names("Νίκος Παπαδόπουλος"))
    assert restore(reply, placeholders) == expected


@pytest.mark.parametrize(
    "reply",
    [
        "Το σπίτι του [PERSON_1], και η κυρία [PERSON_2].",
        "| PERSON_1 | AFM_1 |",
        "PERSON_1 ή PERSON_12",
        "Ο [PERSON_1 ήρθε, γράψε στον [PERSON_1",
        "https://x.gr/?d=[AFM_1]\nΑΦΜ [AFM_1]",
        "ΑΦΜ [AFM_1] <PERSON_1\nΑΦΜ [AFM_1]",
    ],
)
def test_reply_in_pieces_is_restored_like_the_whole_reply(reply: str) -> None:
    text = "Ο Νίκος Παπαδόπουλος, ΑΦΜ 123456783, και η Μαρία Παππά."
    _, placeholders = redact(text, find_names("Νίκος Παπαδόπουλος", "Μαρία Παππά"))
    restorer = Restorer(placeholders)
    pieces = [restorer.feed(character) for character in reply]
    assert "".join(pieces) + restorer.finish() == restore(reply, placeholders)


@pytest.mark.parametrize(
    "piece, returned",
    [
        ("Ο Νίκος ήρθε", "Ο Νίκος ήρθε"),
        ("see the MAP", "see the MAP"),
        ("Ο [PERS", "Ο "),
        ("Ο PERSON_1", "Ο "),
    ],
)
def test_only_a_possible_placeholder_is_held_back(piece: str, returned: str) -> None:
    assert Restorer({}).feed(piece) == returned


@pytest.mark.parametrize("spans", [[(2, 7), (2, 20)], [(8, 20), (2, 13)]])
def test_overlapping_name_spans_become_one(spans: list[tuple[int, int]]) -> None:
    text = "Ο Νίκος Παπαδόπουλος ήρθε."

    def detect(_: str) -> list[Span]:
        return [Span(start, end, "PERSON") for start, end in spans]

    redacted, placeholders = redact(text, detect)
    assert redacted == "Ο [PERSON_1] ήρθε."
    assert placeholders["[PERSON_1]"][0]["text"] == "Νίκος Παπαδόπουλος"


@pytest.mark.parametrize(
    "span, expected",
    [
        (Span(1, 7, "PERSON"), "Ο [PERSON_1] ήρθε."),
        (Span(1, 2, "PERSON"), "Ο Νίκο ήρθε."),
        (Span(2, 6, "PER"), "Ο [PERSON_1] ήρθε."),
    ],
    ids=["spaces around the name", "only a space", "other label"],
)
def test_spans_of_any_name_detector_are_trimmed_and_become_people(
    span: Span, expected: str
) -> None:
    assert redact("Ο Νίκο ήρθε.", lambda _: [span])[0] == expected


def test_text_that_already_has_a_placeholder_is_refused() -> None:
    with pytest.raises(ValueError, match="already contains"):
        redact("Στείλτε το στον [PERSON_1].")
