import random

import pytest
from train.spacing import natural_spacing


@pytest.mark.parametrize(
    ("text", "spaced_text", "names", "organisations"),
    [
        (
            "Ο Νίκος Παππάς , υπουργός ( ΝΔ ) .",
            "Ο Νίκος Παππάς, υπουργός (ΝΔ).",
            ["Νίκος Παππάς"],
            ["ΝΔ"],
        ),
        ('Η " Άλφα Βήτα " κλείνει .', 'Η "Άλφα Βήτα" κλείνει.', [], ["Άλφα Βήτα"]),
        # Only the hyphen inside the name closes up, not the dashes between words.
        (
            "Η Άννα - Μαρία - η αδελφή του - έφυγε .",
            "Η Άννα-Μαρία - η αδελφή του - έφυγε.",
            ["Άννα - Μαρία"],
            [],
        ),
        ("Ο Γ. Παππάς ήρθε .", "Ο Γ.Παππάς ήρθε.", ["Γ. Παππάς"], []),
    ],
)
def test_punctuation_spaces_go_and_spans_keep_their_words(
    text: str, spaced_text: str, names: list[str], organisations: list[str]
) -> None:
    def labelled(words: list[str], kind: str) -> list[list]:
        return [[text.index(word), text.index(word) + len(word), kind] for word in words]

    record = {
        "text": text,
        "spans": labelled(names, "PERSON"),
        "places_and_organisations": labelled(organisations, "ORG"),
    }
    # The first draw of seed 1 is under GLUED_INITIAL_SHARE, so initials close up.
    spaced = natural_spacing(record, random.Random(1))
    assert spaced["text"] == spaced_text
    spans = spaced["spans"] + spaced["places_and_organisations"]
    covered = [spaced_text[start:end] for start, end, _ in spans]
    closed_up = [word.replace(" - ", "-").replace(". ", ".") for word in names + organisations]
    assert covered == closed_up
