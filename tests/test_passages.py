import random
import re

from train.make_passages import redraw_ids, swap_names

from greek_pii_redactor.inflect import strip_accents


def test_names_are_swapped_and_the_rest_stays() -> None:
    text = "Ο Παππάς Νίκος του\nΙωάννη, 1. ΡΗΓΑ Μ.\nΑπόφαση για: ΠΑΠΠΑΣ ΝΙΚΟΣ (ΑΔΤ ΑΒ 1)"
    name_words = {"Παππάς", "Νίκος", "Ιωάννη", "ΡΗΓΑ", "Μ", "ΠΑΠΠΑΣ", "ΝΙΚΟΣ"}
    words = [match.span() for match in re.finditer(r"\w+", text) if match[0] in name_words]
    swapped, spans = swap_names(text, words, random.Random(1))
    names = [swapped[start:end] for start, end, _ in spans]

    assert not name_words - {"Μ"} & set(re.findall(r"\w+", swapped))
    # Taking the new names out leaves the text between the old ones.
    expected = "Ο {} του\n{}, 1. {}.\nΑπόφαση για: {} (ΑΔΤ ΑΒ 1)"
    assert expected.format(*names) == swapped
    first, _, _, again = names
    assert again == strip_accents(first).upper()


def test_phones_and_codes_are_redrawn_but_not_dates() -> None:
    ohm_code = "61ΔΧ\u2126ΨΛΞ7Β-ΗΚΤ"
    ids = ["ΩΨΛΞΡΣΤ-ΑΒ1", ohm_code, "2310.688 111", "210 123.4567", "812345678"]
    stays = "ΚΑΤΑΚΥΡΩΣΗ 2026.03.17 12:30:45"
    text = "\n".join([*ids, "129087-" + stays])
    redrawn = redraw_ids(text, [], random.Random(1)).split("\n")
    assert redrawn[-1].endswith("-" + stays)
    for old, new in zip(ids, redrawn, strict=False):
        assert old != new
        assert re.sub(r"\w", "x", old.replace("\u2126", "Ω")) == re.sub(r"\w", "x", new)
