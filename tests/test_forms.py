import re

from train.make_forms import WordLists, generate


def test_spans_hold_whole_names_and_no_legal_form() -> None:
    words = WordLists(
        titles=[("M", "Ταμίας"), ("F", "νοσοκόμα"), (None, "υπάλληλος γραφείου")],
        organizations=["ΔΗΜΟΣ ΚΟΖΑΝΗΣ", "ΥΠΟΥΡΓΕΙΟ ΥΓΕΙΑΣ"],
        goods=["Βενζίνη αμόλυβδη", "Χαρτί εκτύπωσης"],
        places=["ΔΗΜΟΣ ΒΟΛΟΥ", "ΔΗΜΟΣ ΣΕΡΡΩΝ"],
    )
    records = generate(words, simple_count=200, detailed_count=300)
    names = [record["text"][start:end] for record in records for start, end, _ in record["spans"]]
    assert all(name and name == name.strip() for name in names)
    # Without these the check below couldn't fail.
    assert any("ΣΙΑ ΟΕ" in record["text"] for record in records)
    assert {"ΟΕ", "ΑΕ", "ΣΙΑ"}.isdisjoint(
        word for name in names for word in re.findall(r"\w+", name)
    )
