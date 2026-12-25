from train.swap_common_names import swap_name


def test_swapped_name_moves_every_span_after_it() -> None:
    text = "Ο {} από την Πάτρα είδε την Άννα Ρήγα. Ο {} έφυγε από τον ΟΣΕ."
    old, new = "Νίκος Παππάς", "Νίκος Μηχανικός"

    def record(name: str) -> dict:
        filled = text.format(name, name)
        again = filled.rindex(name)

        def span(words: str, kind: str) -> list:
            return [filled.index(words), filled.index(words) + len(words), kind]

        return {
            "text": filled,
            "spans": [
                span(name, "PERSON"),
                span("Άννα Ρήγα", "PERSON"),
                [again, again + len(name), "PERSON"],
            ],
            "places_and_organisations": [span("Πάτρα", "LOC"), span("ΟΣΕ", "ORG")],
        }

    assert swap_name(record(old), old, new) == record(new)
