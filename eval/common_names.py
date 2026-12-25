"""Counts how often names that are also common words get hidden.

Plain surnames in the same places are the comparison. It also counts how often the same words get
hidden outside people's names.

Names like ΦΩΤΙΑ (fire) and ΚΛΑΔΟΣ (branch) are ordinary words too. train/common_names.json lists
144: train/swap_common_names.py puts the "swapped_in" ones into the training names, and the
"kept_back" ones are never a person's name in the training text.

The swap test takes the places in 225 real decisions where a person's surname stands next to the
first name (common_names_set.json, offsets and gender only) and puts a common-word surname there,
then a plain surname of the same gender. It uses PLACES_PER_WORD places per word, with CONTEXT
characters on both sides. A name counts as hidden when all of its letters are. The intervals are
95% bootstrap intervals over the words. With two weights folders it also prints the second minus
the first.

The other uses are the 144 words outside the labelled people's names of Universal NER, WikiANN test
and elNER test, so also inside places and organisations, once as written and once in capitals
without accents. One counts as hidden if any of its letters is. A sentence whose length changes in
capitals is left out.

Only counts are printed, never text from the decisions.

Setup: pip install -e ".[eval,tagger]", then
    python eval/download_names.py
    python eval/download_ner.py
    python eval/download_diavgeia.py --set eval/common_names_set.json \
        --out data/diavgeia_common_names
Run:
    python eval/common_names.py --docs data/diavgeia_common_names/txt --model-dir <weights dir>
"""

import argparse
import json
import random
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
from leaks import caps_without_accents, hidden_characters, leak_outcome, rewrite_texts
from records import (
    ELNER_TEST,
    MODEL_DIR_HELP,
    UNER_ALL,
    WIKIANN_TEST,
    load_records,
    person_spans,
    require_model_dir,
)

from greek_pii_redactor.redact import spans_to_hide
from greek_pii_redactor.rules import Span
from greek_pii_redactor.tagger import WORD, load_tagger

SET_PATH = Path(__file__).with_name("common_names_set.json")
WORDS_PATH = Path(__file__).parent.parent / "train" / "common_names.json"
GROUPS = ("kept_back", "swapped_in")
SEED = 13
PLACES_PER_WORD = 12
CONTEXT = 1000  # characters
BOOTSTRAP_SEED = 7
BOOTSTRAP_SAMPLES = 5000

# (text before the surname, text after it, whether the surname is in capitals)
Place = tuple[str, str, bool]
# (group, common word in capitals, place, common-word surname, plain surname)
Swap = tuple[str, str, Place, str, str]


def load_places(docs_dir: Path, rng: random.Random) -> dict[str, list[Place]]:
    """One place per person, by gender."""
    places: dict[str, list[Place]] = {"M": [], "F": []}
    for document in json.loads(SET_PATH.read_text(encoding="utf-8")):
        path = docs_dir / f"{document['id']}.txt"
        if not path.is_file():
            raise SystemExit(
                f"{path} not found. Create it with: python eval/download_diavgeia.py "
                f"--set eval/common_names_set.json --out {docs_dir.parent.as_posix()}"
            )
        text = path.read_text(encoding="utf-8")
        for person in document["people"]:
            start, end = rng.choice(person["surnames"])
            before, after = text[max(0, start - CONTEXT) : start], text[end : end + CONTEXT]
            places[person["gender"]].append((before, after, text[start:end].isupper()))
    return places


def draw_swaps(
    names: list[dict],
    word_lists: dict[str, list[str]],
    places: dict[str, list[Place]],
    rng: random.Random,
) -> list[Swap]:
    common_words = {word for words in word_lists.values() for word in words}
    surnames = [name for name in names if name["role"] == "surname"]
    plain: dict[str, list[str]] = {"M": [], "F": []}
    common: dict[str, list[dict]] = {}
    for surname in surnames:
        word = caps_without_accents(surname["word"])
        if word not in common_words:
            plain[surname["gender"]].append(surname["word"])
        else:
            common.setdefault(word, []).append(surname)
    return [
        (group, word, place, surname["word"], rng.choice(plain[surname["gender"]]))
        for group in GROUPS
        for word in word_lists[group]
        for surname in common.get(word, [])
        for place in rng.sample(places[surname["gender"]], PLACES_PER_WORD)
    ]


def is_hidden(name: str, place: Place, hide: Callable[[str], list[Span]]) -> bool:
    before, after, in_capitals = place
    if in_capitals:
        name = caps_without_accents(name)
    text = before + name + after
    hidden = hidden_characters(text, hide(text))
    return leak_outcome(text, hidden, len(before), len(before) + len(name)) == "hidden"


def share_with_interval(values: np.ndarray, words: np.ndarray, rng: np.random.Generator) -> str:
    """Mean of the words' means in percent, so each word counts the same."""
    means = np.array([values[words == word].mean() for word in np.unique(words)])
    draws = rng.integers(0, len(means), (BOOTSTRAP_SAMPLES, len(means)))
    low, high = np.percentile(means[draws].mean(axis=1), [2.5, 97.5])
    return f"{100 * means.mean():.1f} [{100 * low:.1f}, {100 * high:.1f}]"


def uses_outside_names(
    data_dir: Path, common_words: set[str]
) -> list[tuple[str, list[tuple[int, int]]]]:
    """(text, positions of the common words outside people's names) for the texts that have some, as
    written and in capitals."""
    records = [
        record
        for file in (UNER_ALL, WIKIANN_TEST, ELNER_TEST)
        for record in load_records(data_dir, *file)
    ]
    texts = []
    pairs, _ = rewrite_texts(records, caps_without_accents)
    for record, in_capitals in pairs:
        names = person_spans(record)
        uses = [
            match.span()
            for match in WORD.finditer(record["text"])
            if caps_without_accents(match[0]) in common_words
            and not any(name.start < match.end() and match.start() < name.end for name in names)
        ]
        if uses:
            texts += [(record["text"], uses), (in_capitals["text"], uses)]
    return texts


def count_hidden_uses(
    texts: list[tuple[str, list[tuple[int, int]]]], hide: Callable[[str], list[Span]]
) -> int:
    count = 0
    for text, uses in texts:
        hidden = hidden_characters(text, hide(text))
        count += sum(leak_outcome(text, hidden, start, end) != "full" for start, end in uses)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, nargs="+", required=True, help=MODEL_DIR_HELP)
    args = parser.parse_args()
    for model_dir in args.model_dir:
        require_model_dir(model_dir)
    names = load_records(args.data_dir, "wiktionary_names.jsonl", "python eval/download_names.py")
    word_lists = json.loads(WORDS_PATH.read_text(encoding="utf-8"))
    texts = uses_outside_names(
        args.data_dir, {word for words in word_lists.values() for word in words}
    )
    use_count = sum(len(uses) for _, uses in texts)
    rng = random.Random(SEED)
    places = load_places(args.docs, rng)
    swaps = draw_swaps(names, word_lists, places, rng)
    groups = np.array([group for group, *_ in swaps])
    words = np.array([word for _, word, *_ in swaps])
    bootstrap = np.random.default_rng(BOOTSTRAP_SEED)

    print(f"Places: {len(places['M'])} men, {len(places['F'])} women")
    for group in GROUPS:
        in_group = groups == group
        print(f"{group}: {len(set(words[in_group]))} words, {in_group.sum()} swaps")

    def print_shares(columns: dict[str, np.ndarray]) -> None:
        for group in GROUPS:
            in_group = groups == group
            shares = [
                f"{label} {share_with_interval(values[in_group], words[in_group], bootstrap)}"
                for label, values in columns.items()
            ]
            print(f"  {group}: {', '.join(shares)}")

    hidden_by_model = []
    for model_dir in args.model_dir:
        hide = partial(spans_to_hide, detect_names=load_tagger(model_dir))
        common = np.array([is_hidden(name, place, hide) for *_, place, name, _ in swaps], float)
        plain = np.array([is_hidden(name, place, hide) for *_, place, _, name in swaps], float)
        hidden_by_model.append((common, plain))
        print(f"\n{model_dir.name}, % hidden")
        print_shares({"common words": common, "plain surnames": plain})
        print(f"  hidden outside people's names: {count_hidden_uses(texts, hide)} of {use_count}")

    if len(hidden_by_model) == 2:
        (common_before, plain_before), (common_after, plain_after) = hidden_by_model
        common, plain = common_after - common_before, plain_after - plain_before
        print("\nSecond minus first, points")
        print_shares(
            {"common words": common, "plain surnames": plain, "gain over plain": common - plain}
        )


if __name__ == "__main__":
    main()
