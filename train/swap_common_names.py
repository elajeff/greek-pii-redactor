"""Seeded copy of the training data where some names are also common words.

Names like ΦΩΤΙΑ (fire) and ΚΛΑΔΟΣ (branch) are ordinary words too, and the tagger misses them more
often than other names. This script swaps one word of a name for such a word in some elNER,
WikiANN, forms and passages records. common_names.json has the words: how many times each of the
"swapped_in" ones can be used at most, and the ones that are kept back for eval/common_names.py.

Only names of a first name and a surname that Wiktionary's case tables give one gender are used.
The new word takes the place of the surname, or of the first name if it can't be a surname there,
in the same case, and every mention of the name in the record changes. A record gets one swap at
most.

--out gets the files train_tagger.py reads from --data-dir: the four changed ones, and the synthetic
sentences and the two validation files as they are. Run:
    python eval/download_names.py
    python train/swap_common_names.py --out data/common_names
    python train/train_tagger.py --data-dir data/common_names --out <weights dir>
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from greek_pii_redactor.inflect import CASES

sys.path.insert(0, str(Path(__file__).parent.parent))
from eval.records import (
    ELNER_TRAIN,
    ELNER_VALIDATION,
    FORMS_TRAIN,
    PASSAGES_TRAIN,
    SYNTHETIC_TRAIN,
    WIKIANN_TRAIN,
    WIKIANN_VALIDATION,
    load_records,
)
from train.make_forms import in_capitals

WORDS_PATH = Path(__file__).with_name("common_names.json")
SEED = 12
SOURCES = {
    ELNER_TRAIN: "news and wiki",
    WIKIANN_TRAIN: "news and wiki",
    FORMS_TRAIN: "forms",
    PASSAGES_TRAIN: "decisions",
}
UNCHANGED = (SYNTHETIC_TRAIN, WIKIANN_VALIDATION, ELNER_VALIDATION)
SOURCE_ORDER = ("decisions", "forms", "news and wiki")
TWO_WORDS = re.compile(r"([^\W\d_]{3,})\s([^\W\d_]{3,})")
# Other forms of the common words ΑΓΙΟΣ and ΑΓΙΑ, as in "Αγίου Νικολάου", a saint.
SAINT_FORMS = {"ΑΓΙΑΣ", "ΑΓΙΟΥ", "ΑΓΙΟ", "ΑΓΙΕ", "ΑΓΙΩΝ", "ΑΓΙΟΙ"}

# (file name, command that creates it), as in records.py
File = tuple[str, str]
# (role, gender, case) triples that a form in capitals can be
Readings = dict[str, set[tuple[str, str, str]]]
# Wiktionary's case tables by (name in capitals, role, gender)
Tables = dict[tuple[str, str, str], list[dict]]
# (file, record index, name, index of the surname in it, gender, possible cases)
Slot = tuple[File, int, str, int, str, set[str]]


def read_tables(names: list[dict]) -> tuple[Readings, Tables]:
    readings: Readings = defaultdict(set)
    tables: Tables = defaultdict(list)
    for name in names:
        role, gender = name["role"], name["gender"]
        table = {"nominative": [name["word"]]} | {case: name[case] for case in CASES}
        for case, forms in table.items():
            for form in forms:
                readings[in_capitals(form)].add((role, gender, case))
        tables[in_capitals(name["word"]), role, gender].append(table)
    return readings, tables


def surname_gender_cases(words: list[str], readings: Readings) -> tuple[int, str, set[str]] | None:
    """Which of the two words is the surname, and the gender and cases that both words can be. None
    if they fit no case together or both genders."""
    for surname_index in (1, 0):
        first = readings.get(words[1 - surname_index], ())
        surname = readings.get(words[surname_index], ())
        shared = {(gender, case) for role, gender, case in first if role == "first"} & {
            (gender, case) for role, gender, case in surname if role == "surname"
        }
        genders = {gender for gender, _ in shared}
        if len(genders) == 1:
            return surname_index, genders.pop(), {case for _, case in shared}
    return None


def find_slots(
    file: File, records: list[dict], readings: Readings, common_words: set[str]
) -> list[Slot]:
    slots = []
    for index, record in enumerate(records):
        text = record["text"]
        names = [text[start:end] for start, end, _ in record["spans"]]
        for name in dict.fromkeys(names):
            match = TWO_WORDS.fullmatch(name)
            if not match or not (name.isupper() or name.istitle()):
                continue
            words = [in_capitals(word) for word in match.groups()]
            if not (common_words | SAINT_FORMS).isdisjoint(words):
                continue
            if found := surname_gender_cases(words, readings):
                slots.append((file, index, name, *found))
    return slots


def name_with(word: str, slot: Slot, tables: Tables) -> tuple[str, str] | None:
    """The word of the slot's name that goes out, and the name with the common word in its place.
    None if the common word isn't a name of that gender with one form for the possible cases."""
    _, _, name, surname_index, gender, cases = slot
    for role, index in (("surname", surname_index), ("first", 1 - surname_index)):
        for table in tables.get((word, role, gender), ()):
            forms = {form for case in cases for form in table[case]}
            if len(forms) == 1:
                form = forms.pop()
                words = name.split()
                old_word, space = words[index], name[len(words[0])]
                words[index] = in_capitals(form) if name.isupper() else form
                return old_word, space.join(words)
    return None


def stands_outside(record: dict, name: str, word: str) -> bool:
    """Whether the word is also in the text away from the mentions of the name, so the swap would
    leave the old one there."""
    text = record["text"]
    mentions = [(start, end) for start, end, _ in record["spans"] if text[start:end] == name]
    return any(
        not any(start <= match.start() < end for start, end in mentions)
        for match in re.finditer(rf"\b{re.escape(word)}\b", text)
    )


def swap_name(record: dict, name: str, new_name: str) -> dict:
    """The record with new_name in every span that reads name, and all spans moved along."""
    text = record["text"]
    starts = [start for start, end, _ in record["spans"] if text[start:end] == name]
    new_text = ""
    copied = 0
    for start in starts:
        new_text += text[copied:start] + new_name
        copied = start + len(name)
    growth = len(new_name) - len(name)

    def moved(position: int) -> int:
        return position + growth * sum(start < position for start in starts)

    swapped = {**record, "text": new_text + text[copied:]}
    for key in ("spans", "places_and_organisations"):
        if key in record:  # only elNER and WikiANN have places and organisations
            swapped[key] = [[moved(start), moved(end), kind] for start, end, kind in record[key]]
    return swapped


def swap_common_names(
    records: dict[File, list[dict]],
    slots: list[Slot],
    limits: dict[str, int],
    tables: Tables,
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Swaps the words of limits into the records, in place. Returns the source and the word of
    every swap."""
    rng.shuffle(slots)
    slots_by_source = defaultdict(list)
    for slot in slots:
        slots_by_source[SOURCES[slot[0]]].append(slot)
    wanted = [word for word, limit in limits.items() for _ in range(limit)]
    rng.shuffle(wanted)

    changed = set()
    swaps = []
    for turn, word in enumerate(wanted):
        # The sources take turns. The other two are tried when one has no place for the word.
        first = SOURCE_ORDER[turn % len(SOURCE_ORDER)]
        sources = [first, *(source for source in SOURCE_ORDER if source != first)]
        for slot in (slot for source in sources for slot in slots_by_source[source]):
            file, index, name, *_ = slot
            if (file, index) in changed:
                continue
            record = records[file][index]
            found = name_with(word, slot, tables)
            if found and not stands_outside(record, name, found[0]):
                records[file][index] = swap_name(record, name, found[1])
                changed.add((file, index))
                swaps.append((SOURCES[file], word))
                break
    return swaps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.data_dir.resolve():
        parser.error("--out is the same folder as --data-dir and would overwrite the training data")
    names = load_records(args.data_dir, "wiktionary_names.jsonl", "python eval/download_names.py")
    records = {file: load_records(args.data_dir, *file) for file in (*SOURCES, *UNCHANGED)}

    word_lists = json.loads(WORDS_PATH.read_text(encoding="utf-8"))
    common_words = {word for words in word_lists.values() for word in words}
    readings, tables = read_tables(names)
    slots = [
        slot for file in SOURCES for slot in find_slots(file, records[file], readings, common_words)
    ]
    swaps = swap_common_names(records, slots, word_lists["swapped_in"], tables, random.Random(SEED))

    args.out.mkdir(parents=True, exist_ok=True)
    for (file_name, _), file_records in records.items():
        with (args.out / file_name).open("w", encoding="utf-8", newline="\n") as out_file:
            for record in file_records:
                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    by_source = Counter(source for source, _ in swaps)
    by_word = Counter(word for _, word in swaps)
    print(", ".join(f"{source} {by_source[source]}" for source in SOURCE_ORDER))
    print(f"{len(by_word)} words: " + ", ".join(f"{w} {n}" for w, n in sorted(by_word.items())))


if __name__ == "__main__":
    main()
