"""Counts how much of each hand-labelled name or ID in a set of documents survives redaction.

Like leaks.py, a gold span is hidden, a partial leak or a full leak by how many of its letters
and digits the spans Redactor.redact replaces (spans_to_hide) cover, and the leak rate is
(partial + full) / gold. Names are also counted per person per document: mentions that same_person
matches are one person, who leaks if any of them is not fully hidden. Private people and officials
are counted apart.

Only counts are printed, never text from the documents, so the output can't be used to tune the
system on them.

--docs holds one NN.txt per document, --labels is a JSON list of
{"id": "NN", "done": true, "spans": [[start, end, kind, surface], ...]} with offsets in code
points. Without --model-dir only the rules run, so no names are hidden.

Run:
    python eval/score_diavgeia.py --docs <folder> --labels <file> --model-dir <weights dir>
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from leaks import hidden_characters, leak_outcome
from records import MODEL_DIR_HELP, require_model_dir

from greek_pii_redactor.redact import KINDS, same_person, spans_to_hide
from greek_pii_redactor.rules import Span

NAME_KINDS = ("private", "official")
GOLD_KINDS = (*NAME_KINDS, "afm", "amka", "iban", "phone", "email")


def load_documents(docs_dir: Path, labels_path: Path) -> list[tuple[str, list[list]]]:
    """(text, gold spans) for every document. Exits if the documents and labels don't fit."""
    entries = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = {entry["id"]: entry for entry in entries}
    paths = {path.stem: path for path in docs_dir.glob("*.txt")}
    if unlabelled := sorted(paths.keys() - labels.keys()):
        raise SystemExit(f"No labels entry for: {', '.join(unlabelled)}")
    if missing := sorted(labels.keys() - paths.keys()):
        raise SystemExit(f"No .txt in {docs_dir} for: {', '.join(missing)}")
    if unfinished := sorted(name for name, entry in labels.items() if not entry["done"]):
        raise SystemExit(f"Not done: {', '.join(unfinished)}")

    documents = []
    for name, path in sorted(paths.items()):
        text = path.read_text(encoding="utf-8")
        for start, end, kind, surface in labels[name]["spans"]:
            # The messages give offsets only, so no document text is printed.
            if kind not in GOLD_KINDS:
                raise SystemExit(f"Document {name}, span {start}-{end}: unknown kind")
            if text[start:end] != surface:
                raise SystemExit(f"Document {name}, span {start}-{end}: surface does not match")
        documents.append((text, labels[name]["spans"]))
    return documents


def score(
    documents: list[tuple[str, list[list]]], detect_names: Callable[[str], list[Span]] | None
) -> tuple[dict[str, Counter], dict[str, Counter], Counter]:
    """Returns the outcomes per gold kind, the people and leaked people per name kind, and the
    redacted spans that overlap no gold span per kind."""
    mentions = {kind: Counter() for kind in GOLD_KINDS}
    people = {kind: Counter() for kind in NAME_KINDS}
    outside_gold: Counter = Counter()
    for text, spans in documents:
        redacted = spans_to_hide(text, detect_names)
        hidden = hidden_characters(text, redacted)
        # [first surface, leaked] per person in this document
        seen: dict[str, list[list]] = {kind: [] for kind in NAME_KINDS}
        for start, end, kind, surface in sorted(spans):
            outcome = leak_outcome(text, hidden, start, end)
            mentions[kind][outcome] += 1
            if kind in NAME_KINDS:
                person = next((p for p in seen[kind] if same_person(p[0], surface)), None)
                if person is None:
                    person = [surface, False]
                    seen[kind].append(person)
                person[1] |= outcome != "hidden"
        for kind in NAME_KINDS:
            people[kind]["gold"] += len(seen[kind])
            people[kind]["leaked"] += sum(leaked for _, leaked in seen[kind])
        for span in redacted:
            if not any(start < span.end and span.start < end for start, end, *_ in spans):
                outside_gold[span.kind] += 1
    return mentions, people, outside_gold


def leak_rate(leaked: int, gold: int) -> str:
    return f"{leaked / gold:.3f}" if gold else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help=MODEL_DIR_HELP)
    args = parser.parse_args()
    if args.model_dir:
        require_model_dir(args.model_dir)
    documents = load_documents(args.docs, args.labels)

    detect_names = None
    if args.model_dir:
        # Imported here so the rules-only run works without torch and transformers installed.
        from greek_pii_redactor.tagger import load_tagger

        detect_names = load_tagger(args.model_dir)
    mentions, people, outside_gold = score(documents, detect_names)

    print(f"Names: {args.model_dir or 'none, rules only'}")
    print(f"Documents: {len(documents)}")
    print("\nPer mention")
    print(f"{'kind':<14}{'gold':>6}{'hidden':>8}{'partial':>9}{'full':>6}{'leak rate':>11}")
    for kind in GOLD_KINDS:
        counts = mentions[kind]
        leaked = counts["partial"] + counts["full"]
        label = f"{kind} names" if kind in NAME_KINDS else kind.upper()
        print(
            f"{label:<14}{counts.total():>6}{counts['hidden']:>8}{counts['partial']:>9}"
            f"{counts['full']:>6}{leak_rate(leaked, counts.total()):>11}"
        )
    print("\nPer person per document")
    for kind in NAME_KINDS:
        gold, leaked = people[kind]["gold"], people[kind]["leaked"]
        print(f"{kind}: {leaked} of {gold} leak, leak rate {leak_rate(leaked, gold)}")
    outside_counts = ", ".join(f"{kind} {outside_gold[kind]}" for kind in KINDS)
    print(f"\nHidden outside gold spans: {outside_counts}")


if __name__ == "__main__":
    main()
