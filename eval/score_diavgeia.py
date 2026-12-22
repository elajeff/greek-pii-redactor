"""Counts how much of each hand-labelled name or ID in a set of documents survives redaction.

Like leaks.py, a gold span is hidden, a partial leak or a full leak by how many of its letters
and digits the spans Redactor.redact replaces (spans_to_hide) cover, and the leak rate is
(partial + full) / gold. Names are also counted per person per document: mentions that same_person
matches are one person, who leaks if any of them is not fully hidden.

Only counts are printed, never text from the documents, so the output can't be used to tune the
system on them.

--docs holds one NN.txt per document, --labels is a JSON list of
{"id": "NN", "done": true, "spans": [[start, end, kind, surface], ...]} with offsets in code
points and kind one of name, afm, amka, iban, phone, email. The surface text is optional, so
eval/diavgeia_set.json (spans without text, no "done") works too; download its documents with
eval/download_diavgeia.py. Without --model-dir, --ollama-model or --presidio only the rules run, so
no names are hidden. --ollama-model asks a local Ollama model for the names with evaluate.py's
instruction, one request per document, and needs evaluate.py's setup. --presidio hides what
Presidio finds instead of our rules and tagger.

Run:
    python eval/score_diavgeia.py --docs <folder> --labels <file> --model-dir <weights dir>
    python eval/score_diavgeia.py --docs <folder> --labels <file> --ollama-model qwen3:4b-instruct
    python eval/score_diavgeia.py --docs <folder> --labels <file> --presidio
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from leaks import hidden_characters, leak_outcome
from ollama_chat import ask_model
from records import MODEL_DIR_HELP, require_model_dir

from greek_pii_redactor.redact import KINDS, same_person, spans_to_hide
from greek_pii_redactor.rules import Span

# The longest of the 50 documents takes 16,105 prompt tokens with the instruction.
LLM_CONTEXT_TOKENS = 40960

GOLD_KINDS = ("name", "afm", "amka", "iban", "phone", "email")


def load_documents(docs_dir: Path, labels_path: Path) -> list[tuple[str, list[list]]]:
    """(text, gold spans) for every document. Exits if the documents and labels don't fit."""
    entries = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = {entry["id"]: entry for entry in entries}
    paths = {path.stem: path for path in docs_dir.glob("*.txt")}
    if unlabelled := sorted(paths.keys() - labels.keys()):
        raise SystemExit(f"No labels entry for: {', '.join(unlabelled)}")
    if missing := sorted(labels.keys() - paths.keys()):
        raise SystemExit(f"No .txt in {docs_dir} for: {', '.join(missing)}")
    if unfinished := sorted(name for name, entry in labels.items() if not entry.get("done", True)):
        raise SystemExit(f"Not done: {', '.join(unfinished)}")

    documents = []
    for name, path in sorted(paths.items()):
        text = path.read_text(encoding="utf-8")
        for start, end, kind, *surface in labels[name]["spans"]:
            # The messages give offsets only, so no document text is printed.
            if kind not in GOLD_KINDS:
                raise SystemExit(f"Document {name}, span {start}-{end}: unknown kind")
            if not 0 <= start < end <= len(text):
                raise SystemExit(f"Document {name}, span {start}-{end}: outside the text")
            if surface and text[start:end] != surface[0]:
                raise SystemExit(f"Document {name}, span {start}-{end}: surface does not match")
        documents.append((text, labels[name]["spans"]))
    return documents


def score(
    documents: list[tuple[str, list[list]]], hide: Callable[[str], list[Span]]
) -> tuple[dict[str, Counter], Counter, Counter]:
    """Returns the outcomes per gold kind, the people and leaked people, and the redacted spans
    that overlap no gold span per kind."""
    mentions = {kind: Counter() for kind in GOLD_KINDS}
    people: Counter = Counter()
    outside_gold: Counter = Counter()
    for text, spans in documents:
        redacted = hide(text)
        hidden = hidden_characters(text, redacted)
        # [first surface, leaked] per person in this document
        seen: list[list] = []
        for start, end, kind, *_ in sorted(spans):
            surface = text[start:end]
            outcome = leak_outcome(text, hidden, start, end)
            mentions[kind][outcome] += 1
            if kind == "name":
                person = next((p for p in seen if same_person(p[0], surface)), None)
                if person is None:
                    person = [surface, False]
                    seen.append(person)
                person[1] |= outcome != "hidden"
        people["gold"] += len(seen)
        people["leaked"] += sum(leaked for _, leaked in seen)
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
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--model-dir", type=Path, help=MODEL_DIR_HELP)
    which.add_argument("--ollama-model", help="LLM as the name detector, e.g. qwen3:4b-instruct")
    which.add_argument("--presidio", action="store_true", help="score Presidio instead")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    args = parser.parse_args()
    if args.model_dir:
        require_model_dir(args.model_dir)
    documents = load_documents(args.docs, args.labels)

    if args.presidio:
        # Imported here so the other runs work without Presidio and spaCy installed.
        from evaluate import build_presidio

        hide = build_presidio()
        names = "Presidio + spaCy el"
    else:
        detect_names = None
        names = args.model_dir or "none, rules only"
        if args.model_dir:
            # Imported here so the rules-only run works without torch and transformers installed.
            from greek_pii_redactor.tagger import load_tagger

            detect_names = load_tagger(args.model_dir)
        elif args.ollama_model:
            # evaluate.py imports Presidio, as above.
            from evaluate import LLM_SEED, NAME_INSTRUCTION, persons_in_reply

            names = f"{args.ollama_model} (Ollama), seed {LLM_SEED}"

            def detect_names(text: str) -> list[Span]:
                reply = ask_model(
                    args.ollama_url,
                    args.ollama_model,
                    LLM_SEED,
                    NAME_INSTRUCTION,
                    text,
                    LLM_CONTEXT_TOKENS,
                )
                return persons_in_reply(reply, text)[0]

        def hide(text: str) -> list[Span]:
            return spans_to_hide(text, detect_names)

    mentions, people, outside_gold = score(documents, hide)

    print(f"Names: {names}")
    print(f"Documents: {len(documents)}")
    print("\nPer mention")
    print(f"{'kind':<14}{'gold':>6}{'hidden':>8}{'partial':>9}{'full':>6}{'leak rate':>11}")
    for kind in GOLD_KINDS:
        counts = mentions[kind]
        leaked = counts["partial"] + counts["full"]
        print(
            f"{kind.upper():<14}{counts.total():>6}{counts['hidden']:>8}{counts['partial']:>9}"
            f"{counts['full']:>6}{leak_rate(leaked, counts.total()):>11}"
        )
    print("\nPer person per document")
    gold, leaked = people["gold"], people["leaked"]
    print(f"{leaked} of {gold} people leak, leak rate {leak_rate(leaked, gold)}")
    outside_counts = ", ".join(f"{kind} {outside_gold[kind]}" for kind in KINDS)
    print(f"\nHidden outside gold spans: {outside_counts}")


if __name__ == "__main__":
    main()
