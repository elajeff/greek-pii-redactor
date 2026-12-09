"""Counts how much of each labelled name or ID is still visible after redaction.

evaluate.py scores exact span matches. This script asks whether any part of a labelled span would
still reach the LLM: it takes the spans Redactor.redact replaces (spans_to_hide) and looks at
each gold span's letters and digits only, so the space between a first name and a surname hidden
as two names is not a leak. A gold span is
- hidden when all of its letters and digits are inside redacted spans,
- a partial leak when some are,
- a full leak when none are.
The leak rate is (partial + full) / gold. Redacted spans that overlap no gold span are counted
per kind as "hidden outside gold spans". The gold labels miss some names, so that count includes
real names as well as words hidden by mistake. Every partial leak is printed with the characters
left visible.

Datasets: Universal NER Greek (the whole file), the same file with its text lowercased, and the
synthetic test file. Without --model-dir only the rules run, so only IDs are hidden.

Setup: pip install -e ".[eval,tagger]" and download the tagger with
    hf download elajeff/greek-pii-redactor-ner --local-dir <weights dir outside the repo>
or, for the 8-bit copy, pip install -e ".[eval,onnx]" and
    hf download elajeff/greek-pii-redactor-ner-onnx --local-dir <weights dir outside the repo>
then create the data (in --data-dir, default data/) with
    python eval/make_synthetic.py --seed 7 --split test --count 2000
    python eval/download_ner.py
Run:
    python eval/leaks.py --model-dir <weights dir>
"""

import argparse
import sys
from collections import Counter
from collections.abc import Callable
from itertools import groupby
from pathlib import Path

from records import MODEL_DIR_HELP, SYNTHETIC_TEST, UNER_ALL, load_records, require_model_dir

from greek_pii_redactor.redact import KINDS, spans_to_hide
from greek_pii_redactor.rules import Span

TABLE_HEADER = f"{'kind':<8}{'gold':>7}{'hidden':>8}{'partial':>9}{'full':>6}{'leak rate':>11}"


def count_leaks(
    records: list[dict], detect_names: Callable[[str], list[Span]] | None
) -> tuple[dict[str, Counter], Counter, list[tuple[str, str]]]:
    """Returns the counts per gold kind, the redacted spans outside gold spans per kind, and
    (gold text, visible characters) for every partial leak."""
    counts: dict[str, Counter] = {}
    outside_gold: Counter = Counter()
    partial_leaks = []
    for record in records:
        text = record["text"]
        redacted = spans_to_hide(text, detect_names)
        hidden = bytearray(len(text))
        for span in redacted:
            hidden[span.start : span.end] = b"\x01" * (span.end - span.start)
        for start, end, kind in record["spans"]:
            flags = [hidden[i] for i in range(start, end) if text[i].isalnum()]
            if all(flags):
                outcome = "hidden"
            elif any(flags):
                outcome = "partial"
                pieces = [
                    "".join(text[i] for i in run).strip()
                    for is_hidden, run in groupby(range(start, end), key=lambda i: hidden[i])
                    if not is_hidden
                ]
                visible = " … ".join(piece for piece in pieces if piece)
                partial_leaks.append((text[start:end], visible))
            else:
                outcome = "full"
            counts.setdefault(kind, Counter())[outcome] += 1
        for span in redacted:
            if not any(start < span.end and span.start < end for start, end, _ in record["spans"]):
                outside_gold[span.kind] += 1
    return counts, outside_gold, partial_leaks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, help=MODEL_DIR_HELP)
    args = parser.parse_args()
    # Redirected output on Windows is cp1252, which cannot print the Greek partial leaks.
    sys.stdout.reconfigure(encoding="utf-8")
    if args.model_dir:
        require_model_dir(args.model_dir)

    uner = load_records(args.data_dir, *UNER_ALL)
    # lower() keeps the length of every text in this file, so the spans still fit.
    lowercased = [{**record, "text": record["text"].lower()} for record in uner]
    datasets = [
        (UNER_ALL[0], uner),
        (f"{UNER_ALL[0]} lowercased", lowercased),
        (SYNTHETIC_TEST[0], load_records(args.data_dir, *SYNTHETIC_TEST)),
    ]
    detect_names = None
    if args.model_dir:
        # Imported here so the rules-only run works without torch and transformers installed.
        from greek_pii_redactor.tagger import load_tagger

        detect_names = load_tagger(args.model_dir)
    print(f"Names: {args.model_dir or 'none, rules only'}")
    for file_name, records in datasets:
        counts, outside_gold, partial_leaks = count_leaks(records, detect_names)
        print(f"\n{file_name}: {len(records)} sentences")
        print(TABLE_HEADER)
        for kind in KINDS:
            if kind in counts:
                gold = counts[kind].total()
                leaked = counts[kind]["partial"] + counts[kind]["full"]
                print(
                    f"{kind:<8}{gold:>7}{counts[kind]['hidden']:>8}{counts[kind]['partial']:>9}"
                    f"{counts[kind]['full']:>6}{leaked / gold:>11.3f}"
                )
        outside_counts = ", ".join(f"{kind} {outside_gold[kind]}" for kind in KINDS)
        print(f"Hidden outside gold spans: {outside_counts}")
        print(f"Partial leaks ({len(partial_leaks)}), gold text -> visible characters:")
        for gold_text, visible in partial_leaks:
            print(f"  {gold_text} -> {visible}")


if __name__ == "__main__":
    main()
