"""Downloads Greek WikiANN, elNER and Universal NER and keeps their person, place and
organisation spans.

Licences:
- unimelb-nlp/wikiann on Hugging Face: "unknown", as stated on its page. The labels are
  machine-generated from Wikipedia.
- nmpartzio/elNER on GitHub (the elNER4 tag set, Greek news text): none stated in the repo.
- UniversalNER/UNER_Greek_GDT on GitHub: none stated in the repo. The Universal NER v2 paper
  (arXiv 2604.12744) says all annotations are CC BY-SA 4.0. The text is from UD_Greek-GDT,
  CC BY-NC-SA 3.0.

Output is one JSON object per line:
{"text": ..., "spans": [[start, end, "PERSON"], ...],
 "places_and_organisations": [[start, end, "LOC" or "ORG"], ...]}
with character offsets, end exclusive. WikiANN and elNER tokens are joined with single spaces;
Universal NER keeps each sentence as it is written.
Within WikiANN and elNER, exact sentence matches are kept in the earliest split: train, then
validation, then test. Universal NER is only used for testing, so its three splits go into one
file with every sentence.
"""

import argparse
import io
import json
import tarfile
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

WIKIANN_REVISION = "f0a3be6dc5564c0cc4150bb660144800a1f539d4"
WIKIANN_URL = f"https://huggingface.co/datasets/unimelb-nlp/wikiann/resolve/{WIKIANN_REVISION}"
SPLITS = ("train", "validation", "test")
# The dataset stores each tag as its position in this list.
WIKIANN_TAGS = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC")
# Tag type in a dataset: span kind here. Other types (MISC and the like) count as O.
SPAN_KINDS = {"PER": "PERSON", "PERSON": "PERSON", "LOC": "LOC", "ORG": "ORG"}
ELNER_REVISION = "414b3f9ac3b5d0e087bfeee86c86bb380d7fbd15"
ELNER_URL = (
    f"https://raw.githubusercontent.com/nmpartzio/elNER/{ELNER_REVISION}/dataset/elNER4/IOB2.tar.gz"
)
ELNER_FILES = {"train": "train", "validation": "dev", "test": "test"}  # our split: elNER's name
UNER_REVISION = "73bbd59607ec776f6eba07ed5a54b3840907c4af"
UNER_URL = f"https://raw.githubusercontent.com/UniversalNER/UNER_Greek_GDT/{UNER_REVISION}"
UNER_SPLITS = ("train", "dev", "test")
UNER_TEXT_PREFIX = "# text = "  # the comment line that holds the sentence as written


def to_record(text: str, tokens: list[str], tags: list[str]) -> dict:
    """tokens appear in text in order; tags holds an IOB tag for each one, such as "B-PERSON",
    "I-LOC" or "O"."""
    spans: list[list] = []
    previous = None
    end = 0
    for token, tag in zip(tokens, tags, strict=True):
        start = text.index(token, end)
        end = start + len(token)
        mark, _, tag_type = tag.partition("-")
        kind = SPAN_KINDS.get(tag_type)
        if kind and (mark == "B" or kind != previous):
            spans.append([start, end, kind])
        elif kind:
            spans[-1][1] = end
        previous = kind
    return {
        "text": text,
        "spans": [span for span in spans if span[2] == "PERSON"],
        "places_and_organisations": [span for span in spans if span[2] != "PERSON"],
    }


def wikiann_records(split: str) -> list[dict]:
    with urlopen(f"{WIKIANN_URL}/el/{split}-00000-of-00001.parquet") as response:
        table = pq.read_table(io.BytesIO(response.read()))
    records = []
    for row in table.to_pylist():
        tags = [WIKIANN_TAGS[number] for number in row["ner_tags"]]
        records.append(to_record(" ".join(row["tokens"]), row["tokens"], tags))
    return records


def elner_records() -> dict[str, list[dict]]:
    """The archive's files have one "token tag" line per token and a blank line after each
    sentence. Tags are like B-PERSON and I-LOC."""
    with urlopen(ELNER_URL) as response:
        archive_bytes = response.read()
    records = {}
    with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as archive:
        for split, name in ELNER_FILES.items():
            iob2_text = archive.extractfile(f"IOB2/{name}_elNER4.iob2").read().decode("utf-8")
            records[split] = []
            for sentence in iob2_text.strip().split("\n\n"):
                rows = [line.split(" ") for line in sentence.splitlines()]
                tokens = [token for token, _ in rows]
                tags = [tag for _, tag in rows]
                records[split].append(to_record(" ".join(tokens), tokens, tags))
    return records


def uner_records() -> list[dict]:
    """The train, dev and test files in that order. Token lines are tab separated (index, token,
    tag, ...). Tags are like B-PER and I-LOC."""
    records = []
    for split in UNER_SPLITS:
        with urlopen(f"{UNER_URL}/el_gdt-ud-{split}.iob2") as response:
            iob2_text = response.read().decode("utf-8")
        for sentence in iob2_text.strip().split("\n\n"):
            lines = sentence.splitlines()
            text = next(
                line.removeprefix(UNER_TEXT_PREFIX)
                for line in lines
                if line.startswith(UNER_TEXT_PREFIX)
            )
            rows = [line.split("\t") for line in lines if not line.startswith("#")]
            records.append(to_record(text, [row[1] for row in rows], [row[2] for row in rows]))
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    datasets = {
        "wikiann_el": {split: wikiann_records(split) for split in SPLITS},
        "elner": elner_records(),
    }
    for dataset, splits in datasets.items():
        seen: set[str] = set()
        for split, records in splits.items():
            kept = [record for record in records if record["text"] not in seen]
            seen.update(record["text"] for record in kept)
            write_jsonl(args.out_dir / f"{dataset}_{split}.jsonl", kept)
            print(f"{dataset} {split}: kept {len(kept)} of {len(records)} records")
    uner = uner_records()
    write_jsonl(args.out_dir / "uner_el_all.jsonl", uner)
    print(f"uner_el all: {len(uner)} records")


if __name__ == "__main__":
    main()
