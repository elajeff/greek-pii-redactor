"""Downloads the Greek word lists that make_forms.py fills its made-up forms with.

Sources and licences:
- Diavgeia (https://diavgeia.gov.gr/opendata): job titles (positions), public bodies
  (organizations), goods and services (the CPV dictionary), municipalities and regions (the
  ADMIN_STRUCTURE_KALLIKRATIS dictionary). Published open government data.
- ESCO v1.0.9 (https://ec.europa.eu/esco): occupation titles. Free reuse for any purpose, as its
  FAQ states (https://esco.ec.europa.eu/en/about-esco/faq). This service uses the ESCO
  classification of the European Commission.

Output is <out-dir>/labels.json, one sorted list of labels per name in DIAVGEIA_LISTS plus
"occupations". It's written after the last download, so a failed one leaves no file behind.

Run:
    python train/download_form_words.py
"""

import argparse
import json
from collections.abc import Iterable
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

USER_AGENT = "python-client"  # Diavgeia has refused the default Python one
TIMEOUT_SECONDS = 90
DIAVGEIA_URL = "https://diavgeia.gov.gr/opendata"
# Name in labels.json: (path of the list, key that holds its items in the reply)
DIAVGEIA_LISTS = {
    "positions": ("positions.json", "positions"),
    "organizations": ("organizations.json", "organizations"),
    "goods": ("dictionaries/CPV.json", "items"),
    "places": ("dictionaries/ADMIN_STRUCTURE_KALLIKRATIS.json", "items"),
}
ESCO_PAGE_SIZE = 100
# The offset is a page number, not a number of results.
ESCO_URL = (
    "https://ec.europa.eu/esco/api/search?type=occupation&language=el&full=false"
    f"&selectedVersion=v1.0.9&limit={ESCO_PAGE_SIZE}&offset="
)


def fetch_json(url: str) -> dict:
    try:
        request = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.load(response)
    except (OSError, HTTPException, ValueError) as error:  # ValueError: the reply isn't JSON
        raise SystemExit(f"Download failed for {url}: {error}") from error


def sorted_labels(labels: Iterable[str]) -> list[str]:
    """Each label once, with single spaces: some have double ones or a line break."""
    return sorted({" ".join(label.split()) for label in labels})


def occupation_titles() -> list[str]:
    titles: list[str] = []
    page = 0
    total = 1  # the first reply has the real number
    while page * ESCO_PAGE_SIZE < total:
        reply = fetch_json(f"{ESCO_URL}{page}")
        total = reply["total"]
        titles.extend(occupation["title"] for occupation in reply["_embedded"]["results"])
        page += 1
    return sorted_labels(titles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("data/form_words"))
    args = parser.parse_args()
    labels = {}
    for name, (path, items_key) in DIAVGEIA_LISTS.items():
        items = fetch_json(f"{DIAVGEIA_URL}/{path}")[items_key]
        labels[name] = sorted_labels(item["label"] for item in items)
        print(f"{name}: {len(labels[name])} labels")
    labels["occupations"] = occupation_titles()
    print(f"occupations: {len(labels['occupations'])} labels")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "labels.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
