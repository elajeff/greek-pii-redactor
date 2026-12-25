"""Downloads the Diavgeia decisions listed in a set file and turns them into text.

The default set is diavgeia_set.json, the 50 decisions that score_diavgeia.py scores.
train/diavgeia_passages.json has the 187 that train/make_passages.py uses, and
common_names_set.json the 225 that common_names.py uses.

Needs pdftotext (poppler) on the PATH. A public body can replace a decision with a corrected one
under the same ADA code, so each PDF comes from https://diavgeia.gov.gr/doc/v/<version>.
The text is checked against the SHA-256 in the set file, so a changed PDF or a different
pdftotext version stops the run with the document number.

Output is <out>/pdf/<id>.pdf and <out>/txt/<id>.txt, with the ids of the set file.

Run:
    python eval/download_diavgeia.py --out data/diavgeia
    python eval/download_diavgeia.py --set train/diavgeia_passages.json --out data/diavgeia_train
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen

SET_PATH = Path(__file__).with_name("diavgeia_set.json")
VERSION_URL = "https://diavgeia.gov.gr/doc/v/"
# Diavgeia prints this line on the pages of a version that has been replaced.
REPLACED_STAMP = "ΜΗ ΕΓΚΥΡΟ - ΔΙΟΡΘΩΘΗΚΕ ΑΠΟ ΝΕΟΤΕΡΟ\n\n"
USER_AGENT = "python-client"  # the default Python one is refused
ATTEMPTS = 3
RETRY_WAIT_SECONDS = 5
POLITE_WAIT_SECONDS = 1  # between documents, so the site isn't hit in a burst


def fetch_pdf(version: str) -> bytes:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            request = Request(VERSION_URL + version, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=90) as response:
                pdf = response.read()
        except OSError as error:
            if attempt == ATTEMPTS:
                raise SystemExit(f"Download failed for version {version}: {error}") from error
            time.sleep(RETRY_WAIT_SECONDS)
            continue
        if not pdf.startswith(b"%PDF"):
            raise SystemExit(f"Version {version}: the reply is not a PDF")
        return pdf
    raise AssertionError("unreachable")


def pdf_text(pdf_path: Path) -> str:
    output = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", pdf_path, "-"], capture_output=True, check=True
    ).stdout
    return output.decode("utf-8", errors="replace").replace("\r", "").replace("\f", "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=Path, default=SET_PATH, help="JSON file with the decisions")
    parser.add_argument("--out", type=Path, default=Path("data/diavgeia"))
    args = parser.parse_args()
    if shutil.which("pdftotext") is None:
        raise SystemExit("pdftotext not found. Install poppler and put it on the PATH.")
    documents = json.loads(args.set.read_text(encoding="utf-8"))
    (args.out / "pdf").mkdir(parents=True, exist_ok=True)
    (args.out / "txt").mkdir(exist_ok=True)
    for document in documents:
        number = document["id"]
        pdf_path = args.out / "pdf" / f"{number}.pdf"
        pdf_path.write_bytes(fetch_pdf(document["version"]))
        text_bytes = pdf_text(pdf_path).replace(REPLACED_STAMP, "").encode("utf-8")
        if hashlib.sha256(text_bytes).hexdigest() != document["sha256"]:
            raise SystemExit(f"Document {number}: the text differs from the one in the set")
        (args.out / "txt" / f"{number}.txt").write_bytes(text_bytes)
        print(f"{number} ok")
        time.sleep(POLITE_WAIT_SECONDS)


if __name__ == "__main__":
    main()
