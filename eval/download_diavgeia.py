"""Downloads the 50 Diavgeia decisions listed in diavgeia_set.json and turns them into text.

Needs pdftotext (poppler) on the PATH. Each PDF comes from https://diavgeia.gov.gr/doc/<ADA>.
The text is checked against the SHA-256 in diavgeia_set.json, so a changed PDF or a different
pdftotext version stops the run with the document number.

Output is <out>/pdf/NN.pdf and <out>/txt/NN.txt, in the layout score_diavgeia.py reads.

Run:
    python eval/download_diavgeia.py --out data/diavgeia
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

SET_PATH = Path(__file__).with_name("diavgeia_set.json")
DOC_URL = "https://diavgeia.gov.gr/doc/"
USER_AGENT = "python-client"  # the default Python one is refused
ATTEMPTS = 3
RETRY_WAIT_SECONDS = 5
POLITE_WAIT_SECONDS = 1  # between documents, so the site isn't hit in a burst


def fetch_pdf(ada: str) -> bytes:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            request = Request(DOC_URL + quote(ada), headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=90) as response:
                pdf = response.read()
        except OSError as error:
            if attempt == ATTEMPTS:
                raise SystemExit(f"Download failed for {ada}: {error}") from error
            time.sleep(RETRY_WAIT_SECONDS)
            continue
        if not pdf.startswith(b"%PDF"):
            raise SystemExit(f"{ada}: the reply is not a PDF")
        return pdf
    raise AssertionError("unreachable")


def pdf_text(pdf_path: Path) -> str:
    output = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", pdf_path, "-"], capture_output=True, check=True
    ).stdout
    return output.decode("utf-8", errors="replace").replace("\r", "").replace("\f", "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/diavgeia"))
    args = parser.parse_args()
    if shutil.which("pdftotext") is None:
        raise SystemExit("pdftotext not found. Install poppler and put it on the PATH.")
    documents = json.loads(SET_PATH.read_text(encoding="utf-8"))
    (args.out / "pdf").mkdir(parents=True, exist_ok=True)
    (args.out / "txt").mkdir(exist_ok=True)
    for document in documents:
        number = document["id"]
        pdf_path = args.out / "pdf" / f"{number}.pdf"
        pdf_path.write_bytes(fetch_pdf(document["ada"]))
        text_bytes = pdf_text(pdf_path).encode("utf-8")
        if hashlib.sha256(text_bytes).hexdigest() != document["sha256"]:
            raise SystemExit(f"Document {number}: the text differs from the one that was scored")
        (args.out / "txt" / f"{number}.txt").write_bytes(text_bytes)
        print(f"{number} ok")
        time.sleep(POLITE_WAIT_SECONDS)


if __name__ == "__main__":
    main()
