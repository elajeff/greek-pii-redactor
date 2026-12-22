# greek pii redactor

Removes personal data from Greek and English text before it goes to an LLM, and puts it back in the reply. It finds person names, ΑΦΜ, ΑΜΚΑ, IBAN, phone numbers and emails and swaps them for placeholders like `[PERSON_1]`. Greek names change with the case, so on the way back it writes each name in the case the reply needs.

There's a [demo on Hugging Face](https://huggingface.co/spaces/elajeff/greek-pii-redactor): paste Greek text, redact it, then edit the redacted text like an LLM reply and restore it.

Built with Python 3.13, PyTorch and Hugging Face Transformers (a fine-tuned XLM-RoBERTa finds the names), FastAPI for the proxy and scikit-learn for the name forms. I started it to see whether a small model trained for one language and one task could beat a general tool and a general LLM at it. The comparison is below.

## How it compares

I compared the name detection with Presidio (using its Greek spaCy model) and with a local LLM, qwen3:4b-instruct run through Ollama and asked to list the names in each sentence or document. The tagger never trained on either of these two sets:

| Names found, unseen text | Universal NER (509 names) | Diavgeia (342 names) | Both (851 names) | Wrong hits |
| --- | --- | --- | --- | --- |
| greek-pii-redactor | 467 (92%) | 311 (91%) | **778 (91%)** | 76 |
| Presidio | 372 (73%) | 163 (48%) | 535 (63%) | 243 |
| qwen3:4b-instruct | 371 (73%) | 216 (63%) | 587 (69%) | 254 |

Universal NER is sentences from the Universal Dependencies Greek treebank, scored by exact span (`eval/evaluate.py`). Diavgeia is 50 government decisions I labelled by hand: payments, hirings, contracts and licences. A name counts as found when every letter of it is hidden (`eval/score_diavgeia.py`), so that column is looser than the first. A wrong hit is a hidden span that isn't a labelled name. The documents are downloaded by `eval/download_diavgeia.py`, and the labels are stored as offsets in `eval/diavgeia_set.json`. Both sets are small. Many of the Diavgeia names are in capitals, and Presidio misses most of those. Of the wrong hits, 34 are on Diavgeia for greek-pii-redactor, 111 for Presidio and only 9 for qwen.

On Diavgeia the same run also covers the IDs. Presidio has no Greek ΑΦΜ or ΑΜΚΑ recognizer in my setup, so its zeros there come from the setup, not from a weak recognizer.

| IDs fully hidden, Diavgeia | Gold | greek-pii-redactor | Presidio |
| --- | --- | --- | --- |
| ΑΦΜ | 42 | 40 | 0 |
| ΑΜΚΑ | 3 | 3 | 0 |
| IBAN | 3 | 3 | 3 |
| Phone | 41 | 36 | 38 |
| Email | 14 | 14 | 14 |

Presidio's Greek model was trained on the treebank the Universal NER sentences come from, though its name labels came from another corpus. With all the Universal NER text lowercased, greek-pii-redactor still finds 464 of the names, with 53 wrong hits, and Presidio 148, with 122.

### Text the tagger trained on

The WikiANN and elNER test sets, 2000 sentences each with 1906 names between them, from the same sources as the training splits:

| | Names found (of 1906) | Wrong hits |
| --- | --- | --- |
| greek-pii-redactor | 1808 | 125 |
| Presidio | 1436 | 450 |
| qwen3:4b-instruct | 1329 | 534 |

### Speed

For the 2000 WikiANN sentences greek-pii-redactor takes 17 seconds on my RTX 5070, against Presidio's 7 and the LLM's 71 minutes. Without a GPU it's the slow part: about 3 minutes. The times are averages of three runs, except the LLM, which I ran once. The tagger also comes as 8-bit ONNX, which on the CPU was about 6 times faster than PyTorch. It finds slightly fewer names on the unseen text: 457 against 467 on Universal NER and 306 against 311 on Diavgeia. On WikiANN it finds 5 more, with 6 fewer wrong hits. Precision and recall for each dataset, and the commands, are in [docs/evaluation.md](https://github.com/elajeff/greek-pii-redactor/blob/main/docs/evaluation.md).

## What it does

- `redact` swaps names and IDs for placeholders and returns the mapping; `restore` puts them back into the LLM's reply.
- IDs (ΑΦΜ, ΑΜΚΑ, IBAN, phone numbers, emails) are found by rules, and names by the tagger. ΑΦΜ, ΑΜΚΑ and IBAN only count when their check digit is right, so a mistyped number is left alone.
- The same person in different Greek cases gets one placeholder. On restore, the word before the placeholder sets the case: with Νίκος Παπαδόπουλος in the input, «του [PERSON_1]» comes back as «του Νίκου Παπαδοπούλου».
- `greek-pii-redactor serve` runs a local proxy that speaks the OpenAI chat completions API, streaming included, and does both steps around every request.
- `greek-pii-redactor redact` and `restore` do the same for files.

## Running it

Python 3.11 or newer (64-bit), in PowerShell, with [Ollama](https://ollama.com) as the upstream:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "greek-pii-redactor[serve]"
ollama pull qwen3:4b-instruct
.\.venv\Scripts\greek-pii-redactor.exe serve --upstream http://localhost:11434/v1
```

Then point an OpenAI client at the proxy instead of the provider:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="qwen3:4b-instruct",
    messages=[{"role": "user", "content": "Γράψε ένα σύντομο ευχαριστήριο email προς τον Νίκο Παπαδόπουλο (ΑΦΜ 123456783)."}],
)
print(reply.choices[0].message.content)
```

The key is passed on to the upstream as the `Authorization` header; Ollama ignores it, a hosted provider needs its real key there. Started like this, the proxy only replaces IDs. To replace names too, install the `tagger` extra (torch and transformers), download the [name tagger](https://huggingface.co/elajeff/greek-pii-redactor-ner) with `hf download elajeff/greek-pii-redactor-ner --local-dir tagger`, and add `--model-dir tagger`. The tagger is a 2.1 GB download. With it, the upstream gets `Γράψε ένα σύντομο ευχαριστήριο email προς τον [PERSON_1] (ΑΦΜ [AFM_1]).` and the name and ΑΦΜ are put back in the reply. Without a GPU, the [8-bit ONNX copy](https://huggingface.co/elajeff/greek-pii-redactor-ner-onnx) has a 561 MB model file, runs faster and is close in accuracy: install the `onnx` extra instead, which doesn't install torch, run `hf download elajeff/greek-pii-redactor-ner-onnx --local-dir tagger-onnx` and add `--model-dir tagger-onnx`.

To work on the code instead, clone the repository and install it with `pip install -e ".[serve]"` from its root.

## Tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

## Project layout

| Path | Contents |
| --- | --- |
| `src/greek_pii_redactor/` | The library: ID rules, the tagger, redact and restore, Greek inflection, the CLI and the proxy |
| `train/` | Training the name tagger and the name-form classifier |
| `eval/` | Dataset downloads, the synthetic data generator and the comparison scripts |
| `tests/` | pytest tests |
| `docs/` | Longer docs |

## More docs

- [Evaluation](https://github.com/elajeff/greek-pii-redactor/blob/main/docs/evaluation.md): full results, commands, test data and licences
- [Name tagger](https://github.com/elajeff/greek-pii-redactor/blob/main/docs/name-tagger.md): training it and what the synthetic sentences add
- [Redact and restore](https://github.com/elajeff/greek-pii-redactor/blob/main/docs/restore.md): the Python API and how the Greek cases are restored
- [Proxy and command line](https://github.com/elajeff/greek-pii-redactor/blob/main/docs/proxy.md)

## Limitations

This is a learning project, not a tested privacy tool. Only names and the five ID kinds are replaced: addresses, ID card numbers, dates of birth and the names the tagger misses go to the upstream as they are. Names in lowercase have only been tested on copies of the Universal NER and synthetic sentences, not on text people wrote that way, and names in capitals leak more often than others. The tagger also hides some ordinary words as names, mostly on forms, such as ΤΑΜΙΑΣ (cashier). The LLM can rewrite a placeholder. Restore also takes one without brackets (`ΑΦΜ: AFM_1`), but any other change, such as `afm_1` or `AFM 1`, leaves the placeholder in the reply instead of the value. Restore can put a name in the wrong Greek case, and the known cases are listed in [docs/restore.md](https://github.com/elajeff/greek-pii-redactor/blob/main/docs/restore.md#known-limits). The proxy doesn't take tools, and training the tagger needs a CUDA GPU.

## License

MIT. See [LICENSE](https://github.com/elajeff/greek-pii-redactor/blob/main/LICENSE).
