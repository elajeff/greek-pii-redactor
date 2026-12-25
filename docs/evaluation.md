# Evaluation

Exact-span precision and recall, apart from the leak counts: a span counts only if start, end and kind all match. Every number here comes from the script named with it, run on my machine (RTX 5070). The tagger is the published one: xlm-roberta-large trained with `train/train_tagger.py --base-model FacebookAI/xlm-roberta-large --grad-accumulation 4 --learning-rate 1e-5 --caps-share 0.25 --seed 3` on WikiANN, elNER, synthetic sentences, made-up forms and passages from real decisions with made-up names ([how it was trained](name-tagger.md#training)).

## Detectors

`eval/evaluate.py` runs four detectors over the same sentences:

- rules only: `find_ids` from `rules.py`, which finds IDs and no names
- Presidio with the Greek spaCy model `el_core_news_lg`. Its phone recognizer is set to the GR region, because with its default regions it reads ΑΜΚΑ and ΑΦΜ numbers as phone numbers.
- the XLM-R tagger for names plus the rules for IDs (`--model-dir`)
- qwen3:4b-instruct through Ollama for names plus the rules for IDs (`--ollama-model`). It asks the model to list the names in each sentence (seed 7, temperature 0) and counts every place a listed name appears in the text.

```powershell
.\.venv\Scripts\python.exe -m spacy download el_core_news_lg
.\.venv\Scripts\python.exe eval/download_ner.py
.\.venv\Scripts\python.exe eval/make_synthetic.py --seed 7 --split test --count 2000 --out data/synthetic_test.jsonl
.\.venv\Scripts\python.exe eval/evaluate.py --model-dir C:\Users\you\weights\xlmr-person --ollama-model qwen3:4b-instruct
```

`el_core_news_lg` is CC BY-NC-SA 3.0, so it is only used here for comparison and isn't part of the package.

## Greek sentences of the synthetic test file

1515 of the 2000 sentences are Greek. Precision / recall:

| Kind | Rules only | Presidio + spaCy el | qwen3:4b-instruct + rules | XLM-R tagger + rules |
| --- | --- | --- | --- | --- |
| Names (1515) | finds none | 0.985 / 0.698 | 0.981 / 0.868 | 0.999 / 0.998 |
| ΑΦΜ (232) | 1.000 / 1.000 | finds none | 1.000 / 1.000 | 1.000 / 1.000 |
| ΑΜΚΑ (270) | 1.000 / 1.000 | finds none | 1.000 / 1.000 | 1.000 / 1.000 |
| IBAN (483) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Phone (769) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Email (263) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

The sentences come from my own templates, and the tagger was trained on sentences from the same generator (other names and other templates), so its score here is a best case. The test IDs are written in the formats I generate, which are the formats the rules look for, so the rules' perfect score shows they match those formats, not how they do on IDs typed by people.

The script prints the same table for the 485 English sentences. Presidio runs there with the Greek spaCy model too, so its English row says little about Presidio.

## Universal NER Greek

All 2521 sentences of the Universal NER Greek set, its train, dev and test splits together, with 509 person names. The tagger didn't train on it; one of the sentences is also in the WikiANN validation split, which helped pick the epoch. Presidio's Greek model was trained on UD Greek GDT, the treebank these sentences come from, though its entity labels came from another corpus. Precision / recall:

| Rules only | Presidio + spaCy el | qwen3:4b-instruct | XLM-R tagger |
| --- | --- | --- | --- |
| finds none | 0.738 / 0.731 | 0.602 / 0.729 | 0.909 / 0.925 |

The script scores the same sentences again with all their text lowercased and the same spans, so none of the 509 names has a capital letter. A quarter of the tagger's training sentences are lowercased each epoch. I didn't run the LLM on this copy. Precision / recall:

| Rules only | Presidio + spaCy el | qwen3:4b-instruct | XLM-R tagger |
| --- | --- | --- | --- |
| finds none | 0.548 / 0.291 | not run | 0.896 / 0.902 |

## Diavgeia decisions

50 decisions from [diavgeia.gov.gr](https://diavgeia.gov.gr), picked at random with seed 2026 from four groups (13 payments, 13 hirings, 12 contracts, 12 licences and other acts about one person), turned into text with `pdftotext` and labelled by hand: 342 name mentions (240 people), 42 ΑΦΜ, 3 ΑΜΚΑ, 3 IBAN, 41 phone numbers and 14 emails. The tagger didn't train on them. `eval/diavgeia_set.json` holds each document's ADA and version, a SHA-256 of its text and the labels as offsets with no text; `eval/download_diavgeia.py` fetches those versions and stops if a text differs from its hash.

```powershell
.\.venv\Scripts\python.exe eval/download_diavgeia.py --out data/diavgeia
.\.venv\Scripts\python.exe eval/score_diavgeia.py --docs data/diavgeia/txt --labels eval/diavgeia_set.json --model-dir C:\Users\you\weights\xlmr-person
.\.venv\Scripts\python.exe eval/score_diavgeia.py --docs data/diavgeia/txt --labels eval/diavgeia_set.json --presidio
.\.venv\Scripts\python.exe eval/score_diavgeia.py --docs data/diavgeia/txt --labels eval/diavgeia_set.json --ollama-model qwen3:4b-instruct
.\.venv\Scripts\python.exe eval/score_diavgeia.py --docs data/diavgeia/txt --labels eval/diavgeia_set.json
```

The script scores by the letters and digits of each labelled span, as in the leak counts below: hidden if all of them are redacted, partial if some are, full if none. A name in the table counts as found when it is hidden. Without `--model-dir`, `--presidio` and `--ollama-model` only the rules run. The LLM gets each document whole, with the same instruction as in `eval/evaluate.py`, and I ran it once (8 minutes on the GPU). The 8-bit column is the `--model-dir` command with the folder of the ONNX copy described below. Hidden / partial / full per mention:

| | Gold | Rules only | Presidio + spaCy el | qwen3:4b-instruct + rules | XLM-R tagger + rules | Tagger as 8-bit ONNX + rules |
| --- | --- | --- | --- | --- | --- | --- |
| Names | 342 | 0 / 0 / 342 | 163 / 20 / 159 | 216 / 13 / 113 | 338 / 3 / 1 | 340 / 1 / 1 |
| ΑΦΜ | 42 | 40 / 2 / 0 | 0 / 0 / 42 | 40 / 2 / 0 | 40 / 2 / 0 | 40 / 2 / 0 |
| ΑΜΚΑ | 3 | 3 / 0 / 0 | 0 / 0 / 3 | 3 / 0 / 0 | 3 / 0 / 0 | 3 / 0 / 0 |
| IBAN | 3 | 3 / 0 / 0 | 3 / 0 / 0 | 3 / 0 / 0 | 3 / 0 / 0 | 3 / 0 / 0 |
| Phone | 41 | 36 / 1 / 4 | 38 / 0 / 3 | 36 / 1 / 4 | 36 / 1 / 4 | 36 / 1 / 4 |
| Email | 14 | 14 / 0 / 0 | 14 / 0 / 0 | 14 / 0 / 0 | 14 / 0 / 0 | 14 / 0 / 0 |

Per person, 3 of the 240 people leak some part of a name with the tagger (0.013), 2 with its 8-bit copy (0.008), 138 with Presidio (0.575), 104 with the LLM (0.433) and all 240 with the rules only. The score counts a lone surname and the full name from the same document as two people. Presidio runs with no recognizer for ΑΦΜ or ΑΜΚΑ, so its zeros there come from the setup.

The score also counts what gets hidden outside every labelled span. The tagger hides 16 names that aren't, its 8-bit copy 17, Presidio 111 and the LLM 9; the rules hide 6 phone numbers that aren't and Presidio 13. Of the 17, 9 are people's names inside company names, like the surname in «ΠΑΠΠΑΣ & ΣΙΑ ΕΕ», and the rules' 6 are five budget codes that start with 212, like an Athens landline, and one reference number. The rules hid 24 until I limited landlines to real area codes, which I did after seeing these documents, so the 6 isn't a result on unseen text. The phone row in the table came out the same before and after. 50 documents is a small set.

Most decisions are longer than the 512 tokens the tagger can read at once, so it reads them in windows that share 128 tokens, and a token in two windows gets its label from the average of both. I picked the window sizes on other decisions, not on these 50.

The tagger reads a word in pieces. The word is hidden when its probability of being a name, averaged over its letters, is above 0.5. I picked that cut-off on 260 other decisions. Up to version 0.4.0 one piece was enough to hide the whole word. With the same tagger that hides 339 of the names here and 36 words that aren't names, against 338 and 16.

## Leaks

An exact-span score counts a name found with the wrong boundary as missed, even when all of it gets redacted. What matters for privacy is whether any part of a name still reaches the LLM. `eval/leaks.py` takes the spans `redact` replaces and looks at the letters and digits of each labelled span: all of them redacted is hidden, some is a partial leak, none is a full leak. It prints every leak with the characters left visible.

```powershell
.\.venv\Scripts\python.exe eval/leaks.py --model-dir C:\Users\you\weights\xlmr-person
```

Hidden / partial / full, for the PyTorch tagger and the 8-bit ONNX copy described below:

| Test set | PyTorch | ONNX, 8-bit |
| --- | --- | --- |
| Universal NER, names (509) | 483 / 10 / 16 | 481 / 11 / 17 |
| Universal NER lowercased, names (509) | 473 / 9 / 27 | 470 / 9 / 30 |
| Synthetic, names (2000) | 1997 / 1 / 2 | 1995 / 0 / 5 |
| Synthetic, IDs (3217) | 3217 / 0 / 0 | 3217 / 0 / 0 |

Most partial leaks are only a title that the Universal NER labels include and the tagger leaves out, as in «βασιλιά Κωνσταντίνο» or «κ. Τρακατέλλης»: 7 of the 10 and 6 of the 9 lowercased with PyTorch, 8 of 11 and 6 of 9 with the 8-bit model. Of the rest, one is a label that starts with a country («Αλγερίας, Νταχού Ουλντ Καμπλία») and the others leave part of a name visible, such as «Ουρανοφόρα» of «Παναγία Ουρανοφόρα».

The script also counts redacted spans that touch no labelled one: 22 names on Universal NER and 28 lowercased with PyTorch, 23 and 29 with the 8-bit model, none in the synthetic file. The labels miss some names, so some of these are real names.

The same run makes copies of Universal NER and of the Greek sentences of the synthetic file with the names written differently, with a fixed seed for the random edits: the whole text without accents, the same in capitals, one typo in each name (two neighbouring letters swapped, one dropped or one doubled), one Greek letter in each name swapped for the Latin one that looks the same (Α, Ο, Ε, Ρ or ο), and the first labelled name of each sentence repeated as written in a sentence added at the end, such as «Κοινοποίηση: Ρεγγίνα Βασιλοπούλου.». A copy counts only the names it changed, and for the repeat only the second mention. It prints the same copies of WikiANN and elNER validation, which are for choosing fixes and appear here only in the paragraph on capitals training below. Hidden / partial / full:

| Copy | Universal NER names | PyTorch | ONNX, 8-bit | Synthetic Greek names | PyTorch | ONNX, 8-bit |
| --- | --- | --- | --- | --- | --- | --- |
| As written | 509 | 483 / 10 / 16 | 481 / 11 / 17 | 1515 | 1512 / 1 / 2 | 1510 / 0 / 5 |
| No accents | 391 | 364 / 12 / 15 | 361 / 11 / 19 | 1514 | 1511 / 0 / 3 | 1511 / 0 / 3 |
| Capitals, no accents | 509 | 462 / 9 / 38 | 461 / 10 / 38 | 1515 | 1475 / 10 / 30 | 1477 / 10 / 28 |
| One typo | 496 | 467 / 10 / 19 | 464 / 10 / 22 | 1498 | 1492 / 1 / 5 | 1493 / 1 / 4 |
| One look-alike letter | 327 | 309 / 8 / 10 | 306 / 9 / 12 | 1113 | 1110 / 0 / 3 | 1108 / 1 / 4 |
| Repeated, second mention | 391 | 371 / 4 / 16 | 371 / 4 / 16 | 1515 | 1506 / 0 / 9 | 1505 / 0 / 10 |

Capitals are the copy that leaks most: 47 Universal NER names instead of 26 with PyTorch and 48 instead of 28 with the 8-bit model. Of the 47, 9 are Latin-script names such as WATSON and VON WOGAU, and 12 are ΚΑΣΤΡΟ (Castro), which leaks 5 times as written. In the synthetic capitals 40 names leak with PyTorch, against 9 with the tagger before this one. Many are also ordinary words in capitals: 8 of the 40 have ΔΗΜΟΣ (municipality) in one of its cases, and others are ΑΚΡΙΒΗ (expensive) and ΤΑΞΙΑΡΧΟΣ (brigadier). `redact` hides only the names the tagger finds, so a second mention it misses stays even when the first is hidden: that happened in 8 of 373 Universal NER sentences and 2 of 1508 synthetic ones with PyTorch, 8 of 371 and 2 of 1507 with the 8-bit model. Universal NER itself repeats a name word for word in one sentence only 4 times, and both models hide all 4 second mentions.

The tagger is trained with a quarter of its sentences in capitals without accents (`--caps-share 0.25`), besides the lowercased quarter. I tested that on the version before this one, and wrote down beforehand when I'd keep it: on the capitals copies of WikiANN and elNER validation, all 3 seeds leak fewer names than the 3 seeds trained without capitals, and the mean validation F1 of the 3 seeds drops by no more than the spread between those without. It passed: 279, 253 and 234 full leaks against 369, 417 and 419 (57, 44 and 50 partial ones against 76, 54 and 68), and F1 dropped by 0.002 against a spread of 0.005. The counts in this paragraph are from when the tagger read 128 tokens at a time. The other copies of the same validation sets leaked more, on average over the seeds: as written 178 full leaks against 150, no accents 211 against 182, one typo 215 against 183 and look-alike letters 158 against 135.

IDs are found by the rules alone, so the script also makes copies of the whole synthetic file with the IDs of one kind written another way, and counts only the IDs a copy changed. Some are formats the rules don't match, such as 291.417.771. Two come from Greek public-sector and contact pages I looked at: `(+30) 210 1234567` and `info[at]example.gr`. The typo copy swaps two different neighbouring digits, and the scan-noise copy writes one 0 as the letter O. Run without `--model-dir`, hidden / partial / full (the PyTorch run gives the same counts):

| Copy | IDs changed | Rules only |
| --- | --- | --- |
| ΑΦΜ as 291 417 771 | 487 | 487 / 0 / 0 |
| ΑΦΜ as 291.417.771 | 487 | 0 / 0 / 487 |
| ΑΦΜ, two digits swapped | 487 | 13 / 0 / 474 |
| ΑΦΜ, a 0 as O | 307 | 0 / 0 / 307 |
| ΑΜΚΑ as 110298 31705 | 500 | 500 / 0 / 0 |
| ΑΜΚΑ, two digits swapped | 500 | 7 / 0 / 493 |
| ΑΜΚΑ, a 0 as O | 484 | 0 / 5 / 479 |
| IBAN in lowercase | 713 | 713 / 0 / 0 |
| IBAN with hyphens between the groups | 713 | 713 / 0 / 0 |
| IBAN, two digits swapped | 713 | 0 / 0 / 713 |
| IBAN, a 0 as O | 665 | 2 / 0 / 663 |
| Phone as 210.123.4567 | 1024 | 1024 / 0 / 0 |
| Phone as (+30) 210 1234567 | 1024 | 1024 / 0 / 0 |
| Landline as (210) 1234567 | 406 | 406 / 0 / 0 |
| Landline as +30 (210) 1234567 | 406 | 406 / 0 / 0 |
| Phone, two digits swapped | 1024 | 748 / 0 / 276 |
| Phone, a 0 as O | 757 | 0 / 0 / 757 |
| Email with [at] for @ | 493 | 493 / 0 / 0 |

Spaced ΑΦΜ and ΑΜΚΑ, lowercase or hyphenated IBANs and emails with [at] are hidden. A dotted ΑΦΜ isn't, because the rules don't take dots: amounts are written with them, and 425.679.554 € passes the ΑΦΜ check. Phones with dots in 3.3.4 groups or with `(+30)` are hidden. A landline has to start with an area code from the EETT numbering plan, with or without brackets. In brackets the code is written with the next digit: (210) 1234567 in Athens, (2310) 123456 in Thessaloniki and five other cities, and five digits like (22410) 12345 for the rest. The copy puts each landline's own area code in brackets, such as (2310) 123456, and all 406 are hidden. A swapped digit hides a ΑΦΜ, ΑΜΚΑ or IBAN only when the new number still passes the check digit by chance (13 ΑΦΜ, 7 ΑΜΚΑ, no IBAN, plus 2 IBANs with an O), while a phone has no check digit and stays hidden unless the swap breaks its start. Of the 276 that leak, 228 no longer start with 69 or 2, and 48 are landlines whose area code turned into one the plan doesn't have. Those 48 were hidden when any 2 followed by 9 digits counted as a phone, but so were budget codes like 2420403001. In the 5 partial ΑΜΚΑ leaks the digits before or after the O pass as a phone (3) or a ΑΦΜ (2).

## WikiANN el

2000 sentences of the WikiANN `el` test split, sampled with seed 7, with 894 person names. Precision / recall:

| Rules only | Presidio + spaCy el | qwen3:4b-instruct | XLM-R tagger |
| --- | --- | --- | --- |
| finds none | 0.639 / 0.649 | 0.647 / 0.628 | 0.921 / 0.941 |

## elNER

2000 sentences of Greek news from the elNER4 test split, sampled with seed 7, with 1012 person names. The tagger was trained on elNER's train split, so this is text of a kind it has seen. Precision / recall:

| Rules only | Presidio + spaCy el | qwen3:4b-instruct | XLM-R tagger |
| --- | --- | --- | --- |
| finds none | 0.875 / 0.846 | 0.771 / 0.759 | 0.954 / 0.962 |

## Names it hasn't seen

`eval/tagger_errors.py --model-dir <tagger>` splits the WikiANN test names by whether their text is in the training data, and edits the Greek names in the synthetic test file. Names can recur between splits even though exact sentences don't, so the unseen row is the harder one.

| | Recall |
| --- | --- |
| WikiANN names seen in training (366) | 0.962 |
| WikiANN names not seen (528) | 0.926 |
| Synthetic, name lowercased | 0.980 |
| Synthetic, surname alone | 0.997 |
| Synthetic, article before the name dropped | 0.999 |

I picked the model on the validation splits, not by these. Earlier test results did steer what I tried, though (training on elNER, lowercasing or capitalising part of the training sentences), so the tests aren't completely blind.

The test JSONL files used here have these SHA-256 checksums:

| File | SHA-256 |
| --- | --- |
| `wikiann_el_test.jsonl` | `59bfe4cc5dd7d5d425eb23c4222c408b9d3e63c636c4290520e4d66a73e9648f` |
| `synthetic_test.jsonl` | `c301bc5c775c73450b38ccf3e0c0f71b63dee68d6bf799993c4167a5264d63db` |
| `elner_test.jsonl` | `a55f70cd3ad73b31b7e88ae456e91a6b417b9a360fbe2fc492ec5fa9efc0e09d` |
| `uner_el_all.jsonl` | `594944c6a0e8d979fe5bc0f8643244fd1002eb916ec5f0f16fd84359adbb2b1f` |

## Speed

Wall time for the 2000 WikiANN sentences, average of three runs of the WikiANN part of `eval/evaluate.py --model-dir <tagger>`. The CPU row is the same with `CUDA_VISIBLE_DEVICES=-1`. The LLM's time is the one run with `--ollama-model` (4260.2 s); I didn't repeat it. These times are from the tagger before this one, which has the same size.

| | Rules only | Presidio + spaCy el | qwen3:4b-instruct | XLM-R tagger |
| --- | --- | --- | --- | --- |
| GPU | 0.1 s | 7.0 s | 4260.2 s | 16.8 s |
| CPU | 0.1 s | 7.0 s | not run | 191.0 s |

The single runs behind the averages: Presidio 7.4, 6.7, 6.8 s on the GPU and 7.3, 6.8, 7.0 s on the CPU; the tagger 16.2, 19.0, 15.1 s on the GPU and 198.1, 199.1, 175.7 s on the CPU. Presidio and spaCy run on the CPU in both rows, so the GPU and CPU rows differ for it only by run-to-run noise. Take the times as rough.

## 8-bit ONNX on the CPU

`CUDA_VISIBLE_DEVICES=-1 python eval/onnx_tagger.py --model-dir <tagger> --out <folder>` exports the tagger to ONNX, quantises its weights to 8-bit integers with ONNX Runtime's dynamic quantisation, and scores PyTorch, ONNX and 8-bit ONNX on the CPU, PERSON only. It quantises with `reduce_range=True` (7-bit weights), because full 8-bit weights can saturate on x86 CPUs without VNNI and lose accuracy; I only ran it on a CPU with VNNI. Each column of a weight matrix gets its own scale. One layer keeps its 32-bit weights: a few values going into it are far larger than the rest, and rounding them all on one 8-bit scale lost names. `<folder>` can be passed as `--model-dir` to the package installed with the `onnx` extra, and the one I made is on [Hugging Face](https://huggingface.co/elajeff/greek-pii-redactor-ner-onnx).

Names, precision / recall. The 8-bit column is `eval/evaluate.py --model-dir <folder>`, the PyTorch column repeats the tables above:

| Test set | PyTorch | ONNX, 8-bit |
| --- | --- | --- |
| Synthetic, Greek sentences (1515) | 0.999 / 0.998 | 1.000 / 0.997 |
| Universal NER (509) | 0.909 / 0.925 | 0.909 / 0.925 |
| Universal NER, lowercased (509) | 0.896 / 0.902 | 0.896 / 0.898 |
| WikiANN (894) | 0.921 / 0.941 | 0.919 / 0.935 |
| elNER (1012) | 0.954 / 0.962 | 0.957 / 0.959 |

On Universal NER as written both find 471 names and make 47 wrong hits. With that text lowercased the 8-bit model finds 457 names against 459, with the same 53 wrong hits. On WikiANN it finds 5 fewer names, with 2 more wrong hits, and on elNER 3 fewer, with 3 fewer wrong hits.

Time and size, average of three `eval/onnx_tagger.py` runs:

| | Universal NER time | WikiANN time | Model weights |
| --- | --- | --- | --- |
| PyTorch | 305.6 s | 202.4 s | 2235 MB |
| ONNX | 147.2 s | 77.6 s | 2236 MB |
| ONNX, 8-bit | 64.3 s | 34.3 s | 574 MB |

ONNX on its own gives the same counts as PyTorch in less than half the time. The 8-bit model is 4.8 times faster than PyTorch on Universal NER and 5.9 on WikiANN. The CPU has 12 threads, and PyTorch ran at its default of 6. The third run was the slowest in every row. On Universal NER the three runs took 296.6, 274.0, 346.3 s with PyTorch, 130.1, 136.3, 175.2 s with ONNX and 52.3, 54.7, 85.8 s with 8-bit; on WikiANN 168.2, 167.6, 271.3, then 70.5, 73.5, 88.9, then 28.6, 35.3, 39.0 s.

## Repeatability

The tagger gave the same counts on the GPU and on the CPU, and so did the rules and Presidio. Ollama's replies aren't exactly repeatable even at temperature 0 with a fixed seed: over three runs the LLM's true positives on the whole synthetic file went from 1795 to 1799, and on WikiANN from 553 to 561.

## Test data and licences

`eval/make_synthetic.py` writes invented Greek and English sentences with labelled names and IDs, about three quarters of them Greek. Landlines get the area code of one of 15 Greek cities and towns from the EETT numbering plan. The same seed gives the same file, and train and test use different names and sentence templates. `eval/download_ner.py` downloads real Greek text with person, place and organisation labels into `data/`, and `eval/download_names.py` the Wiktionary case tables of Greek names. `train/download_form_words.py` gets the word lists that fill the made-up forms the tagger trains on. Nothing from these datasets is stored in the repo except the 144 Wiktionary names in `train/common_names.json`, and the weights are on Hugging Face, not in the repo.

| Data or model | Used for | Licence on its own page |
| --- | --- | --- |
| [unimelb-nlp/wikiann](https://huggingface.co/datasets/unimelb-nlp/wikiann) (`el`) | training and testing | unknown; labels are machine-generated from Wikipedia |
| [nmpartzio/elNER](https://github.com/nmpartzio/elNER) (elNER4) | training and testing | none stated in the repo |
| [Universal NER Greek](https://github.com/UniversalNER/UNER_Greek_GDT) | testing | none stated in the repo; the [v2 paper](https://arxiv.org/abs/2604.12744) says all annotations are CC BY-SA 4.0, and the text is from [UD_Greek-GDT](https://github.com/UniversalDependencies/UD_Greek-GDT), CC BY-NC-SA 3.0 |
| [Diavgeia](https://diavgeia.gov.gr) decisions, the 50 in `eval/diavgeia_set.json` | testing | published open government data |
| [Diavgeia](https://diavgeia.gov.gr) decisions, the 187 in `train/diavgeia_passages.json` | training, with made-up names | published open government data |
| [Diavgeia](https://diavgeia.gov.gr) decisions, the 225 in `eval/common_names_set.json` | testing names that are also common words | published open government data |
| [Diavgeia](https://diavgeia.gov.gr/opendata) lists of job titles, public bodies, goods and places | training, as words in the made-up forms | published open government data |
| [ESCO](https://esco.ec.europa.eu) v1.0.9 occupation titles in Greek, without the parts in brackets | training, as words in the made-up forms | free reuse for any purpose, as its [FAQ](https://esco.ec.europa.eu/en/about-esco/faq) states. This service uses the ESCO classification of the European Commission. |
| Greek Wiktionary, through the [kaikki.org](https://kaikki.org/elwiktionary/rawdata.html) extract | the name forms in `--names-dir`, checking the inflection rules, and the names in `train/common_names.json` | Wiktionary text is CC BY-SA 4.0; the kaikki.org page names no other licence |
| [FacebookAI/xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large) | base model of the published tagger | MIT |
| [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) | base model of the older published version and the training script's default | MIT |
| [elajeff/greek-pii-redactor-ner](https://huggingface.co/elajeff/greek-pii-redactor-ner) | the published tagger | MIT, set by me; WikiANN's licence is unknown and elNER states none |
| [el_core_news_lg](https://spacy.io/models/el#el_core_news_lg) | the Presidio baseline | CC BY-NC-SA 3.0 |
| [qwen3:4b-instruct](https://ollama.com/library/qwen3) | the LLM baseline and placeholder survival | Apache 2.0 |

## Placeholder survival

An LLM can rewrite a placeholder (translate it) and then restore has nothing to match. One with its brackets dropped is still restored. `eval/survival.py` sends redacted test sentences to a local Ollama model, asks for a polite rewrite, and counts how many placeholders come back unchanged. Temperature is 0 and the seed is set, but Ollama's replies can still differ slightly from run to run.

```powershell
ollama pull qwen3:4b-instruct
.\.venv\Scripts\python.exe eval/survival.py --model-dir C:\Users\you\weights\xlmr-person
```

Without `--model-dir` only IDs are redacted. On one sentence template the 4B model then wrapped the whole reply in brackets and dropped the placeholder's own brackets, so the ID-only numbers and the with-names numbers are not comparable.
