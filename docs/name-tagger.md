# Name tagger

`train/train_tagger.py` fine-tunes [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) (MIT) to tag person names. It trains on the WikiANN `el` train split, the elNER train split (Greek news), 2000 synthetic sentences, 6500 made-up forms and 1645 passages from government decisions with made-up names, and keeps the epoch with the best mean of its F1 scores on the WikiANN and elNER validation splits, stopping after 2 epochs without a gain (15 at most). The mean counts both splits the same, although WikiANN's has about four times the sentences; with `--without-elner` the WikiANN split alone picks the epoch. What gets scored and saved is a moving average of the weights, updated every 10 steps, while training goes on from the plain weights. It also learns the places and organisations that WikiANN and elNER label, so it has to tell them apart from people, though only the names are redacted. The synthetic sentences, the forms and the passages don't say what is a place or organisation, so their words outside a name are trained only as not a person. WikiANN and elNER put spaces around punctuation marks, so `train/spacing.py` takes them out in 3 of 4 of their sentences. That includes validation, so its F1 can't be compared with the F1 of taggers trained before that. Each epoch a fresh seeded quarter of the training sentences is lowercased with the same labels (`--lowercase-share`, 0 turns it off), and `--caps-share` writes another seeded share in capitals without accents (off by default); validation stays cased. `--base-model` fine-tunes another model instead, such as [FacebookAI/xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large) (MIT), and `--learning-rate` sets the peak learning rate (2e-5 by default). `--grad-accumulation 4` runs each batch of 32 as four micro-batches with one optimizer step, which xlm-roberta-large needs to stay within 12 GB of GPU memory. `--seed`, `--without-elner`, `--without-synthetic` and `--train-fraction` change the seed, drop the elNER sentences or the synthetic ones with the forms and passages, and train on a seeded share of the records; each epoch's numbers go to `epochs.json` in the output folder.

## Training

It needs a CUDA GPU. The default PyPI torch wheel on Windows is CPU-only, so install the CUDA build first:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -e ".[tagger,eval]"
.\.venv\Scripts\python.exe eval/download_ner.py
.\.venv\Scripts\python.exe eval/make_synthetic.py --seed 11 --split train --count 2000 --out data/synthetic_train.jsonl
.\.venv\Scripts\python.exe train/download_form_words.py
.\.venv\Scripts\python.exe train/make_forms.py
.\.venv\Scripts\python.exe eval/download_diavgeia.py --set train/diavgeia_passages.json --out data/diavgeia_train
.\.venv\Scripts\python.exe train/make_passages.py
.\.venv\Scripts\python.exe train/train_tagger.py --base-model FacebookAI/xlm-roberta-large --grad-accumulation 4 --learning-rate 1e-5 --caps-share 0.25 --seed 3 --out C:\Users\you\weights\xlmr-person
```

The forms are made-up signatures, labelled fields, tables, address lines, company names and digital signature stamps, because decisions are full of those and the other training text is all sentences. Only people's names are labelled, so the tagger learns that a job title, a field label or the ΟΕ of a company isn't one. `train/download_form_words.py` gets the job titles, organisations, goods and places in them from Diavgeia and ESCO, and `train/make_forms.py` uses half of each list, so the other half can test the tagger on entries it hasn't seen.

Made-up forms don't have the broken lines, spacing and layouts that `pdftotext` gives on a real decision, so the tagger also trains on 568 passages from 187 Diavgeia decisions. `train/diavgeia_passages.json` holds their ADA codes and versions and the positions of the passages and of the names in them, with no text. `train/make_passages.py` puts made-up names in place of the real ones, in the same capitals, initials and mostly the same gender and case, and redraws phones, long numbers, ADA codes and the names in e-mail addresses. Each passage with names is used four times, with other names each time.

For example, `.\.venv\Scripts\python.exe train/train_tagger.py --out C:\Users\you\weights\wikiann-only --without-elner --without-synthetic --train-fraction 0.5 --seed 1` trains on half of WikiANN with seed 1.

The weights stay outside the repo. For the model behind the scores in this repo, download the [published tagger](https://huggingface.co/elajeff/greek-pii-redactor-ner) and pass its folder to `--model-dir` of the eval scripts, the CLI and the proxy. Training on a GPU isn't exactly repeatable, so running the command above again gives a slightly different model.

The published model comes from that command, run before these changes:

- the tagger learns places and organisations too, not only names
- the scored and saved weights are a moving average
- each micro-batch is weighted by its labelled tokens, where before each counted the same
- the synthetic landlines have real area codes
- most WikiANN and elNER sentences have normal spacing around punctuation
- the tagger trains on made-up forms and tables too
- it also trains on passages from real decisions, with made-up names

## Base or large

I trained three seeds each of xlm-roberta-base (learning rate 3e-5, the best of four tried) and xlm-roberta-large (1e-5, the better of two), all before the changes listed under [Training](#training). Mean validation F1, over the WikiANN and elNER validation splits, was 0.930 for base and 0.951 for large, and every large seed scored above every base seed. Large costs size and speed: 2.1 GB against 1.1 GB, and in one CPU run on the 2000 WikiANN test sentences 172 s against 53 s (seed 3 of each). The published model is large with seed 3, the seed with the highest score, trained again with `--caps-share 0.25` so that it leaks fewer names written in capitals (see [the leak counts](evaluation.md#leaks)).

## What the synthetic sentences add

`python eval/tagger_errors.py --model-dir <seed 1> <seed 2> <seed 3>`, once for taggers trained with `train/train_tagger.py --without-elner --lowercase-share 0 --seed N` and once for `--without-elner --without-synthetic --lowercase-share 0 --seed N`. They were trained before those changes too. Mean over the three seeds, standard deviation in brackets. The probes edit the Greek names in the synthetic test file: lowercase the name, keep only the surname of a two-word name, or drop the article before it.

| | WikiANN + synthetic | WikiANN only |
| --- | --- | --- |
| WikiANN F1 | 0.919 (0.004) | 0.918 (0.003) |
| Recall, lowercased name | 0.782 (0.045) | 0.372 (0.027) |
| Recall, surname alone | 0.963 (0.038) | 0.540 (0.086) |
| Recall, no article | 1.000 (0.000) | 0.829 (0.021) |

The synthetic sentences don't change the WikiANN score and teach the tagger lowercase names and surnames on their own. The probes are edits of the generator's own sentences, so they likely favour the tagger trained on the generator's sentences.

`eval/tagger_errors.py` also prints the errors split into wrong boundary, missed and extra, with examples, and recall on names seen and not seen in each model's training data, and how many labelled names have characters the tagger did not cover. `eval/label_flags.py` lists WikiANN labels a trained tagger disagrees with, for checking by hand.

Within WikiANN and elNER, `download_ner.py` keeps exact sentence matches in the earliest split.
