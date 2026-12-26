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

I changed the scripts that make the forms and the passages a little after training the published model, so they write other names and forms of the same kinds than the ones it saw.

## Base or large

I trained three seeds each of xlm-roberta-base (learning rate 3e-5, the best of four tried) and xlm-roberta-large (1e-5, the better of two), all on WikiANN, elNER and synthetic sentences only, without the averaged weights, the normal spacing, the places and organisations, the forms or the passages. Mean validation F1, over the WikiANN and elNER validation splits, was 0.930 for base and 0.951 for large, and every large seed scored above every base seed. Large costs size and speed: 2.1 GB against 1.1 GB, and in one CPU run on the 2000 WikiANN test sentences 172 s against 53 s (seed 3 of each). The published model is large with seed 3, the seed with the highest score, trained once with everything under [Training](#training).

## Names that are also common words

Some Greek names are ordinary words too, like Φωτιά (fire) and Κλάδος (branch), and the published tagger misses them more often than other surnames. I tried to fix that by changing the training text. It worked on those names, but the new tagger also hid more words that aren't names, so I didn't publish it.

`train/common_names.json` lists 144 of these names. Wiktionary has each one as a name and as a noun or adjective, and in the training text it stands outside people's names at least 5 times, and at least twice as often as in them. That counts places too, like Σπάρτα. `train/swap_common_names.py` puts 68 of them into people's names in the training text, in the same case and gender, at most 20 times each and never more often than the word stands outside them. The other 76 are kept back. 54 of those are never a person's name in the training text, and the test uses the 48 of them that are surnames, to see if the tagger learns more than the words it was given.

```powershell
.\.venv\Scripts\python.exe eval/download_names.py
.\.venv\Scripts\python.exe train/swap_common_names.py --out data/common_names
.\.venv\Scripts\python.exe train/train_tagger.py --data-dir data/common_names --base-model FacebookAI/xlm-roberta-large --grad-accumulation 4 --learning-rate 1e-5 --caps-share 0.25 --seed 3 --out C:\Users\you\weights\common-names
.\.venv\Scripts\python.exe eval/download_diavgeia.py --set eval/common_names_set.json --out data/diavgeia_common_names
.\.venv\Scripts\python.exe eval/common_names.py --docs data/diavgeia_common_names/txt --model-dir C:\Users\you\weights\xlmr-person C:\Users\you\weights\common-names
```

`eval/common_names.py` takes 252 places in 225 newer decisions where a signer or payee from Diavgeia's own record is named, and puts a common-word surname and a plain one in the same place. Two of the 252 turned out to be a public body entered as the signer. It also counts how often the 144 words are hidden outside people's names in Universal NER, WikiANN test and elNER test, as written and in capitals. The other rows are `eval/evaluate.py` as written, on all of Universal NER and 2000 sentences each of the other two, and `eval/score_diavgeia.py` on the 50 decisions. I set the limits before training:

| | Published | Retrained | Limit |
| --- | --- | --- | --- |
| Kept-back surnames hidden (48) | 94.5% | 96.6% | a bigger gain than plain surnames, with the whole 95% interval above 0 |
| Plain surnames in the same places | 99.0% | 99.1% | |
| Swapped-in surnames hidden (59 of the 68 words) | 93.3% | 98.3% | |
| The 144 words hidden outside people's names | 9 of 3240 | 10 of 3240 | at most 0.5 points more |
| Names found, three public test sets | 2286 | 2285 | at least 2275 |
| Wrong hits there | 166 | 163 | at most 174 |
| Names hidden, 50 decisions | 338 of 342 | 339 of 342 | at least 336 |
| Hidden there without being a name | 16 | 29 | at most 18 |

The kept-back surnames gained 1.9 points more than the plain ones (95% interval over the words: 0.5 to 3.6). The last limit was about the names in the records of the newer decisions: both taggers hid the same ones. But 29 is over its limit, so the published tagger stays. None of the 29 contains one of the 144 words, and I trained once, so I can't say if the swaps caused them or if another run would differ as much anyway. The retrained tagger saw the forms and passages of the published one and another random draw of the swaps, so the commands above put the same words into other names.

## Company names hidden as people

On the 260 decisions I read by hand, the published tagger hides 4203 words of names and 63 that have nothing to do with one. 24 of the 63 stand near a company. In the made-up forms, 80 of 100 companies have a person in their name and an invented brand is always in Latin letters, so a Greek word before ΑΕ or ΟΕ is mostly a surname there. In the passages from real decisions, a name comes right before ΟΕ or ΕΕ in 12 of 27 places and before the other legal forms in 5 of 30.

I changed only the companies in the forms: a person in 70% of the partnerships and 30% of the others, invented Greek brands like ΜΑΛΟΔΟΜΗ, legal forms written out, and more forms with a company in them. Then I trained once with the command under [Training](#training). The retrained tagger hides 10 wrong words near a company instead of 24. In 103 places where a real decision has a company, it hides 20% of invented Greek names instead of 43%, but also fewer surnames, 71% instead of 77%. Wrong words elsewhere went from 39 to 54, so on its own it's no better. It's one run, and it saw another random draw of the forms and passages than the published tagger, so part of the difference can be chance.

Averaging the probabilities of the two taggers did better: 4210 words of names and 46 wrong ones on the 260 decisions. With a cutoff of 0.4 instead of 0.5 the average hid 82 wrong ones, over my limit of 50. At 0.5 it missed a different limit, also set before training. On the WikiANN and elNER validation sentences it leaves 150 of 4215 names fully visible, and the limit was the published tagger's 145. I ran the final test on the average anyway, with its limits unchanged:

| | Published | Average of both | Limit |
| --- | --- | --- | --- |
| Names in the records of 300 newer decisions | 421 of 426 | 423 of 426 | at least 421 |
| Words there that aren't names and that only this one hides | 67 | 70 | fewer than the published tagger |
| Names hidden, 50 decisions | 338 of 342 | 339 of 342 | at least 338 |
| Hidden there without being a name | 16 | 17 | at most 16 |
| Names found, three public test sets | 2286 | 2294 | at least 2281 |
| Wrong hits there | 166 | 150 | at most 166 |

Two limits are missed, so the published tagger stays. In the second row I judged the 150 words that only one of the two hides, without seeing which. One decision whose PDF text comes out in the wrong letters, like Φσηνηππία for Φωτοτυπία, has 53 of the average's 70 and 30 of the published tagger's 67. Without it the average has 17 and the published tagger 37, but I only split it that way after seeing the result. The average also runs two models on every text.

The changed forms and the averaging aren't in the repo, and neither are the 260 and the 300 decisions, so these numbers can't be rerun from it.

## What the synthetic sentences add

`python eval/tagger_errors.py --model-dir <seed 1> <seed 2> <seed 3>`, once for taggers trained with `train/train_tagger.py --without-elner --lowercase-share 0 --seed N` and once for `--without-elner --without-synthetic --lowercase-share 0 --seed N`. They were trained on the older data too. Mean over the three seeds, standard deviation in brackets. The probes edit the Greek names in the synthetic test file: lowercase the name, keep only the surname of a two-word name, or drop the article before it.

| | WikiANN + synthetic | WikiANN only |
| --- | --- | --- |
| WikiANN F1 | 0.919 (0.004) | 0.918 (0.003) |
| Recall, lowercased name | 0.782 (0.045) | 0.372 (0.027) |
| Recall, surname alone | 0.963 (0.038) | 0.540 (0.086) |
| Recall, no article | 1.000 (0.000) | 0.829 (0.021) |

The synthetic sentences don't change the WikiANN score and teach the tagger lowercase names and surnames on their own. The probes are edits of the generator's own sentences, so they likely favour the tagger trained on the generator's sentences.

`eval/tagger_errors.py` also prints the errors split into wrong boundary, missed and extra, with examples, and recall on names seen and not seen in each model's training data, and how many labelled names have characters the tagger did not cover. `eval/label_flags.py` lists WikiANN labels a trained tagger disagrees with, for checking by hand.

Within WikiANN and elNER, `download_ner.py` keeps exact sentence matches in the earliest split.
