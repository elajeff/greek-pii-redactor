"""Fine-tunes XLM-R to tag PERSON spans, along with places and organisations (labels O, B-PERSON,
I-PERSON, B-LOC, I-LOC, B-ORG, I-ORG).

Base model: FacebookAI/xlm-roberta-base unless --base-model names another, such as
FacebookAI/xlm-roberta-large. Both are MIT licensed (stated on their Hugging Face model pages).
Training data: WikiANN el train, elNER train (Greek news), data/synthetic_train.jsonl, the made-up
forms of make_forms.py and the passages of make_passages.py, real decisions with made-up names. The
last three don't say what is a place or organisation, so their tokens outside a name are only
trained as "not a person". The ID spans of the synthetic sentences (AFM, AMKA, IBAN, PHONE, EMAIL)
are among those: the rules find IDs. Each epoch gets an exact character-span F1 for names on
WikiANN el validation and on elNER validation, and the mean of the two picks the epoch, so both
count the same although WikiANN has about four times the sentences. With --without-elner, WikiANN
validation alone picks it. Training stops after PATIENCE epochs without a gain. Needs a CUDA GPU.

WikiANN and elNER put spaces around punctuation marks, so spacing.py takes them out in
NATURAL_SPACING_SHARE of their sentences. That includes validation, so its F1 can't be compared
with F1 on the files as they are.

The weights that are scored and saved are an exponential moving average of the training weights
over the steps. Training itself goes on from the plain weights.

Each epoch a fresh seeded share of the training sentences (--lowercase-share, 0 turns it off) is
lowercased with the same spans, so the tagger also sees names without capital letters.
--caps-share writes another share in capitals without accents (off by default). A sentence is used
in one of the three forms per epoch. Validation stays cased.

--learning-rate sets the peak learning rate. --grad-accumulation N splits each batch into
micro-batches of BATCH_SIZE / N with one optimizer step per batch, so the step count and the
learning-rate schedule stay the same; xlm-roberta-large needs 4 to stay within 12 GB of GPU memory.

--without-elner leaves out elNER, --without-synthetic the synthetic sentences, forms and passages.
--train-fraction uses a seeded sample of the training records (for a learning curve) and --seed
seeds Python's and torch's random generators. --leave-out-fold K (0 to 4, with --without-elner and
--without-synthetic) leaves one fifth of the WikiANN training records out, to score them with a
model that never saw them. Each epoch's numbers go to epochs.json in --out.

Setup: pip install -e ".[tagger]". A missing data file prints the command that creates it.
Run (the weights directory must be outside the repo, nothing from it is committed):
    python train/train_tagger.py --out C:/Users/me/greek-pii-redactor-weights/xlmr-person
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
from spacing import natural_spacing
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizerFast,
    get_linear_schedule_with_warmup,
)

from greek_pii_redactor.inflect import strip_accents
from greek_pii_redactor.rules import Span
from greek_pii_redactor.tagger import (
    BEGIN,
    INSIDE,
    LABELS,
    ONNX_FILE,
    OUTSIDE,
    decode_spans,
    tag_texts,
)

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
from records import (
    ELNER_VALIDATION,
    FOLDS,
    MAX_LENGTH,
    WIKIANN_VALIDATION,
    load_records,
    person_spans,
    training_records,
)

DEFAULT_BASE_MODEL = "FacebookAI/xlm-roberta-base"
DEFAULT_SEED = 42
DEFAULT_LOWERCASE_SHARE = 0.25  # most sentences stay cased, like most real text
NATURAL_SPACING_SHARE = 0.75  # the rest keep their spaces, so the tagger still reads those
# Its own generator, apart from --seed, so runs on all the records respace the same sentences.
SPACING_SEED = 31
IGNORE = -100  # label id that the loss skips (special tokens)
# The first three are tagger.LABELS. decode_spans ends a name at any of the other four.
TAGS = (*LABELS, "B-LOC", "I-LOC", "B-ORG", "I-ORG")
# Label id of a token that is some label other than B-PERSON and I-PERSON, but not known which.
NOT_PERSON = -1
NOT_PERSON_IDS = [index for index in range(len(TAGS)) if index not in (BEGIN, INSIDE)]
# base fits in 12 GB at this length with bf16; large spills into shared system memory unless
# --grad-accumulation 4 splits each batch.
BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 2e-5  # a common starting value for fine-tuning an encoder like this
# The linear schedule needs a fixed number of steps; patience can stop training before this.
MAX_EPOCHS = 15
PATIENCE = 2  # epochs without a validation F1 gain over the best so far before training stops
WARMUP_FRACTION = 0.1  # the first tenth of the steps ramp the rate up, then it decays linearly
MAX_GRAD_NORM = 1.0  # clips rare exploding gradients
EMA_EVERY = 10  # steps between updates of the average, so most steps copy nothing to the CPU
# After n updates the average keeps n / (n + EMA_LAG) of itself. So it leans on about the last
# ninth of the steps so far, and the untrained weights it starts from fade fast.
EMA_LAG = 9
EVAL_BATCH_SIZE = 64  # no gradients are stored, so a larger batch than in training is fine


def fraction(text: str) -> float:
    try:
        share = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0 < share <= 1:
        raise argparse.ArgumentTypeError(f"{text} is outside (0, 1]")
    return share


def respace(records: list[dict], rng: random.Random) -> list[dict]:
    """natural_spacing on NATURAL_SPACING_SHARE of the records that have places and organisations.
    The synthetic sentences, forms and passages don't, and have their own spacing."""
    return [
        natural_spacing(record, rng)
        if "places_and_organisations" in record and rng.random() < NATURAL_SPACING_SHARE
        else record
        for record in records
    ]


def label_tokens(offsets: list[tuple[int, int]], spans: set[Span]) -> list[int]:
    """B for the first token overlapping a gold span, I for the other overlapping tokens."""
    labels = []
    opened: set[Span] = set()
    for token_start, token_end in offsets:
        if token_start == token_end:
            labels.append(IGNORE)
            continue
        label = OUTSIDE
        for span in spans:
            if token_start < span.end and span.start < token_end:
                label = INSIDE if span in opened else BEGIN
                opened.add(span)
                break
        labels.append(label)
    return labels


def all_labels(offsets: list[tuple[int, int]], record: dict) -> list[int]:
    """Labels for names, places and organisations. A name wins a token it shares with another."""
    labels = label_tokens(offsets, person_spans(record))
    if "places_and_organisations" not in record:
        return [NOT_PERSON if label == OUTSIDE else label for label in labels]
    for kind in ("LOC", "ORG"):
        spans = {Span(*span) for span in record["places_and_organisations"] if span[2] == kind}
        begin = TAGS.index(f"B-{kind}")
        for index, label in enumerate(label_tokens(offsets, spans)):
            if labels[index] == OUTSIDE and label in (BEGIN, INSIDE):
                labels[index] = begin + label - BEGIN  # the I tag follows its B tag
    return labels


def token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Summed over the labelled tokens. A NOT_PERSON token costs
    -log(1 - P(B-PERSON) - P(I-PERSON))."""
    log_probabilities = logits.float().log_softmax(-1)
    exact = labels >= 0
    picked = log_probabilities[exact].gather(1, labels[exact][:, None])
    not_person = log_probabilities[labels == NOT_PERSON][:, NOT_PERSON_IDS].logsumexp(-1)
    return -(picked.sum() + not_person.sum())


def tokenize(tokenizer: PreTrainedTokenizerFast, records: list[dict]) -> BatchEncoding:
    """Token ids and character offsets per record, cut at MAX_LENGTH tokens."""
    return tokenizer(
        [record["text"] for record in records],
        truncation=True,
        max_length=MAX_LENGTH,
        return_offsets_mapping=True,
    )


def encode(records: list[dict], encoded: BatchEncoding) -> list[tuple[list[int], list[int]]]:
    """(token ids, labels) per record."""
    return [
        (ids, all_labels(offsets, record))
        for ids, offsets, record in zip(
            encoded["input_ids"], encoded["offset_mapping"], records, strict=True
        )
    ]


def print_unreproducible_share(name: str, records: list[dict], encoded: BatchEncoding) -> None:
    """Gold spans that labelling tokens and decoding them does not give back exactly."""
    total = lost = cut = 0
    for record, offsets in zip(records, encoded["offset_mapping"], strict=True):
        gold = person_spans(record)
        rebuilt = set(decode_spans(offsets, label_tokens(offsets, gold)))
        total += len(gold)
        lost += len(gold - rebuilt)
        cut += any(span.end > offsets[-2][1] for span in gold)  # past the last real token
    print(
        f"{name}: {lost} of {total} gold spans ({lost / total:.2%}) cannot be rebuilt exactly "
        f"from token boundaries; {cut} sentences have a name past the {MAX_LENGTH}-token cut"
    )


def make_batch(
    examples: list[tuple[list[int], list[int]]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    longest = max(len(ids) for ids, _ in examples)
    input_ids = torch.full((len(examples), longest), pad_token_id)
    labels = torch.full((len(examples), longest), IGNORE)
    attention_mask = torch.zeros((len(examples), longest), dtype=torch.long)
    for row, (ids, tags) in enumerate(examples):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        labels[row, : len(tags)] = torch.tensor(tags)
        attention_mask[row, : len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def score(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast, records: list[dict]
) -> tuple[float, ...]:
    """Exact character-span precision, recall and F1, decoded the way inference does."""
    model.eval()
    true_pos = false_pos = false_neg = 0
    for first in range(0, len(records), EVAL_BATCH_SIZE):
        chunk = records[first : first + EVAL_BATCH_SIZE]
        predictions = tag_texts(model, tokenizer, [record["text"] for record in chunk])
        for record, predicted in zip(chunk, predictions, strict=True):
            gold = person_spans(record)
            true_pos += len(gold & set(predicted))
            false_pos += len(set(predicted) - gold)
            false_neg += len(gold - set(predicted))
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="directory for the weights")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face id of the model to fine-tune"
    )
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--grad-accumulation",
        type=int,
        choices=(1, 2, 4, 8),
        default=1,
        help=f"micro-batches per batch of {BATCH_SIZE}, to fit a larger model in GPU memory",
    )
    parser.add_argument(
        "--without-elner", action="store_true", help="leave out elNER train and validation"
    )
    parser.add_argument(
        "--without-synthetic",
        action="store_true",
        help="leave out the synthetic sentences, the forms and the passages",
    )
    parser.add_argument(
        "--train-fraction",
        type=fraction,
        default=1.0,
        help="share of the training records to use, in (0, 1]",
    )
    parser.add_argument(
        "--lowercase-share",
        type=float,
        default=DEFAULT_LOWERCASE_SHARE,
        help="share of the training sentences lowercased each epoch, in [0, 1]",
    )
    parser.add_argument(
        "--caps-share",
        type=float,
        default=0.0,
        help="share of the training sentences in capitals without accents each epoch, in [0, 1]",
    )
    parser.add_argument(
        "--leave-out-fold",
        type=int,
        choices=range(FOLDS),
        help="leave this fold of the WikiANN training records out of training",
    )
    args = parser.parse_args()
    if args.leave_out_fold is not None and not (args.without_elner and args.without_synthetic):
        parser.error("--leave-out-fold needs --without-elner and --without-synthetic")
    if args.leave_out_fold is not None and args.train_fraction < 1.0:
        parser.error("--leave-out-fold cannot be combined with --train-fraction")
    if not 0 <= args.lowercase_share <= 1:
        parser.error(f"--lowercase-share {args.lowercase_share} is outside [0, 1]")
    if not 0 <= args.caps_share <= 1:
        parser.error(f"--caps-share {args.caps_share} is outside [0, 1]")
    if args.lowercase_share + args.caps_share > 1:
        parser.error(
            f"--lowercase-share {args.lowercase_share} and --caps-share {args.caps_share} add up "
            "to more than 1"
        )
    # load_tagger prefers ONNX_FILE, so the old int8 model would be served instead of this one.
    if (args.out / ONNX_FILE).is_file():
        parser.error(f"{args.out} already holds {ONNX_FILE}; train into a folder without it")

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Training on the CPU is not supported.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_records = training_records(
        args.data_dir,
        seed=args.seed,
        without_elner=args.without_elner,
        without_synthetic=args.without_synthetic,
        train_fraction=args.train_fraction,
        leave_out_fold=args.leave_out_fold,
    )
    print(f"{len(train_records)} training records")
    wikiann_validation = load_records(args.data_dir, *WIKIANN_VALIDATION)
    elner_validation = [] if args.without_elner else load_records(args.data_dir, *ELNER_VALIDATION)
    # One generator for all three, so this order decides which sentences are respaced.
    spacing_rng = random.Random(SPACING_SEED)
    train_records = respace(train_records, spacing_rng)
    wikiann_validation = respace(wikiann_validation, spacing_rng)
    elner_validation = respace(elner_validation, spacing_rng)
    # str.lower() turns İ into two characters, which would shift the span offsets after it, so
    # those sentences stay cased.
    lowercased_records = [
        {**record, "text": record["text"].lower()}
        if len(record["text"].lower()) == len(record["text"])
        else record
        for record in train_records
    ]
    # Separate combining marks (mostly accents) drop out and ß becomes SS, which would shift the
    # spans too, so those sentences stay cased.
    capitals_records = [
        {**record, "text": strip_accents(record["text"]).upper()}
        if len(strip_accents(record["text"]).upper()) == len(record["text"])
        else record
        for record in train_records
    ]
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    train_encoded = tokenize(tokenizer, train_records)
    lowercased_encoded = tokenize(tokenizer, lowercased_records)
    capitals_encoded = tokenize(tokenizer, capitals_records)
    print_unreproducible_share("train", train_records, train_encoded)
    print_unreproducible_share("lowercased train", lowercased_records, lowercased_encoded)
    print_unreproducible_share("capitals train", capitals_records, capitals_encoded)
    print_unreproducible_share(
        "WikiANN validation", wikiann_validation, tokenize(tokenizer, wikiann_validation)
    )
    if elner_validation:
        print_unreproducible_share(
            "elNER validation", elner_validation, tokenize(tokenizer, elner_validation)
        )

    examples = encode(train_records, train_encoded)
    lowercased_examples = encode(lowercased_records, lowercased_encoded)
    capitals_examples = encode(capitals_records, capitals_encoded)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, num_labels=len(TAGS), id2label=dict(enumerate(TAGS))
    ).to("cuda")
    # fused peaks lower in GPU memory than the default foreach version and runs faster.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, fused=True)
    micro_size = BATCH_SIZE // args.grad_accumulation
    # Stopping early leaves the rate partly decayed, since the schedule runs to MAX_EPOCHS.
    total_steps = MAX_EPOCHS * math.ceil(len(examples) / BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(WARMUP_FRACTION * total_steps), total_steps
    )

    args.out.mkdir(parents=True, exist_ok=True)
    # On the CPU: a second copy of xlm-roberta-large doesn't fit next to training in 12 GB.
    average = [weight.detach().cpu() for weight in model.parameters()]
    steps = 0
    epoch_log = []
    best_f1 = -1.0
    best_epoch = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        # Drawn again every epoch, so a sentence can be seen in each form over the epochs. One
        # draw per sentence picks the form, so --caps-share 0 draws the same epochs as
        # lowercasing alone.
        epoch_examples = []
        for cased, lowercased, capitals in zip(
            examples, lowercased_examples, capitals_examples, strict=True
        ):
            draw = random.random()
            if draw < args.lowercase_share:
                epoch_examples.append(lowercased)
            elif draw < args.lowercase_share + args.caps_share:
                epoch_examples.append(capitals)
            else:
                epoch_examples.append(cased)
        random.shuffle(epoch_examples)
        loss_sum = 0.0
        batches = 0
        for first in range(0, len(epoch_examples), BATCH_SIZE):
            step_examples = epoch_examples[first : first + BATCH_SIZE]
            # Gradients of the micro-batches add up. Dividing each micro-batch's summed loss by the
            # step's labelled tokens gives the mean over the whole step, as one batch of 32 would.
            step_tokens = sum(tag != IGNORE for _, tags in step_examples for tag in tags)
            for micro_first in range(0, len(step_examples), micro_size):
                batch = make_batch(
                    step_examples[micro_first : micro_first + micro_size], tokenizer.pad_token_id
                )
                batch = {name: tensor.to("cuda") for name, tensor in batch.items()}
                labels = batch.pop("labels")
                # bf16 is native on the RTX 5070, halves activation memory and needs no loss
                # scaling.
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**batch).logits
                loss = token_loss(logits, labels) / step_tokens
                loss.backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            batches += 1
            steps += 1
            if steps % EMA_EVERY == 0:
                updates = steps // EMA_EVERY
                keep = updates / (updates + EMA_LAG)
                for averaged, weight in zip(average, model.parameters(), strict=True):
                    averaged.lerp_(weight.detach().cpu(), 1 - keep)

        # The averaged weights go into the model to be scored and saved.
        plain = [weight.detach().cpu() for weight in model.parameters()]
        with torch.no_grad():
            for weight, averaged in zip(model.parameters(), average, strict=True):
                weight.copy_(averaged)
        torch.cuda.empty_cache()  # the training batches' cache leaves too little for scoring
        precision, recall, f1 = score(model, tokenizer, wikiann_validation)
        epoch_numbers = {
            "epoch": epoch,
            "train_loss": loss_sum / batches,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        report = (
            f"epoch {epoch}: train loss {loss_sum / batches:.4f}, WikiANN validation "
            f"precision {precision:.3f} recall {recall:.3f} F1 {f1:.3f}"
        )
        selection_f1 = f1
        if elner_validation:
            elner_precision, elner_recall, elner_f1 = score(model, tokenizer, elner_validation)
            selection_f1 = (f1 + elner_f1) / 2
            epoch_numbers |= {
                "elner_precision": elner_precision,
                "elner_recall": elner_recall,
                "elner_f1": elner_f1,
                "mean_f1": selection_f1,
            }
            report += (
                f", elNER validation precision {elner_precision:.3f} recall {elner_recall:.3f} "
                f"F1 {elner_f1:.3f}, mean F1 {selection_f1:.3f}"
            )
        print(report)
        if selection_f1 > best_f1:
            best_f1 = selection_f1
            best_epoch = epoch
            model.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)
            print(f"saved epoch {epoch} to {args.out}")
        with torch.no_grad():
            for weight, before in zip(model.parameters(), plain, strict=True):
                weight.copy_(before)
        epoch_log.append(epoch_numbers)
        # Written every epoch so a crash keeps the epochs that ran.
        summary = {
            "seed": args.seed,
            "base_model": args.base_model,
            "learning_rate": args.learning_rate,
            "grad_accumulation": args.grad_accumulation,
            "without_elner": args.without_elner,
            "without_synthetic": args.without_synthetic,
            "train_fraction": args.train_fraction,
            "lowercase_share": args.lowercase_share,
            "caps_share": args.caps_share,
            "leave_out_fold": args.leave_out_fold,
            "train_records": len(train_records),
            "best_epoch": best_epoch,
            "epochs": epoch_log,
        }
        (args.out / "epochs.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if epoch - best_epoch >= PATIENCE:
            print(f"no gain in {PATIENCE} epochs, stopping")
            break


if __name__ == "__main__":
    main()
