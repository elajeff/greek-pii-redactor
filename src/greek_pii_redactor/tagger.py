"""PERSON tagger: a fine-tuned XLM-R token classifier (see train/train_tagger.py).

Runs the PyTorch weights, or their 8-bit ONNX export (see eval/onnx_tagger.py), which needs no
torch. torch and onnxruntime are imported where they are used: an install may have only one of them.
"""

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

from greek_pii_redactor import ONNX_FILE
from greek_pii_redactor.rules import Span, whole_words

# A model may have more labels after these (places, organisations). They count as not a name.
LABELS = ("O", "B-PERSON", "I-PERSON")
OUTSIDE, BEGIN, INSIDE = range(len(LABELS))
# Picked on 260 Diavgeia decisions I read by hand. A higher one misses more names, a lower one
# hides more words that aren't names.
NAME_CUTOFF = 0.5
WORD = re.compile(r"[^\W\d_]+")
# The longest input xlm-roberta takes, special tokens included.
WINDOW_LENGTH = 512
# A longer text is cut into windows that share this many tokens, so a token near the edge of one
# window has more text around it in the next. Truncating instead would silently drop the names
# after the cut.
WINDOW_OVERLAP = 128
# A long text has many windows; running them all at once ran out of 12 GB on a 1 MB text.
# 16 windows of 512 tokens add about 0.4 GB to xlm-roberta-large's 2.2 GB.
WINDOW_BATCH_SIZE = 16


def decode_spans(offsets: list[tuple[int, int]], labels: list[int]) -> list[Span]:
    """Turns token labels into character spans, from the first token's start to the last's end."""
    spans: list[Span] = []
    start = end = None
    for (token_start, token_end), label in zip(offsets, labels, strict=True):
        if token_start == token_end:  # special or padding token
            continue
        # An I with no open span still starts one: missing a name leaks it, an extra one does not.
        if label == BEGIN or (label == INSIDE and start is None):
            if start is not None:
                spans.append(Span(start, end, "PERSON"))
            start, end = token_start, token_end
        elif label == INSIDE:
            end = token_end
        elif start is not None:
            spans.append(Span(start, end, "PERSON"))
            start = end = None
    if start is not None:
        spans.append(Span(start, end, "PERSON"))
    return spans


def label_pieces(text: str, sums: dict[tuple[int, int], np.ndarray]) -> list[int]:
    """One label per piece, in the order of sums. The pieces of a word are judged together, on
    their name probability averaged over the word's letters."""
    share = np.zeros(len(text))
    for (start, end), summed in sums.items():
        share[start:end] = summed[[BEGIN, INSIDE]].sum() / summed.sum()
    for word in WORD.finditer(text):
        share[word.start() : word.end()] = share[word.start() : word.end()].mean()
    labels = []
    for (start, end), summed in sums.items():
        if share[start:end].max() <= NAME_CUTOFF:
            labels.append(OUTSIDE)
        else:
            labels.append(BEGIN if summed[BEGIN] >= summed[INSIDE] else INSIDE)
    return labels


def tag_windows(
    tokenizer: PreTrainedTokenizerFast,
    texts: list[str],
    score_windows: Callable[[dict], np.ndarray],
) -> list[list[Span]]:
    """score_windows takes a batch of tokenized windows and returns their logits, shaped (windows,
    tokens, labels). A token in two windows counts once, with both windows' probabilities."""
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=WINDOW_LENGTH,
        stride=WINDOW_OVERLAP,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="np",
    )
    offsets = encoded.pop("offset_mapping").tolist()
    text_indices = encoded.pop("overflow_to_sample_mapping").tolist()
    # Per text, each token's character offsets and its probabilities summed over the windows.
    token_sums: list[dict[tuple[int, int], np.ndarray]] = [{} for _ in texts]
    for first in range(0, len(text_indices), WINDOW_BATCH_SIZE):
        window_slice = slice(first, first + WINDOW_BATCH_SIZE)
        # numpy 1 makes int32 arrays on Windows, and the ONNX model only takes int64.
        batch = {name: array[window_slice].astype("int64") for name, array in encoded.items()}
        logits = score_windows(batch)
        # Softmax. Taking the max off first keeps exp from overflowing.
        exponentials = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)
        for text_index, window_offsets, window_probabilities in zip(
            text_indices[window_slice], offsets[window_slice], probabilities, strict=True
        ):
            sums = token_sums[text_index]
            for (start, end), token_probabilities in zip(
                window_offsets, window_probabilities, strict=True
            ):
                if start != end:  # not a special or padding token
                    sums[start, end] = sums.get((start, end), 0) + token_probabilities

    found = []
    for text, sums in zip(texts, token_sums, strict=True):
        labels = label_pieces(text, sums)
        # A later piece labelled B splits a word into two spans, and a piece that reaches into a
        # second word can end a span inside it. whole_words widens and joins these.
        found.append(whole_words(text, decode_spans(list(sums), labels)))
    return found


def tag_texts(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast, texts: list[str]
) -> list[list[Span]]:
    import torch

    def score_windows(batch: dict) -> np.ndarray:
        tensors = {name: torch.from_numpy(array).to(model.device) for name, array in batch.items()}
        with torch.no_grad():
            return model(**tensors).logits.cpu().numpy()

    return tag_windows(tokenizer, texts, score_windows)


def load_onnx_tagger(
    onnx_path: Path, tokenizer: PreTrainedTokenizerFast
) -> Callable[[str], list[Span]]:
    from onnxruntime import InferenceSession

    session = InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    def score_windows(batch: dict) -> np.ndarray:
        (logits,) = session.run(None, batch)
        return logits

    def tag(text: str) -> list[Span]:
        return tag_windows(tokenizer, [text], score_windows)[0]

    return tag


def load_tagger(model_dir: Path) -> Callable[[str], list[Span]]:
    """A folder with ONNX_FILE runs on ONNX Runtime; any other is loaded as PyTorch weights."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    onnx_path = model_dir / ONNX_FILE
    if onnx_path.is_file():
        return load_onnx_tagger(onnx_path, tokenizer)

    import torch

    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def tag(text: str) -> list[Span]:
        return tag_texts(model, tokenizer, [text])[0]

    return tag
