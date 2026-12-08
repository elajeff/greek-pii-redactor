"""PERSON tagger: a fine-tuned XLM-R token classifier (see train/train_tagger.py).

Runs the PyTorch weights, or their 8-bit ONNX export (see eval/onnx_tagger.py), which needs no
torch. torch and onnxruntime are imported where they are used: an install may have only one of them.
"""

from collections.abc import Callable
from pathlib import Path

from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

from greek_pii_redactor import ONNX_FILE
from greek_pii_redactor.rules import Span, whole_words

LABELS = ("O", "B-PERSON", "I-PERSON")
OUTSIDE, BEGIN, INSIDE = range(len(LABELS))
# 99% of WikiANN el train sentences are 60 tokens or fewer; 128 leaves room for longer ones.
MAX_LENGTH = 128
# A longer text is cut into windows that share this many tokens, so a name cut at the edge of one
# window is whole in the next. Truncating instead would silently drop the names after the cut.
WINDOW_OVERLAP = 32
# A long text has many windows; running them all at once ran out of 12 GB on a 1 MB text.
# 64 windows of 128 tokens add about 0.4 GB to xlm-roberta-large's 2.2 GB.
WINDOW_BATCH_SIZE = 64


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


def tag_windows(
    tokenizer: PreTrainedTokenizerFast,
    texts: list[str],
    label_windows: Callable[[dict], list[list[int]]],
) -> list[list[Span]]:
    """label_windows takes a batch of tokenized windows and returns a label for each token."""
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LENGTH,
        stride=WINDOW_OVERLAP,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="np",
    )
    offsets = encoded.pop("offset_mapping").tolist()
    text_indices = encoded.pop("overflow_to_sample_mapping").tolist()
    labels: list[list[int]] = []
    for first in range(0, len(text_indices), WINDOW_BATCH_SIZE):
        window_slice = slice(first, first + WINDOW_BATCH_SIZE)
        # numpy 1 makes int32 arrays on Windows, and the ONNX model only takes int64.
        batch = {name: array[window_slice].astype("int64") for name, array in encoded.items()}
        labels += label_windows(batch)

    found: list[list[Span]] = [[] for _ in texts]
    for text_index, window_offsets, window_labels in zip(
        text_indices, offsets, labels, strict=True
    ):
        found[text_index] += decode_spans(window_offsets, window_labels)

    # Labels are per token, so a span can stop inside a word. The merge also joins a name seen in
    # two windows, or cut in one and whole in the other.
    return [whole_words(text, spans) for text, spans in zip(texts, found, strict=True)]


def tag_texts(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast, texts: list[str]
) -> list[list[Span]]:
    import torch

    def label_windows(batch: dict) -> list[list[int]]:
        tensors = {name: torch.from_numpy(array).to(model.device) for name, array in batch.items()}
        with torch.no_grad():
            return model(**tensors).logits.argmax(dim=-1).tolist()

    return tag_windows(tokenizer, texts, label_windows)


def load_onnx_tagger(
    onnx_path: Path, tokenizer: PreTrainedTokenizerFast
) -> Callable[[str], list[Span]]:
    from onnxruntime import InferenceSession

    session = InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    def label_windows(batch: dict) -> list[list[int]]:
        (logits,) = session.run(None, batch)
        return logits.argmax(axis=-1).tolist()

    def tag(text: str) -> list[Span]:
        return tag_windows(tokenizer, [text], label_windows)[0]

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
