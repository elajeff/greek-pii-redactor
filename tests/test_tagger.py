import numpy as np
import pytest

# CI's test jobs install only the dev extra; its tagger job runs this file.
pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from greek_pii_redactor.rules import Span
from greek_pii_redactor.tagger import WINDOW_LENGTH, WINDOW_OVERLAP, tag_windows

NAME_ID = 4
WINDOW_WORDS = WINDOW_LENGTH - 2  # one token per word, plus <s> and </s>
SECOND_WINDOW_START = WINDOW_WORDS - WINDOW_OVERLAP
EDGE = 10  # words this close to the end of a window count as near its edge
UNSURE_NAME = [0.0, 1.0, 0.0]  # logits in the order of tagger.LABELS
SURE_NOT_NAME = [5.0, 0.0, 0.0]


@pytest.fixture
def tokenizer() -> PreTrainedTokenizerFast:
    """One token per word, so a word's place in a window is known."""
    vocabulary = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "Νίκος": NAME_ID}
    words = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    words.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)]
    )
    return PreTrainedTokenizerFast(tokenizer_object=words, pad_token="<pad>")


def text_with_name_at(*positions: int) -> str:
    words = ["και"] * (2 * WINDOW_WORDS)
    for position in positions:
        words[position] = "Νίκος"
    return " ".join(words)


def test_the_surer_window_decides_a_word_two_windows_share(tokenizer):
    def unsure_name_near_an_edge(batch: dict) -> np.ndarray:
        ids = batch["input_ids"]
        logits = np.full((*ids.shape, 3), SURE_NOT_NAME)
        near_edge = np.zeros(ids.shape, dtype=bool)
        near_edge[:, :EDGE] = near_edge[:, -EDGE:] = True
        logits[(ids == NAME_ID) & near_edge] = UNSURE_NAME
        return logits

    # One name near the end of the first window, one near the start of the second.
    text = text_with_name_at(SECOND_WINDOW_START + 2, WINDOW_WORDS - 3)

    assert tag_windows(tokenizer, [text], unsure_name_near_an_edge) == [[]]


def test_finds_a_name_past_the_first_window(tokenizer):
    def every_name(batch: dict) -> np.ndarray:
        ids = batch["input_ids"]
        logits = np.full((*ids.shape, 3), SURE_NOT_NAME)
        logits[ids == NAME_ID] = UNSURE_NAME
        return logits

    text = text_with_name_at(WINDOW_WORDS + 100)
    start = text.index("Νίκος")

    assert tag_windows(tokenizer, [text], every_name) == [[Span(start, start + 5, "PERSON")]]


@pytest.mark.parametrize(
    ("name_pieces", "expected"),
    [
        (["δ"], []),  # one letter of six
        (["##απάν"], [Span(0, 6, "PERSON")]),  # four of six letters, one of three pieces
    ],
)
def test_a_word_is_judged_on_all_its_pieces(name_pieces, expected):
    vocabulary = {"<pad>": 0, "<unk>": 1, "δ": 2, "##απάν": 3, "##η": 4}
    pieces = Tokenizer(models.WordPiece(vocabulary, unk_token="<unk>"))
    pieces.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    splitting = PreTrainedTokenizerFast(tokenizer_object=pieces, pad_token="<pad>")

    def name_in_some_pieces(batch: dict) -> np.ndarray:
        ids = batch["input_ids"]
        logits = np.zeros((*ids.shape, 7))  # places and organisations after the person labels
        logits[..., 5] = 10.0  # B-ORG
        logits[np.isin(ids, [vocabulary[piece] for piece in name_pieces])] = [0, 10, 0, 0, 0, 0, 0]
        return logits

    assert tag_windows(splitting, ["δαπάνη"], name_in_some_pieces) == [expected]
