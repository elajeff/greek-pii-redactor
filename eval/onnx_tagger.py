"""Scores the PERSON tagger on the CPU as PyTorch, as ONNX and as ONNX with int8 weights.

Exports --model-dir to ONNX in a temporary folder (over 2 GB, so the weights go into separate
files next to model.onnx), quantises its weights to int8 with ONNX Runtime's dynamic quantisation
into --out/model_int8.onnx, and scores all three on the Universal NER file and the WikiANN el
test sample evaluate.py uses, PERSON only, with the wall time of each row. Everything runs on the
CPU.

Setup: pip install -e ".[eval,tagger]" and download the weights with
    hf download elajeff/greek-pii-redactor-ner --local-dir <weights dir outside the repo>
Run:
    python eval/onnx_tagger.py --model-dir <weights dir> --out <folder outside the repo>

Data (in --data-dir, default data/), created by:
    python eval/download_ner.py
"""

import argparse
import tempfile
from pathlib import Path

import torch
from evaluate import TABLE_HEADER, run_detectors, sample_records
from onnxruntime import InferenceSession
from onnxruntime.quantization import QuantType, quantize_dynamic
from records import MODEL_DIR_HELP, UNER_ALL, WIKIANN_TEST, load_records, require_model_dir
from transformers import AutoModelForTokenClassification, AutoTokenizer, PreTrainedTokenizerFast

from greek_pii_redactor.rules import Span, whole_words
from greek_pii_redactor.tagger import (
    MAX_LENGTH,
    WINDOW_BATCH_SIZE,
    WINDOW_OVERLAP,
    decode_spans,
    tag_texts,
)

INPUT_NAMES = ["input_ids", "attention_mask"]
# Batch size and sentence length change from call to call.
DYNAMIC_AXES = {name: {0: "batch", 1: "tokens"} for name in [*INPUT_NAMES, "logits"]}


def tag_with_onnx(
    session: InferenceSession, tokenizer: PreTrainedTokenizerFast, text: str
) -> list[Span]:
    """tag_texts for one text, with an ONNX Runtime session in place of the PyTorch model."""
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        stride=WINDOW_OVERLAP,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="np",
    )
    offsets = encoded.pop("offset_mapping").tolist()
    encoded.pop("overflow_to_sample_mapping")
    spans: list[Span] = []
    for first in range(0, len(offsets), WINDOW_BATCH_SIZE):
        window_slice = slice(first, first + WINDOW_BATCH_SIZE)
        (logits,) = session.run(None, {name: encoded[name][window_slice] for name in INPUT_NAMES})
        for window_offsets, window_labels in zip(
            offsets[window_slice], logits.argmax(axis=-1).tolist(), strict=True
        ):
            spans += decode_spans(window_offsets, window_labels)
    return whole_words(text, spans)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, required=True, help=MODEL_DIR_HELP)
    parser.add_argument("--out", type=Path, required=True, help="folder for model_int8.onnx")
    args = parser.parse_args()
    require_model_dir(args.model_dir)
    datasets = [
        (file_name, load_records(args.data_dir, file_name, command))
        for file_name, command in (UNER_ALL, WIKIANN_TEST)
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    int8_path = args.out / "model_int8.onnx"
    with tempfile.TemporaryDirectory() as export_dir:
        fp32_path = Path(export_dir) / "model.onnx"
        example = tokenizer(["Καλημέρα."], return_tensors="pt")
        torch.onnx.export(
            model,
            tuple(example[name] for name in INPUT_NAMES),
            str(fp32_path),  # with a Path it refuses a model over 2 GB
            input_names=INPUT_NAMES,
            output_names=["logits"],
            dynamic_axes=DYNAMIC_AXES,
            dynamo=False,  # the default exporter needs onnxscript
        )
        quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
        fp32_bytes = sum(path.stat().st_size for path in Path(export_dir).iterdir())
        print(
            f"ONNX fp32 {fp32_bytes / 1e6:.0f} MB, "
            f"{int8_path} {int8_path.stat().st_size / 1e6:.0f} MB"
        )
        fp32_session = InferenceSession(fp32_path)
        int8_session = InferenceSession(int8_path)
        detectors = {
            "PyTorch": lambda text: tag_texts(model, tokenizer, [text])[0],
            "ONNX fp32": lambda text: tag_with_onnx(fp32_session, tokenizer, text),
            "ONNX int8": lambda text: tag_with_onnx(int8_session, tokenizer, text),
        }
        for file_name, records in datasets:
            records = sample_records(file_name, records)
            print(TABLE_HEADER)
            _, seconds = run_detectors(detectors, records, ("PERSON",))
            times = ", ".join(f"{name} {s:.1f}" for name, s in seconds.items())
            print(f"Wall time in seconds, single run on this machine, not a benchmark: {times}")


if __name__ == "__main__":
    main()
