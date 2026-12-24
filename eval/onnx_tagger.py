"""Scores the PERSON tagger on the CPU as PyTorch, as ONNX and as ONNX with int8 weights.

Exports --model-dir to ONNX in a temporary folder (over 2 GB, so the weights go into separate
files next to model.onnx) and quantises its weights to int8 with ONNX Runtime's dynamic
quantisation, except those of FP32_NODE. --out gets model_int8.onnx, the tokenizer files and
config.json, so it can be passed to the package as --model-dir. All three models are scored on the
Universal NER file and the WikiANN el test sample evaluate.py uses, PERSON only, with the wall time
of each row. Everything runs on the CPU.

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
from onnxruntime.quantization import QuantType, quantize_dynamic
from records import MODEL_DIR_HELP, UNER_ALL, WIKIANN_TEST, load_records, require_model_dir
from transformers import AutoModelForTokenClassification, AutoTokenizer

from greek_pii_redactor.tagger import ONNX_FILE, load_onnx_tagger, load_tagger, tag_texts

INPUT_NAMES = ["input_ids", "attention_mask"]
# Batch size and sentence length change from call to call.
DYNAMIC_AXES = {name: {0: "batch", 1: "tokens"} for name in [*INPUT_NAMES, "logits"]}
# A few values going into this layer are far larger than the rest, in xlm-roberta-large and in the
# taggers trained from it. One 8-bit scale over all of them rounds the small ones away, and names
# get lost, so it stays 32-bit (13 MB more).
FP32_NODE = "/roberta/encoder/layer.15/output/dense/MatMul"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, required=True, help=MODEL_DIR_HELP)
    parser.add_argument("--out", type=Path, required=True, help="folder for the int8 model")
    args = parser.parse_args()
    require_model_dir(args.model_dir)
    datasets = [
        (file_name, load_records(args.data_dir, file_name, command))
        for file_name, command in (UNER_ALL, WIKIANN_TEST)
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    int8_path = args.out / ONNX_FILE
    tokenizer.save_pretrained(args.out)
    model.config.save_pretrained(args.out)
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
        # 7-bit weights: with 8, ONNX Runtime's int8 kernels can saturate on x86 CPUs without VNNI.
        # per_channel gives each column of a weight matrix its own scale.
        quantize_dynamic(
            fp32_path,
            int8_path,
            weight_type=QuantType.QInt8,
            reduce_range=True,
            per_channel=True,
            nodes_to_exclude=[FP32_NODE],
        )
        fp32_bytes = sum(path.stat().st_size for path in Path(export_dir).iterdir())
        print(
            f"ONNX fp32 {fp32_bytes / 1e6:.0f} MB, "
            f"{int8_path} {int8_path.stat().st_size / 1e6:.0f} MB"
        )
        detectors = {
            "PyTorch": lambda text: tag_texts(model, tokenizer, [text])[0],
            "ONNX fp32": load_onnx_tagger(fp32_path, tokenizer),
            "ONNX int8": load_tagger(args.out),
        }
        for file_name, records in datasets:
            records = sample_records(file_name, records)
            print(TABLE_HEADER)
            _, seconds = run_detectors(detectors, records, ("PERSON",))
            times = ", ".join(f"{name} {s:.1f}" for name, s in seconds.items())
            print(f"Wall time in seconds, single run on this machine, not a benchmark: {times}")


if __name__ == "__main__":
    main()
