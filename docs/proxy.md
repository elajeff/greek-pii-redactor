# Proxy and command line

## Proxy

`serve` runs a local server that speaks the OpenAI chat completions API. Point a client at it instead of the provider: it redacts every message, forwards the request to `--upstream`, and restores the reply.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[serve,tagger,names]"
.\.venv\Scripts\greek-pii-redactor.exe serve --upstream http://localhost:11434/v1 --model-dir C:\Users\you\weights\xlmr-person --names-dir C:\Users\you\weights\names
```

It listens on `http://127.0.0.1:8080/v1` and passes the `Authorization` header on to the upstream. It doesn't log requests or replies. Without `--model-dir` only IDs are replaced. With `--names-dir`, replies are restored with the name forms from `train/train_inflection.py`, as in the `restore` command below.

What it refuses with a 400, without forwarding anything:

- tools and function calls
- any request field outside `model`, `messages`, `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `seed`, `stop`, `n`, `presence_penalty`, `frequency_penalty`, `stream` and `stream_options`, or one of these with the wrong type
- anything in `stream_options` other than `include_usage` and `include_obfuscation`, each true or false
- message keys other than `role` and `content`, a role other than `system`, `developer`, `user` and `assistant`, a `content` that is null, and parts other than `{"type": "text", "text": ...}`
- a message that already contains a placeholder

A body over 2,000,000 bytes (`MAX_BODY_BYTES`) gets a 413 instead and isn't forwarded either.

Message text and `stop` strings are redacted. Text parts in the same message are joined without a separator and sent as one text part so names and IDs split between parts can be found. `model` is sent as it is.

In the reply, the message `content` is restored, whether it's a string or a list of parts; in a list only the `text` parts are. A `thinking` part (Mistral's reasoning trace), `refusal` and `reasoning_content` keep their placeholders.

With `"stream": true` the `content` of each chunk's `delta` is restored as it arrives. A placeholder can be split over several chunks, so text that may be the start of one is held back until more text for that choice settles it, or sent in the chunk with its `finish_reason`: `[PERS`, but also `PERSON_1`, which may still become `PERSON_12`. If the stream ends without a `finish_reason`, the text held back is dropped. Lines that aren't chat chunks, such as comments and `data: [DONE]`, are passed on as they are. If the upstream ignores `stream` and answers with plain JSON, so does the proxy.

If the upstream can't be reached it answers 502 with only the error type. If the upstream breaks in the middle of a stream, the 200 is already sent, so the last event is `data: {"error": {"message": "..."}}` with the same text, and there is no `data: [DONE]`. Requests are redacted one at a time, on a separate thread: a long message holds up the requests after it, but not the replies already coming back. `eval/latency.py` measures the time the proxy adds per request against an in-process fake upstream.

## Command line

Installing the package adds a `greek-pii-redactor` command. `redact` prints the file with placeholders and writes the mapping next to it, `restore` puts the originals back into a reply:

```powershell
.\.venv\Scripts\greek-pii-redactor.exe redact letter.txt --model-dir C:\Users\you\weights\xlmr-person > letter.redacted.txt
.\.venv\Scripts\greek-pii-redactor.exe restore reply.txt --mapping letter.txt.mapping.json --names-dir C:\Users\you\weights\names
```

`--model-dir` needs the `tagger` extra (torch, transformers). A folder with `model_int8.onnx`, the 8-bit ONNX copy of the tagger, with its tokenizer files and `config.json`, needs the `onnx` extra (ONNX Runtime, transformers) instead and runs on the CPU, with or without torch installed; `eval/onnx_tagger.py` writes such a folder to `--out`, and `hf download elajeff/greek-pii-redactor-ner-onnx --local-dir <folder>` downloads [the one I made](https://huggingface.co/elajeff/greek-pii-redactor-ner-onnx). Its scores next to the PyTorch model's are in [evaluation.md](evaluation.md#8-bit-onnx-on-the-cpu). Without `--model-dir` only IDs are replaced. `--names-dir` takes the name forms built by `train/train_inflection.py` and needs the `names` extra (scikit-learn); without it restore uses the rules in `inflect.py`. Its `models.joblib` is a pickle, which can run code when loaded, so only pass a names dir you built yourself. The mapping file holds the original personal data, so treat it like the original text.
