"""Sends one chat request to a local Ollama server, for the eval scripts that ask a model."""

import json
import urllib.error
import urllib.request

# Stops a hung server from blocking the run forever.
REQUEST_TIMEOUT_SECONDS = 120


def ask_model(
    url: str,
    model: str,
    seed: int,
    instruction: str,
    message: str,
    context_tokens: int | None = None,
) -> str:
    """context_tokens is Ollama's num_ctx; without it Ollama uses its default (4096 on my machine)
    and refuses a longer request."""
    options = {"temperature": 0, "seed": seed}
    if context_tokens:
        options["num_ctx"] = context_tokens
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": message},
            ],
            "stream": False,
            "think": False,
            "options": options,
        }
    ).encode()
    request = urllib.request.Request(
        f"{url}/api/chat", body, {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return json.load(response)["message"]["content"]
    except urllib.error.HTTPError as error:
        # The body has the reason: a model that isn't pulled, or a request over num_ctx.
        raise SystemExit(
            f"Ollama at {url} returned HTTP {error.code}: {error.read().decode()}"
        ) from error
    except OSError as error:
        raise SystemExit(f"No reply from Ollama at {url}: {error}") from error
