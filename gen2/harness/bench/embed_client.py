"""
Minimal Voyage AI embeddings client over raw HTTP (no SDK dependency).

Endpoint defaults to the Voyage AI API; override with AVS_EMBED_ENDPOINT to point at
another Voyage-compatible /v1/embeddings endpoint (for example an Atlas-hosted one).
Auth is `Authorization: Bearer $VOYAGE_API_KEY`.
"""
import json
import os
import time
import urllib.error
import urllib.request

ENDPOINT = os.environ.get("AVS_EMBED_ENDPOINT",
                          "https://api.voyageai.com/v1/embeddings")


def embed(texts, model, dims, dtype="float", api_key=None, input_type="document",
          max_retries=6, timeout=300):
    """Return (embeddings, total_tokens). Retries on 429 and transport errors."""
    key = api_key or os.environ.get("VOYAGE_API_KEY", "")
    if not key:
        raise RuntimeError("VOYAGE_API_KEY not set")
    body = json.dumps({"input": list(texts), "model": model,
                       "output_dimension": dims, "output_dtype": dtype,
                       "input_type": input_type, "truncation": True}).encode()
    for attempt in range(max_retries):
        req = urllib.request.Request(ENDPOINT, data=body, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read())
            return ([item["embedding"] for item in d["data"]],
                    (d.get("usage") or {}).get("total_tokens", 0))
        except urllib.error.HTTPError as e:
            detail = e.read()[:160]
            if e.code == 401:
                raise RuntimeError(
                    f"401 from {ENDPOINT}: {detail!r}. Check that VOYAGE_API_KEY "
                    "was issued for this endpoint.")
            wait = min(2 ** attempt * 5, 120) if e.code == 429 else min(2 ** attempt, 30)
            print(f"[embed] HTTP {e.code} retry in {wait}s "
                  f"({attempt + 1}/{max_retries}): {detail}", flush=True)
            time.sleep(wait)
        except Exception as e:
            wait = min(2 ** attempt, 30)
            print(f"[embed] {type(e).__name__} retry in {wait}s "
                  f"({attempt + 1}/{max_retries}): {str(e)[:120]}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"embedding failed after {max_retries} retries")
