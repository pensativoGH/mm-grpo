#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request

TINY_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/w8AAusB9Y9l9xkAAAAASUVORK5CYII="
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoke test an OpenAI-compatible multimodal endpoint.")
    ap.add_argument("--base-url", required=True, help="Example: http://127.0.0.1:8010/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    payload = {
        "model": args.model,
        "max_tokens": 32,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Reply with exactly: multimodal-ok"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{TINY_PNG_BASE64}",
                        },
                    },
                ],
            }
        ],
    }

    req = urllib.request.Request(
        url=args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {args.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
      with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
      detail = exc.read().decode("utf-8", errors="replace")
      print(detail, file=sys.stderr)
      return exc.code or 1
    except Exception as exc:  # noqa: BLE001
      print(str(exc), file=sys.stderr)
      return 1

    choice = body["choices"][0]["message"]
    out = {
        "content": choice.get("content"),
        "reasoning": choice.get("reasoning"),
        "model": body.get("model"),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
