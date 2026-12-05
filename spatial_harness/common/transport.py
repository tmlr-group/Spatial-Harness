"""Per-item API evidence, without credentials or authorization headers."""

import json
from pathlib import Path
import threading

ROLE = "policy"


def capture_requests(case):
    from openai.resources.chat.completions import Completions

    original = Completions.create
    errors = []
    lock = threading.Lock()
    root = Path(case) / "api"
    root.mkdir(exist_ok=True)
    sequence = max((int(p.name) for p in root.iterdir() if p.is_dir()), default=0)

    def capture(client, *args, **kwargs):
        nonlocal sequence
        with lock:
            sequence += 1
            request = root / f"{sequence:06d}"
            request.mkdir()
        # This is the SDK body, never headers or client credentials.
        (request / "request.json").write_text(
            json.dumps({"role": ROLE, "body": kwargs}, ensure_ascii=False), encoding="utf-8"
        )
        try:
            response = original(client, *args, **kwargs)
            (request / "response.json").write_text(response.model_dump_json(), encoding="utf-8")
            return response
        except Exception as exc:
            info = {"role": ROLE, "type": type(exc).__name__}
            errors.append(info)
            (request / "error.json").write_text(json.dumps(info), encoding="utf-8")
            raise

    Completions.create = capture
    return errors
