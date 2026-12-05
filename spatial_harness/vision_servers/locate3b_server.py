"""LocateAnything-3B open-vocab detector MCP server.

Contract: detect_objects(image_ref, object_names) →
{"bboxes": [{"name","bbox":[x1,y1,x2,y2],"confidence"}], "score": 1}.
One generate call per entity name so name↔box association is exact (the joint
"</c>" form loses it). Boxes come back as <box><x1><y1><x2><y2></box> in 0-1000
normalized ints; generative model emits no score → confidence fixed at 0.5
(detector evidence stays the weakest rung of the source ladder anyway).
"""

from __future__ import annotations

import argparse
import logging
import os
import re

import torch
from fastmcp import FastMCP
from PIL import Image
import transformers.utils
import transformers.modeling_utils as _mu

transformers.utils.is_flash_attn_2_available = lambda *a, **k: False
transformers.utils.is_flash_attn_3_available = lambda *a, **k: False
for _m in (transformers.utils, _mu):
    for _n in ("is_flash_attn_2_available", "is_flash_attn_3_available"):
        if hasattr(_m, _n):
            setattr(_m, _n, lambda *a, **k: False)
from transformers import AutoModel, AutoProcessor, AutoTokenizer

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("locate3b_server")
MODEL_PATH = os.environ.get("SPATIAL_HARNESS_LOCATE3B_MODEL", "nvidia/LocateAnything-3B")
_BOX = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=19200)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    log.info("loading LocateAnything-3B from %s on %s", MODEL_PATH, args.device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = (
        AutoModel.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        )
        .to(args.device)
        .eval()
    )

    @torch.no_grad()
    def locate(img: Image.Image, name: str) -> list[list[float]]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {
                        "type": "text",
                        "text": f"Locate all the instances that matches the following description: {name}.",
                    },
                ],
            }
        ]
        text = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = processor.process_vision_info(messages)
        inputs = processor(text=[text], images=images, videos=videos, return_tensors="pt").to(args.device)
        response = model.generate(
            pixel_values=inputs["pixel_values"].to(torch.bfloat16),
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_hws=inputs.get("image_grid_hws", None),
            tokenizer=tokenizer,
            max_new_tokens=1024,
            generation_mode="hybrid",
            use_cache=True,
            temperature=0.01,
            do_sample=False,
            verbose=False,
        )
        answer = response[0] if isinstance(response, (tuple, list)) else response
        W, H = img.size
        return [
            [int(x1) / 1000 * W, int(y1) / 1000 * H, int(x2) / 1000 * W, int(y2) / 1000 * H]
            for x1, y1, x2, y2 in _BOX.findall(str(answer))
        ]

    mcp = FastMCP("locate3b-detect")

    @mcp.tool
    def detect_objects(image_ref: str, object_names: list[str]) -> dict:
        names = [str(n).strip() for n in (object_names or []) if str(n).strip()]
        if not names:
            return {"bboxes": [], "score": 1}
        img = Image.open(image_ref).convert("RGB")
        bboxes = []
        scanned, failures = [], []
        for name in names:
            try:
                for bb in locate(img, name):
                    bboxes.append({"name": name, "bbox": bb, "confidence": 0.5})
                scanned.append(name)
            except Exception as e:
                log.warning("locate(%r) failed: %s", name, e)
                failures.append({"entity": name, "type": type(e).__name__, "message": str(e)})
        if failures:
            return {
                "bboxes": bboxes,
                "score": 0,
                "status": "partial_failure" if scanned else "failed",
                "scanned_entities": scanned,
                "failed_entities": failures,
                "infrastructure_error": {
                    "type": "DetectorExecutionError",
                    "message": "One or more requested entities could not be scanned",
                },
            }
        return {"bboxes": bboxes, "score": 1, "status": "success", "scanned_entities": scanned}

    log.info("serving detect_objects on http://%s:%s/mcp", args.host, args.port)
    mcp.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
