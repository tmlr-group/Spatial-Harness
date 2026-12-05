"""Prepare released SpatialRGPT quantitative records for the canonical pipeline.

Each region reference carries the official mask, matching the released benchmark
protocol.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from alphaapollo.core.environments.spatial_reasoning.utils.coco_rle import decode_coco_rle
from alphaapollo.core.environments.spatial_reasoning.utils.compute_score import _parse_spatialrgpt_answer
from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import judge_record_fields


def _judge_fields(ground_truth: str, category: str, question: str) -> dict:
    """Direction answers use the clock judge; every other category is a length.
    The released answer sentence is parsed once here, with the scorer's parser."""
    value = _parse_spatialrgpt_answer(ground_truth, category)
    if category == "direction":
        return judge_record_fields("clock_direction", {"clock_hour": int(value)}, question)
    return judge_record_fields("metric_distance", {"value_m": float(value)}, question)


_CATEGORIES = (
    "direction",
    "horizontal_distance_data",
    "distance_data",
    "vertical_distance_data",
    "width_data",
    "height_data",
)
_EXPECTED_COUNTS = {
    "direction": 107,
    "horizontal_distance_data": 122,
    "distance_data": 148,
    "vertical_distance_data": 106,
    "width_data": 133,
    "height_data": 133,
}
_COLORS = ((230, 57, 70), (29, 124, 167), (42, 157, 143), (244, 162, 97), (106, 76, 147), (46, 125, 50))
_ANSWER_FORMAT = (
    "Return the final answer inside <answer>...</answer>. For a numeric answer, "
    "state one value and its unit; for a direction, state one clock hour."
)


def _literal(value: Any, field: str) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"invalid {field} literal") from exc


def _marked_image(image: Image.Image, rles: list[dict[str, Any]], bboxes: list[list[float]]) -> Image.Image:
    rgb = np.asarray(image.convert("RGB")).copy()
    height, width = rgb.shape[:2]
    labels: list[tuple[int, list[float], tuple[int, int, int]]] = []
    for index, (rle, bbox) in enumerate(zip(rles, bboxes, strict=True)):
        mask = decode_coco_rle(rle)
        if mask.shape != (height, width):
            raise ValueError(f"Region [{index}] mask shape does not match image")
        color = np.asarray(_COLORS[index % len(_COLORS)], dtype=np.uint8)
        rgb[mask] = (0.72 * rgb[mask] + 0.28 * color).astype(np.uint8)
        labels.append((index, [float(item) for item in bbox], tuple(int(item) for item in color)))
    output = Image.fromarray(rgb)
    draw = ImageDraw.Draw(output)
    for index, (x1, y1, x2, y2), color in labels:
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        text = f"Region [{index}]"
        text_box = draw.textbbox((0, 0), text)
        text_w, text_h = text_box[2] - text_box[0], text_box[3] - text_box[1]
        tx = max(0, min(int(x1), width - text_w - 6))
        ty = max(0, int(y1) - text_h - 8)
        draw.rectangle((tx, ty, tx + text_w + 6, ty + text_h + 6), fill=color)
        draw.text((tx + 3, ty + 2), text, fill=(255, 255, 255))
    return output


def prepare_spatialrgpt(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
) -> list[dict[str, Any]]:
    """Write an env-ready 749-item quantitative set with generic visual references."""
    root = Path(dataset_root).resolve()
    manifest_path = root / "SpatialRGPT-Bench_v1.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing SpatialRGPT manifest {manifest_path}")
    with manifest_path.open(encoding="utf-8") as handle:
        source_rows = json.load(handle)
    if not isinstance(source_rows, list):
        raise ValueError("SpatialRGPT manifest must contain a JSON list")

    output = Path(output_dir)
    marked_dir = output / "images" / "marked"
    marked_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for row in source_rows:
        qa_info = _literal(row["qa_info"], "qa_info")
        if qa_info.get("type") != "quantitative":
            continue
        category = str(qa_info.get("category") or "")
        if category not in _CATEGORIES:
            raise ValueError(f"unexpected quantitative category {category!r}")
        image_info = _literal(row["image_info"], "image_info")
        conversations = _literal(row["conversations"], "conversations")
        bboxes = _literal(row["bbox"], "bbox")
        rles = _literal(row["rle"], "rle")
        if len(bboxes) != len(rles) or not conversations or conversations[-1].get("from") != "gpt":
            raise ValueError(f"{row['id']}: malformed released regions or answer")

        relative_path = Path(str(row["file_path"]))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"{row['id']}: unsafe released image path")
        raw_path = (root / relative_path).resolve()
        if root not in raw_path.parents or not raw_path.is_file():
            raise FileNotFoundError(f"{row['id']}: missing released image {raw_path}")
        with Image.open(raw_path) as loaded:
            image = loaded.convert("RGB")
        expected_size = (int(image_info["width"]), int(image_info["height"]))
        if image.size != expected_size:
            raise ValueError(f"{row['id']}: image dimensions differ from manifest")

        marked_path = marked_dir / f"{row['id']}.png"
        _marked_image(image, rles, bboxes).save(marked_path)
        references = [
            {
                "entity": f"Region [{index}]",
                "view_idx": 0,
                "bbox": [float(value) for value in bbox],
                "source": "official_query_mask",
                "mask_rle": rle,
            }
            for index, (bbox, rle) in enumerate(zip(bboxes, rles, strict=True))
        ]
        question = str(row["text_q"])
        marked = str(marked_path.resolve())
        records.append(
            {
                "env_kwargs": {
                    "question": f"<image>\n{question}\n\n{_ANSWER_FORMAT}",
                    "images": [{"type": "image", "image": marked, "max_pixels": 1024 * 1024}],
                    "perception_images": [{"type": "image", "image": str(raw_path), "max_pixels": 1024 * 1024}],
                    "visual_references": references,
                    "metric_scene": True,
                    "category": category,
                    "ground_truth": str(conversations[-1]["value"]),
                    **_judge_fields(str(conversations[-1]["value"]), category, question),
                    "data_source": "spatialrgpt",
                    "id": str(row["id"]),
                    "cognitive_map": None,
                }
            }
        )
    records.sort(key=lambda item: item["env_kwargs"]["id"])
    counts = Counter(item["env_kwargs"]["category"] for item in records)
    if dict(counts) != _EXPECTED_COUNTS:
        raise ValueError(f"SpatialRGPT quantitative counts changed: {dict(counts)} != {_EXPECTED_COUNTS}")
    output.mkdir(parents=True, exist_ok=True)
    out_path = output / "spatialrgpt_quantitative.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    records = prepare_spatialrgpt(dataset_root=args.dataset_root, output_dir=args.output_dir)
    print(json.dumps({"n": len(records), "output_dir": str(Path(args.output_dir).resolve())}))


if __name__ == "__main__":
    main()
