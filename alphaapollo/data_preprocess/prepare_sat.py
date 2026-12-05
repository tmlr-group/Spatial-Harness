# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare SAT-Synth for Spatial Harness.

SAT-Synth is regenerated from ``SAT_val.parquet`` with the pinned index manifest
``sat_synth500_rand42_indices.json``.

SAT-Synth selection details:

This module selects the SAT-Synth subset deterministically. The selection recipe is:

* source: ``array/SAT`` ``SAT_val.parquet``;
* categories: action consequence, ego movement, object movement, goal aim,
  and perspective, in that fixed order;
* 100 source rows per category;
* category-specific selection seeds ``seed + category_position``;
* balanced original/reversed answer order using
  ``(seed + category_position) * 1009 + 7``.

The generated dataset and images are runtime artifacts and must not be
committed. The small index manifest may be committed to pin the exact source
rows for apples-to-apples runs.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
import shutil
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image, ImageOps

from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import judge_record_fields

DATASET_REPO = "array/SAT"
SPLIT = "val"
DEFAULT_SEED = 42
DEFAULT_PER_CATEGORY = 100
DEFAULT_MAX_PIXELS = 1_605_632
ENV_IMAGE_MAX_PIXELS = 409_600
SELECTION_ALGORITHM = "spatial-harness-sat-synth-5x100"
ANSWER_ORDER_ALGORITHM = "balanced-orig-rev-category-seed-x1009-plus-7"
ANSWER_INSTRUCTION = "Provide your final answer between the <answer> </answer> tags. Please provide only the single option letter within the <answer> </answer> tags."
REQUIRED_COLUMNS = {"image_bytes", "question", "answers", "question_type", "correct_answer"}
QUESTION_TYPE_TO_CATEGORY = {
    "action_consequence": "action_consequence",
    "action_conseq": "action_consequence",
    "action_sequence": "ego_movement",
    "ego_movement": "ego_movement",
    "goal_aim": "goal_aim",
    "obj_movement": "obj_movement",
    "perspective": "perspective",
}
CATEGORY_ORDER = (
    "action_consequence",
    "ego_movement",
    "obj_movement",
    "goal_aim",
    "perspective",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Written through a temporary sibling and a rename: never a truncated file."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, output)


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        listed = value.tolist()
        return listed if isinstance(listed, list) else [listed]
    return [value]


def normalize_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def category_for_question_type(question_type: str) -> str:
    return QUESTION_TYPE_TO_CATEGORY.get(normalize_text(question_type), normalize_text(question_type))


def answer_to_letter(correct_answer: str, answers: list[str]) -> str:
    correct = normalize_text(correct_answer)
    for index, answer in enumerate(answers):
        if normalize_text(answer) == correct:
            return chr(ord("A") + index)
    correct_lower = correct.lower()
    for index, answer in enumerate(answers):
        if normalize_text(answer).lower() == correct_lower:
            return chr(ord("A") + index)
    raise ValueError(f"could not match correct_answer {correct_answer!r} to answers {answers!r}")


def build_question_text(question: str, answers: list[str]) -> str:
    options = "\n".join(f"({chr(ord('A') + index)}) {answer}" for index, answer in enumerate(answers))
    return f"{question} Choose from the following options:\n{options}\n{ANSWER_INSTRUCTION}"


def build_prompt(question: str, image_paths: list[str]) -> str:
    return ("<image>\n" * len(image_paths)) + question


def build_env_kwargs(
    *, record_id: str, category: str, data_source: str, question: str, ground_truth: str, image_paths: list[str]
) -> dict[str, Any]:
    """The env-ready payload every Spatial Harness entry reads (see prepare_mindcube)."""
    if not category:
        raise ValueError(f"{record_id}: SAT record has no category")
    missing = [path for path in image_paths if not os.path.isabs(path)]
    if missing:
        raise ValueError(f"{record_id}: image paths must be absolute, got {missing[0]!r}")
    return {
        "id": record_id,
        "category": category,
        "data_source": data_source,
        "question": build_prompt(question, image_paths),
        "ground_truth": ground_truth,
        "images": [{"type": "image", "image": path, "max_pixels": ENV_IMAGE_MAX_PIXELS} for path in image_paths],
        **judge_record_fields("choice", {"answer": ground_truth}, question),
    }


def balanced_orders(count: int, seed: int) -> list[str]:
    half = count // 2
    orders = ["orig"] * half + ["rev"] * (count - half)
    random.Random(seed).shuffle(orders)
    return orders


def resize_if_needed(image: Image.Image, max_pixels: int) -> Image.Image:
    width, height = image.size
    if width * height <= max_pixels:
        return image
    scale = (max_pixels / (width * height)) ** 0.5
    return image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS)


def image_filename(row_index: int, image_index: int, image_count: int) -> str:
    return f"{row_index:06d}_{image_index}.jpg" if image_count > 1 else f"{row_index:06d}.jpg"


STAGING_DIR = ".staging"  # changed images wait here until the whole dataset is prepared


def save_row_images(
    image_values: list[Any],
    *,
    row_index: int,
    image_dir: str | Path,
    max_pixels: int,
    overwrite: bool,
    staged: list[tuple[Path, Path]] | None = None,
) -> list[str]:
    """Encode one row's images and return their final paths. With ``staged``, an image whose
    bytes change is written under ``image_dir/.staging`` and recorded as (staged, final), so
    the caller publishes it only once the whole dataset is ready."""
    if not image_values:
        raise ValueError(f"SAT row {row_index} has no images")
    output_dir = Path(image_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for image_index, image_bytes in enumerate(image_values):
        path = output_dir / image_filename(row_index, image_index, len(image_values))
        try:
            with Image.open(io.BytesIO(bytes(image_bytes))) as image:
                # Upright first: re-saving drops EXIF, which would freeze a rotated scene.
                upright = ImageOps.exif_transpose(image)
                buffer = io.BytesIO()
                resize_if_needed(upright.convert("RGB"), max_pixels).save(buffer, format="JPEG", quality=95)
        except Exception as exc:
            raise ValueError(f"could not decode image {image_index} for SAT row {row_index}") from exc
        data = buffer.getvalue()
        # A reused image directory never keeps an image from an earlier source.
        if overwrite or not path.is_file() or path.read_bytes() != data:
            if staged is not None:
                stage = output_dir / STAGING_DIR / path.name
                stage.parent.mkdir(parents=True, exist_ok=True)
                stage.write_bytes(data)
                staged.append((stage, path))
            else:
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, path)
        paths.append(str(path.resolve()))
    return paths


def _read_source(input_path: str | Path) -> tuple[dict[str, list[Any]], int]:
    table = pq.read_table(input_path)
    missing = sorted(REQUIRED_COLUMNS - set(table.column_names))
    if missing:
        raise ValueError(f"SAT source is missing required columns: {missing}")
    return table.to_pydict(), table.num_rows


def select_sat_syn_indices(
    columns: dict[str, list[Any]],
    *,
    source_filename: str,
    source_sha256: str,
    source_rows: int,
    per_category: int = DEFAULT_PER_CATEGORY,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if per_category <= 0:
        raise ValueError("per_category must be positive")

    indices_by_category: dict[str, list[int]] = collections.defaultdict(list)
    raw_question_types: collections.Counter[str] = collections.Counter()
    for row_index in range(source_rows):
        question_type = normalize_text(columns["question_type"][row_index])
        raw_question_types[question_type] += 1
        indices_by_category[category_for_question_type(question_type)].append(row_index)

    unexpected = sorted(set(indices_by_category) - set(CATEGORY_ORDER))
    if unexpected:
        raise ValueError(f"SAT source has unexpected normalized categories: {unexpected}")

    records: list[dict[str, Any]] = []
    source_category_counts: dict[str, int] = {}
    for category_position, category in enumerate(CATEGORY_ORDER):
        category_indices = indices_by_category.get(category, [])
        source_category_counts[category] = len(category_indices)
        if len(category_indices) < per_category:
            raise ValueError(
                f"category {category!r} has only {len(category_indices)} rows; cannot sample {per_category}"
            )
        category_seed = seed + category_position
        chosen = sorted(random.Random(category_seed).sample(category_indices, per_category))
        orders = balanced_orders(per_category, seed=category_seed * 1009 + 7)
        for position, row_index in enumerate(chosen):
            question_type = normalize_text(columns["question_type"][row_index])
            answer_order = orders[position]
            records.append(
                {
                    "id": f"sat_val_{category}_{row_index}_{answer_order}",
                    "hf_row_index": row_index,
                    "question_type": question_type,
                    "category": category,
                    "answer_order": answer_order,
                }
            )

    return {
        "schema_version": 1,
        "dataset_repo": DATASET_REPO,
        "split": SPLIT,
        "source_filename": source_filename,
        "source_sha256": source_sha256,
        "source_rows": source_rows,
        "source_question_type_counts": dict(sorted(raw_question_types.items())),
        "source_category_counts": source_category_counts,
        "selection_origin": "regenerated_historical_algorithm",
        "selection_algorithm": SELECTION_ALGORITHM,
        "answer_order_algorithm": ANSWER_ORDER_ALGORITHM,
        "seed": seed,
        "per_category": per_category,
        "category_order": list(CATEGORY_ORDER),
        "records": records,
    }


def validate_indices_manifest(
    manifest: dict[str, Any],
    columns: dict[str, list[Any]],
    *,
    source_sha256: str,
    source_rows: int,
) -> list[dict[str, Any]]:
    if manifest.get("schema_version") != 1:
        raise ValueError(f"unsupported indices manifest schema_version: {manifest.get('schema_version')!r}")
    if manifest.get("dataset_repo") != DATASET_REPO or manifest.get("split") != SPLIT:
        raise ValueError("indices manifest does not describe array/SAT val")
    if manifest.get("source_sha256") != source_sha256:
        raise ValueError(f"source SHA-256 mismatch: manifest={manifest.get('source_sha256')} actual={source_sha256}")
    if manifest.get("source_rows") != source_rows:
        raise ValueError(f"source row-count mismatch: manifest={manifest.get('source_rows')} actual={source_rows}")
    if manifest.get("category_order") != list(CATEGORY_ORDER):
        raise ValueError("indices manifest category order does not match the canonical SAT order")

    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("indices manifest records must be a non-empty list")

    per_category = manifest.get("per_category")
    if not isinstance(per_category, int) or per_category <= 0:
        raise ValueError("indices manifest per_category must be a positive integer")
    expected_records = per_category * len(CATEGORY_ORDER)
    if len(records) != expected_records:
        raise ValueError(f"indices manifest has {len(records)} records; expected {expected_records}")

    seen_indices: set[int] = set()
    seen_ids: set[str] = set()
    category_counts: collections.Counter[str] = collections.Counter()
    order_counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    validated: list[dict[str, Any]] = []
    for position, value in enumerate(records):
        if not isinstance(value, dict):
            raise ValueError(f"indices manifest record {position} is not an object")
        row_index = value.get("hf_row_index")
        if not isinstance(row_index, int) or not 0 <= row_index < source_rows:
            raise ValueError(f"indices manifest record {position} has invalid hf_row_index {row_index!r}")
        if row_index in seen_indices:
            raise ValueError(f"indices manifest repeats hf_row_index {row_index}")
        seen_indices.add(row_index)

        question_type = normalize_text(columns["question_type"][row_index])
        category = category_for_question_type(question_type)
        answer_order = value.get("answer_order")
        expected_id = f"sat_val_{category}_{row_index}_{answer_order}"
        if value.get("question_type") != question_type or value.get("category") != category:
            raise ValueError(f"indices manifest source metadata mismatch at hf_row_index {row_index}")
        if answer_order not in {"orig", "rev"}:
            raise ValueError(f"indices manifest record {position} has invalid answer_order {answer_order!r}")
        if value.get("id") != expected_id:
            raise ValueError(f"indices manifest record {position} has non-canonical id {value.get('id')!r}")
        if expected_id in seen_ids:
            raise ValueError(f"indices manifest repeats id {expected_id!r}")
        seen_ids.add(expected_id)
        category_counts[category] += 1
        order_counts[category][answer_order] += 1
        validated.append(dict(value))

    for category in CATEGORY_ORDER:
        if category_counts[category] != per_category:
            raise ValueError(
                f"indices manifest category {category!r} has {category_counts[category]} records; expected {per_category}"
            )
        if abs(order_counts[category]["orig"] - order_counts[category]["rev"]) > 1:
            raise ValueError(f"indices manifest category {category!r} does not balance orig/rev")
    return validated


def _build_sat_synth_records(
    selections,
    columns,
    image_dir,
    max_pixels,
    overwrite_images,
    staged,
    records,
    minimal_records,
    category_counts,
    order_counts,
    answer_counts,
) -> None:
    """One record per selection; changed images go to ``staged`` (see ``save_row_images``)."""
    for selection in selections:
        row_index = selection["hf_row_index"]
        category = selection["category"]
        answer_order = selection["answer_order"]
        question = normalize_text(columns["question"][row_index])
        original_answers = [normalize_text(value) for value in as_list(columns["answers"][row_index])]
        if len(original_answers) != 2:
            raise ValueError(f"SAT row {row_index} expected 2 answers, got {len(original_answers)}")
        correct_answer = normalize_text(columns["correct_answer"][row_index])
        answers = list(reversed(original_answers)) if answer_order == "rev" else list(original_answers)
        ground_truth = answer_to_letter(correct_answer, answers)
        image_paths = save_row_images(
            as_list(columns["image_bytes"][row_index]),
            row_index=row_index,
            image_dir=image_dir,
            max_pixels=max_pixels,
            overwrite=overwrite_images,
            staged=staged,
        )
        question_text = build_question_text(question, answers)
        record = {
            "dataset": "sat_syn",
            "split": SPLIT,
            "id": selection["id"],
            "hf_row_index": row_index,
            "question_type": selection["question_type"],
            "category": category,
            "answer_order": answer_order,
            "original_answers": original_answers,
            "answers": answers,
            "correct_answer": correct_answer,
            "answer": ground_truth,
            "question": question_text,
            "images": image_paths,
            "prompt": build_prompt(question_text, image_paths),
            **judge_record_fields("choice", {"answer": ground_truth}, question_text),
            "env_kwargs": build_env_kwargs(
                record_id=selection["id"],
                category=category,
                data_source="sat_syn",
                question=question_text,
                ground_truth=ground_truth,
                image_paths=image_paths,
            ),
        }
        records.append(record)
        minimal_records.append({"id": record["id"], "question": question_text, "images": image_paths})
        category_counts[category] += 1
        order_counts[answer_order] += 1
        answer_counts[ground_truth] += 1


def prepare_sat_synth(
    *,
    input_path: str,
    output_dir: str,
    per_category: int = DEFAULT_PER_CATEGORY,
    seed: int = DEFAULT_SEED,
    indices_in: str | None = None,
    indices_out: str | None = None,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    overwrite_images: bool = False,
) -> dict[str, Any]:
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(f"SAT source parquet not found: {source}")
    if indices_in and indices_out:
        raise ValueError("use either indices_in or indices_out, not both")

    columns, source_rows = _read_source(source)
    source_digest = sha256_file(source)
    if indices_in:
        indices_manifest = load_json(indices_in)
        selections = validate_indices_manifest(
            indices_manifest, columns, source_sha256=source_digest, source_rows=source_rows
        )
    else:
        indices_manifest = select_sat_syn_indices(
            columns,
            source_filename=source.name,
            source_sha256=source_digest,
            source_rows=source_rows,
            per_category=per_category,
            seed=seed,
        )
        selections = validate_indices_manifest(
            indices_manifest, columns, source_sha256=source_digest, source_rows=source_rows
        )
        if indices_out:
            write_json(indices_out, indices_manifest)

    output = Path(output_dir)
    image_dir = output / "images"
    output.mkdir(parents=True, exist_ok=True)
    size = indices_manifest["per_category"] * len(CATEGORY_ORDER)
    output_stem = f"sat_synth{size}_rand{indices_manifest['seed']}"
    full_path = output / f"{output_stem}.jsonl"
    minimal_path = output / f"{output_stem}.minimal.jsonl"
    manifest_path = output / "run_manifest.json"

    # Changed images are staged and published together with the JSONL, so a run that stops
    # half way leaves the previous questions and images together.
    staging = image_dir / STAGING_DIR
    shutil.rmtree(staging, ignore_errors=True)
    staged: list[tuple[Path, Path]] = []
    records: list[dict[str, Any]] = []
    minimal_records: list[dict[str, Any]] = []
    category_counts: collections.Counter[str] = collections.Counter()
    order_counts: collections.Counter[str] = collections.Counter()
    answer_counts: collections.Counter[str] = collections.Counter()

    try:
        _build_sat_synth_records(
            selections,
            columns,
            image_dir,
            max_pixels,
            overwrite_images,
            staged,
            records,
            minimal_records,
            category_counts,
            order_counts,
            answer_counts,
        )
        for stage, final in staged:
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage, final)
        write_jsonl(full_path, records)
        write_jsonl(minimal_path, minimal_records)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    image_reference_count = sum(len(row["images"]) for row in records)

    missing_images = sum(1 for row in records for path in row["images"] if not Path(path).is_file())
    bad_placeholders = sum(1 for row in records if row["prompt"].count("<image>") != len(row["images"]))
    unique_indices = len({row["hf_row_index"] for row in records})
    unique_ids = len({row["id"] for row in records})
    expected_records = indices_manifest["per_category"] * len(CATEGORY_ORDER)
    checks = {
        "expected_records": expected_records,
        "records": len(records),
        "unique_source_rows": unique_indices,
        "unique_ids": unique_ids,
        "category_counts": dict(category_counts),
        "answer_order_counts": dict(order_counts),
        "ground_truth_counts": dict(answer_counts),
        "image_references": image_reference_count,
        "missing_images": missing_images,
        "bad_placeholders": bad_placeholders,
    }
    ok = (
        len(records) == expected_records
        and unique_indices == expected_records
        and unique_ids == expected_records
        and all(category_counts[category] == indices_manifest["per_category"] for category in CATEGORY_ORDER)
        and missing_images == 0
        and bad_placeholders == 0
    )
    if not ok:
        raise RuntimeError(f"generated SAT-Synth data failed validation: {checks}")

    run_manifest = {
        "schema_version": 1,
        "status": "complete",
        "dataset_repo": DATASET_REPO,
        "split": SPLIT,
        "source_path": str(source.resolve()),
        "source_sha256": source_digest,
        "source_rows": source_rows,
        "indices_path": str(Path(indices_in).resolve())
        if indices_in
        else (str(Path(indices_out).resolve()) if indices_out else None),
        "indices_sha256": sha256_file(indices_in or indices_out) if (indices_in or indices_out) else None,
        "selection_origin": indices_manifest["selection_origin"],
        "selection_algorithm": indices_manifest["selection_algorithm"],
        "seed": indices_manifest["seed"],
        "per_category": indices_manifest["per_category"],
        "full_jsonl": str(full_path.resolve()),
        "full_jsonl_sha256": sha256_file(full_path),
        "minimal_jsonl": str(minimal_path.resolve()),
        "minimal_jsonl_sha256": sha256_file(minimal_path),
        "image_dir": str(image_dir.resolve()),
        "checks": checks,
    }
    write_json(manifest_path, run_manifest)
    return run_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SAT-Synth from SAT_val.parquet.")
    parser.add_argument("--input", default=None, help="Path to the array/SAT SAT_val.parquet source.")
    parser.add_argument("--output-dir", default=None, help="Directory for generated JSONL, images, and run manifest.")
    parser.add_argument("--per-category", type=int, default=DEFAULT_PER_CATEGORY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--indices-in", default=None, help="Existing canonical index manifest to replay strictly.")
    parser.add_argument("--indices-out", default=None, help="Path to write a newly sampled canonical index manifest.")
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--overwrite-images", action="store_true")
    args = parser.parse_args()

    root = Path(os.environ.get("SAT_DATA_ROOT", "."))
    input_path = args.input or str(root / "hf_data" / "SAT_val.parquet")
    default_size = args.per_category * len(CATEGORY_ORDER)
    output_dir = args.output_dir or str(root / "processed" / f"sat_synth{default_size}_rand{args.seed}")
    manifest = prepare_sat_synth(
        input_path=input_path,
        output_dir=output_dir,
        per_category=args.per_category,
        seed=args.seed,
        indices_in=args.indices_in,
        indices_out=args.indices_out,
        max_pixels=args.max_pixels,
        overwrite_images=args.overwrite_images,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
