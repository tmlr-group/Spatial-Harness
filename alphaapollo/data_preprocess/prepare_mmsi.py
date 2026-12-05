#!/usr/bin/env python3
"""Prepare MMSI-Bench for the Spatial Harness entry points.

Reads the official ``MMSI_Bench.parquet`` file, writes each sample's embedded images
to local files, and emits one env-ready JSONL record per question.

Example:
    python -m alphaapollo.data_preprocess.prepare_mmsi \
      --input <raw>/MMSI-Bench/MMSI_Bench.parquet \
      --image_dir <out>/mmsi/images \
      --out_jsonl <out>/mmsi/mmsi_bench.jsonl \
      --manifest <out>/mmsi/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import judge_record_fields

PROMPT_SUFFIX = (
    "Answer with the option's letter from the given choices directly. Enclose the option's letter within ``."
)
MAX_PIXELS = 480 * 480


def safe_id(value: Any) -> str:
    """Return a filesystem-safe, stable id string."""
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    text = text.strip("._-")
    return text or "sample"


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def json_default(value: Any) -> Any:
    if pd.isna(value) if not isinstance(value, (list, tuple, dict)) else False:
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def normalize_answer(value: Any) -> str:
    text = str(value).strip()
    m = re.search(r"\b([A-D])\b", text.upper())
    if not m:
        raise ValueError(f"answer is not A/B/C/D: {value!r}")
    return m.group(1)


def normalize_images_cell(value: Any) -> list[Any]:
    """Normalize HF/pandas image sequence representations into a Python list."""
    if value is None:
        return []
    if hasattr(value, "tolist") and not isinstance(value, (bytes, bytearray, memoryview, str)):
        value = value.tolist()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return value
    return [value]


def is_jpeg(data: bytes) -> bool:
    return len(data) >= 3 and data[0:3] == b"\xff\xd8\xff"


def bytes_from_image_obj(image_obj: Any) -> bytes:
    """Extract encoded bytes from common HuggingFace Image parquet shapes."""
    if isinstance(image_obj, bytes):
        return image_obj
    if isinstance(image_obj, bytearray):
        return bytes(image_obj)
    if isinstance(image_obj, memoryview):
        return image_obj.tobytes()
    if isinstance(image_obj, dict):
        raw = image_obj.get("bytes")
        if raw is not None:
            return bytes_from_image_obj(raw)
        path = image_obj.get("path")
        if path:
            with open(path, "rb") as f:
                return f.read()
    if hasattr(image_obj, "save"):
        # A decoded PIL image: turn it upright first, re-encoding would drop its EXIF orientation.
        from PIL import ImageOps

        buf = io.BytesIO()
        ImageOps.exif_transpose(image_obj).convert("RGB").save(buf, format="JPEG", quality=95)
        return buf.getvalue()
    if isinstance(image_obj, str) and os.path.exists(image_obj):
        with open(image_obj, "rb") as f:
            return f.read()
    raise TypeError(f"unsupported image object type: {type(image_obj).__name__}")


def jpeg_bytes(image_obj: Any) -> bytes:
    """The JPEG written for one image: JPEG bytes are kept as published; other formats are
    turned upright from their EXIF orientation first (re-encoding drops the tag)."""
    data = bytes_from_image_obj(image_obj)
    if is_jpeg(data):
        return data
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Pillow is required to convert non-JPEG MMSI images to .jpg") from exc
    with Image.open(io.BytesIO(data)) as img:
        buf = io.BytesIO()
        ImageOps.exif_transpose(img).convert("RGB").save(buf, format="JPEG", quality=95)
        return buf.getvalue()


def build_prompt(question: str, n_images: int) -> str:
    return ("<image>\n" * n_images) + question.strip() + "\n" + PROMPT_SUFFIX


def row_to_record(row: dict[str, Any], image_paths: list[str]) -> dict[str, Any]:
    question = str(row["question"]).strip()
    answer = normalize_answer(row["answer"])
    question_type = None if pd.isna(row.get("question_type")) else str(row.get("question_type")).strip()
    if not question_type:
        raise ValueError("row has no question_type (the MMSI reporting category)")
    record = {
        "id": str(row["id"]),
        "question_type": question_type,
        "category": question_type,
        "question": question,
        "answer": answer,
        "images": image_paths,
        "difficulty": None if pd.isna(row.get("difficulty")) else row.get("difficulty"),
        "mean_normed_duration_seconds": None
        if pd.isna(row.get("mean_normed_duration_seconds"))
        else row.get("mean_normed_duration_seconds"),
        "prompt": build_prompt(question, len(image_paths)),
        "env_kwargs": {
            "question": build_prompt(question, len(image_paths)),
            "images": [{"type": "image", "image": p, "max_pixels": MAX_PIXELS} for p in image_paths],
            "ground_truth": answer,
            "data_source": "mmsi_bench",
            "id": str(row["id"]),
            "category": question_type,
            "question_type": question_type,
            **judge_record_fields("choice", {"answer": answer}, build_prompt(question, len(image_paths))),
        },
    }
    return record


def load_rows(input_path: str, limit: int = 0) -> list[dict[str, Any]]:
    df = pd.read_parquet(input_path)
    if limit > 0:
        df = df.head(limit)
    return df.to_dict(orient="records")


def _write_records(
    rows,
    image_root: Path,
    staging: Path,
    staged: list,
    sample_files: dict,
    used_dirs: set,
    errors: list,
    tmp_jsonl: Path,
    overwrite: bool,
) -> int:
    """Write every row's record to ``tmp_jsonl`` and return how many were written. An image
    whose bytes differ from the file in place (or every image, with ``overwrite``) is written
    under ``staging`` and recorded as (staged, final) in ``staged``. Row failures go to
    ``errors``."""
    written = 0
    with tmp_jsonl.open("w", encoding="utf-8") as f:
        for index, row in enumerate(rows):
            # Allocate against every directory already used: a "_n" suffix can equal another
            # row's own id ("a b", "a_b", "a_b_1"), which would share or overwrite its images.
            base = safe_id(row.get("id", index))
            sid, n = base, 0
            while sid in used_dirs:
                n += 1
                sid = f"{base}_{n}"
            used_dirs.add(sid)
            try:
                images = normalize_images_cell(row.get("images"))
                if not images:
                    raise ValueError("row has no images")
                sample_dir = image_root / sid
                paths = []
                for image_index, image_obj in enumerate(images):
                    img_path = sample_dir / f"{image_index:02d}.jpg"
                    data = jpeg_bytes(image_obj)
                    if overwrite or not img_path.is_file() or img_path.read_bytes() != data:
                        stage = staging / sid / img_path.name
                        stage.parent.mkdir(parents=True, exist_ok=True)
                        stage.write_bytes(data)
                        staged.append((stage, img_path))
                    paths.append(str(img_path))
                record = row_to_record(row, paths)
                f.write(json.dumps(record, ensure_ascii=False, default=json_default) + "\n")
                sample_files[sample_dir] = {Path(p).name for p in paths}
                written += 1
            except Exception as exc:  # noqa: BLE001 - manifest should preserve row-level failures.
                errors.append(
                    {"index": str(index), "id": str(row.get("id", index)), "error": f"{type(exc).__name__}: {exc}"}
                )
    return written


def prepare_data(
    *,
    input_path: str,
    image_dir: str,
    out_jsonl: str,
    manifest_path: str,
    limit: int = 0,
    overwrite: bool = False,
) -> dict[str, Any]:
    rows = load_rows(input_path, limit=limit)
    # Absolute: the Spatial Harness entries require absolute image paths.
    image_root = Path(image_dir).resolve()
    out_path = Path(out_jsonl)
    manifest = Path(manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    image_root.mkdir(parents=True, exist_ok=True)

    started = time.time()
    errors: list[dict[str, str]] = []
    records_written = 0
    total_images = 0
    used_dirs: set[str] = set()

    # Changed images are staged and published together with the JSONL: a run that stops half
    # way (row errors, a crash) leaves the previous questions and images together.
    staging = image_root / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    staged: list[tuple[Path, Path]] = []
    sample_files: dict[Path, set[str]] = {}
    tmp_jsonl = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        records_written = _write_records(
            rows, image_root, staging, staged, sample_files, used_dirs, errors, tmp_jsonl, overwrite
        )
        total_images = sum(len(names) for names in sample_files.values())
        if not errors:
            for stage, final in staged:
                final.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage, final)
            if overwrite:  # files of an earlier source the new rows no longer use
                for sample_dir, names in sample_files.items():
                    for extra in sample_dir.iterdir():
                        if extra.is_file() and extra.name not in names:
                            extra.unlink()
            os.replace(tmp_jsonl, out_path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    summary = {
        "input_parquet": os.path.abspath(input_path),
        "input_sha256": sha256_file(input_path) if os.path.exists(input_path) else None,
        "image_dir": os.path.abspath(image_dir),
        "out_jsonl": os.path.abspath(out_jsonl),
        "total_input_rows": len(rows),
        "records_written": records_written,
        "total_image_count": total_images,
        "skipped_error_count": len(errors),
        "errors": errors[:20],
        "prompt_suffix": PROMPT_SUFFIX,
        "created_at_unix": round(started, 3),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    tmp_manifest = manifest.with_suffix(manifest.suffix + ".tmp")
    tmp_manifest.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=json_default) + "\n", encoding="utf-8"
    )
    os.replace(tmp_manifest, manifest)
    if errors:
        # A benchmark missing rows would shrink every accuracy denominator: publish nothing.
        tmp_jsonl.unlink(missing_ok=True)
        raise RuntimeError(
            f"{len(errors)} of {len(rows)} MMSI rows failed (see {manifest}); "
            f"{out_path} was not written. First: {errors[0]}"
        )
    return summary


def check_prepared(*, input_path: str, image_dir: str, out_jsonl: str, manifest_path: str) -> dict[str, Any]:
    expected_rows = len(pd.read_parquet(input_path, columns=["id"]))
    rows = 0
    missing_images = 0
    bad_placeholders = 0
    bad_answers = 0
    thought_leaks = 0
    first_error = None

    with open(out_jsonl, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            rows += 1
            try:
                rec = json.loads(line)
                images = rec.get("images") or []
                prompt = rec.get("prompt") or ""
                if prompt.count("<image>") != len(images):
                    bad_placeholders += 1
                if rec.get("answer") not in {"A", "B", "C", "D"}:
                    bad_answers += 1
                if "thought" in prompt.lower():
                    thought_leaks += 1
                for path in images:
                    if not os.path.isfile(path):
                        missing_images += 1
            except Exception as exc:  # noqa: BLE001 - preserve first malformed line.
                if first_error is None:
                    first_error = f"line {line_no}: {type(exc).__name__}: {exc}"

    manifest_data = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest_data = json.load(f)

    result = {
        "input_parquet": os.path.abspath(input_path),
        "image_dir": os.path.abspath(image_dir),
        "out_jsonl": os.path.abspath(out_jsonl),
        "manifest": os.path.abspath(manifest_path),
        "expected_rows": expected_rows,
        "jsonl_rows": rows,
        "records_written_manifest": manifest_data.get("records_written"),
        "missing_images": missing_images,
        "bad_placeholders": bad_placeholders,
        "bad_answers": bad_answers,
        "thought_prompt_leaks": thought_leaks,
        "first_parse_error": first_error,
        "ok": rows == expected_rows
        and missing_images == 0
        and bad_placeholders == 0
        and bad_answers == 0
        and thought_leaks == 0
        and first_error is None,
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare MMSI-Bench parquet into image files plus the prepared JSONL.")
    ap.add_argument("--input", required=True, help="MMSI_Bench.parquet")
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--limit", type=int, default=0, help="Optional debug cap; 0 means all rows.")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove each sample's image directory first "
        "(images are always rewritten when their bytes differ from the source).",
    )
    ap.add_argument(
        "--check_only", action="store_true", help="Validate an existing prepared JSONL without writing outputs."
    )
    args = ap.parse_args()

    if args.check_only:
        result = check_prepared(
            input_path=args.input, image_dir=args.image_dir, out_jsonl=args.out_jsonl, manifest_path=args.manifest
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=json_default))
        if not result["ok"]:
            raise SystemExit(1)
        return

    summary = prepare_data(
        input_path=args.input,
        image_dir=args.image_dir,
        out_jsonl=args.out_jsonl,
        manifest_path=args.manifest,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=json_default))


if __name__ == "__main__":
    main()
