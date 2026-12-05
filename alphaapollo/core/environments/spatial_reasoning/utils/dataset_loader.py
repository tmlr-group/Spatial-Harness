"""Dataset loader for the spatial_reasoning env.

Reads the ``env_kwargs`` block emitted by ``alphaapollo/data_preprocess/prepare_*.py``
(the env-ready payload) into the per-problem dicts that SpatialReasoningEnvManager.reset
consumes, over JSONL.
"""

from __future__ import annotations

import json


def load_spatial_problems(file_path: str) -> list[dict]:
    """Load spatial-reasoning problems from a prepared JSONL.

    Each record carries an ``env_kwargs`` dict (at least question, images, ground_truth,
    data_source and id; cognitive_map when a map is supplied), as
    ``alphaapollo/data_preprocess/prepare_*.py`` writes it.
    """
    problems: list[dict] = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ek = rec["env_kwargs"]

            # Optional fields (category, visual references, metric scene, judge
            # configuration, ...) are taken from env_kwargs or, failing that, from the
            # record root, and are passed through unchanged.
            def optional(name):
                return ek.get(name, rec.get(name))

            problems.append(
                {
                    "question": ek.get("question"),
                    "ground_truth": ek.get("ground_truth"),
                    "data_source": ek.get("data_source"),
                    "images": ek.get("images"),
                    "videos": ek.get("videos", None),
                    "cognitive_map": ek.get("cognitive_map", None),
                    "id": ek.get("id"),
                    "category": optional("category"),
                    "visual_references": optional("visual_references"),
                    "perception_images": optional("perception_images"),
                    "metric_scene": optional("metric_scene"),
                    "metric_context": optional("metric_context"),
                    "frame_state": optional("frame_state"),
                    "judge": optional("judge"),
                    "judge_target": optional("judge_target"),
                }
            )
            # Preserve explicit pristine provenance independently of the formatted
            # request. The router uses the same root-before-env precedence.
            original_question = rec.get("original_question") or ek.get("original_question")
            if original_question:
                problems[-1]["original_question"] = original_question
    return problems
