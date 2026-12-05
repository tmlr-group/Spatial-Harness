"""Single-source path resolution for MindCube.

MindCube preparation (``prepare_mindcube.py``) resolves its prompt, image and data paths
through this helper; ``spatial_harness/pipeline/run_reasoner.py`` uses ``image_root()`` for
relative image paths. Each path resolves by the same rule: a per-path override env var
first, then a value derived from the single ``MINDCUBE_DATA_ROOT`` base, then a relative
fallback under the current working directory.

MindCube data layout derived from the base root:
    prompts:  <root>/data/prompts/general
    images:   <root>/data
"""

from __future__ import annotations

import os

# Env var names the resolver consults. The single base; the rest are per-path overrides.
MINDCUBE_DATA_ROOT = "MINDCUBE_DATA_ROOT"
MINDCUBE_PROMPT_DIR = "MINDCUBE_PROMPT_DIR"
MINDCUBE_IMAGE_ROOT = "MINDCUBE_IMAGE_ROOT"


def data_root() -> str:
    """Return the MindCube base data root.

    Resolution: ``$MINDCUBE_DATA_ROOT`` when set, else the relative fallback ``"."``
    (the current working directory). Never a machine-specific absolute default.

    Returns:
        The base root from which :func:`prompt_dir` and :func:`image_root` derive.
    """
    return os.environ.get(MINDCUBE_DATA_ROOT, ".")


def prompt_dir() -> str:
    """Return the directory holding the MindCube general prompts.

    Resolution: ``$MINDCUBE_PROMPT_DIR`` when set (override wins), else derived from
    :func:`data_root` via the MindCube layout ``<root>/data/prompts/general``.

    Returns:
        The prompt directory path.
    """
    override = os.environ.get(MINDCUBE_PROMPT_DIR)
    if override is not None:
        return override
    return os.path.join(data_root(), "data", "prompts", "general")


def image_root() -> str:
    """Return the root under which per-problem relative image paths resolve.

    Resolution: ``$MINDCUBE_IMAGE_ROOT`` when set (override wins), else derived from
    :func:`data_root` via the MindCube layout ``<root>/data``.

    Returns:
        The image root path.
    """
    override = os.environ.get(MINDCUBE_IMAGE_ROOT)
    if override is not None:
        return override
    return os.path.join(data_root(), "data")
