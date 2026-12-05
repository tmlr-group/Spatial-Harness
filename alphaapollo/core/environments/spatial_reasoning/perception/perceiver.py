"""Perceiver — build the frame-anchored world state (measurement graph, no BEV).

``Perceiver.build`` fixes the pipeline order: text parse → per-view VLM observe (with the
query-conditioned attribute ask riding along) → detector/depth/orient metric observe +
Reloc3r → motion → targeted pair probes → edge factories → motion/consistency derivation →
FrameWorldState. ``Perceiver.build_metric`` is the continuous single-image profile.

The caller parses the query first (``parse_query``) so ``run_perceiver`` can decide whether
to invoke this expensive vision pipeline without repeating the text-channel calls. The BEV
cogmap, when a consumer needs one, is ``compile.compile_frame_state(state)`` — a projection,
never the state.
"""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from alphaapollo.core.environments.spatial_reasoning.perception.derive import derive_motion, select_pose_components
from alphaapollo.core.environments.spatial_reasoning.perception.factories import (
    build_frames,
    build_identities,
    build_objects,
    build_pose_hypotheses,
)
from alphaapollo.core.environments.spatial_reasoning.perception.graph import (
    MAP_PAIR_RELATIONS,
    TUNABLES,
    FrameWorldState,
    TextEdge,
)
from alphaapollo.core.environments.spatial_reasoning.perception.input_grounding import (
    VisualReference,
    build_metric_state,
    coerce_visual_references,
    resolve_visual_references,
)
from alphaapollo.core.environments.spatial_reasoning.perception.text_parse import (
    ParsedQuery,
    parse_question,
)
from alphaapollo.core.environments.spatial_reasoning.perception.vision import (
    Observation,
    observe,
    tool_payload,
)
from alphaapollo.core.tools.failures import ToolInfrastructureError


class _VLM(Protocol):
    def get_action_from_gpt(self, obs: str, images: Any = None, engine_image_indices: Any = None) -> str: ...


class _ToolGroup(Protocol):
    def execute_tool(self, name: str, *args: Any, **kwargs: Any) -> Any: ...
    def get_tool(self, name: str) -> Any: ...


@dataclass
class VisualEvidence:
    """Everything the visual channel contributes to one frame build."""

    entities: list[str]  # query entities plus harvested anchors
    view_obs: list[dict]  # per-view VLM observations (pair probes merged)
    harvested: set[str]  # lowercased anchors exempt from closed-world absence
    observations: list[Observation]  # detector/depth/orient measurements
    intrinsics_by_view: dict[int, dict[str, float]]
    bindings: dict  # reranker bindings + "detect_ok_views" + "ambiguous_aliases"
    reloc_dirs: list
    reloc_yaws: list
    motions: list
    probe_log: dict


class Perceiver:
    """Images + question → FrameWorldState.

    ``build`` and ``build_metric`` own the order of the stages: ``parse_query`` (the text
    channel) runs first, then ``acquire_visual`` (the visual channel).
    """

    def __init__(self, vlm: _VLM, toolgroup: _ToolGroup, *, debug: dict | None = None) -> None:
        self.vlm = vlm
        self.toolgroup = toolgroup
        self.debug = debug if debug is not None else {}

    # ------------------------------------------------------------------ pipelines
    def build(
        self,
        image_refs: Sequence[str],
        question: str,
        *,
        parsed_query: ParsedQuery,
        visual_references: Sequence[Mapping[str, Any]] | None = None,
    ) -> FrameWorldState:
        """Build one frame-anchored FrameWorldState after the caller has authorized perception.

        When ``visual_references`` are supplied, their text handles are resolved from the
        question and replace detector localization only for those explicitly named
        entity/view pairs.
        """
        n = len(image_refs)
        selected = self._selected_references(image_refs, question, visual_references)
        parsed = parsed_query
        parsed_entities = _merge_entities(parsed.entities, [r.entity for r in selected])
        asked_attrs = _asked_attributes(parsed.required_info)
        visual = self.acquire_visual(image_refs, parsed, parsed_entities, selected)

        detect_ok_views = visual.bindings.pop("detect_ok_views", set())
        ambiguous_aliases = visual.bindings.pop("ambiguous_aliases", {})
        claim_notes: list[str] = [
            f"view {view}: skipped detector alias {alias!r} shared by {', '.join(names)}"
            for view, aliases in sorted(ambiguous_aliases.items())
            for alias, names in sorted(aliases.items())
        ]
        frames = build_frames(
            n,
            visual.entities,
            visual.observations,
            visual.intrinsics_by_view,
            visual.view_obs,
            detect_ok_views=detect_ok_views,
            no_absent=visual.harvested,
            notes=claim_notes,
        )
        poses = build_pose_hypotheses(
            n, parsed.camera_poses, visual.view_obs, visual.motions, visual.reloc_dirs, visual.reloc_yaws
        )
        attrs_by_entity: dict[str, dict[str, str]] = {}
        for vo in visual.view_obs:
            for ent, vals in (vo or {}).get("attrs", {}).items():
                attrs_by_entity.setdefault(ent, {}).update(vals)
        objects = build_objects(visual.entities, frames, attrs_by_entity)
        identities = build_identities(visual.entities, visual.observations, visual.bindings)
        text_edges = tuple(
            TextEdge(
                subject=r.subject,
                relation=r.relation,
                object=r.object,
                scope=_text_scope(r.frame),
                confidence=r.confidence,
            )
            for r in parsed.text_relations
        )

        state = FrameWorldState(
            objects=tuple(objects),
            frames=tuple(frames),
            pose_hypotheses=tuple(poses),
            text_relations=text_edges,
            identities=tuple(identities),
            query_pairs=tuple((a, b) for a, b in visual.probe_log.get("pairs_list") or []),
            grid_range=(0, 9),
            grid_scale=1.0,
        )
        motion_edges, notes = derive_motion(state)
        state = state.model_copy(
            update={"motions": tuple(motion_edges), "consistency_notes": tuple([*notes, *claim_notes])}
        )

        self.debug.update(
            {
                "entities": list(visual.entities),
                "camera_poses_text": list(parsed.camera_poses),
                "viewpoint_anchor": parsed.viewpoint_anchor,
                "view_obs": visual.view_obs,
                "motions": visual.motions,
                "reloc_dirs": visual.reloc_dirs,
                "reloc_yaws": visual.reloc_yaws,
                "asked_attributes": asked_attrs,
                "pair_probes": visual.probe_log,
                "ambiguous_detect_aliases": {str(view): aliases for view, aliases in ambiguous_aliases.items()},
                "visual_references": [reference.entity for reference in selected],
                "capture_semantics": _PATTERN_SEMANTICS.get(parsed.camera_pattern or "", "unknown"),
            }
        )
        return state

    def build_metric(
        self,
        image_refs: Sequence[str],
        question: str,
        *,
        parsed_query: ParsedQuery,
        visual_references: Sequence[Mapping[str, Any]] | None = None,
    ) -> FrameWorldState:
        """Continuous single-image profile: supplied masks (or boxes when no mask is present)
        are measured by the MoGe geometry tool; the measurements become the returned
        WorldState. It never compiles a BEV."""
        n = len(image_refs)
        selected = self._selected_references(image_refs, question, visual_references)
        if n != 1:
            raise ValueError("metric scene perception requires exactly one image")
        if not selected:
            raise ValueError("metric scene perception requires question-selected visual references")
        if self.toolgroup.get_tool("estimate_metric_geometry") is None:
            raise RuntimeError("metric scene perception requires estimate_metric_geometry")
        regions = []
        for reference in selected:
            region = {"entity": reference.entity, "bbox": list(reference.bbox)}
            if reference.mask_rle is not None:
                region["mask_rle"] = reference.mask_rle
            regions.append(region)
        geometry = self.toolgroup.execute_tool(
            "estimate_metric_geometry",
            {
                "image_ref": image_refs[0],
                "regions": regions,
            },
        )
        if not isinstance(geometry, Mapping) or float(geometry.get("score", 0)) <= 0:
            detail = geometry.get("text_result") if isinstance(geometry, Mapping) else geometry
            raise RuntimeError(f"metric geometry measurement failed: {detail}")
        state = build_metric_state(selected, geometry)
        self.debug.update(
            {
                "entities": [reference.entity for reference in selected],
                "visual_references": [reference.entity for reference in selected],
                "metric_scene": True,
                "metric_geometry": {
                    "regions": geometry.get("regions"),
                    "pairs": geometry.get("pairs"),
                },
            }
        )
        return state

    # ------------------------------------------------------------------ stages
    def parse_query(
        self,
        image_refs: Sequence[str],
        question: str,
        choices: Sequence[str] = (),
        *,
        explicit_entity_handles: Sequence[str] = (),
    ) -> ParsedQuery:
        """Text channel: the scene-text parse plus entity / relation / camera-pose extraction."""
        return parse_question(
            question,
            list(choices),
            self.vlm,
            self.toolgroup,
            n_images=len(image_refs),
            explicit_entity_handles=list(explicit_entity_handles),
        )

    def acquire_visual(
        self,
        image_refs: Sequence[str],
        parsed: ParsedQuery,
        entities: Sequence[str],
        references: Sequence[VisualReference] = (),
    ) -> VisualEvidence:
        """Visual channel: per-view VLM observations, metric measurements, motion and probes."""
        view_obs = _observe_views(self.toolgroup, image_refs, entities, _asked_attributes(parsed.required_info))
        # camera-motion / open-quantifier queries name no scene object — promote the VLM's
        # proposed landmarks to first-class entities so the graph is never empty
        all_entities, view_obs = _harvest_anchors(entities, view_obs)
        # harvested anchors locate the camera; they carry no existence claims (no closed-world
        # "absent" for an entity the VLM was never asked to scan — false-absent guard)
        harvested = {e.lower() for e in all_entities} - {e.lower() for e in entities}
        bindings: dict = {}
        observations, intrinsics_by_view = observe(
            image_refs,
            all_entities,
            self.toolgroup,
            binding_sink=bindings,
            detect_aliases=parsed.detect_aliases,
            visual_references=references,
        )
        reloc_dirs, reloc_yaws = _reloc_poses(self.toolgroup, image_refs)
        motions = _estimate_motions(self.toolgroup, image_refs, parsed.camera_poses, reloc_dirs, reloc_yaws, view_obs)
        # targeted pair evidence: query-critical pairs with no direct claim get a forced-choice
        # probe — same-view where co-visible, two-image cross-view where they never share a frame
        view_obs, probe_log = _probe_query_pairs(
            self.toolgroup,
            image_refs,
            view_obs,
            anchor=parsed.viewpoint_anchor,
            entities=all_entities,
            text_poses=parsed.camera_poses,
        )
        return VisualEvidence(
            entities=list(all_entities),
            view_obs=view_obs,
            harvested=harvested,
            observations=observations,
            intrinsics_by_view=intrinsics_by_view,
            bindings=bindings,
            reloc_dirs=reloc_dirs,
            reloc_yaws=reloc_yaws,
            motions=motions,
            probe_log=probe_log,
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _selected_references(image_refs, question, visual_references) -> list[VisualReference]:
        references = coerce_visual_references(visual_references or ())
        if any(reference.view_idx >= len(image_refs) for reference in references):
            raise ValueError("visual reference view_idx exceeds the supplied image list")
        return resolve_visual_references(question, references) if references else []


def _reloc_poses(toolgroup: _ToolGroup, image_refs: Sequence[str]) -> tuple[list, list]:
    """Reloc3r per-view (translation direction, relative yaw CCW+) in view-0's frame.

    The server's ``yaw_deg_cw_from_up`` field is CCW-positive despite its name, so it is
    passed through without negation. A failed or malformed result raises.
    """
    if len(image_refs) < 2:
        return [], []
    res = tool_payload(toolgroup.execute_tool("estimate_camera_poses", {"image_refs": list(image_refs)}))
    if not res:
        return [], []
    poses = res.get("poses")
    if not isinstance(poses, list) or len(poses) != len(image_refs):
        count = len(poses) if isinstance(poses, list) else type(poses).__name__
        raise ToolInfrastructureError(f"estimate_camera_poses returned {count} poses for {len(image_refs)} images")
    dirs = [p.get("rel_translation_dir") if isinstance(p, dict) else None for p in poses]

    def finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    raw = [
        float(p["yaw_deg_cw_from_up"]) if isinstance(p, dict) and finite(p.get("yaw_deg_cw_from_up")) else None
        for p in poses
    ]
    # Relative yaw requires an observed anchor, not an invented zero baseline.
    base = raw[0]
    yaws = [None if y is None or base is None else ((y - base + 180.0) % 360.0 - 180.0) for y in raw]
    dirs = [d if isinstance(d, (list, tuple)) and len(d) == 3 and all(finite(v) for v in d) else None for d in dirs]
    return dirs, yaws


def _estimate_motions(
    toolgroup: _ToolGroup,
    image_refs: Sequence[str],
    text_poses: Sequence[dict],
    reloc_dirs=(),
    reloc_yaws=(),
    view_obs=(),
) -> list[dict | None]:
    """Decide which consecutive image pairs need a VLM motion estimate, and request it.

    A view with no text pose always gets one. A view with a text pose gets one only if
    text, Reloc3r and landmark evidence still leave a pose component unknown (a text yaw
    alone does not give the translation).
    """
    from alphaapollo.core.tools.camera_tools import coerce_camera_poses

    text_poses = coerce_camera_poses(list(text_poses or []), len(image_refs))
    existing = build_pose_hypotheses(len(image_refs), text_poses, view_obs, [], reloc_dirs, reloc_yaws)
    covered = {
        i
        for i in range(1, len(image_refs))
        if all(h is not None for h in select_pose_components(h for h in existing if h.view_idx == i))
    }
    text_views = {p.get("view_idx") for p in (text_poses or []) if isinstance(p, dict)}
    # Views without a text pose are always estimated; views with one only when a pose
    # component is still missing.
    todo = [i for i in range(1, len(image_refs)) if i not in text_views or i not in covered]
    motions: list[dict | None] = [None] * len(image_refs)

    def one(i):
        res = toolgroup.execute_tool(
            "estimate_view_motion", {"image_ref_a": image_refs[i - 1], "image_ref_b": image_refs[i]}
        )
        return i, (res if isinstance(res, dict) else None)

    if todo:
        with ThreadPoolExecutor(max_workers=min(3, len(todo))) as ex:
            for i, res in ex.map(one, todo):
                motions[i] = res
    return motions


# Every CAMERA_PATTERN letter describes camera PLACEMENT around one scene (viewpoint list /
# turn sequence / explicit poses — never events between frames), i.e. a declared-static
# world. Event narration classifies D → unknown.
_PATTERN_SEMANTICS = {"A": "static_multiview", "B": "static_multiview", "C": "static_multiview"}


def _merge_entities(*groups: Sequence[str]) -> list[str]:
    """Deduplicate entity handles case-insensitively while preserving first spelling/order."""
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for entity in group:
            name = str(entity or "").strip()
            if name and name.casefold() not in seen:
                seen.add(name.casefold())
                merged.append(name)
    return merged


def _probe_query_pairs(
    toolgroup: _ToolGroup,
    image_refs: Sequence[str],
    view_obs: list[dict],
    *,
    anchor: str | None,
    entities: Sequence[str],
    text_poses: Sequence[dict],
) -> tuple[list[dict], dict]:
    """Fire targeted pair probes for query-critical pairs lacking a direct claim.

    Same-view pairs are batched into ONE probe_pairs call per view and merged into
    ``view_obs[v]["pairwise"]`` (claims about that photo). Never-co-visible pairs get ONE
    probe_pair_cross call each; the claim — B relative to A along the reference view's
    camera left/right, not a position in its photo — goes to
    ``view_obs[va]["camera_pairwise"]``.
    """
    ents = [e for e in dict.fromkeys(entities) if str(e).strip()]
    if len(ents) < 2 or toolgroup.get_tool("probe_pairs") is None:
        return view_obs, {}

    # ordered pair list, anchor-first (the queried subject's relations answer the question)
    low_anchor = (anchor or ents[0]).lower()
    pairs = [(a, b) for i, a in enumerate(ents) for b in ents[i + 1 :]]
    pairs.sort(key=lambda p: 0 if low_anchor in (p[0].lower(), p[1].lower()) else 1)
    pairs = pairs[: TUNABLES.max_query_pairs]

    vis: list[dict[str, bool]] = []
    claimed: set[tuple[str, str]] = set()
    for vo in view_obs:
        vis.append({o["entity"].lower(): bool(o.get("visible")) for o in (vo or {}).get("observations", [])})
        for c in (vo or {}).get("pairwise", []) or []:
            # "near" and "behind" never constrain the map, so they must not stand in for a probe
            if str(c.get("rel", "")) in MAP_PAIR_RELATIONS:
                claimed.add((str(c.get("a", "")).lower(), str(c.get("b", "")).lower()))

    def _has_claim(a: str, b: str) -> bool:
        return (a.lower(), b.lower()) in claimed or (b.lower(), a.lower()) in claimed

    per_view: dict[int, list[tuple[str, str]]] = {}
    cross: list[tuple[int, int, str, str]] = []
    for a, b in pairs:
        if _has_claim(a, b):
            continue
        co = [v for v in range(len(view_obs)) if vis[v].get(a.lower()) and vis[v].get(b.lower())]
        if co:
            per_view.setdefault(co[0], []).append((a, b))
        else:
            va = next((v for v in range(len(view_obs)) if vis[v].get(a.lower())), None)
            vb = next((v for v in range(len(view_obs)) if vis[v].get(b.lower())), None)
            if va is not None and vb is not None and va != vb:
                cross.append((va, vb, a, b))

    log = {"same_view": [], "cross_view": []}
    merged = [dict(vo or {}) for vo in view_obs]
    for vo in merged:
        vo["pairwise"] = list(vo.get("pairwise") or [])
        vo["camera_pairwise"] = list(vo.get("camera_pairwise") or [])

    def _probe_view(item):
        v, plist = item
        args = {"image_ref": image_refs[v], "pairs": plist}
        return v, toolgroup.execute_tool("probe_pairs", args)

    if per_view:
        with ThreadPoolExecutor(max_workers=min(4, len(per_view))) as ex:
            primary = list(ex.map(_probe_view, sorted(per_view.items())))
        for v, res in primary:
            for r in (res or {}).get("pairs") or []:
                for rel_key in ("lateral", "depth"):
                    rel = r.get(rel_key)
                    if rel and rel != "unclear":
                        merged[v]["pairwise"].append({"a": r["a"], "rel": rel, "b": r["b"]})
                log["same_view"].append({"view": v, **r})

    yaw_by_view = {
        int(p.get("view_idx", -1)): p.get("yaw_deg")
        for p in (text_poses or [])
        if isinstance(p, dict) and p.get("yaw_deg") is not None
    }

    def _probe_cross(item):
        va, vb, a, b = item
        hint = ""
        ya, yb = yaw_by_view.get(va, 0.0 if va == 0 else None), yaw_by_view.get(vb, 0.0 if vb == 0 else None)
        if ya is not None and yb is not None:
            rel_yaw = (float(yb) - float(ya) + 180.0) % 360.0 - 180.0
            if abs(rel_yaw) >= 15.0:
                side = "left" if rel_yaw > 0 else "right"
                hint = f"(The second photo's camera is rotated roughly {abs(rel_yaw):.0f}° {side} of the first's.)"
        res = toolgroup.execute_tool(
            "probe_pair_cross",
            {"image_ref_a": image_refs[va], "image_ref_b": image_refs[vb], "a": a, "b": b, "hint": hint},
        )
        return va, vb, a, b, (res or {})

    if cross:
        with ThreadPoolExecutor(max_workers=min(3, len(cross))) as ex:
            for va, vb, a, b, res in ex.map(_probe_cross, cross):
                # lateral only: a cross-view depth judgement is too unreliable to use, so it
                # is logged and never merged.
                rel = res.get("lateral")
                if rel and rel != "unclear":
                    # claim: B relative to A along view va's camera left/right axis
                    merged[va]["camera_pairwise"].append({"a": b, "rel": rel, "b": a})
                log["cross_view"].append(
                    {
                        "view_a": va,
                        "view_b": vb,
                        "a": a,
                        "b": b,
                        "lateral": res.get("lateral"),
                        "depth": res.get("depth"),
                    }
                )

    # coverage: which query-critical pairs now hold ANY direct claim (readers + routing read this)
    have: set[tuple[str, str]] = set()
    for vo in merged:
        for c in [*(vo.get("pairwise") or []), *(vo.get("camera_pairwise") or [])]:
            if str(c.get("rel", "")) in MAP_PAIR_RELATIONS:
                have.add((str(c.get("a", "")).lower(), str(c.get("b", "")).lower()))
    covered = sum(1 for a, b in pairs if (a.lower(), b.lower()) in have or (b.lower(), a.lower()) in have)
    log["coverage"] = {"pairs": len(pairs), "covered": covered}
    log["pairs_list"] = [list(p) for p in pairs]
    return merged, log


def _harvest_anchors(entities: Sequence[str], view_obs: list[dict], cap: int = 6) -> tuple[list[str], list[dict]]:
    """When the query names <2 scene objects, promote the VLM's proposed landmarks to
    entities and inject them as visible observations in the views that proposed them."""
    ents = list(dict.fromkeys(entities))
    if len(ents) >= 2:
        return ents, view_obs
    known = {e.lower() for e in ents}
    for vo in view_obs:
        for lm in (vo or {}).get("landmarks", []) or []:
            name = str(lm.get("name") or "").strip()
            if name and name.lower() not in known and len(ents) < cap:
                ents.append(name)
                known.add(name.lower())
    if len(ents) == len(entities):
        return ents, view_obs
    merged: list[dict] = []
    for vo in view_obs:
        vo = dict(vo or {})
        obs = list(vo.get("observations") or [])
        have = {str(o.get("entity", "")).lower() for o in obs}
        for lm in vo.get("landmarks", []) or []:
            name = str(lm.get("name") or "").strip()
            if name and name.lower() in known and name.lower() not in have:
                obs.append({"entity": name, "visible": True, "bearing": lm.get("bearing"), "depth_rank": None})
                have.add(name.lower())
        vo["observations"] = obs
        merged.append(vo)
    return ents, merged


def _text_scope(frame: str) -> str:
    """Rel.frame → TextEdge.scope: "world" stays; "image_<n>" (1-based) → "frame:<view_idx>";
    "ego" kept verbatim (viewer-relative, not enforceable in any single chart)."""
    frame = str(frame or "world").strip().lower()
    if frame.startswith("image_") and frame[6:].isdigit():
        return f"frame:{int(frame[6:]) - 1}"
    return frame if frame in ("world", "ego") else "world"


def _asked_attributes(required_info: list[dict] | None) -> list[str]:
    """The appearance spans become the attribute ask, verbatim — the observe VLM reads
    "what color" as well as any normalized label would."""
    return [
        r.get("span") or "appearance"
        for r in (required_info or [])
        if isinstance(r, dict) and str(r.get("class") or "").strip() == "appearance_state"
    ]


def _observe_views(
    toolgroup: _ToolGroup, image_refs: Sequence[str], entities: Sequence[str], attributes: Sequence[str]
) -> list[dict]:
    """One observe_view call per image (with the attribute ask); landmark proposals when scarce;
    a one-clause action/arrangement note rides along for multi-frame sequences."""
    propose = 3 if len(entities) < 2 else 0
    want_note = len(image_refs) >= 2

    def one(ref):
        res = toolgroup.execute_tool(
            "observe_view",
            {
                "image_ref": ref,
                "entities": list(entities),
                "propose_landmarks": propose,
                "attributes": list(attributes),
                "scene_note": want_note,
            },
        )
        return res if isinstance(res, dict) else {}

    if len(image_refs) <= 1:
        return [one(r) for r in image_refs]
    with ThreadPoolExecutor(max_workers=min(4, len(image_refs))) as ex:
        return list(ex.map(one, image_refs))


__all__ = ["Perceiver", "VisualEvidence"]
