"""Perceiver LLM prompts. The scene-text parse splits the question; entities, relations, and
camera poses are each extracted by their own tool."""

from __future__ import annotations

SCENE_TEXT_PARSE_PROMPT = """You parse a spatial-reasoning question into a structured JSON object. \
Work from the TEXT only (do not imagine the images). There are {n_images} input image(s), \
indexed from 0 in the order written.

Question:
{question}

Answer choices (JSON array, may be empty):
{choices}

Return ONLY a JSON object with these keys:
- "context": ONLY declarative scene/setup sentences (how things are arranged / how images were taken). \
Use "" when none are stated. Exclude the question, answer alternatives and hypothetical observer \
actions; those belong to query/required_info. Never convert a asked-for relation into a premise.
- "query": the actual question being asked (the interrogative part).
- "choices": the answer options the question offers, as a JSON array of strings (the \
multiple-choice candidates, in whatever format they appear in the text); [] if the question is \
open-ended or lists none.
- "query_operator": one of ["relation","orientation","perspective","camera_motion","distance",\
"count","existence","change","identify","measure","navigate","predict","unknown"].
  This is the PRIMARY operation asked for, not a referent selector or an incidental action. \
  "distance" asks for proximity/distance; "orientation" asks for heading/facing; \
  "camera_motion" asks about actual camera motion between observations.
- "shown_subject": the physical object the images are explicitly said to show / be centered on \
(e.g. "the black sneaker" in "images showing the black sneaker from different viewpoints"), else null.
- "required_info": a MULTI-LABEL list of atomic information requirements. Emit EVERY requirement \
needed either to decide the answer or to bind a referenced entity, view, region, or event. Do not \
pick only the main class. A "referent_selector" guides upstream grounding; only \
"answer_condition" requirements determine whether the final BEV can answer the question.

Each item is {{"class": ..., "span": ..., "role": ...}}:
  * "class" must be exactly one of the information classes listed below. "answer_condition" and \
"referent_selector" are role values only; NEVER emit either one as a class.
  * "span" is the shortest contiguous, verbatim quote from the question or choices that proves \
this requirement. Never paraphrase it.
  * "role" is "answer_condition" when the answer asks for this information, or \
"referent_selector" when it only identifies which referent is involved.
  * If one span needs multiple kinds of information, emit multiple items. If no class fits, emit \
"unsupported_other"; never silently omit the need or return [] for a spatial question.
  * Do not turn generic setup wording into a requirement unless answering or binding actually \
depends on that information. For example, "views showing the same scene" alone is NOT a \
cross_view_identity requirement.

Information classes:
  * "horizontal_relation": qualitative ground-plane location among entities or the observer: \
left/right, front/behind, beside, between, around. Screen-left/right is image_plane. The direction \
of camera movement/turning is camera_motion only, not horizontal_relation.
  * "object_orientation": an object's heading/facing. For "the chair faces the table", also emit \
horizontal_relation because the table's position is required.
  * "perspective_transform": evaluating a relation in a named/adopted viewpoint while the scene \
stays fixed. This includes an object's viewpoint, a supplied "Image k" viewpoint, the implicit \
observer in a one-image question, or a hypothetical turn. Also emit the class of the relation \
ACTUALLY evaluated: distance_order for relative proximity, horizontal_relation for ground-plane \
direction, or another applicable class. A viewpoint change does not by itself require a \
horizontal_relation. This is not actual camera motion between images.
  * "directional_visibility": whether a target lies in front of an observer/object given its \
position and facing direction, with no claim about blocking or physical occlusion. "If I stood at \
the sneaker facing the same way, could I see the curtains?" uses perspective_transform + \
directional_visibility + horizontal_relation.
  * "camera_motion": actual planar translation or yaw of the camera/photographer/observer between \
ordered supplied images. Up/down translation, pitch, or roll also requires vertical_geometry.
  * "distance_order": qualitative or ordinal nearer/farther/closest distance, not exact values.
  * "relation_existence": whether a specifically named/query-targeted entity satisfies a spatial \
relation, e.g. "Is there a bin behind the chair?" Also emit the relation class. This is not a \
closed-world inventory request.
  * "scene_inventory": existence, absence, count, set membership, or listing scene contents \
independently of a relative-position predicate. An object merely used as a relation operand is not \
inventory. NEVER emit scene_inventory for "is there X behind Y?" or "what/which object is \
left/right/front/behind..."; use relation_existence for the former and the relation class for both.
  * "cross_view_identity": deciding whether particular detections in different images are the \
same physical entity. A statement that the supplied views show the same scene is given context, \
not an identity decision.
  * "object_change": actual object movement, rotation, appearance/disappearance, state change, or \
remaining stationary across observations. This is never camera_motion.
  * "appearance_state": color, material, texture, written text, open/closed, on/off, held, or \
other visually observed attributes/states.
  * "vertical_geometry": above/below, height, elevation, stacked, upward/downward motion, pitch, \
roll, or any non-ground-plane direction.
  * "region_topology": inside/contains, overlaps, covers, disconnected, boundary, or region \
membership. Touching/supporting/attached uses physical_contact_state.
  * "image_plane": a relation in a particular photo: screen-left/right, pixel location, bounding \
box, cropped/cut off, or which picture region contains something.
  * "visibility_occlusion": physically hidden, blocked, occluded, line-of-sight obstruction, or \
visibility through a mirror/window. Do NOT use this for the directional field-of-view question \
covered by directional_visibility.
  * "metric_geometry": exact or fine PLANAR distance, coordinate, heading, angle, tolerance, or \
wording such as "slightly". Numeric planar positions and headings are represented in the BEV.
  * "shape_geometry": shape, contour, object extent, size, area, volume, alignment, fit, or \
geometric similarity.
  * "part_structure": part-of, component, subregion, or attachment structure.
  * "physical_contact_state": touching, supporting, resting on, attached, held, collision, or \
physical containment/contact.
  * "layout_pattern": symmetry, row, circle, cluster, distribution, or other global arrangement.
  * "absolute_location": compass/geographic direction, address, latitude/longitude, or a global \
coordinate datum.
  * "path_reachability": route planning, traversability, shortest path, obstacle avoidance, or \
whether an agent can reach a place.
  * "counterfactual_dynamics": consequences of hypothetically moving/removing/rotating an object \
or otherwise changing the scene. A hypothetical observer viewpoint is perspective_transform.
  * "future_prediction": what will happen after the observed state, including future trajectory.
  * "temporal_order": infer before/after, event order, or which observation occurred first.
  * "unsupported_other": any required spatial information not covered above.

Mandatory contrast examples:
  * "In which direction did I move from the first view to the second?" -> camera_motion ONLY. \
Do not emit horizontal_relation or cross_view_identity.
  * "From Image 1, what is to the left of the yellow ball? A. chairs B. door" -> \
perspective_transform + horizontal_relation. Do not emit scene_inventory merely because the \
answer is an object.
  * "From Image 2, what is to the left of the chair?" -> perspective_transform + \
horizontal_relation ONLY. The generic words "what is" are not scene_inventory.
  * "From Image 3, is there a square bin behind the trash can?" -> perspective_transform + \
relation_existence + horizontal_relation. Do not emit scene_inventory.

Motion/reference checks:
  * Actual camera changes -> camera_motion; actual object changes -> object_change.
  * Any named/adopted observer reference frame -> perspective_transform, including "from Image 2".
  * Hypothetical scene manipulation -> counterfactual_dynamics; future outcomes -> future_prediction.
  * Physical ground-plane left/right -> horizontal_relation; screen-left/right -> image_plane.
  * Object-relative left/front also requires object_orientation; adopted viewpoints require \
perspective_transform. Emit the union of all requirements.
  * A numbered mark, answer-choice object, pronoun, or ordinary named referent is not an \
information class. Use role "referent_selector" on the actual required class; never emit \
"referent_selector" as a class.
  * Check PRIMARY operator/requirement consistency before returning: distance needs a \
distance_order or metric_geometry answer condition for a planar comparison; a non-planar \
distance can instead require vertical_geometry. Orientation needs object_orientation or \
metric_geometry for heading, vertical_geometry for tilt/elevation, or image_plane for screen \
orientation; camera_motion needs camera_motion (plus vertical_geometry for non-planar motion). \
A referent_selector alone cannot satisfy the primary answer requirement. If operator and \
requirements disagree, reread the question and correct whichever field is wrong; do not \
automatically add a class without textual support. Keep any other required classes too.
  * For object_orientation, make the span identify only the orientation target plus its cue, e.g. \
"chair faces", not the target and reference object together. If the target cannot be isolated, \
emit unsupported_other too.
- "viewpoint_anchor": when perspective_transform is required, the exact entity or supplied view \
whose viewpoint/heading is used (e.g. "the sofa" or "Image 2"). For an implicit observer in a \
one-image question use "Image 1"; with multiple views and no resolvable reference, emit \
unsupported_other and use null. Otherwise use null.

Output the JSON object and nothing else."""

__all__ = ["SCENE_TEXT_PARSE_PROMPT"]
