# ruff: noqa: E501
# ------------- Spatial reasoning (MuJoCo-grounded Reasoner) prompts -------------
#
# Two scene kinds share one template: a cognitive map (grid coordinates, labeled
# cylinders) and a continuous metric scene (camera-frame metres, labeled boxes).
# Each kind has its own API reference, tool-use guide and scene note.


MUJOCO_API_SPECIFICATION = """
Available API (a `mujoco_sim` object and the `math` module are pre-imported; you may also use Python builtins like print/len)

Camera Navigation:
mujoco_sim.set_camera(position, facing)    -- Teleport camera to a cognitive-map pose. position: [x, y] grid coordinates from the map or derived from the question; facing: the absolute heading from the cognitive map, either "up", "down", "left", "right", or a numeric yaw in degrees (0=right, 90=up, 180=left, 270=down; positive yaw turns left). Preserve numeric yaw without rounding. This argument is not a relative turn angle; use rotate_left/right after setting the reference pose for relative turns. Example: mujoco_sim.set_camera([5, 6], "up").
mujoco_sim.turn_left()                     -- Turn 90 degrees left from the current heading. Returns: None
mujoco_sim.turn_right()                    -- Turn 90 degrees right from the current heading. Returns: None
mujoco_sim.turn_around()                   -- Turn 180 degrees (useful for "what is behind me?"). Returns: None
mujoco_sim.rotate_left(angle)              -- Rotate left by an ARBITRARY angle in degrees (not limited to 90). angle: float, e.g. 44. Use this whenever the question asks about a non-right-angle turn. Returns: None
mujoco_sim.rotate_right(angle)             -- Rotate right by an ARBITRARY angle in degrees (not limited to 90). angle: float, e.g. 44. Use this whenever the question asks about a non-right-angle turn. Returns: None
mujoco_sim.move_forward(distance=1)        -- Move camera forward. distance: float, grid steps (default 1). Returns: None
mujoco_sim.move_backward(distance=1)       -- Move camera backward. distance: float, grid steps. Returns: None
mujoco_sim.move_left(distance=1)           -- Strafe camera left (facing unchanged). distance: float, grid steps. Returns: None
mujoco_sim.move_right(distance=1)          -- Strafe camera right (facing unchanged). distance: float, grid steps. Returns: None

Observation:
mujoco_sim.capture_image()                 -- Take a photo. Returns: str (image file path). The tool response also includes [capture_info].objects_in_view, a list of {{"name": str, "distance": float}}; use those names/distances as evidence, not the path string itself.
mujoco_sim.get_current_view()              -- Get the camera's current pose. Returns: {{"location": [x, y, z], "rotation": [pitch, yaw, roll]}}. x and y are the camera's cognitive-map grid coordinates and z is its height; rotation is in degrees and yaw uses the same convention as set_camera's facing. Read yaw as pose["rotation"][1]. There are no "position" or "facing" keys. Example: pose = mujoco_sim.get_current_view(); x, y = pose["location"][:2]; yaw_deg = pose["rotation"][1]
mujoco_sim.get_distances()                 -- Get distances from the camera to each object in grid units. Returns: dict, e.g. {{"object_a": 3.5, "object_b": 5.2}} (names match the cognitive map exactly)
mujoco_sim.describe_camera_motion(v1, v2)  -- Describe camera/observer motion from view v1 to v2; this does not prove that an object itself moved. v1, v2: str. Returns: str, e.g. "Forward", "Left", "Diagonally forward and right"
"""


MUJOCO_SCENE_REPRESENTATION_NOTE = """
Objects in the images are shown as labeled cylinders (placeholders), NOT real object appearances. Focus on spatial relationships (positions, distances, directions) between them.

The question may include a cognitive map. To initialize a camera pose, use the relevant [x, y] position and facing from the map or derive them from the question. For an existing camera view, use that view's position and facing. For a target point such as "X" or another marked location, use that point's position and the intended facing direction.
"""


MUJOCO_TOOL_USE_GUIDE = """
(To save context, we do not provide images in the examples)
Use only the APIs listed in the API Reference above.
For "what is to my left/right/behind after ..." questions, first execute the described movement or turn, then turn the camera toward the queried side and call capture_image(); equal get_distances() values alone do not identify direction.
If capture_image() returns an empty objects_in_view list or no answer-option objects, change to the relevant adjacent facing and capture again before answering.
Answer from the tool response: before answering, state in <think> what the latest tool response shows (the objects_in_view names, distances or printed values) and derive the answer from it.

Example Question 1:
Based on these four images (image 1, 2, 3, and 4) showing the black sneaker from different viewpoints (front, left, back, and right), with each camera aligned with room walls and partially capturing the surroundings: From the viewpoint presented in image 2, what is to the right of the black sneaker?

Example Answer 1:
<think>To determine what is located to the right of the black sneaker from the perspective of Image 2, I need to adjust the camera's orientation. First, I will find Image 2 in the cognitive map's views list and set the camera using that view's position and facing. Since I need to identify what is to the right of the sneaker from this specific vantage point, I will turn the camera right to face the queried side. Finally, I will capture a new image to visually identify the surrounding objects in that direction.</think>
<mujoco_code>
# From the cognitive map, Image 2 has position [4, 5] and facing "right".
mujoco_sim.set_camera([4, 5], "right")
mujoco_sim.turn_right()
image_path = mujoco_sim.capture_image()
</mujoco_code>

Example Question 2:
Based on these four images (image 1, 2, 3, and 4) showing the pink bottle from different viewpoints (front, left, back, and right), with each camera aligned with room walls and partially capturing the surroundings: If I am standing at the same spot and facing the same direction as shown in image 1, then I turn right and move forward, will I get closer to the pink plush toy and headboard?

Example Answer 2:
<think>To determine if turning right and moving forward from the viewpoint of Image 1 brings me closer to the pink plush toy and the headboard, I need to measure the change in distance to these objects. First, I will initialize the camera to the position and orientation of Image 1. Before moving, I will retrieve the current distances to all objects in the scene to establish a baseline. Next, I will perform the actions specified in the prompt: rotating 90 degrees to the right and then moving forward. Finally, I will call the distance measurement function again. By comparing the distance to the pink plush toy and headboard before and after the movement, I can quantitatively verify whether the proximity has increased.</think>
<mujoco_code>
# From the cognitive map, Image 1 has position [5, 6] and facing "up".
mujoco_sim.set_camera([5, 6], "up")
distance_before = mujoco_sim.get_distances()
mujoco_sim.turn_right()
mujoco_sim.move_forward()
distance_after = mujoco_sim.get_distances()
print("before", distance_before)
print("after", distance_after)
</mujoco_code>

Example Question 2b:
Starting from View 1, if I move to the marked location P, will I be closer to the lamp?

Example Answer 2b:
<think>I need to compare the distance to the same lamp before and after moving. I will initialize the camera at View 1 and measure the distance, then move the camera to P's position from the map and measure again. I will keep the facing unchanged because this question asks only about distance.</think>
<mujoco_code>
# In this example's map, View 1 is at [2, 6], facing "up",
# and the marked location P is at [5, 6].
mujoco_sim.set_camera([2, 6], "up")
distance_before = mujoco_sim.get_distances()
mujoco_sim.set_camera([5, 6], "up")
distance_after = mujoco_sim.get_distances()
print("lamp distance before", distance_before["lamp"])
print("lamp distance after", distance_after["lamp"])
</mujoco_code>

Example Question 3:
Based on these two views showing the same scene: in which direction did I move from the first view to the second view?

Example Answer 3:
<think>To determine the direction of movement from the first view to the second, I need to analyze the relative change in the camera's spatial coordinates and orientation between the two viewpoints. Instead of manual estimation, I will utilize the `describe_camera_motion` function, which is specifically designed to compare two camera poses. By passing "View 1" as the starting point and "View 2" as the target, the function will compare the two camera positions (not their facings) and return a textual description of the movement (such as moving forward, backward, left, or right). This will provide a direct answer to the question.</think>
<mujoco_code>
camera_motion = mujoco_sim.describe_camera_motion("View 1", "View 2")
print(camera_motion)
</mujoco_code>

Example Question 4:
These three images (image 1, 2, and 3) show the same scene from three different viewpoints. Image 2 was taken after turning the camera 90 degrees to the right from image 1, and image 3 after turning another 90 degrees to the right. If I am standing at the same spot and facing the same direction as shown in image 3, then I turn 180 degrees around, what is to my right? A. Sofa B. Door C. Lamp

Example Answer 4 (first step):
<think>The question starts from image 3's viewpoint, so I take Image 3's position and facing from the cognitive map's views list rather than image 1's. I first execute the described turn (180 degrees around), and only then turn toward the queried side: "to my right" is one more right turn. I will capture the view on that side to see which objects are there.</think>
<mujoco_code>
# In this example's map, Image 3 is at [4, 4], facing "down".
mujoco_sim.set_camera([4, 4], "down")
mujoco_sim.turn_around()   # the described turn
mujoco_sim.turn_right()    # toward the queried side
image_path = mujoco_sim.capture_image()
</mujoco_code>

Example tool response 4:
<tool_response>[capture_info] {{"objects_in_view": [{{"name": "door", "distance": 3.2}}]}}</tool_response>

Example Answer 4 (next step):
<think>After the 180-degree turn from image 3's facing, the capture toward my right shows only the door (objects_in_view: door at 3.2). The sofa and the lamp are not on that side, so the tool response gives the door, whatever the relation list suggested before.</think>
<answer>B. Door</answer>
"""


METRIC_API_SPECIFICATION = """
Available API (a `mujoco_sim` object and the `math` module are pre-imported; you may also use Python builtins like print/len)

Coordinates: the camera frame of the [Continuous World State] (+x right, +y down, +z forward from the original photo's camera), in metres. A heading is measured on the ground plane seen from above with the photo's forward direction pointing up: 0 = right (+x), 90 = forward (+z), 180 = left, 270 = backward; positive angles turn left.

Camera Navigation:
mujoco_sim.set_camera(position, facing)    -- Teleport the camera and level it. position: [x, y, z] in the camera frame above (for example an object's center_camera_m), or [x, z] to keep the current camera height; facing: a heading in degrees as defined above, or one of "forward", "backward", "left", "right". Example: mujoco_sim.set_camera([0.4, 0.1, 2.5], 90).
mujoco_sim.turn_left()                     -- Turn 90 degrees left from the current heading. Returns: None
mujoco_sim.turn_right()                    -- Turn 90 degrees right from the current heading. Returns: None
mujoco_sim.turn_around()                   -- Turn 180 degrees. Returns: None
mujoco_sim.rotate_left(angle)              -- Rotate left by an ARBITRARY angle in degrees. angle: float, e.g. 30. Returns: None
mujoco_sim.rotate_right(angle)             -- Rotate right by an ARBITRARY angle in degrees. angle: float, e.g. 30. Returns: None
mujoco_sim.move_forward(distance=1)        -- Move along the current heading on the ground plane. distance: float, metres. Returns: None
mujoco_sim.move_backward(distance=1)       -- Move backward on the ground plane. distance: float, metres. Returns: None
mujoco_sim.move_left(distance=1)           -- Strafe left (heading unchanged). distance: float, metres. Returns: None
mujoco_sim.move_right(distance=1)          -- Strafe right (heading unchanged). distance: float, metres. Returns: None

Observation:
mujoco_sim.capture_image()                 -- Take a photo from the current camera. Returns: str (image file path). The tool response also includes [capture_info].objects_in_view, a list of {{"name": str, "distance": float}} with ground-plane distances in metres; use those names/distances as evidence, not the path string itself.
mujoco_sim.get_current_view()              -- Get the camera's current pose. Returns: {{"location": [x, y, z], "rotation": [pitch, yaw, roll]}} in the camera frame above (metres) and degrees; yaw uses the heading convention above. Read yaw as pose["rotation"][1].
mujoco_sim.get_distances()                 -- Get the ground-plane distance in metres from the camera to each object's center. Returns: dict, e.g. {{"Region [0]": 2.41, "Region [1]": 3.05}} (names match the World State exactly)
"""


METRIC_SCENE_REPRESENTATION_NOTE = """
Objects in the images are shown as labeled boxes (placeholders) at their measured centers and sizes, NOT real object appearances. The first engine view is rendered from the original photo's camera. Use the [Continuous World State] measurements for numeric answers; the engine views show the measured spatial layout.
"""


METRIC_TOOL_USE_GUIDE = """
(To save context, we do not provide images in the examples)
Use only the APIs listed in the API Reference above.
If capture_image() returns an empty objects_in_view list or no question objects, turn toward the relevant objects and capture again before answering.

Example Question 1:
What is the distance between Region [0] and Region [1]?

Example Answer 1:
<think>The World State lists a pair measurement for Region [0] and Region [1]; center_distance_m is the generic distance between two objects. Before answering, I will capture the view from the original camera to check that both regions are where the World State places them.</think>
<mujoco_code>
image_path = mujoco_sim.capture_image()
</mujoco_code>

Example Question 2:
If you are at Region [0], where will you find Region [1]?

Example Answer 2:
<think>The pair measurement gives a clock_hour for Region [1] seen from Region [0]. To check it, I will stand at Region [0]'s ground position at the current camera height, face forward (the photo's viewing direction, 12 o'clock), and capture a view to see where Region [1] lies relative to that heading.</think>
<mujoco_code>
# In this example's World State, Region [0] has center_camera_m [0.5, 0.2, 3.1].
mujoco_sim.set_camera([0.5, 3.1], "forward")
image_path = mujoco_sim.capture_image()
</mujoco_code>
"""


_TEMPLATE_HEAD = """You are a spatial reasoning agent. Solve the problem step-by-step using the MuJoCo simulation tool.

## Your Question
{question}

## API Reference
"""

_HISTORY = """

## Interaction History
Prior to this step, you have already taken {step_count} of your {max_steps} step(s). Below is the interaction history
{memory_context}"""

_INSTRUCTIONS = """

## Instructions
Now it's your turn to respond to the current step.

You should first conduct the reasoning process. This process MUST be enclosed within <think> </think> tags.
**You MUST use the MuJoCo tool at least once before giving your final answer.** Do NOT answer directly without interacting with the simulation first.
You have a budget of {max_steps} steps; each response is one step. After the last step you must give the final answer without further tool use.
After completing your reasoning, choose only one of the following actions (do not perform both):
1) <mujoco_code>...</mujoco_code>: You MUST interact with the MuJoCo simulation to gather spatial information (e.g. capture new views, measure distances). Emit exactly ONE <mujoco_code>...</mujoco_code> block with pure Python 3 based on the API Reference. The execution result will be returned in <tool_response>; if it disagrees with your reasoning, correct yourself.
2) <answer>...</answer>: Only after you have already used the MuJoCo tool in a previous step, provide the self-contained solution inside <answer>...</answer>.
"""


def _template(api: str, guide: str, note: str, use_history: bool) -> str:
    return (
        _TEMPLATE_HEAD
        + api
        + "\n\n## MuJoCo Tool Use Guide\n"
        + guide
        + "\n\n## Scene Note\n"
        + note
        + (_HISTORY if use_history else "")
        + _INSTRUCTIONS
    )


SCENE_PROMPTS = {
    "cognitive_map": (MUJOCO_API_SPECIFICATION, MUJOCO_TOOL_USE_GUIDE, MUJOCO_SCENE_REPRESENTATION_NOTE),
    "metric": (METRIC_API_SPECIFICATION, METRIC_TOOL_USE_GUIDE, METRIC_SCENE_REPRESENTATION_NOTE),
}


# The answer request of the Reasoner's final request (below).
_FINAL_ANSWER_REQUEST = (
    "give your final answer now. You may first explain it briefly, in at most three "
    "sentences; do not write code or call tools. {answer_rule} This replaces any earlier "
    "answer-format instruction. End your reply with the closing </answer> tag."
)

_FINAL_ANSWER_TEMPLATE = (
    """You are a spatial reasoning agent. Your interaction with the MuJoCo simulation tool has ended; no further tool calls are possible.

## Your Question
{question}

## Scene Note
"""
    + "{scene_note}"
    + """

## Interaction History
{memory_context}

## Final Answer
Using the question, the images and the interaction history above, """
    + _FINAL_ANSWER_REQUEST
)


def get_final_answer_prompt(scene_kind: str = "cognitive_map") -> str:
    """The one final request after the step loop ends without an answer.

    Unlike the policy prompt it carries no tool API, tool-use guide or step instructions,
    which ask for reasoning and tool use. The returned template takes ``{question}``,
    ``{memory_context}`` and ``{answer_rule}``.
    """
    # Scene notes are format-ready, exactly as in the policy template.
    return _FINAL_ANSWER_TEMPLATE.replace("{scene_note}", SCENE_PROMPTS[scene_kind][2].strip())


def get_policy_spatial_reasoning_prompt(
    scene_kind: str = "cognitive_map", use_history: bool = False, max_steps: int = 8
) -> str:
    """Policy prompt template for one scene kind.

    The returned template still takes ``{question}`` and, with history,
    ``{memory_context}`` and ``{step_count}``; the step budget is filled in here.
    """
    api, guide, note = SCENE_PROMPTS[scene_kind]
    return _template(api, guide, note, use_history).replace("{max_steps}", str(int(max_steps)))


__all__ = [
    "METRIC_API_SPECIFICATION",
    "METRIC_SCENE_REPRESENTATION_NOTE",
    "METRIC_TOOL_USE_GUIDE",
    "MUJOCO_API_SPECIFICATION",
    "MUJOCO_SCENE_REPRESENTATION_NOTE",
    "MUJOCO_TOOL_USE_GUIDE",
    "SCENE_PROMPTS",
    "get_final_answer_prompt",
    "get_policy_spatial_reasoning_prompt",
]
