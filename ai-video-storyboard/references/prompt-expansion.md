# Prompt expansion

Turn each short user instruction into one concise English video prompt. Preserve the user's intent and image-derived facts; do not add a new ethnicity, costume family, architecture, or visual genre that is absent from the references or user request.

## Required content

Write one continuous paragraph in this order:

1. **Opening composition**: shot size, subject placement, pose, environment, and relation to the previous frame.
2. **Identity and wardrobe lock**: retain exact face, hair, garment construction, colors, materials, patterns, ornaments, and props from the analyzed references.
3. **Action timeline**: describe how the motion begins, develops, and settles during the requested duration.
4. **Camera**: specify framing, movement type, direction, speed, amplitude, and whether the shot remains continuous.
5. **Lighting and physical detail**: state only details supported by references or requested by the user.
6. **Anti-drift constraints**: prohibit face replacement, costume redesign, character duplication, abrupt cuts, or unintended style/cultural changes.

Aim for 90–180 English words for one 3–10 second shot. Avoid redundant quality slogans such as `8K`, `4K`, or `60fps` when the workflow output does not use those settings.

## Camera vocabulary

Choose one primary movement per short shot:

| Intent | Camera wording |
| --- | --- |
| Establish the scene | static wide shot or slow push-in |
| Follow forward movement | slow tracking shot at subject speed |
| Reveal surroundings | restrained pull-back or slow pan |
| Focus on an interaction | medium close-up with minimal drift |
| Move around subjects | slow 90–180 degree arc; avoid a full orbit unless necessary |
| Preserve exact continuity | locked camera for the opening beat, then begin a small controlled move |

Do not combine several large camera moves in one short clip. When continuing from a prior frame, explicitly keep the opening camera position and composition before movement begins.

## Audit fields

Keep the user's original text in `shots[].user_prompt` and place the expanded version in `shots[].prompt`. The runner uses `prompt`; `user_prompt` remains an audit trail.
