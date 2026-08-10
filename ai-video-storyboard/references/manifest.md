# Storyboard manifest

The runner accepts one JSON object. Paths in `initial_image` and `reference_images` are resolved beneath ComfyUI's `input/` directory.

## Fields

| Field | Required | Meaning |
| --- | --- | --- |
| `name` | Yes | Run identifier: ASCII letters, digits, `_`, `-`. It becomes the output folder name. |
| `initial_image` | No | First-shot input image. Omit for first-shot text-to-video. |
| `reference_images` | No | One to three persistent character/style reference images. Required for useful `ref2v`. |
| `reference_subjects` | With reference images | One vision-derived English description per `reference_images` entry, in identical order. Describe exact visible identity, hair, costume construction, materials, colors, patterns, accessories, and props. |
| `defaults` | Yes | Shared quality and continuity settings. |
| `defaults.base_prompt` | Recommended | Stable character, wardrobe, visual style, and artifact constraints. |
| `defaults.mode` | No | First-shot mode: `i2v` (default) or `ref2v`. |
| `defaults.continuation_mode` | No | Mode for shot 2 onward: `i2v` for stronger first-frame continuity or `ref2v` for persistent references. Defaults to `defaults.mode`. |
| `defaults.prompt_style` | No | `direct` (default) or `official`. Direct uses concise natural-language reference instructions. |
| `defaults.quality_preset` | No | `quality` (default, 20 steps), `balanced` (12), or `fast` (8). Explicit `steps` overrides it. |
| `defaults.width`, `height` | Recommended | Keep these constant in one connected sequence. |
| `defaults.duration_seconds` | Recommended | 1–15; use 3–6 for iteration. |
| `defaults.steps` | Recommended | 1–40. The original H3 baseline is commonly 12. |
| `defaults.reference_image_size` | Ref2V only | `match` or `max`; `match` is the AMD 48 GB baseline. |
| `shots` | Yes | Non-empty ordered list. |
| `shots[].id` | Recommended | Stable short shot identifier. |
| `shots[].user_prompt` | Recommended | Original short user instruction retained for audit. |
| `shots[].prompt` | Yes | Vision-aware expanded action, composition, camera, lighting, continuity, and anti-drift prompt. Falls back to `user_prompt` when absent. |
| `shots[].mode` | No | Per-shot `i2v` or `ref2v` override. |

## Continuity rules

- Analyze every supplied image with a vision-capable model before creating `reference_subjects`; never guess from filenames or archetype names.
- Expand simple prompts using `prompt-expansion.md`; retain the original in `shots[].user_prompt`.
- The previous clip's decoded final frame is automatically used for the next clip's `first_frame`.
- In `ref2v`, fixed references are tagged `<Picture 1>...`; the prior final frame becomes the last picture. Do not manually add conflicting picture tags.
- A new `name` creates a fresh run. `--resume` only resumes a run with the same, unchanged manifest.
- First/last-image endpoint constraints are a separate native ComfyUI workflow; the chained runner supports first-frame inheritance, not an explicit final-frame image.
