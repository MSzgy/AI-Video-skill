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
| `defaults.mode` | No | `i2v` (default) or `ref2v`. Override on an individual shot when necessary. |
| `defaults.width`, `height` | Recommended | Keep these constant in one connected sequence. |
| `defaults.duration_seconds` | Recommended | 1–15; use 3–6 for iteration. |
| `defaults.steps` | Recommended | 1–40. The original H3 baseline is commonly 12. |
| `defaults.reference_image_size` | Ref2V only | `match` or `max`; `match` is the AMD 48 GB baseline. |
| `shots` | Yes | Non-empty ordered list. |
| `shots[].id` | Recommended | Stable short shot identifier. |
| `shots[].prompt` | Yes | Incremental action, camera, expression, and location for this shot. |

## Continuity rules

- Analyze every supplied image with a vision-capable model before creating `reference_subjects`; never guess from filenames or archetype names.
- The previous clip's decoded final frame is automatically used for the next clip's `first_frame`.
- In `ref2v`, fixed references are tagged `<Picture 1>...`; the prior final frame becomes the last picture. Do not manually add conflicting picture tags.
- A new `name` creates a fresh run. `--resume` only resumes a run with the same, unchanged manifest.
- First/last-image endpoint constraints are a separate native ComfyUI workflow; the chained runner supports first-frame inheritance, not an explicit final-frame image.
