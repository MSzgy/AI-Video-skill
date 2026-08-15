---
name: ai-video-storyboard
description: Create resumable, character-consistent AI video storyboards with MiniMax H3 through an already-running ComfyUI API. Use when turning a novel, murder-mystery script, scene list, or shot list into sequential text-to-video, image-to-video, or multi-reference video clips; when reference images must be analyzed for character, costume, accessories, background, composition, and visual style before prompting; when the next shot must inherit the previous clip's final frame; or when a long video-generation job needs checkpointing and resume support.
---

# AI Video Storyboard

Turn scene cards into short, sequential MiniMax H3 clips. The bundled runner submits one shot at a time to ComfyUI, stores a state file, extracts each completed clip's final frame, and uses that frame as the next shot's input.

## Analyze every supplied reference image

When `initial_image` or `reference_images` are supplied, inspect the actual pixels with an available vision-capable model before writing the storyboard. Never derive identity, culture, clothing, or setting from filenames or a generic fantasy archetype. If no vision-capable model/tool can inspect every image, pause and ask for either accessible images or user-authored descriptions; do not generate guessed `reference_subjects`.

Read [references/reference-analysis.md](references/reference-analysis.md) and produce its structured analysis for every image. Then:

1. Convert each image's visible subject analysis into the matching ordered `reference_subjects` entry.
2. Put stable cultural setting, architecture, rendering style, palette, and explicit anti-drift constraints in `defaults.base_prompt`.
3. Enumerate exact garment silhouette, layers, neckline, sleeves, waist, lower garment, materials, colors, patterns, armor, jewelry, hair ornaments, and props that must remain unchanged.
4. Distinguish observed facts from user-provided intent. Preserve user-provided names and cultural provenance; do not invent them from appearance alone.
5. Show the analysis and resulting identity/costume lock to the user before starting a long run. Generate only the first two 3–6 second clips for validation unless the user explicitly authorizes the whole sequence.

For multiple images, keep the analysis order identical to `reference_images`. A full-body portrait used only as a subject reference is not a first-frame anchor. When the requested output aspect ratio differs substantially from the references, create or request a composition-correct first-frame image before a long run.

## Expand simple prompts

Accept a short user prompt as creative intent, then read [references/prompt-expansion.md](references/prompt-expansion.md) and expand it into each `shots[].prompt`. Keep the user's requested action and tone; add only visually supported character, exact costume, setting, chronological motion, lighting, material behavior, continuity, and camera details. Never replace image-derived identity or clothing with a generic genre archetype.

Default to `prompt_style: direct`, which uses concise natural-language reference instructions. Use `official` only when explicitly requested for comparison. Default to `quality_preset: quality` (20 steps); use `balanced` (12) or `fast` (8) only when the user prioritizes iteration speed.

Use [assets/01_Z-Image-Turbo_文生图_AMD48G.json](assets/01_Z-Image-Turbo_文生图_AMD48G.json) to create character, costume, and scene reference images for the storyboard. It targets the AMD-safe Z-Image Turbo INT8 model, Qwen 3 4B text encoder, and Z-Image VAE.

Use [assets/05_SeedVR2_3B_INT8_2x_视频超分_AMD48G.json](assets/05_SeedVR2_3B_INT8_2x_视频超分_AMD48G.json) after a shot or a completed sequence to apply 2× temporal video restoration/upscaling. It needs `seedvr2_3b_int8_convrot.safetensors` in `models/diffusion_models/` and `seedvr2_ema_vae_fp16.safetensors` in `models/vae/`.

## Decide the generation mode

| Need | Use |
| --- | --- |
| Start from a written scene | `i2v` with no `initial_image`; H3 produces text-to-video for the first shot. |
| Continue an immediately preceding camera view | `i2v`; the runner automatically supplies the prior clip's final frame. |
| Keep a character, outfit, or style stable across cuts | `ref2v` with 1–3 fixed `reference_images`; the runner also supplies the prior final frame. |
| Force the end composition | Use the native ComfyUI First/Last Image workflow for that individual shot; do not expect the runner to provide a `last_frame` constraint. |

Do not attempt to make a full episode in one request. Use 3–6 second clips, validate the first two clips, then scale out.

Set `defaults.mode` for the first shot and `defaults.continuation_mode` for shots 2 onward. Use `i2v` continuation when exact opening-frame continuity matters most; use `ref2v` continuation when persistent character/costume references matter most. A `shots[].mode` value overrides either default for one shot.

## Prepare the storyboard

1. Read [references/manifest.md](references/manifest.md), then copy and adapt [references/storyboard.template.json](references/storyboard.template.json).
2. Analyze all supplied images using [references/reference-analysis.md](references/reference-analysis.md).
3. Populate ordered `reference_subjects` from the analysis; never use generic labels such as only "empress", "gown", or "fantasy woman".
4. Keep character identity, exact wardrobe, cultural setting, world style, aspect ratio, and prohibited drift in `defaults.base_prompt`.
5. Expand the user's simple intent using [references/prompt-expansion.md](references/prompt-expansion.md), including deliberate camera framing and movement.
6. Place `initial_image` and every `reference_images` file inside the target ComfyUI `input/` directory. Use paths relative to that directory.
7. Keep the same width, height, and base prompt across a connected sequence unless a deliberate scene break is wanted.

## Run safely

The runner does not start, stop, reconfigure, or expose ComfyUI. Confirm that the desired ComfyUI instance and required models are already installed and idle. Keep the API bound to loopback (for example, `127.0.0.1:8190`) or reach it through an authenticated tunnel; ComfyUI's API has no built-in authorization.

Copy `scripts/h3_storyboard_chain.py` and the JSON manifest onto the ComfyUI host. The runner refuses to enqueue while ComfyUI is busy unless `--allow-busy` is explicitly supplied. For the current AMD 48 GB H3 deployment, use:

```bash
cd /workspace/apps/ComfyUI-H3
env H3_COMFY_ROOT=/workspace/apps/ComfyUI-H3 \
    H3_COMFY_INPUT_ROOT=/workspace/apps/ComfyUI-H3/input \
    H3_COMFY_OUTPUT_ROOT=/workspace/output \
    H3_COMFY_API=http://127.0.0.1:8190 \
    /workspace/venvs/h3/bin/python /workspace/tools/h3_storyboard_chain.py \
    /workspace/tools/my-storyboard.json --api http://127.0.0.1:8190
```

For a long job, use the host's normal background-job mechanism. When interrupted, rerun the identical manifest with `--resume`; completed clips with a valid final-frame file are skipped.

Use `--concat` only where `ffmpeg` is installed. Without it, clips and `chain_state.json` are still produced; concatenate them later in an editor or a dedicated post-processing job.

## Check results and recover

After every shot, inspect `output/chains/<name>/chain_state.json`:

- Confirm that `video` and `last_frame` exist for each completed shot.
- If the next shot drifts in identity, switch that sequence to `ref2v`, add a clean character reference image, and keep `reference_image_size` as `match` on AMD 48 GB.
- If a prompt is wrong, choose a new `name` before rerunning. Do not overwrite or resume an earlier run with changed prompts.
- If a ComfyUI job fails, correct the underlying model/node issue, then restart with `--resume`.

## Runtime contract

The script needs Python `requests`; it uses `ffmpeg` for final-frame extraction when available and falls back to PyAV when it is installed. It expects the MiniMax H3 FL2VA model for `i2v`, the Ref2VA model for `ref2v`, the H3 Qwen3-VL text encoder, and both H3 VAEs. See [references/runtime.md](references/runtime.md) before adapting it to a different ComfyUI or model installation.
