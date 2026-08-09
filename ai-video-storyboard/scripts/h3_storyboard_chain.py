#!/usr/bin/env python3
"""Run a MiniMax H3 storyboard as sequential text/image-to-video shots.

Each completed shot contributes its final decoded frame as the first frame of the
next shot.  The script talks to an already-running local ComfyUI server; it does
not start, stop, or modify ComfyUI itself.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import requests


COMFY_ROOT = Path(os.environ.get("H3_COMFY_ROOT", "/comfyui_workspace/ComfyUI-H3"))
DEFAULT_API = os.environ.get("H3_COMFY_API", "http://127.0.0.1:8190")
NATIVE_UNET = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
REFERENCE_UNET = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"


def fail(message: str) -> None:
    raise RuntimeError(message)


def log(message: str) -> None:
    print(f"[chain] {message}", flush=True)


def safe_name(value: str, field: str) -> str:
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    cleaned = "".join(char if char in allowed else "_" for char in value).strip("_")
    if not cleaned:
        fail(f"{field} must contain at least one letter or number")
    return cleaned[:80]


def safe_output_path(output_root: Path, subfolder: str, filename: str) -> Path:
    candidate = (output_root / subfolder / filename).resolve()
    if output_root.resolve() not in candidate.parents:
        fail("ComfyUI returned an unsafe output path")
    return candidate


def as_relative_input(path: Path, input_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(input_root.resolve()).as_posix()
    except ValueError as error:
        raise RuntimeError(f"image is outside ComfyUI input directory: {path}") from error


def valid_length(seconds: float) -> int:
    if not 1 <= seconds <= 15:
        fail("duration_seconds must be between 1 and 15")
    # This is the frame grid proven with the installed H3 node: a 5-second shot
    # uses 124 frames, while a 10-second shot uses 244 frames.
    return math.ceil(seconds * 24 / 4) * 4 + 4


def build_prompt(base_prompt: str, shot_prompt: str) -> str:
    parts = [part.strip() for part in (base_prompt, shot_prompt) if part and part.strip()]
    if not parts:
        fail("every shot needs a prompt, either in defaults.base_prompt or shot.prompt")
    return "\n\n".join(parts)


def reference_prompt(prompt: str, stable_count: int, has_previous_frame: bool) -> str:
    """Add the reference tags required by MiniMax-H3 Reference-to-Video."""
    guidance: list[str] = []
    if stable_count:
        tags = ", ".join(f"<Picture {number}>" for number in range(1, stable_count + 1))
        guidance.append(
            f"Use {tags} as the immutable character/style reference. Preserve identity, face, hair, "
            "outfit, age, and visual style exactly."
        )
    if has_previous_frame:
        guidance.append(
            f"Use <Picture {stable_count + 1}> as the final frame of the prior shot. Continue its "
            "camera position, composition, pose, lighting, and scene naturally."
        )
    if not guidance:
        fail("a ref2v shot needs at least one reference image or a prior/initial frame")
    return "\n\n".join([*guidance, prompt])


def build_graph(
    *,
    prompt: str,
    width: int,
    height: int,
    seconds: float,
    steps: int,
    seed: int,
    output_prefix: str,
    first_frame: str | None,
    mode: str = "i2v",
    stable_references: list[str] | None = None,
    reference_image_size: str = "match",
) -> dict[str, Any]:
    if mode not in {"i2v", "ref2v"}:
        fail("mode must be either 'i2v' or 'ref2v'")
    stable_references = stable_references or []
    if reference_image_size not in {"match", "max"}:
        fail("reference_image_size must be either 'match' or 'max'")

    conditioning: dict[str, Any]
    unet_name = NATIVE_UNET
    if mode == "ref2v":
        references = [*stable_references]
        if first_frame:
            references.append(first_frame)
        conditioning = {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "clip": ["127", 0],
                "vae": ["119", 0],
                "audio_vae": ["120", 0],
                "prompt": reference_prompt(prompt, len(stable_references), bool(first_frame)),
                "width": width,
                "height": height,
                "length": valid_length(seconds),
                "ref_image_size": reference_image_size,
                "ref_images": {},
            },
        }
        for number, reference in enumerate(references):
            node_id = str(140 + number)
            conditioning["inputs"]["ref_images"][f"ref_image_{number}"] = [node_id, 0]
        unet_name = REFERENCE_UNET
    else:
        conditioning = {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["127", 0],
                "vae": ["119", 0],
                "prompt": prompt,
                "width": width,
                "height": height,
                "length": valid_length(seconds),
            },
        }
    graph: dict[str, Any] = {
        "119": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "120": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "121": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["124", 0], "vae": ["120", 0]}},
        "122": {"class_type": "VAEDecode", "inputs": {"samples": ["124", 0], "vae": ["119", 0]}},
        "123": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "124": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["128", 0],
                "guider": ["125", 0],
                "sampler": ["123", 0],
                "sigmas": ["133", 0],
                "latent_image": ["136", 1],
            },
        },
        "125": {"class_type": "BasicGuider", "inputs": {"model": ["126", 0], "conditioning": ["136", 0]}},
        "126": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "127": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax"},
        },
        "128": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "129": {"class_type": "CreateVideo", "inputs": {"images": ["122", 0], "audio": ["121", 0], "fps": 24, "bitdepth": "8"}},
        "92": {
            "class_type": "SaveVideo",
            "inputs": {"video": ["129", 0], "filename_prefix": output_prefix, "format": "mp4", "codec": "auto"},
        },
        "133": {"class_type": "BasicScheduler", "inputs": {"model": ["126", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "136": conditioning,
    }
    if mode == "i2v" and first_frame:
        graph["130"] = {"class_type": "LoadImage", "inputs": {"image": first_frame}}
        conditioning["inputs"]["first_frame"] = ["130", 0]
    if mode == "ref2v":
        references = [*stable_references]
        if first_frame:
            references.append(first_frame)
        for number, reference in enumerate(references):
            graph[str(140 + number)] = {"class_type": "LoadImage", "inputs": {"image": reference}}
    return graph


def submit_and_wait(api: str, graph: dict[str, Any], timeout_seconds: int) -> tuple[str, dict[str, Any]]:
    try:
        response = requests.post(
            f"{api}/prompt",
            json={"prompt": graph, "client_id": f"h3-chain-{uuid.uuid4()}"},
            timeout=30,
        )
        response.raise_for_status()
        prompt_id = response.json()["prompt_id"]
    except (KeyError, requests.RequestException) as error:
        raise RuntimeError(f"could not submit task to ComfyUI: {error}") from error

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            history = requests.get(f"{api}/history/{prompt_id}", timeout=30).json()
        except requests.RequestException as error:
            log(f"history request temporarily failed: {error}")
            time.sleep(10)
            continue
        task = history.get(prompt_id)
        if task and task.get("status", {}).get("completed"):
            if task["status"].get("status_str") != "success":
                fail(f"shot task {prompt_id} did not succeed: {task['status']}")
            return prompt_id, task
        time.sleep(10)
    fail(f"timed out after {timeout_seconds}s waiting for {prompt_id}")


def output_video(task: dict[str, Any], output_root: Path) -> Path:
    images = task.get("outputs", {}).get("92", {}).get("images", [])
    if not images:
        fail("ComfyUI completed the task but did not return SaveVideo output")
    item = images[0]
    path = safe_output_path(output_root, item.get("subfolder", ""), item["filename"])
    if not path.is_file():
        fail(f"ComfyUI returned a missing output file: {path}")
    return path


def extract_last_frame(video: Path, frame: Path) -> None:
    frame.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-vf", "reverse", "-frames:v", "1", str(frame)]
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(f"could not extract final frame from {video}: {error}") from error
    else:
        # Hosted images sometimes omit ffmpeg.  PyAV is a ComfyUI dependency and
        # lets the chain continue without adding a system package.
        try:
            import av

            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                final_frame = None
                for decoded in container.decode(stream):
                    final_frame = decoded
            if final_frame is None:
                fail(f"video has no decodable frames: {video}")
            final_frame.to_image().save(frame)
        except (ImportError, OSError, ValueError) as error:
            raise RuntimeError(f"could not extract final frame from {video}: {error}") from error
    if not frame.is_file() or frame.stat().st_size == 0:
        fail(f"final-frame extraction produced no file: {frame}")


def save_state(path: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def copy_initial_image(value: str, run_input: Path, input_root: Path) -> str:
    source = Path(value).expanduser()
    if not source.is_absolute():
        source = input_root / source
    if not source.is_file():
        fail(f"initial_image does not exist: {source}")
    destination = run_input / f"initial{source.suffix.lower() or '.png'}"
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    return as_relative_input(destination, input_root)


def copy_reference_images(values: Any, run_input: Path, input_root: Path) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, list) or not all(isinstance(value, str) and value.strip() for value in values):
        fail("reference_images must be a list of non-empty image paths")
    references: list[str] = []
    for number, value in enumerate(values, start=1):
        source = Path(value).expanduser()
        if not source.is_absolute():
            source = input_root / source
        if not source.is_file():
            fail(f"reference_images[{number}] does not exist: {source}")
        destination = run_input / f"reference_{number:02d}{source.suffix.lower() or '.png'}"
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        references.append(as_relative_input(destination, input_root))
    return references


def concatenate(videos: list[Path], destination: Path) -> None:
    list_file = destination.with_suffix(".concat.txt")
    list_file.write_text("".join(f"file '{video.as_posix()}'\n" for video in videos), encoding="utf-8")
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(destination)]
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"could not concatenate shots: {error}") from error


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a chained MiniMax H3 storyboard through ComfyUI.")
    parser.add_argument("manifest", type=Path, help="storyboard JSON file")
    parser.add_argument("--api", default=DEFAULT_API, help=f"ComfyUI URL (default: {DEFAULT_API})")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run with the same name")
    parser.add_argument("--concat", action="store_true", help="also create a stream-copy concatenated MP4")
    parser.add_argument("--timeout", type=int, default=7200, help="maximum seconds per shot (default: 7200)")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    shots = manifest.get("shots")
    if not isinstance(shots, list) or not shots:
        fail("manifest.shots must be a non-empty list")
    defaults = manifest.get("defaults", {})
    if not isinstance(defaults, dict):
        fail("manifest.defaults must be an object")

    run_name = safe_name(str(manifest.get("name") or datetime.now().strftime("story_%Y%m%d_%H%M%S")), "name")
    input_root = COMFY_ROOT / "input"
    output_root = COMFY_ROOT / "output"
    run_input = input_root / "chains" / run_name
    run_output = output_root / "chains" / run_name
    state_path = run_output / "chain_state.json"

    if run_output.exists() and not args.resume:
        fail(f"run already exists: {run_output}; use --resume to continue it")
    run_input.mkdir(parents=True, exist_ok=True)
    run_output.mkdir(parents=True, exist_ok=True)

    if args.resume and state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("run_name") != run_name:
            fail("state file does not match this run name")
    else:
        state = {"run_name": run_name, "manifest": manifest, "shots": []}
        save_state(state_path, state)

    initial_image = manifest.get("initial_image")
    initial_relative = copy_initial_image(str(initial_image), run_input, input_root) if initial_image else None
    reference_values = manifest.get("reference_images", defaults.get("reference_images"))
    stable_references = copy_reference_images(reference_values, run_input, input_root)
    completed_videos: list[Path] = []
    previous_frame: str | None = initial_relative

    for index, shot in enumerate(shots, start=1):
        if not isinstance(shot, dict):
            fail(f"shot {index} must be an object")
        shot_id = safe_name(str(shot.get("id") or f"shot_{index:02d}"), f"shots[{index}].id")
        prior = next((item for item in state["shots"] if item.get("index") == index), None)
        if prior and prior.get("video") and prior.get("last_frame"):
            video = Path(prior["video"])
            frame = Path(prior["last_frame"])
            if video.is_file() and frame.is_file():
                log(f"shot {index}/{len(shots)} already complete; resuming from it")
                completed_videos.append(video)
                previous_frame = as_relative_input(frame, input_root)
                continue

        width = int(shot.get("width", defaults.get("width", 480)))
        height = int(shot.get("height", defaults.get("height", 864)))
        seconds = float(shot.get("duration_seconds", defaults.get("duration_seconds", 5)))
        steps = int(shot.get("steps", defaults.get("steps", 12)))
        if not 1 <= steps <= 40:
            fail("steps must be between 1 and 40")
        seed = int(shot.get("seed", defaults.get("seed", 100000 + index)))
        prompt = build_prompt(str(defaults.get("base_prompt", "")), str(shot.get("prompt", "")))
        mode = str(shot.get("mode", defaults.get("mode", "i2v"))).lower()
        reference_image_size = str(
            shot.get("reference_image_size", defaults.get("reference_image_size", "match"))
        ).lower()
        output_prefix = f"chains/{run_name}/{index:02d}_{shot_id}"
        if mode == "ref2v":
            ref_count = len(stable_references) + (1 if previous_frame else 0)
            log(
                f"submitting shot {index}/{len(shots)}: {shot_id}; mode=ref2v; "
                f"references={ref_count}; image_size={reference_image_size}"
            )
        else:
            log(f"submitting shot {index}/{len(shots)}: {shot_id}; mode=i2v; first_frame={previous_frame or 'none (T2V)'}")
        graph = build_graph(
            prompt=prompt,
            width=width,
            height=height,
            seconds=seconds,
            steps=steps,
            seed=seed,
            output_prefix=output_prefix,
            first_frame=previous_frame,
            mode=mode,
            stable_references=stable_references,
            reference_image_size=reference_image_size,
        )
        prompt_id, task = submit_and_wait(args.api.rstrip("/"), graph, args.timeout)
        video = output_video(task, output_root)
        frame = run_input / f"{index:02d}_{shot_id}_last.png"
        extract_last_frame(video, frame)
        completed_videos.append(video)
        previous_frame = as_relative_input(frame, input_root)
        record = {
            "index": index,
            "id": shot_id,
            "prompt_id": prompt_id,
            "video": str(video),
            "last_frame": str(frame),
            "seconds_requested": seconds,
            "steps": steps,
            "seed": seed,
            "mode": mode,
            "reference_image_size": reference_image_size if mode == "ref2v" else None,
        }
        state["shots"] = [item for item in state["shots"] if item.get("index") != index] + [record]
        save_state(state_path, state)
        log(f"shot {index} complete: {video.name}; next first frame: {frame.name}")

    if args.concat:
        final_video = run_output / f"{run_name}_concat.mp4"
        concatenate(completed_videos, final_video)
        state["concat_video"] = str(final_video)
        save_state(state_path, state)
        log(f"concatenated video: {final_video}")
    log(f"storyboard finished: {run_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"[chain] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
