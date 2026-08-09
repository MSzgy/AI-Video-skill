# MiniMax H3 / ComfyUI runtime

The bundled script is intentionally tied to the MiniMax H3 nodes and model names used by the AMD ROCm deployment:

```text
diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
vae/minimax_h3_video_vae_fp16.safetensors
vae/minimax_h3_audio_vae_fp32.safetensors
```

Required ComfyUI node types are `MiniMaxH3ImageToVideo`, `MiniMaxH3ReferenceToVideo`, `UNETLoader`, `CLIPLoader`, `VAELoader`, `SamplerCustomAdvanced`, `CreateVideo`, and `SaveVideo`.

Set these only for the command which runs the script:

```text
H3_COMFY_ROOT=/absolute/path/to/ComfyUI
H3_COMFY_API=http://127.0.0.1:8190
```

The runner sends `POST /prompt` and polls `GET /history/<prompt_id>`. It never calls ComfyUI's management endpoints. Configure reverse proxies, authentication, queues, retention, and external storage outside this skill when exposing video jobs to an application.
