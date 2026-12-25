import os
import subprocess
import modal

VLLM_PORT = 8000
MINUTES = 60
MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

hf_cache_vol = modal.Volume.from_name("visrag-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("visrag-vllm-cache", create_if_missing=True)

app = modal.App("visrag-vllm")


@app.function(
    image=vllm_image,
    gpu="L4",
    scaledown_window=3 * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    # Switch between baseline / fp8 / fp8_cached when running Phase 4 benchmarks
    profile = os.environ.get("VLLM_PROFILE", "fp8_cached")
    cmd = [
        "vllm", "serve", MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--max-model-len", "8192",
        "--limit-mm-per-prompt", '{"image": 4}',
        "--enforce-eager",
    ]
    if profile in ("fp8", "fp8_cached"):
        cmd += ["--quantization", "fp8"]
    if profile == "fp8_cached":
        cmd += ["--enable-prefix-caching"]

    print("Starting vLLM:", " ".join(cmd))
    subprocess.Popen(cmd)