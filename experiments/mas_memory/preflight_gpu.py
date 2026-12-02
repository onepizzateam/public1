"""No-generation GPU preflight for the X5 vLLM backend.

Run this only inside the selected GPU environment after installation and before
loading model weights. It checks the installed vLLM API against the adapter.
"""
import importlib.metadata as md
import inspect
import os
import subprocess
import sys
from pathlib import Path

MEMCUT_DIR = Path(__file__).resolve().parents[1] / "memcut_headroom"
sys.path.insert(0, str(MEMCUT_DIR))


def main():
    # The cutlass warm-up import runs in a fresh process before engine init.
    cutlass = subprocess.run([sys.executable, "-c", "import cutlass; print('CUTLASS_IMPORT_OK')"],
                             check=False, capture_output=True, text=True)
    if cutlass.returncode != 0 or "CUTLASS_IMPORT_OK" not in cutlass.stdout:
        raise RuntimeError("STOP: fresh-process cutlass import failed: " + cutlass.stderr[-1500:])
    print(cutlass.stdout.strip())
    v = md.version("vllm")
    torch = md.version("torch")
    print("vllm", v, "| torch", torch)
    import torch
    from vllm import LLM, SamplingParams
    devices = torch.cuda.device_count()
    expected_devices = int(os.environ.get("MAS_EXPECTED_GPU_COUNT", "2"))
    if devices != expected_devices:
        raise RuntimeError(f"STOP: expected {expected_devices} CUDA devices, detected {devices}")
    print("CUDA devices", devices)
    print("LLM signature:", inspect.signature(LLM))
    print("SamplingParams signature:", inspect.signature(SamplingParams))
    if "seed" not in inspect.signature(SamplingParams).parameters:
        raise RuntimeError("STOP: installed vLLM lacks SamplingParams(seed=...).")
    if "use_tqdm" not in inspect.signature(LLM.generate).parameters:
        raise RuntimeError("STOP: installed vLLM lacks the expected generate(..., use_tqdm=...) API.")
    from transformers import AutoTokenizer
    model = os.environ.get("MAS_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ")
    revision = os.environ.get("MAS_MODEL_REVISION")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    context = int(os.environ.get("MAS_MAX_MODEL_LEN", "4096"))
    if context != 4096:
        raise RuntimeError(f"STOP: expected the frozen 4,096-token context, got {context}")
    probe = tokenizer.apply_chat_template(
        [{"role": "system", "content": "Answer from the records."},
         {"role": "user", "content": "Records: (none)\nQuestion: preflight"}],
        tokenize=False, add_generation_prompt=True)
    if len(tokenizer(probe, add_special_tokens=False)["input_ids"]) + 256 > context:
        raise RuntimeError("STOP: tokenizer chat template exceeds the frozen context")
    print("tokenizer", model, "revision", revision, "configured_context", context)
    import memcut_headroom as M
    print("adapter import OK:", M.make_vllm_reader.__name__)
    print("PREFLIGHT OK; no model was loaded")


if __name__ == "__main__":
    main()
