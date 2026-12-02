"""Run the remaining frozen Paper 1 and Paper 2 inference on a Linux GPU host."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAS = ROOT / "experiments/mas_memory"
SCRIPTS = ROOT / "scripts"
MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"
PHI_SHA = "945876c7454689a2bd0524a2b09ae9e7c57ed387c62bdff736f0011f738d5b92"
EPISODES = tuple(f"EP{i:02d}" for i in range(8, 16))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stop(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


class Campaign:
    def __init__(self, out, limit):
        self.out = out
        self.deadline = time.monotonic() + limit
        self.env = os.environ.copy() | {
            "PYTHONUNBUFFERED": "1", "MAS_MODEL": MODEL, "MAS_MODEL_REVISION": REVISION,
            "MAS_MAX_MODEL_LEN": "4096", "MAS_TOP_K": "6", "MAS_CUT_CANDIDATES": "24",
            "MAS_RETRIEVER": "fastembed", "HF_HOME": str(out / "model-cache"),
        }

    def remaining(self):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Campaign time cap reached. Keep the output directory to resume.")
        return left

    def spawn(self, stack, args, env=None, log=None):
        self.remaining()
        stream = stack.enter_context(log.open("ab")) if log else None
        print("START", Path(args[0]).name, *map(str, args[1:]), flush=True)
        proc = subprocess.Popen(args, cwd=ROOT, env=env or self.env, start_new_session=True,
                                stdout=stream, stderr=subprocess.STDOUT if stream else None)
        stack.callback(stop, proc)
        return proc

    def run(self, args, env=None):
        with ExitStack() as stack:
            proc = self.spawn(stack, args, env)
            code = proc.wait(timeout=self.remaining())
            if code:
                raise subprocess.CalledProcessError(code, args)

    def ready(self, proc, url, log):
        until = time.monotonic() + min(self.remaining(), 600)
        while time.monotonic() < until:
            if proc.poll() is not None:
                raise RuntimeError(f"Service exited. See {log}")
            try:
                with urllib.request.urlopen(url, timeout=4) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2)
        raise TimeoutError(f"Service did not become ready. See {log}")

    def environment(self):
        uv = shutil.which("uv")
        envs = self.out / "envs"
        if uv is None:
            bootstrap = envs / "bootstrap"
            uv = str(bootstrap / "uv")
            if not Path(uv).is_file():
                installer = self.out / "uv-install.sh"
                self.run(["curl", "--fail", "--silent", "--show-error", "--location",
                          "https://astral.sh/uv/install.sh", "--output", str(installer)])
                self.run(["sh", str(installer)], self.env | {
                    "UV_INSTALL_DIR": str(bootstrap), "UV_NO_MODIFY_PATH": "1",
                })
        specs = (
            ("gpu", ["--torch-backend=cu130", "vllm==0.34.0", "nvidia-cutlass-dsl[cu13]==4.8.0",
                     "transformers>=5.16.1,<5.23.0", "jinja2==3.1.6", "requests"]),
            ("embed", ["fastembed==0.7.4"]),
        )
        for name, deps in specs:
            path = envs / name
            if not (path / "bin/python").exists():
                self.run([uv, "venv", "--python", "3.13", str(path)])
            self.run([uv, "pip", "install", "--python", str(path / "bin/python"), *deps])
        return tuple(str(envs / name / "bin/python") for name, _ in specs)

    def paper1(self, gpu, phi, gpu_id):
        out = self.out / "paper1"
        out.mkdir(exist_ok=True)
        judge = out / "judge_cache01_phi_test.jsonl"
        env = self.env | {"CUDA_VISIBLE_DEVICES": gpu_id}
        if not judge.is_file():
            listen = port()
            base = f"http://127.0.0.1:{listen}"
            log = out / "vllm.log"
            with ExitStack() as stack:
                proc = self.spawn(stack, [
                    gpu, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL,
                    "--revision", REVISION, "--tokenizer-revision", REVISION, "--served-model-name",
                    "mem0-reader", "--dtype", "half", "--tensor-parallel-size", "1",
                    "--max-model-len", "4096", "--quantization", "awq", "--host", "127.0.0.1",
                    "--port", str(listen),
                ], env, log)
                self.ready(proc, base + "/health", log)
                judge_env = env | {"CACHE01_BASE_URL": base + "/v1",
                                   "CACHE01_JUDGE_MODEL": "mem0-reader"}
                script = str(SCRIPTS / "judge_cache01.py")
                self.run([gpu, script, "--live-schema-preflight"], judge_env)
                pending = judge.with_name(judge.stem + ".pending.jsonl")
                self.run([gpu, script, "--input", str(phi), "--output", str(pending)], judge_env)
                pending.replace(judge)
        summary = out / "exp_cache01_phi_test_judge_summary.json"
        self.run([gpu, str(SCRIPTS / "summarize_cache01_judge.py"), "--test-only",
                  "--judge", str(judge), "--output", str(summary)])
        result = out / "exp_cache01.json"
        result.write_text(json.dumps({
            "phi_judge_input_sha256": digest(phi), "phi_judge_rows_sha256": digest(judge),
            "phi_judge_summary": json.loads(summary.read_text(encoding="utf-8")),
        }, indent=2) + "\n", encoding="utf-8")

    def paper2(self, gpu, embed, devices):
        out = self.out / "paper2"
        out.mkdir(exist_ok=True)
        runner = [gpu, str(MAS / "heldout_runner.py")]
        env = self.env | {"MAS_HELDOUT_OUTPUT": str(out)}
        self.run([*runner, "--freeze-only"], env)
        collision = out / "exp_mas02_collision.json"
        if not collision.is_file():
            self.run([*runner, "--collision-only"], env | {"CUDA_VISIBLE_DEVICES": devices[0]})
        listen = port()
        embedding_url = f"http://127.0.0.1:{listen}"
        with ExitStack() as stack:
            log = out / "fastembed.log"
            proc = self.spawn(stack, [embed, str(MAS / "embed_server.py")],
                              env | {"MAS_EMBED_PORT": str(listen), "CUDA_VISIBLE_DEVICES": ""}, log)
            self.ready(proc, embedding_url + "/health", log)
            shards = []
            workers = {}
            for i, device in enumerate(devices):
                shard = out / f"shard-{i}"
                shard.mkdir(exist_ok=True)
                shards.append(shard)
                log = shard / "run.log"
                worker = self.spawn(stack, [*runner, "--episodes", *EPISODES[i::len(devices)]],
                                    env | {"CUDA_VISIBLE_DEVICES": device,
                                           "MAS_HELDOUT_OUTPUT": str(shard),
                                           "MAS_EMBEDDING_URL": embedding_url}, log)
                workers[worker] = log
            while workers:
                self.remaining()
                for worker, log in list(workers.items()):
                    code = worker.poll()
                    if code is None:
                        continue
                    if code:
                        raise RuntimeError(f"Held-out worker exited with code {code}. See {log}")
                    del workers[worker]
                if workers:
                    time.sleep(4)
        self.run([*runner, "--merge", *map(str, shards)], env)
        self.run([gpu, str(SCRIPTS / "analyze_pivot_mas_heldout.py"), "--input",
                  str(out / "exp_mas01_heldout.jsonl"), "--output",
                  str(out / "exp_mas01_heldout_contrasts.json")])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("gpu-results"))
    parser.add_argument("--phi-input", type=Path,
                        default=ROOT / "campaign-inputs/exp_cache01_phi_test.jsonl")
    parser.add_argument("--seconds", type=int, default=21_300)
    args = parser.parse_args()
    if platform.system() != "Linux" or not 1 <= args.seconds <= 21_600:
        parser.error("Use Linux and a wall-time limit of at most 21,600 seconds.")
    phi = args.phi_input.resolve()
    if not phi.is_file() or digest(phi) != PHI_SHA:
        parser.error(f"Missing or incorrect frozen Phi input: {phi}")
    manifest = ROOT / "campaign-manifest.json"
    if manifest.exists():
        for name, expected in json.loads(manifest.read_text(encoding="utf-8")).items():
            if digest(ROOT / name) != expected:
                raise ValueError(f"Campaign file hash mismatch: {name}")
    if shutil.which("nvidia-smi") is None:
        parser.error("The terminal needs a working NVIDIA driver and nvidia-smi.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    campaign = Campaign(out, args.seconds)
    gpu, embed = campaign.environment()
    probe = subprocess.check_output([gpu, "-c", "import torch; print(torch.cuda.device_count())"],
                                    timeout=min(60, campaign.remaining()), text=True)
    count = int(probe.strip().splitlines()[-1])
    if not 1 <= count <= 4:
        raise RuntimeError(f"Expected one to four visible CUDA GPUs, found {count}.")
    visible = campaign.env.get("CUDA_VISIBLE_DEVICES") or ",".join(map(str, range(count)))
    devices = visible.split(",")
    devices = devices[:count]
    layout = out / "device-count.txt"
    if layout.is_file() and layout.read_text().strip() != str(count):
        raise RuntimeError("Resume with the same GPU count or use a fresh output directory.")
    layout.write_text(str(count) + "\n")
    campaign.run([gpu, str(MAS / "preflight_gpu.py")],
                 campaign.env | {"MAS_EXPECTED_GPU_COUNT": str(count)})
    campaign.paper1(gpu, phi, devices[0])
    campaign.paper2(gpu, embed, devices)
    print("CAMPAIGN_COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
