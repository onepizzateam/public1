# StackForget GPU campaign

Use an x86-64 Linux terminal with one to four CUDA-visible GPUs, a driver
compatible with CUDA 13, internet access for dependencies and model weights,
and a persistent writable disk. The four A100s can each load one Qwen replica.
The launcher creates separate Python 3.13 environments for vLLM and FastEmbed.
Each replica batches reader requests across up to eight independent claims.
The first batch timing appears as `MAS_CLAIM_BATCH` in each worker log.

From the extracted private handoff or a checkout with the frozen Phi inputs
in `campaign-inputs/`, run:

```bash
python3 scripts/run_papers_gpu.py
```

The command runs the judge on the saved Phi responses, the 40-case development
binding control, then the sealed k=4 evaluation. It checks full matrix coverage
before it writes aggregate results. Judge and snapshot checkpoint files are
kept under `gpu-results/`. Use the same command, directory and GPU count to
resume. The launch command allows 5h55m including environment installation.
GPU reservations are managed by the provider.

After `CAMPAIGN_COMPLETE`, return these private directories or files:

- `gpu-results/paper1/` judge rows and summary
- `gpu-results/paper2/frozen_protocol.json`
- `gpu-results/paper2/exp_mas01_heldout.jsonl`
- `gpu-results/paper2/exp_mas01_heldout.json`
- `gpu-results/paper2/exp_mas01_heldout_contrasts.json`
- `gpu-results/paper2/exp_mas02_collision.json`

Worker output is in `gpu-results/paper2/shard-*/run.log`. Phi service output is
in `gpu-results/paper1/vllm.log`.
