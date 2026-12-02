# StackForget GPU runner

On the GPU terminal, place the privately supplied `stackforget-phi-input.zip`
beside this checkout and run from its root:

```sh
python3 -m zipfile -e ../stackforget-phi-input.zip . && python3 scripts/run_papers_gpu.py
```

See [GPU workflow](scripts/GPU_CAMPAIGN.md) for requirements and outputs.
MemCut data is distributed with its [license](data/memcut/unzipped/LICENSE)
and [original README](data/memcut/unzipped/README.md).
