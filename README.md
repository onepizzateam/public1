# StackForget GPU runner

Run from a Linux GPU terminal:

```sh
git clone https://github.com/onepizzateam/public1.git stackforget-a100 && cd stackforget-a100 && python3 -m zipfile -e stackforget-phi-input.zip . && python3 scripts/run_papers_gpu.py
```

The ZIP includes the 40 frozen synthetic Phi trajectories. The launcher verifies
the input against its pinned SHA-256 before installing dependencies. See the
[GPU workflow](scripts/GPU_CAMPAIGN.md) for requirements and results.

MemCut data is distributed with its [license](data/memcut/unzipped/LICENSE)
and [original README](data/memcut/unzipped/README.md).
