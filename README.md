# wasb-jax

> original reference repo: <https://github.com/nttcom/WASB-SBDT>

A JAX/Flax port of **WASB**, the sports ball detector from
[Widely Applicable Strong Baseline for Sports Ball Detection and Tracking](https://arxiv.org/abs/2311.05237)
(Tarashima et al., BMVC 2023), with a converter for the PyTorch checkpoints published in
[nttcom/WASB-SBDT](https://github.com/nttcom/WASB-SBDT) and a parity check against the original
PyTorch code.

WASB is a small HRNet (1,481,427 parameters). It reads three consecutive RGB frames and returns
one ball heatmap per frame at full input resolution.

## What is here

| Path | What it does |
|---|---|
| `src/wasb_jax/model.py` | The network in Flax (`WASB`, `WASBConfig`). NHWC, inference and training mode. |
| `src/wasb_jax/layers.py` | The building blocks the network is assembled from. |
| `src/wasb_jax/config.py` | Architecture settings and the released configurations. |
| `src/wasb_jax/convert.py` | PyTorch `state_dict` to Flax variables, strict in both directions; `.npz` save and load with provenance metadata. |
| `tests/` | Shapes, configuration errors and converter strictness. Needs no reference model. |
| `parity/` | Development only, not installed: everything that compares against PyTorch. |
| `parity/reference/hrnet_torch.py` | The upstream PyTorch model, unmodified, as the parity reference. |
| `parity/test_parity.py` | Parity on seeded random weights. |
| `parity/check_parity.py` | Parity on a real checkpoint. |
| `parity/benchmark.py` | Forward-pass timing, Flax against PyTorch. |

Not ported yet: the frame preprocessing (resize to 288x512, ImageNet normalisation), the
heatmap post-processing (threshold 0.5, connected components, weighted centroid) and the online
tracker. The network output here is the raw logits; apply a sigmoid for scores.

## Use

```bash
uv sync                       # or: pip install -e ".[torch]"
uv run wasb-jax convert wasb_tennis_best.pth.tar _rnd/wasb_tennis.npz \
    --license "research only: trained on the TrackNet tennis dataset (no stated licence)" \
    --source "https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md"
```

```python
from pathlib import Path

import jax
import jax.numpy as jnp

from wasb_jax import WASB, load_variables

variables, metadata = load_variables(Path("_rnd/wasb_tennis.npz"))
model = WASB()
apply = jax.jit(lambda frames: model.apply(variables, frames, train=False)[0])

frames = jnp.zeros((1, 288, 512, 9))  # three normalised RGB frames on the channel axis
scores = jax.nn.sigmoid(apply(frames))  # (1, 288, 512, 3): one heatmap per frame
```

Every layer is a direct child of `WASB` named with its upstream `state_dict` prefix
(`stage2.0.branches.1.0.conv1`), so the parameter tree is flat and reads one to one against a
PyTorch checkpoint. Convolution kernels are transposed from `(out, in, h, w)` to
`(h, w, in, out)`; batch-norm `weight`, `bias`, `running_mean` and `running_var` become `scale`,
`bias`, `mean` and `var`.

## Parity

Measured on 2026-11-26 on a 4-core x86_64 Linux CPU, float32, jax 0.12.1, flax 0.12.12,
torch 2.15.0, against the unmodified upstream model.

**Published tennis checkpoint** (`wasb_tennis_best.pth.tar`, sha256 `9d391239…2b4bb`),
`parity/check_parity.py`, 4 seeded batches of 2 at 288x512 (24 heatmaps):

| Metric | Worst batch |
|---|---|
| Max abs difference, logits | 5.7e-06 |
| Mean abs difference, logits | 6.6e-07 |
| Max abs difference, sigmoid scores | 6.0e-08 |
| Heatmaps with the same peak pixel | 100% |

The inputs are Gaussian noise, not tennis frames, so the reference logits sit between about
-10.8 and -2.9 (no ball anywhere). This shows the two networks compute the same function on
those inputs; it is not a detection-accuracy measurement.

**Seeded random weights** (`parity/test_parity.py`, runs with `uv run pytest parity`): every tensor is
randomised, including the batch-norm running statistics, so the outputs span a wide range. It
covers the WASB configuration at two input sizes and a second configuration with several
modules per stage and two output scales. A fourth test corrupts one running variance and
confirms the check fails.

## Speed

`parity/benchmark.py`, same machine, CPU only, median of 15 forward passes at 288x512 after
warm-up, two runs:

| Batch | PyTorch (eager) | JAX (jit) | JAX first call |
|---|---|---|---|
| 1 | 417 and 475 ms | 280 and 227 ms | 1.3 s |
| 4 | 2231 and 2115 ms | 881 and 904 ms | 1.7 s |

This is a small shared CPU and the PyTorch side is plain eager mode with no `channels_last` or
`torch.compile`, so read it as "the port is not slower", not as a tuned comparison. **No GPU
or Apple Silicon numbers have been measured.**

## Weights and licences

The code is MIT, as is upstream (see `NOTICE.md`).

I'm trying to get better at jax, and these are pertinent models to some other lighter research
work I'm doing. I don't ship any weights with this repo. Again, this is for research only. If
you convert anything using this repo (`wasb-jax convert`), you'll need to provide the license and
source, and both are stored in the output file that's generated.

Some other repos in a similar gist:

- [rfdetr-jax](https://github.com/johnlarkin1/rfdetr-jax): RF-DETR object detection in Flax/JAX
- [rtmpose-jax](https://github.com/johnlarkin1/rtmpose-jax): RTMPose pose estimation in Flax/JAX

## Known differences from upstream

- Arrays are NHWC.
- In training mode PyTorch updates the running variance with the unbiased batch variance and
  Flax uses the biased one. Inference is unaffected, and so is parity. Fine-tuning will not
  track a PyTorch run bit for bit.
- Deconvolution heads (`NUM_DECONVS > 0`) are not implemented; no released WASB config uses
  them. Configurations that change the width of an existing branch after stage 2 are refused.

## Development

```bash
uv sync
uv run pytest                 # tests/ only: no reference model needed
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

Parity against PyTorch lives in `parity/` and is run separately:

```bash
uv run pytest parity
uv run mypy parity
uv run python -m parity.check_parity _rnd/wasb_tennis_best.pth.tar
uv run python -m parity.benchmark
```

## Authorship

Written by John Larkin with substantial help from Claude, Anthropic's AI model, which wrote much of
the code.
