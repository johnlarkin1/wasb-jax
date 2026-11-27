"""Check the Flax port against upstream PyTorch on a real checkpoint.

    uv run python -m parity.check_parity _rnd/wasb_tennis_best.pth.tar

Loads the checkpoint into the vendored upstream model and, through the converter, into the Flax
model, runs both on the same seeded inputs and prints the differences. Exits non-zero when the
largest logit difference exceeds ``--tolerance``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from parity.metrics import compare, flax_forward, make_inputs
from parity.torch_reference import build_reference, torch_forward
from wasb_jax import WASB_CONFIG
from wasb_jax.convert import convert_state_dict, load_torch_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()

    config = WASB_CONFIG
    state = load_torch_checkpoint(args.checkpoint)
    reference = build_reference(config)
    reference.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    torch_fn = torch_forward(reference)
    flax_fn = flax_forward(config, convert_state_dict(state, config))

    rng = np.random.default_rng(args.seed)
    worst = 0.0
    for index in range(args.batches):
        x = make_inputs(rng, config, args.batch_size, config.input_height, config.input_width)
        report = compare(torch_fn(x), flax_fn(x))
        worst = max(worst, report.max_abs_logit_diff)
        sys.stdout.write(f"batch {index}\n  " + "\n  ".join(report.lines()) + "\n")
    ok = worst < args.tolerance
    sys.stdout.write(
        f"worst max abs logit diff {worst:.3e} ({'within' if ok else 'OVER'} {args.tolerance:g})\n"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
