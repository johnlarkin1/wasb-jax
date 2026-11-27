"""Time the Flax port against upstream PyTorch on this machine.

    uv run python -m parity.benchmark [--checkpoint _rnd/wasb_tennis_best.pth.tar]

Reports the median wall time of a forward pass at the model's input size, after warm-up (so JAX
compilation is excluded and reported separately). Speed does not depend on the weight values,
so without ``--checkpoint`` seeded random weights are used.
"""

import argparse
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import jax
import numpy as np
import torch

from parity.metrics import make_inputs
from parity.torch_reference import build_reference, randomize, state_dict_numpy
from wasb_jax import WASB, WASB_CONFIG
from wasb_jax.convert import convert_state_dict, load_torch_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = WASB_CONFIG
    reference = build_reference(config)
    if args.checkpoint is None:
        randomize(reference, args.seed)
    else:
        state = load_torch_checkpoint(args.checkpoint)
        reference.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    variables = convert_state_dict(state_dict_numpy(reference), config)
    model = WASB(config)
    apply = jax.jit(lambda x: model.apply(variables, x, train=False)[0])

    sys.stdout.write(
        f"{platform.machine()} {platform.system()}, {torch.get_num_threads()} torch threads, "
        f"jax {jax.__version__} on {jax.devices()[0].platform}, torch {torch.__version__} on cpu\n"
        f"input {config.input_height}x{config.input_width}, {config.frames_in} frames, "
        f"median of {args.repeats}\n"
    )
    rng = np.random.default_rng(args.seed)
    for batch in args.batch_sizes:
        x = make_inputs(rng, config, batch, config.input_height, config.input_width)
        x_torch = torch.from_numpy(x)
        x_jax = jax.numpy.asarray(x.transpose(0, 2, 3, 1))

        def run_torch(batch_input: torch.Tensor = x_torch) -> None:
            reference(batch_input)

        def run_jax(batch_input: jax.Array = x_jax) -> None:
            apply(batch_input).block_until_ready()

        start = time.perf_counter()
        run_jax()
        compile_s = time.perf_counter() - start
        with torch.inference_mode():
            run_torch()
            torch_ms = _median_ms(run_torch, args.repeats)
        jax_ms = _median_ms(run_jax, args.repeats)
        sys.stdout.write(
            f"batch {batch}: torch {torch_ms:8.1f} ms   jax {jax_ms:8.1f} ms   "
            f"(jax/torch {jax_ms / torch_ms:.2f}x, jax first call {compile_s:.1f} s)\n"
        )
    return 0


def _median_ms(run: Callable[[], None], repeats: int) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


if __name__ == "__main__":
    raise SystemExit(main())
