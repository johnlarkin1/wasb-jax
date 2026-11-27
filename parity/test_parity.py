"""The Flax port must reproduce the vendored upstream PyTorch model.

These tests use seeded random weights, so they need no checkpoint and no network. Parity on the
published checkpoints is checked by ``parity/check_parity.py``.
"""

import numpy as np
import pytest

from parity.metrics import compare, flax_forward, make_inputs
from parity.torch_reference import build_reference, randomize, state_dict_numpy, torch_forward
from wasb_jax import WASB_CONFIG, StageConfig, WASBConfig
from wasb_jax.convert import convert_state_dict

# float32 round-off through roughly 40 convolutions; a wrong layer is off by orders more.
LOGIT_TOLERANCE = 1e-3

MULTI_MODULE_CONFIG = WASBConfig(
    frames_in=2,
    frames_out=2,
    stem_channels=32,
    stage1=StageConfig("BOTTLENECK", (2,), (16,)),
    stages=(
        StageConfig("BASIC", (1, 1), (8, 16), num_modules=2),
        StageConfig("BASIC", (2, 1, 1), (8, 16, 32)),
        StageConfig("BASIC", (1, 1, 1, 1), (8, 16, 32, 64), num_modules=2),
    ),
    # Upstream indexes its heads by scale, so it only runs when the scales are 0, 1, ...
    out_scales=(0, 1),
)


@pytest.mark.parametrize(
    ("config", "batch", "height", "width", "seed"),
    [
        (WASB_CONFIG, 2, 288, 512, 0),
        (WASB_CONFIG, 1, 64, 96, 1),
        (MULTI_MODULE_CONFIG, 2, 64, 64, 2),
    ],
)
def test_matches_upstream_pytorch(
    config: WASBConfig, batch: int, height: int, width: int, seed: int
) -> None:
    reference = build_reference(config)
    randomize(reference, seed)
    variables = convert_state_dict(state_dict_numpy(reference), config)
    x = make_inputs(np.random.default_rng(seed), config, batch, height, width)

    for scale in config.out_scales:
        expected = torch_forward(reference, scale)(x)
        report = compare(expected, flax_forward(config, variables, scale)(x))
        spread = expected.max() - expected.min()
        assert spread > 0.1, "degenerate reference output would make parity meaningless"
        assert report.max_abs_logit_diff < LOGIT_TOLERANCE * max(1.0, float(spread))
        assert report.peak_agreement == 1.0


def test_parity_check_catches_a_wrong_weight() -> None:
    reference = build_reference(WASB_CONFIG)
    randomize(reference, 3)
    state = state_dict_numpy(reference)
    state["stage3.0.fuse_layers.0.2.1.running_var"] = (
        state["stage3.0.fuse_layers.0.2.1.running_var"] * 1.5
    )
    variables = convert_state_dict(state, WASB_CONFIG)
    x = make_inputs(np.random.default_rng(3), WASB_CONFIG, 1, 64, 96)

    report = compare(torch_forward(reference)(x), flax_forward(WASB_CONFIG, variables)(x))

    assert report.max_abs_logit_diff > 10 * LOGIT_TOLERANCE
