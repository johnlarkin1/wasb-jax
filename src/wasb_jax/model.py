"""WASB ball detector (a small HRNet) in Flax.

A port of ``src/models/hrnet.py`` from https://github.com/nttcom/WASB-SBDT (MIT). The network
takes ``frames_in`` RGB frames stacked on the channel axis and returns one heatmap of logits per
output frame.

Two things differ from the PyTorch original on purpose:

* Arrays are NHWC, the JAX convention. ``wasb_jax.convert`` transposes the weights.
* Every layer is a direct child of ``WASB`` and is named with the PyTorch ``state_dict`` prefix
  it was ported from (``stage2.0.branches.1.0.conv1``), so the parameter tree is flat and maps
  one to one onto an upstream checkpoint.
"""

from dataclasses import field
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from wasb_jax.config import WASB_CONFIG, WASBConfig
from wasb_jax.layers import batch_norm, block, conv, hr_module, transition


def init_variables(
    config: WASBConfig = WASB_CONFIG, *, seed: int = 0, height: int = 32, width: int = 32
) -> dict[str, Any]:
    """Randomly initialised ``{"params", "batch_stats"}`` for ``config``.

    The network is fully convolutional, so the shapes do not depend on ``height`` and ``width``.
    """
    dummy = jnp.zeros((1, height, width, config.in_channels), jnp.float32)
    variables = WASB(config).init(jax.random.PRNGKey(seed), dummy)
    return {"params": dict(variables["params"]), "batch_stats": dict(variables["batch_stats"])}


class WASB(nn.Module):
    """The WASB network.

    Call with ``(batch, height, width, config.in_channels)`` floats and get a dict from output scale
    to ``(batch, height, width, frames_out)`` heatmap logits (apply a sigmoid for scores).
    Height and width must be divisible by 8 at the default settings. With ``train=True`` the
    batch statistics are used and ``batch_stats`` must be passed as mutable.
    """

    config: WASBConfig = field(default_factory=WASBConfig)

    @nn.compact
    def __call__(self, x: jax.Array, train: bool = False) -> dict[int, jax.Array]:
        cfg = self.config
        if x.ndim != 4 or x.shape[-1] != cfg.in_channels:
            raise ValueError(
                f"expected (batch, height, width, {cfg.in_channels}) NHWC input, got {x.shape}"
            )
        x = conv(cfg.stem_channels, 3, cfg.stem_strides[0], "conv1")(x)
        x = nn.relu(batch_norm(train, "bn1")(x))
        x = conv(cfg.stem_channels, 3, cfg.stem_strides[1], "conv2")(x)
        x = nn.relu(batch_norm(train, "bn2")(x))

        channels = cfg.stem_channels
        for b in range(cfg.stage1.num_blocks[0]):
            x = block(
                cfg.stage1.block, x, channels, cfg.stage1.num_channels[0], train, f"layer1.{b}"
            )
            channels = cfg.stage1.widths[0]

        xs = [x]
        previous = cfg.stage1.widths
        for index, stage in enumerate(cfg.stages):
            xs = transition(xs, previous, stage.widths, train, f"transition{index + 1}")
            for m in range(stage.num_modules):
                xs = hr_module(xs, stage, train, f"stage{index + 2}.{m}")
            previous = stage.widths

        out: dict[int, jax.Array] = {}
        for position, scale in enumerate(cfg.out_scales):
            head = conv(
                cfg.frames_out, cfg.final_kernel, 1, f"final_layers.{position}", use_bias=True
            )
            out[scale] = head(xs[scale])
        return out
