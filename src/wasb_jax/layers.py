"""Building blocks. Each creates its Flax layers under the module that calls it."""

import flax.linen as nn
import jax
import jax.numpy as jnp

from wasb_jax.config import EXPANSION, BlockKind, StageConfig

# PyTorch ``BatchNorm2d(momentum=0.1)`` keeps 0.9 of the running value, which is Flax's 0.9.
_BN_MOMENTUM = 0.9
_BN_EPSILON = 1e-5


def transition(
    xs: list[jax.Array],
    previous: tuple[int, ...],
    current: tuple[int, ...],
    train: bool,
    prefix: str,
) -> list[jax.Array]:
    """Adapt the branches of one stage to the next, adding a stride-2 branch when it is wider."""
    out: list[jax.Array] = []
    for i, width in enumerate(current):
        if i < len(previous):
            x = xs[i]
            if width != previous[i]:
                x = conv(width, 3, 1, f"{prefix}.{i}.0")(x)
                x = nn.relu(batch_norm(train, f"{prefix}.{i}.1")(x))
        else:
            x = xs[-1]
            steps = i + 1 - len(previous)
            for j in range(steps):
                features = width if j == steps - 1 else previous[-1]
                x = conv(features, 3, 2, f"{prefix}.{i}.{j}.0")(x)
                x = nn.relu(batch_norm(train, f"{prefix}.{i}.{j}.1")(x))
        out.append(x)
    return out


def hr_module(xs: list[jax.Array], stage: StageConfig, train: bool, prefix: str) -> list[jax.Array]:
    """``HighResolutionModule``: run each branch, then exchange information across them."""
    branches = [
        _branch(x, stage, index, train, f"{prefix}.branches.{index}") for index, x in enumerate(xs)
    ]
    if len(branches) == 1:
        return branches
    return [
        _fuse(branches, target, stage.widths, train, f"{prefix}.fuse_layers.{target}")
        for target in range(len(branches))
    ]


def _branch(x: jax.Array, stage: StageConfig, index: int, train: bool, prefix: str) -> jax.Array:
    for b in range(stage.num_blocks[index]):
        x = block(
            stage.block, x, stage.widths[index], stage.num_channels[index], train, f"{prefix}.{b}"
        )
    return x


def _fuse(
    branches: list[jax.Array], target: int, widths: tuple[int, ...], train: bool, prefix: str
) -> jax.Array:
    """Sum every branch after bringing it to the resolution and width of branch ``target``."""
    terms = [
        _resample(branch, (source, target), widths, train, f"{prefix}.{source}")
        for source, branch in enumerate(branches)
    ]
    return nn.relu(sum(terms[1:], start=terms[0]))


def _resample(
    x: jax.Array, branch_pair: tuple[int, int], widths: tuple[int, ...], train: bool, prefix: str
) -> jax.Array:
    """Bring branch ``source`` to the resolution and width of branch ``target``."""
    source, target = branch_pair
    if source == target:
        return x
    if source > target:
        x = batch_norm(train, f"{prefix}.1")(conv(widths[target], 1, 1, f"{prefix}.0")(x))
        return _upsample_nearest(x, 2 ** (source - target))
    halvings = target - source
    for k in range(halvings):
        is_last = k == halvings - 1
        x = conv(widths[target] if is_last else widths[source], 3, 2, f"{prefix}.{k}.0")(x)
        x = batch_norm(train, f"{prefix}.{k}.1")(x)
        if not is_last:
            x = nn.relu(x)
    return x


def block(
    kind: BlockKind, x: jax.Array, in_channels: int, planes: int, train: bool, prefix: str
) -> jax.Array:
    """A residual block (``BasicBlock`` or ``Bottleneck`` upstream), stride 1."""
    out_channels = planes * EXPANSION[kind]
    residual = x
    if kind == "BASIC":
        out = nn.relu(batch_norm(train, f"{prefix}.bn1")(conv(planes, 3, 1, f"{prefix}.conv1")(x)))
        out = batch_norm(train, f"{prefix}.bn2")(conv(planes, 3, 1, f"{prefix}.conv2")(out))
    else:
        out = nn.relu(batch_norm(train, f"{prefix}.bn1")(conv(planes, 1, 1, f"{prefix}.conv1")(x)))
        out = nn.relu(
            batch_norm(train, f"{prefix}.bn2")(conv(planes, 3, 1, f"{prefix}.conv2")(out))
        )
        out = batch_norm(train, f"{prefix}.bn3")(conv(out_channels, 1, 1, f"{prefix}.conv3")(out))
    if in_channels != out_channels:
        residual = conv(out_channels, 1, 1, f"{prefix}.downsample.0")(x)
        residual = batch_norm(train, f"{prefix}.downsample.1")(residual)
    return nn.relu(out + residual)


def _upsample_nearest(x: jax.Array, factor: int) -> jax.Array:
    return jnp.repeat(jnp.repeat(x, factor, axis=1), factor, axis=2)


def conv(features: int, kernel: int, stride: int, name: str, *, use_bias: bool = False) -> nn.Conv:
    pad = kernel // 2
    return nn.Conv(
        features,
        (kernel, kernel),
        strides=(stride, stride),
        padding=((pad, pad), (pad, pad)),
        use_bias=use_bias,
        name=name,
    )


def batch_norm(train: bool, name: str) -> nn.BatchNorm:
    return nn.BatchNorm(
        use_running_average=not train, momentum=_BN_MOMENTUM, epsilon=_BN_EPSILON, name=name
    )
