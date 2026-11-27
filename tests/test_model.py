"""Shape, configuration and training-mode behaviour of the Flax model. No PyTorch needed."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from wasb_jax import WASB, WASB_CONFIG, StageConfig, WASBConfig, init_variables

# Parameter count of the upstream model built from ``configs/model/wasb.yaml``.
UPSTREAM_PARAMETERS = 1_481_427


def test_default_config_matches_upstream_size() -> None:
    variables = init_variables()
    count = sum(
        int(np.prod(a.shape)) for leaves in variables["params"].values() for a in leaves.values()
    )
    assert count == UPSTREAM_PARAMETERS


def test_output_is_one_full_resolution_heatmap_per_frame() -> None:
    variables = init_variables()
    out = WASB().apply(variables, jnp.zeros((2, 64, 96, 9)))
    assert set(out) == {0}
    assert out[0].shape == (2, 64, 96, 3)


def test_wrong_channel_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="NHWC"):
        WASB().apply(init_variables(), jnp.zeros((1, 9, 64, 96)))


def test_train_mode_updates_batch_stats_and_has_gradients() -> None:
    variables = init_variables(seed=1)
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 32, 32, 9))

    def loss(params: dict[str, dict[str, jax.Array]]) -> tuple[jax.Array, dict[str, jax.Array]]:
        out, updates = WASB().apply(
            {"params": params, "batch_stats": variables["batch_stats"]},
            x,
            train=True,
            mutable=["batch_stats"],
        )
        return jnp.mean(out[0] ** 2), updates["batch_stats"]

    (value, new_stats), grads = jax.value_and_grad(loss, has_aux=True)(variables["params"])

    assert np.isfinite(float(value))
    assert float(jnp.abs(grads["conv1"]["kernel"]).max()) > 0.0
    assert not np.allclose(new_stats["bn1"]["mean"], variables["batch_stats"]["bn1"]["mean"])


def test_config_rejects_unsupported_shapes() -> None:
    with pytest.raises(ValueError, match="differ in length"):
        StageConfig("BASIC", (2,), (16, 32))
    with pytest.raises(ValueError, match="changes the width"):
        WASBConfig(
            stages=(
                StageConfig("BASIC", (2, 2), (16, 32)),
                StageConfig("BASIC", (2, 2, 2), (24, 32, 64)),
            )
        )
    with pytest.raises(ValueError, match="out_scales"):
        WASBConfig(out_scales=(4,))
    assert WASB_CONFIG.stages[-1].widths == (16, 32, 64, 128)
