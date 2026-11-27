"""Converter strictness and the save/load round trip."""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch

from wasb_jax import init_variables
from wasb_jax.convert import (
    ConversionError,
    convert_state_dict,
    load_torch_checkpoint,
    load_variables,
    save_variables,
)

FloatArray = npt.NDArray[np.float32]


@pytest.fixture(scope="module")
def state() -> dict[str, FloatArray]:
    return _as_torch_state(init_variables())


def _as_torch_state(variables: dict[str, Any]) -> dict[str, FloatArray]:
    """Seeded noise in the shapes of ``variables``, under PyTorch names and layouts."""
    rng = np.random.default_rng(0)
    state: dict[str, FloatArray] = {}
    for layer, leaves in variables["params"].items():
        for name, array in leaves.items():
            noise = rng.standard_normal(array.shape, dtype=np.float32)
            if name == "kernel":
                state[f"{layer}.weight"] = noise.transpose(3, 2, 0, 1)
            else:
                state[f"{layer}.{'weight' if name == 'scale' else 'bias'}"] = noise
    for layer, stats in variables["batch_stats"].items():
        state[f"{layer}.running_mean"] = rng.standard_normal(stats["mean"].shape, dtype=np.float32)
        state[f"{layer}.running_var"] = rng.random(stats["var"].shape, dtype=np.float32) + 0.5
        state[f"{layer}.num_batches_tracked"] = np.zeros((), np.float32)
    return state


def test_layouts_and_names(state: dict[str, FloatArray]) -> None:
    variables = convert_state_dict(state)

    kernel = variables["params"]["conv1"]["kernel"]
    assert kernel.shape == (3, 3, 9, 64)
    np.testing.assert_array_equal(kernel[1, 2, 4, 7], state["conv1.weight"][7, 4, 1, 2])
    np.testing.assert_array_equal(variables["params"]["bn1"]["scale"], state["bn1.weight"])
    np.testing.assert_array_equal(
        variables["batch_stats"]["layer1.0.downsample.1"]["var"],
        state["layer1.0.downsample.1.running_var"],
    )
    np.testing.assert_array_equal(
        variables["params"]["final_layers.0"]["bias"], state["final_layers.0.bias"]
    )


def test_every_upstream_tensor_is_used(state: dict[str, FloatArray]) -> None:
    variables = convert_state_dict(state)
    converted = sum(len(leaves) for layers in variables.values() for leaves in layers.values())
    upstream = sum(1 for key in state if not key.endswith("num_batches_tracked"))
    assert converted == upstream


def test_data_parallel_prefix_is_stripped(state: dict[str, FloatArray]) -> None:
    prefixed = {f"module.{key}": value for key, value in state.items()}
    assert convert_state_dict(prefixed).keys() == convert_state_dict(state).keys()


def test_missing_key_is_named(state: dict[str, FloatArray]) -> None:
    broken = {k: v for k, v in state.items() if k != "stage2.0.branches.1.0.bn2.running_mean"}
    with pytest.raises(
        ConversionError, match=r"missing batch_stats/stage2\.0\.branches\.1\.0\.bn2"
    ):
        convert_state_dict(broken)


def test_unexpected_key_is_named(state: dict[str, FloatArray]) -> None:
    broken = {**state, "deconv_layers.0.0.0.weight": np.zeros((16, 16, 4, 4), np.float32)}
    with pytest.raises(ConversionError, match=r"unexpected params/deconv_layers"):
        convert_state_dict(broken)


def test_shape_mismatch_is_named(state: dict[str, FloatArray]) -> None:
    broken = {**state, "conv1.weight": np.zeros((64, 3, 3, 3), np.float32)}
    with pytest.raises(ConversionError, match=r"shape of params/conv1/kernel"):
        convert_state_dict(broken)


def test_save_and_load_round_trip(state: dict[str, FloatArray], tmp_path: Path) -> None:
    variables = convert_state_dict(state)
    path = tmp_path / "weights.npz"
    metadata = {"license": "test-only", "source": "seeded random weights"}

    save_variables(path, variables, metadata)
    loaded, loaded_metadata = load_variables(path)

    assert loaded_metadata == metadata
    for collection, layers in variables.items():
        for layer, leaves in layers.items():
            for name, array in leaves.items():
                np.testing.assert_array_equal(loaded[collection][layer][name], array)


def test_load_torch_checkpoint_unwraps_upstream_format(
    state: dict[str, FloatArray], tmp_path: Path
) -> None:
    path = tmp_path / "wasb_best.pth.tar"
    tensors = {key: torch.from_numpy(value) for key, value in state.items()}
    torch.save({"model_state_dict": tensors}, path)

    loaded = load_torch_checkpoint(path)

    assert loaded.keys() == state.keys()
    convert_state_dict(loaded)
