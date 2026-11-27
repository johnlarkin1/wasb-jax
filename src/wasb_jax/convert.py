"""Convert a PyTorch WASB ``state_dict`` to Flax variables, and save or load them.

The conversion itself needs only NumPy. ``load_torch_checkpoint`` is the one function that
imports ``torch``, and it does so lazily, so inference with converted weights has no PyTorch
dependency.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from wasb_jax.config import WASB_CONFIG, WASBConfig
from wasb_jax.model import init_variables

Variables = dict[str, dict[str, dict[str, npt.NDArray[Any]]]]

_WRAPPER_KEYS = ("model_state_dict", "state_dict", "model")
_DATA_PARALLEL_PREFIX = "module."
_MAX_PROBLEMS_SHOWN = 10
_METADATA_KEY = "__metadata__"


class ConversionError(ValueError):
    """The checkpoint does not match the architecture it is being converted to."""


def convert_state_dict(
    state_dict: Mapping[str, npt.ArrayLike], config: WASBConfig = WASB_CONFIG
) -> Variables:
    """Map PyTorch names and layouts onto the Flax tree of ``WASB(config)``.

    Convolution weights go from ``(out, in, height, width)`` to ``(height, width, in, out)``.
    The conversion is strict in both directions: an unexpected key, a missing key or a shape
    mismatch raises ``ConversionError`` and names every offender.
    """
    variables: Variables = {"params": {}, "batch_stats": {}}
    for raw_key, value in state_dict.items():
        key = raw_key.removeprefix(_DATA_PARALLEL_PREFIX)
        layer, _, leaf = key.rpartition(".")
        if leaf == "num_batches_tracked":
            continue
        array = np.asarray(value, dtype=np.float32)
        if leaf == "weight" and array.ndim == 4:
            collection, name, array = "params", "kernel", array.transpose(2, 3, 1, 0)
        elif leaf == "weight" and array.ndim == 1:
            collection, name = "params", "scale"
        elif leaf == "bias":
            collection, name = "params", "bias"
        elif leaf == "running_mean":
            collection, name = "batch_stats", "mean"
        elif leaf == "running_var":
            collection, name = "batch_stats", "var"
        else:
            raise ConversionError(f"cannot place {raw_key!r} with shape {array.shape}")
        variables[collection].setdefault(layer, {})[name] = np.ascontiguousarray(array)

    _check_against_template(variables, config)
    return variables


def load_torch_checkpoint(path: Path) -> dict[str, npt.NDArray[Any]]:
    """Read a ``.pth`` or ``.pth.tar`` file and return its ``state_dict`` as NumPy arrays.

    Loads with ``weights_only=True``, so a checkpoint cannot run code when it is opened.
    """
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "reading a PyTorch checkpoint needs torch: install wasb-jax[torch]"
        ) from exc

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    for wrapper in _WRAPPER_KEYS:
        if isinstance(loaded, dict) and isinstance(loaded.get(wrapper), dict):
            loaded = loaded[wrapper]
            break
    if not isinstance(loaded, dict) or not all(
        isinstance(v, torch.Tensor) for v in loaded.values()
    ):
        raise ConversionError(f"{path} does not hold a state_dict")
    return {str(key): value.numpy() for key, value in loaded.items()}


def save_variables(
    path: Path,
    variables: Mapping[str, Mapping[str, Mapping[str, npt.ArrayLike]]],
    metadata: Mapping[str, str],
) -> None:
    """Write variables to an ``.npz`` file with ``metadata`` (provenance, licence) alongside.

    ``metadata`` is required so that converted weights never lose track of where they came from
    and what licence their training data carries.
    """
    arrays: dict[str, npt.NDArray[Any]] = {
        key: np.asarray(array) for key, array in _flatten(variables).items()
    }
    encoded = json.dumps(dict(metadata), sort_keys=True).encode()
    arrays[_METADATA_KEY] = np.frombuffer(encoded, dtype=np.uint8)
    # numpy types savez's keyword arrays as its ``allow_pickle`` flag; the call itself is fine.
    np.savez(path, **arrays)  # type: ignore[arg-type]


def load_variables(
    path: Path, config: WASBConfig = WASB_CONFIG
) -> tuple[Variables, dict[str, str]]:
    """Read variables written by ``save_variables`` and check them against ``config``."""
    variables: Variables = {"params": {}, "batch_stats": {}}
    metadata: dict[str, str] = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            if key == _METADATA_KEY:
                metadata = json.loads(archive[key].tobytes().decode())
                continue
            collection, layer, name = key.split("/")
            variables.setdefault(collection, {}).setdefault(layer, {})[name] = archive[key]
    _check_against_template(variables, config)
    return variables, metadata


def _check_against_template(variables: Variables, config: WASBConfig) -> None:
    expected = {key: tuple(a.shape) for key, a in _flatten(init_variables(config)).items()}
    actual = {key: tuple(a.shape) for key, a in _flatten(variables).items()}
    problems: list[str] = []
    problems += [f"missing {key}" for key in sorted(expected.keys() - actual.keys())]
    problems += [f"unexpected {key}" for key in sorted(actual.keys() - expected.keys())]
    problems += [
        f"shape of {key} is {actual[key]}, expected {expected[key]}"
        for key in sorted(expected.keys() & actual.keys())
        if actual[key] != expected[key]
    ]
    if problems:
        shown = "; ".join(problems[:_MAX_PROBLEMS_SHOWN])
        hidden = len(problems) - _MAX_PROBLEMS_SHOWN
        more = f" (and {hidden} more)" if hidden > 0 else ""
        raise ConversionError(f"checkpoint does not match the model: {shown}{more}")


def _flatten(variables: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    return {
        f"{collection}/{layer}/{name}": array
        for collection, layers in variables.items()
        for layer, leaves in layers.items()
        for name, array in leaves.items()
    }
