"""Build the vendored upstream PyTorch WASB model (``parity/reference/hrnet_torch.py``).

Used by the parity tests and by the scripts beside it. The vendored file is byte-for-byte
upstream, so the config it expects is rebuilt here in the shape of ``configs/model/wasb.yaml``.
"""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import torch

from parity.metrics import FloatArray, Forward
from wasb_jax import StageConfig, WASBConfig

_REFERENCE = Path(__file__).parent / "reference" / "hrnet_torch.py"


class _AttrDict(dict[str, Any]):
    """Upstream reads its config both as ``cfg["MODEL"]`` and as ``cfg.MODEL``."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def build_reference(config: WASBConfig) -> torch.nn.Module:
    """The upstream network in eval mode, with PyTorch's default initialisation."""
    spec = importlib.util.spec_from_file_location("hrnet_torch", _REFERENCE)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_REFERENCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model: torch.nn.Module = module.HRNet(upstream_config(config))
    return model.eval()


def upstream_config(config: WASBConfig) -> _AttrDict:
    """``config`` in the layout the upstream ``HRNet`` constructor reads."""
    if len(config.stages) != 3:
        raise ValueError("the upstream model has exactly three multi-branch stages")
    extra = _AttrDict(
        FINAL_CONV_KERNEL=config.final_kernel,
        PRETRAINED_LAYERS=["*"],
        STEM=_AttrDict(INPLANES=config.stem_channels, STRIDES=list(config.stem_strides)),
        STAGE1=_stage(config.stage1),
        STAGE2=_stage(config.stages[0]),
        STAGE3=_stage(config.stages[1]),
        STAGE4=_stage(config.stages[2]),
        DECONV=_AttrDict(NUM_DECONVS=0, KERNEL_SIZE=[], NUM_BASIC_BLOCKS=2),
    )
    return _AttrDict(
        name="hrnet",
        frames_in=config.frames_in,
        frames_out=config.frames_out,
        out_scales=list(config.out_scales),
        MODEL=_AttrDict(EXTRA=extra, INIT_WEIGHTS=True),
    )


def _stage(stage: StageConfig) -> _AttrDict:
    return _AttrDict(
        NUM_MODULES=stage.num_modules,
        NUM_BRANCHES=len(stage.num_channels),
        BLOCK=stage.block,
        NUM_BLOCKS=list(stage.num_blocks),
        NUM_CHANNELS=list(stage.num_channels),
        FUSE_METHOD="SUM",
    )


def randomize(model: torch.nn.Module, seed: int) -> None:
    """Give every tensor, the batch-norm running statistics included, a seeded non-trivial value.

    Fresh batch-norm layers have mean 0 and variance 1, which would hide a converter that
    dropped or swapped the running statistics.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name.endswith("num_batches_tracked"):
                continue
            noise = torch.randn(tensor.shape, generator=generator)
            if name.endswith("running_var"):
                tensor.copy_(0.5 + noise.abs())
            elif tensor.ndim == 4:
                tensor.copy_(noise * (2.0 / tensor[0].numel()) ** 0.5)
            elif name.endswith("weight"):
                tensor.copy_(1.0 + 0.1 * noise)
            else:
                tensor.copy_(0.1 * noise)


def state_dict_numpy(model: torch.nn.Module) -> dict[str, FloatArray]:
    return {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}


def torch_forward(model: torch.nn.Module, scale: int = 0) -> Forward:
    """The PyTorch model as an NCHW-in, NCHW-out NumPy function."""

    def forward(x: FloatArray) -> FloatArray:
        with torch.no_grad():
            out: FloatArray = model(torch.from_numpy(x))[scale].numpy().astype(np.float32)
        return out

    return forward
