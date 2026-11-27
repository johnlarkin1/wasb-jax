"""Compare the Flax port with a PyTorch reference on the same inputs.

Framework-neutral on purpose: both sides are passed in as functions from an NCHW NumPy batch to
NCHW NumPy logits, so this module imports neither ``torch`` nor the upstream code.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
import numpy.typing as npt

from wasb_jax import WASB, WASBConfig

FloatArray = npt.NDArray[np.float32]
Forward = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class ParityReport:
    """How far the two implementations are apart on one batch."""

    shape: tuple[int, ...]
    max_abs_logit_diff: float
    mean_abs_logit_diff: float
    max_abs_score_diff: float
    reference_logit_range: tuple[float, float]
    peak_agreement: float

    def lines(self) -> list[str]:
        low, high = self.reference_logit_range
        return [
            f"output shape (NCHW)          {self.shape}",
            f"reference logit range        [{low:.3f}, {high:.3f}]",
            f"max abs diff, logits         {self.max_abs_logit_diff:.3e}",
            f"mean abs diff, logits        {self.mean_abs_logit_diff:.3e}",
            f"max abs diff, sigmoid scores {self.max_abs_score_diff:.3e}",
            f"heatmaps with the same peak  {self.peak_agreement:.1%}",
        ]


def compare(reference: FloatArray, candidate: FloatArray) -> ParityReport:
    """Summarise the difference between two NCHW logit batches."""
    if reference.shape != candidate.shape:
        raise ValueError(f"shapes differ: {reference.shape} and {candidate.shape}")
    ref = reference.astype(np.float64)
    cand = candidate.astype(np.float64)
    diff = np.abs(ref - cand)
    maps = ref.shape[0] * ref.shape[1]
    same_peak = ref.reshape(maps, -1).argmax(axis=1) == cand.reshape(maps, -1).argmax(axis=1)
    return ParityReport(
        shape=tuple(reference.shape),
        max_abs_logit_diff=float(diff.max()),
        mean_abs_logit_diff=float(diff.mean()),
        max_abs_score_diff=float(np.abs(_sigmoid(ref) - _sigmoid(cand)).max()),
        reference_logit_range=(float(ref.min()), float(ref.max())),
        peak_agreement=float(same_peak.mean()),
    )


def _sigmoid(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    # exp(-log(1 + exp(-x))): the plain form overflows for large negative logits.
    return np.exp(-np.logaddexp(0.0, -x))


def make_inputs(
    rng: np.random.Generator, config: WASBConfig, batch: int, height: int, width: int
) -> FloatArray:
    """A seeded NCHW batch on the scale of ImageNet-normalised frames."""
    shape = (batch, config.in_channels, height, width)
    return rng.standard_normal(shape, dtype=np.float32)


def flax_forward(config: WASBConfig, variables: dict[str, Any], scale: int = 0) -> Forward:
    """The Flax model as an NCHW-in, NCHW-out NumPy function, jit-compiled."""
    model = WASB(config)

    @jax.jit
    def apply(x: jax.Array) -> jax.Array:
        # Flax types ``apply`` as returning its variable collections; here it is the heatmaps.
        heatmaps: dict[int, jax.Array] = model.apply(variables, x, train=False)  # type: ignore[assignment]
        return heatmaps[scale]

    def forward(x: FloatArray) -> FloatArray:
        y = np.asarray(apply(jax.numpy.asarray(x.transpose(0, 2, 3, 1))))
        return y.transpose(0, 3, 1, 2)

    return forward
