"""Architecture settings and the released configurations."""

from dataclasses import dataclass
from typing import Literal

BlockKind = Literal["BASIC", "BOTTLENECK"]

_RGB_CHANNELS = 3
EXPANSION: dict[BlockKind, int] = {"BASIC": 1, "BOTTLENECK": 4}


@dataclass(frozen=True, slots=True)
class StageConfig:
    """One HRNet stage: ``num_modules`` modules of parallel branches that are fused at the end."""

    block: BlockKind
    num_blocks: tuple[int, ...]
    num_channels: tuple[int, ...]
    num_modules: int = 1

    def __post_init__(self) -> None:
        if len(self.num_blocks) != len(self.num_channels):
            raise ValueError(
                f"num_blocks {self.num_blocks} and num_channels {self.num_channels} "
                "differ in length"
            )
        if self.num_modules < 1 or not self.num_channels:
            raise ValueError(f"empty stage: {self}")

    @property
    def widths(self) -> tuple[int, ...]:
        """Output channels of each branch."""
        return tuple(c * EXPANSION[self.block] for c in self.num_channels)


@dataclass(frozen=True, slots=True)
class WASBConfig:
    """Architecture settings. The defaults are upstream ``src/configs/model/wasb.yaml``."""

    frames_in: int = 3
    frames_out: int = 3
    stem_channels: int = 64
    stem_strides: tuple[int, int] = (1, 1)
    stage1: StageConfig = StageConfig("BOTTLENECK", (1,), (32,))
    stages: tuple[StageConfig, ...] = (
        StageConfig("BASIC", (2, 2), (16, 32)),
        StageConfig("BASIC", (2, 2, 2), (16, 32, 64)),
        StageConfig("BASIC", (2, 2, 2, 2), (16, 32, 64, 128)),
    )
    out_scales: tuple[int, ...] = (0,)
    final_kernel: int = 1
    input_height: int = 288
    input_width: int = 512

    def __post_init__(self) -> None:
        if len(self.stage1.num_channels) != 1:
            raise ValueError("stage1 must have exactly one branch")
        previous = self.stage1.widths
        for index, stage in enumerate(self.stages):
            if len(stage.widths) < len(previous):
                raise ValueError(f"stage {index + 2} has fewer branches than the stage before it")
            # Upstream feeds a width-changing transition from the *last* branch after stage 2,
            # an HRNet quirk no released WASB config exercises. Refuse it instead of guessing.
            if index > 0 and stage.widths[: len(previous)] != previous:
                raise ValueError(
                    f"stage {index + 2} changes the width of an existing branch "
                    f"({previous} to {stage.widths}); this port does not support that"
                )
            previous = stage.widths
        if not self.stages:
            raise ValueError("at least one multi-branch stage is required")
        for scale in self.out_scales:
            if not 0 <= scale < len(self.stages[-1].widths):
                raise ValueError(f"out_scales entry {scale} is not a branch of the last stage")

    @property
    def in_channels(self) -> int:
        """Channels of the input: ``frames_in`` RGB frames stacked on the channel axis."""
        return _RGB_CHANNELS * self.frames_in


WASB_CONFIG = WASBConfig()
