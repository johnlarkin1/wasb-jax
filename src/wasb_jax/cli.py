"""Command line entry point: ``wasb-jax convert CHECKPOINT OUTPUT --license ... --source ...``."""

import argparse
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path

from wasb_jax.convert import convert_state_dict, load_torch_checkpoint, save_variables


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wasb-jax", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert", help="convert a PyTorch checkpoint to .npz")
    convert.add_argument("checkpoint", type=Path, help="upstream .pth or .pth.tar file")
    convert.add_argument("output", type=Path, help=".npz file to write")
    convert.add_argument(
        "--license",
        required=True,
        help="licence of the checkpoint, including its training data (stored in the file)",
    )
    convert.add_argument("--source", required=True, help="where the checkpoint came from (URL)")
    args = parser.parse_args(argv)

    variables = convert_state_dict(load_torch_checkpoint(args.checkpoint))
    metadata = {
        "architecture": "wasb-hrnet",
        "license": args.license,
        "source": args.source,
        "source_file": args.checkpoint.name,
        "source_sha256": _sha256(args.checkpoint),
    }
    save_variables(args.output, variables, metadata)
    tensors = sum(len(leaves) for layers in variables.values() for leaves in layers.values())
    sys.stdout.write(f"wrote {tensors} tensors to {args.output}\n")
    return 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
