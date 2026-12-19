import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file


CKPT_DIR = Path(__file__).resolve().parents[3] / "data" / "ckpts" / "lightwam" / "wan"


def convert(checkpoint_path: Path, output_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # conv1 is the 1x1 convolution after the encoder; conv2 and decoder.* go the other way.
    state = {
        key: tensor.float().contiguous()
        for key, tensor in checkpoint.items()
        if key.startswith(("encoder.", "conv1."))
    }
    if "encoder.conv1.weight" not in state or "conv1.weight" not in state:
        raise ValueError(f"{checkpoint_path} is not Wan2.1's VAE checkpoint")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, output_path)
    print(f"{checkpoint_path} -> {output_path} ({len(state)} tensors)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the encoder of Wan2.1_VAE.pth to data/ckpts/lightwam/wan/model.safetensors."
    )
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=CKPT_DIR / "Wan2.1_VAE.pth",
        help="default: %(default)s",
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    convert(args.checkpoint, CKPT_DIR / "model.safetensors")


if __name__ == "__main__":
    main()
