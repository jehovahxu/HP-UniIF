"""Fuse a single registered pair or two directories of matched images."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.transforms.functional import to_pil_image

from hpuniif.images import pairs, read
from hpuniif.model import load_model


def positions(length):
    last = length - 512
    return [*range(0, last, 256), last]


@torch.inference_mode()
def fuse(model, first, second, device):
    if first.shape != second.shape:
        raise ValueError(
            "Register the two images at the same resolution before fusion."
        )
    h, w = first.shape[-2:]
    images = torch.stack([first, second]).to(device)
    if min(h, w) < 512:
        scale = 512 / min(h, w)
        images = F.interpolate(
            images,
            (round(h * scale), round(w * scale)),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    images = F.pad(images, (128,) * 4, mode="reflect")
    height, width = images.shape[-2:]
    total = images.new_zeros((1, 3, height, width))
    weights = images.new_zeros((1, 1, height, width))
    axis = torch.arange(512, device=device) - 256
    window = torch.exp(-(axis[:, None] ** 2 + axis**2) / (2 * 64**2))
    for y in positions(height):
        for x in positions(width):
            area = (..., slice(y, y + 512), slice(x, x + 512))
            tile = images[area]
            total[area] += model([tile[:1], tile[1:]]) * window
            weights[area] += window
    result = (total / weights.clamp_min_(1e-6))[..., 128:-128, 128:-128]
    if result.shape[-2:] != (h, w):
        result = F.interpolate(
            result, (h, w), mode="bicubic", align_corners=False, antialias=True
        )
    return result[0].clamp(0, 1).cpu()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("first", type=Path, help="Visible image/folder")
    parser.add_argument("second", type=Path, help="Infrared image/folder")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Destination for fused PNG files",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Final Stage 3 checkpoint",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    args = parser.parse_args()
    try:
        inputs = pairs(args.first, args.second)
        if any(
            args.output.resolve() in (a.parent.resolve(), b.parent.resolve())
            for a, b in inputs
        ):
            parser.error("Choose an output directory separate from both inputs.")
        model = load_model(args.weights, args.device)
        args.output.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(args.seed)
        for i, (a, b) in enumerate(inputs, 1):
            output = args.output / (a.stem + ".png")
            result = fuse(model, read(a), read(b), args.device)
            to_pil_image(result.mul(255).round().byte()).save(output)
            print(f"[{i}/{len(inputs)}] {output}")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
