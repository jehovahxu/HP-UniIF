"""Aligned training samples for the fusion backbone and the two applications."""

import random
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from . import corruptions
from .images import pairs, read
from .model import ROUTES

SOURCES = {
    "vi_ir": [
        ("LLVIP/visible/train", "LLVIP/infrared/train"),
        ("MSRS/train/vi", "MSRS/train/ir"),
        ("M3FD/vi", "M3FD/ir"),
    ],
    "multi_exposure": [("SCIE/oe", "SCIE/ue")],
    "multi_focus": [
        ("RealMFF/imageA", "RealMFF/imageB"),
        ("MFI-WHU/source_1", "MFI-WHU/source_2"),
    ],
}


def degrade(images, family):
    if random.random() < (0.2 if family == "vi_ir" else 0.4):
        return images, 0
    extra = {"vi_ir": [8, 9, 10], "multi_exposure": [8, 11], "multi_focus": [9]}
    route = random.choice([*range(1, 8), *extra[family]])
    branch = random.randrange(2)
    if family == "vi_ir" and route in (8, 10):
        branch = int(route == 10)
    severity = random.choices(range(1, 6), weights=[5, 25, 40, 25, 5])[0]
    image = TF.to_pil_image(images[branch])
    array = getattr(corruptions, ROUTES[route])(image, severity)
    result = images.clone()
    result[branch] = TF.to_tensor(np.array(array, dtype=np.uint8, copy=True))
    return result, route


def annotation(root, app, stem, h, w, flip):
    if app == "segmentation":
        with Image.open(root / "MSRS/train/label" / (stem + ".png")) as mask:
            labels = torch.from_numpy(
                np.array(
                    mask.resize((512, 512), Image.Resampling.NEAREST), dtype=np.int64
                )
            )
        if labels.ndim != 2 or ((labels > 8) & (labels != 255)).any():
            raise ValueError(f"{stem}: expected MSRS IDs 0..8 or 255")
        return (labels.flip(1) if flip else labels).unsqueeze(0)
    rows = []
    xml = ET.parse(root / "LLVIP/Annotations" / (stem + ".xml"))
    for obj in xml.findall("object"):
        if obj.findtext("name", "person") != "person":
            continue
        box = obj.find("bndbox")
        x, y, r, b = [
            float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")
        ]
        if r > x and b > y:
            cx = (x + r) / (2 * w)
            rows.append(
                [
                    0,
                    0,
                    1 - cx if flip else cx,
                    (y + b) / (2 * h),
                    (r - x) / w,
                    (b - y) / h,
                ]
            )
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)


def training_pairs(root, app):
    if app:
        a, b = SOURCES["vi_ir"][int(app == "segmentation")]
        return {"vi_ir": pairs(root / a, root / b)}
    result = {}
    for family, folders in SOURCES.items():
        items = []
        for a, b in folders:
            if not (root / a).exists() and not (root / b).exists():
                continue
            if a.startswith("RealMFF"):
                for path in sorted((root / a).glob("*_A.*")):
                    other = root / b / path.name.replace("_A.", "_B.")
                    if not other.is_file():
                        raise FileNotFoundError(other)
                    items.append((path, other))
            else:
                items.extend(pairs(root / a, root / b))
        if not items:
            raise ValueError(
                f"Missing {family} pairs under {root}. See Dataset preparation."
            )
        result[family] = items
    return result


def samples(root, groups, app, device):
    while True:
        family = random.choice(list(groups))
        a, b = random.choice(groups[family])
        pair = torch.stack([read(a), read(b)])
        h, w = pair.shape[-2:]
        flip = random.random() < 0.5
        if app:
            pair = TF.resize(pair, [512, 512], antialias=True)
            target = annotation(root, app, a.stem, h, w, flip).to(device)
        else:
            if min(h, w) < 512:
                pair = TF.resize(pair, 512, antialias=True)
            h, w = pair.shape[-2:]
            pair = TF.crop(
                pair, random.randint(0, h - 512), random.randint(0, w - 512), 512, 512
            )
            if random.random() < 0.5:
                pair = pair.flip(-2)
            target = None
        if flip:
            pair = pair.flip(-1)
        inputs, route = (pair, 0) if app else degrade(pair, family)
        yield (
            family,
            inputs.to(device).split(1),
            pair.to(device).split(1),
            route,
            target,
        )
