"""Frozen supervision networks used only during Stage 3 training."""

import sys

import torch
from torch.nn import functional as F


def supervisor(app, path, device, yolo_dir):
    if not path or not path.is_file():
        raise ValueError(
            "Stage 3 requires --teacher with the trained supervisor weights."
        )
    if app == "segmentation":
        from torchvision.models.segmentation import deeplabv3_resnet50

        net = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=9)
        # Original IF-DeepLabV3 checkpoints contain argparse metadata.
        data = torch.load(path, map_location="cpu", weights_only=False)
        state = data.get("model", data)
        net.load_state_dict(
            {k: v for k, v in state.items() if not k.startswith("aux_classifier.")}
        )
        net.to(device).eval().requires_grad_(False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

        def segmentation(images, masks):
            return F.cross_entropy(
                net((images - mean) / std)["out"], masks, ignore_index=255
            )

        return segmentation

    if not (yolo_dir / "models/yolo.py").is_file():
        raise ValueError("Point --yolo-dir to the LLVIP YOLOv5 source directory.")
    sys.path.insert(0, str(yolo_dir.resolve()))
    from utils.loss import ComputeLoss

    data = torch.load(path, map_location="cpu", weights_only=False)
    net = (
        (data.get("ema") or data["model"])
        .float()
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    net.hyp = {
        "box": 0.05,
        "cls": 0.5,
        "cls_pw": 1.0,
        "obj": 1.0,
        "obj_pw": 1.0,
        "fl_gamma": 0.0,
        "anchor_t": 4.0,
        "label_smoothing": 0.0,
    }
    # Return raw anchor predictions while keeping the backbone in eval mode.
    net.model[-1].train()
    criterion = ComputeLoss(net)

    def detection(images, boxes):
        images = F.interpolate(images, (640, 640), mode="bilinear", align_corners=False)
        return criterion(net(images.clamp(0, 1)), boxes)[0].mean()

    return detection
