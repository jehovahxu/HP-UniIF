"""HP-UniIF model construction and checkpoint boundaries."""

from pathlib import Path

import torch

from .fusion import HPUniIF

APPS = {"detection": "llvip_det", "segmentation": "msrs_seg"}
ROUTES = [
    "clean",
    "gaussian_blur",
    "motion_blur",
    "downsample",
    "gaussian_noise",
    "rain",
    "haze",
    "snow",
    "low_exposure",
    "low_contrast",
    "nonuniformity",
    "high_exposure",
]
STAGE1 = (
    "ae.vae.fuse",
    "ae.vae.decoder.fuse",
    "ae.vae.decoder.conv_out",
    "ae.family_prompt",
)
STAGE2 = ("controller", "ae.vae.decoder.restore")
EDITORS = "base_model.csc_editors"
PROMPTS = "ae.vae.decoder.task_prompts"
TASK = (PROMPTS, "ae.vae.decoder.task_editors")


TRAINABLE = {1: STAGE1, 2: STAGE2, 3: TASK}


def build(stage, app):
    routes = ROUTES if stage >= 2 else []
    application = APPS[app] if stage == 3 else None
    return HPUniIF(routes, application).eval().requires_grad_(False)


def groups(stage):
    names = list(STAGE1)
    if stage >= 2:
        names.extend((*STAGE2, EDITORS))
    if stage == 3:
        names.extend(TASK)
    return names


def save_model(model, path, stage, app):
    path.parent.mkdir(parents=True, exist_ok=True)
    modules = {name: model.get_submodule(name).state_dict() for name in groups(stage)}
    torch.save({"stage": stage, "app": app, "modules": modules}, path)


def read_checkpoint(path, expected):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Supply a Stage {expected} checkpoint."
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != expected:
        raise ValueError(f"{path} must be a cumulative Stage {expected} checkpoint.")
    return checkpoint


def restore(model, checkpoint):
    for name in groups(checkpoint["stage"]):
        if name not in checkpoint["modules"]:
            raise ValueError(f"Missing checkpoint module: {name}")
        model.get_submodule(name).load_state_dict(checkpoint["modules"][name])


def load_model(path: Path, device):
    checkpoint = read_checkpoint(path, 3)
    app = checkpoint["app"]
    if app not in APPS:
        raise ValueError("Expected a detection or segmentation checkpoint.")
    model = build(3, app)
    restore(model, checkpoint)
    return model.to(device)
