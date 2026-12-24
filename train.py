"""Train HP-UniIF one stage at a time."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hpuniif.data import samples, training_pairs
from hpuniif.losses import FUSION_LOSS
from hpuniif.model import APPS, TRAINABLE, build, read_checkpoint, restore, save_model
from hpuniif.supervision import supervisor


def configure(stage, app, previous, device):
    checkpoint = read_checkpoint(previous, stage - 1) if stage > 1 else None
    model = build(stage, app)
    if checkpoint:
        restore(model, checkpoint)
    for name in TRAINABLE[stage]:
        model.get_submodule(name).train().requires_grad_(True)
    return model.to(device)


def optimize(args, model, samples, objective):
    params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"Stage {args.stage} | {sum(p.numel() for p in params):,} trainable parameters"
    )
    lr = args.lr * (args.accumulate / 64) ** 0.5
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = None
    if args.steps > 10:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, total_steps=args.steps, pct_start=0.1, div_factor=10
        )
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.accumulate):
            loss = objective(model, next(samples)) / args.accumulate
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at step {step}")
            loss.backward()
            total += loss.item()
        optimizer.step()
        if scheduler:
            scheduler.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(f"{step}/{args.steps} loss={total:.5f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_model(model, args.output, args.stage, args.app)
            print(f"Saved {args.output}", flush=True)


def training_loss(model, sample, stage, teacher):
    family, inputs, clean, route, labels = sample
    output, z, target = model.training_forward(inputs, clean, family)
    fusion = FUSION_LOSS[family](*clean, output)
    if stage == 1:
        return fusion + F.mse_loss(z, target)
    logits = [
        block[0].prompt_pool.router_logits for block in model.ae.vae.decoder.restore
    ]
    route_id = torch.tensor([route], device=output.device)
    router = torch.stack(
        [F.cross_entropy(scores, route_id, label_smoothing=0.05) for scores in logits]
    ).mean()
    if stage == 2:
        return fusion + F.mse_loss(z, target) + 0.05 * router
    return teacher(output, labels) + 0.1 * fusion + 0.05 * router


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=(1, 2, 3))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--app", choices=APPS, help="Required for Stage 3")
    parser.add_argument(
        "--teacher", type=Path, help="Trusted pretrained YOLOv5 or DeepLabV3 file"
    )
    parser.add_argument("--yolo-dir", type=Path, default=Path("yolov5"))
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("weights"),
        help="Read and write cumulative checkpoints here",
    )
    parser.add_argument(
        "--steps",
        type=positive,
        help="Optimizer updates (200k for Stage 1/2, 250k for Stage 3)",
    )
    parser.add_argument("--save-every", type=positive, default=1000)
    parser.add_argument("--accumulate", type=positive, default=6)
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Peak LR at reference batch size 64"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if (args.stage == 3) != bool(args.app):
        parser.error("Use --app only for Stage 3, where it is required.")
    args.steps = args.steps or (250000 if args.stage == 3 else 200000)
    args.output = args.weights / ((args.app or f"stage{args.stage}") + ".pt")
    random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        groups = training_pairs(args.data, args.app)
        teacher = (
            supervisor(args.app, args.teacher, args.device, args.yolo_dir)
            if args.app
            else None
        )
        torch.manual_seed(args.seed)
        previous = args.weights / f"stage{args.stage - 1}.pt"
        model = configure(args.stage, args.app, previous, args.device)
        batches = samples(args.data, groups, args.app, args.device)
        optimize(
            args, model, batches, lambda m, b: training_loss(m, b, args.stage, teacher)
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
