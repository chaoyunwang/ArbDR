"""
Sequential 3-stage training script for ArbDR using HuggingFace Accelerate.

Paper Sec. IV-A training schedule:
- Stage 1 (`--stage lnet`): 30 epochs on large-scale/background-composited samples.
- Stage 2 (`--stage cnet`): 30 epochs on boundary-cropped samples.
- Stage 3 (`--stage fnet`): 10 epochs initialized from converged C-Net weights (no L_Affine).
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed

from arbdr.geometry import bilinear_unwarping, compose_grids
from arbdr.losses import ArbDRLoss
from arbdr.model import IMG_SIZE, ArbDRNet, load_arbdr_model
from data import Doc3DDataset, MixDataset, UVDocDataset


def build_dataloader(args: argparse.Namespace) -> torch.utils.data.DataLoader:
    datasets = []
    if args.data_to_use in {"doc3d", "both"}:
        if not args.data_path_doc3d:
            raise ValueError("--data_path_doc3d is required when --data_to_use is doc3d or both")
        datasets.append(
            Doc3DDataset(
                data_path=args.data_path_doc3d,
                split="train",
                stage=args.stage,
                bg_dir=args.bg_dir,
                bg_txt=args.bg_txt,
                appearance_augmentation=args.appearance_aug,
            )
        )
    if args.data_to_use in {"uvdoc", "both"}:
        if not args.data_path_uvdoc:
            raise ValueError("--data_path_uvdoc is required when --data_to_use is uvdoc or both")
        datasets.append(
            UVDocDataset(
                data_path=args.data_path_uvdoc,
                stage=args.stage,
                bg_dir=args.bg_dir,
                bg_txt=args.bg_txt,
                appearance_augmentation=args.appearance_aug,
            )
        )

    dataset = datasets[0] if len(datasets) == 1 else MixDataset(datasets[0], datasets[1])
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
    )


def forward_stage(model: ArbDRNet, imgs: torch.Tensor, stage: str) -> torch.Tensor:
    raw = model.module if hasattr(model, "module") else model
    if stage == "lnet":
        return raw.forward_lnet(imgs)
    if stage == "cnet":
        return raw.forward_cnet(imgs)
    if stage == "fnet":
        with torch.no_grad():
            coarse_grid = raw.forward_cnet(imgs)
            coarse_unwarped = bilinear_unwarping(imgs, coarse_grid, IMG_SIZE)
        local_grid = raw.forward_fnet(coarse_unwarped)
        return compose_grids(coarse_grid, local_grid, padding_mode="reflection")
    raise ValueError(f"Unknown stage '{stage}'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ArbDR Sequential Training")
    parser.add_argument("--stage", type=str, required=True, choices=["lnet", "cnet", "fnet"])
    parser.add_argument("--data_to_use", type=str, default="both", choices=["both", "doc3d", "uvdoc"])
    parser.add_argument("--data_path_doc3d", type=str, default="")
    parser.add_argument("--data_path_uvdoc", type=str, default="")
    parser.add_argument("--bg_dir", type=str, default=None, help="Indoor background images directory.")
    parser.add_argument("--bg_txt", type=str, default=None, help="Optional image_list.txt under bg_dir.")

    parser.add_argument("--epochs", type=int, default=None, help="Defaults: 30 for lnet/cnet, 10 for fnet.")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=9,
        help="Per-GPU batch size (use 9 on 4 GPUs for paper global batch size 36; 36 on 1 GPU).",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (-1 to disable).")

    parser.add_argument("--alpha", type=float, default=1.0, help="Weight for L_2D.")
    parser.add_argument("--beta", type=float, default=0.05, help="Weight for L_SSIM.")
    parser.add_argument("--gamma", type=float, default=0.2, help="Weight for L_AL.")
    parser.add_argument("--lam", type=float, default=5.0, help="Weight for L_Affine (lnet/cnet only).")

    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to load before training.")
    parser.add_argument(
        "--init_fnet_from_cnet",
        action="store_true",
        help="Copy C-Net weights into F-Net after loading --resume (for starting Stage 3).",
    )
    parser.add_argument("--output_dir", type=str, default="./runs/arbdr")
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=0, help="Optional cap on steps per epoch (0 = full epoch).")
    parser.add_argument(
        "--appearance_aug",
        nargs="*",
        default=["visual", "color"],
        choices=["shadow", "blur", "visual", "noise", "color"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    epochs = args.epochs if args.epochs is not None else (10 if args.stage == "fnet" else 30)

    if args.seed >= 0:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        set_seed(args.seed)

    ddp_kwargs = DistributedDataParallelKwargs(broadcast_buffers=False, find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(
                f"Resume checkpoint not found: '{args.resume}'. Please provide an exact .pkl file path."
            )
        model = load_arbdr_model(args.resume, device="cpu", strict=False)
        accelerator.print(f"Loaded checkpoint from {args.resume}")
    else:
        model = ArbDRNet(num_filter=32, kernel_size=5)

    if args.stage == "fnet" and args.init_fnet_from_cnet:
        model.init_fnet_from_cnet()
        accelerator.print("Initialized F-Net weights from C-Net.")

    model.set_trainable_stage(args.stage)
    criterion = ArbDRLoss(
        stage=args.stage,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        lam=args.lam,
    )

    trainloader = build_dataloader(args)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.0, total_iters=max(1, epochs)
    )

    model, optimizer, trainloader = accelerator.prepare(model, optimizer, trainloader)
    criterion = criterion.to(accelerator.device)

    out_dir = Path(args.output_dir) / args.stage
    if accelerator.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0

        for step, (imgs, gt_unwarped, gt_grid) in enumerate(trainloader, start=1):
            imgs = imgs.to(accelerator.device, non_blocking=True)
            gt_unwarped = gt_unwarped.to(accelerator.device, non_blocking=True)
            gt_grid = gt_grid.to(accelerator.device, non_blocking=True)

            optimizer.zero_grad()
            pred_grid = forward_stage(model, imgs, args.stage)
            loss, metrics = criterion(pred_grid, gt_grid, imgs, gt_unwarped)

            accelerator.backward(loss)
            optimizer.step()

            running_loss += metrics["total"]
            steps += 1

            if accelerator.is_main_process and (step % args.log_interval == 0 or step == 1):
                msg = f"[Stage {args.stage}][Ep {epoch}/{epochs}][Step {step}] " + " ".join(
                    f"{k}={v:.5f}" for k, v in metrics.items()
                )
                accelerator.print(msg)

            if args.max_steps > 0 and step >= args.max_steps:
                break

        scheduler.step()
        avg_loss = running_loss / max(1, steps)
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            ckpt_path = out_dir / f"ep_{epoch}_{avg_loss:.5f}.pkl"
            torch.save({"epoch": epoch, "stage": args.stage, "model_state": unwrapped.state_dict()}, ckpt_path)
            accelerator.print(f"Saved checkpoint: {ckpt_path} (avg_loss={avg_loss:.5f})")


if __name__ == "__main__":
    main()
