#!/usr/bin/env python3

"""Train a conditional 2.5D SPECT-DDIP model on Lu177 paired data."""

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DSDK_ROOT = os.path.join(REPO_ROOT, "dsdk")
if DSDK_ROOT not in sys.path:
    sys.path.insert(0, DSDK_ROOT)

from baselines.ddip.data.dataset_ddip_spect import DDIPSliceDataset
from deep_kem_experiment import (
    DEFAULT_LU177_TRAIN_ROOT,
    ensure_dir,
    select_case_dirs,
    setup_device,
    write_json,
)
from baselines.ddip.guided_diffusion.script_util import (
    sr_create_model_and_diffusion,
    sr_model_and_diffusion_defaults,
)


def split_indices(length: int, val_ratio: float) -> Dict[str, List[int]]:
    if length < 2 or val_ratio <= 0.0:
        return {"train": list(range(length)), "val": []}
    n_val = max(1, int(round(length * val_ratio)))
    n_val = min(n_val, length - 1)
    indices = list(range(length))
    return {"train": indices[:-n_val], "val": indices[-n_val:]}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Lu177-conditioned SPECT-DDIP baseline.")
    parser.add_argument("--data-root", default=DEFAULT_LU177_TRAIN_ROOT)
    parser.add_argument("--save-dir", default="results/train_spect_ddip")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--num-channels", type=int, default=64)
    parser.add_argument("--num-res-blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attention-resolutions", default="32,16,8")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--save-every", type=int, default=1)
    return parser


def build_model_and_diffusion(image_size: int, args: argparse.Namespace):
    defaults = sr_model_and_diffusion_defaults()
    defaults.update(
        {
            "large_size": image_size,
            "small_size": image_size,
            "learn_sigma": False,
            "diffusion_steps": args.diffusion_steps,
            "num_channels": args.num_channels,
            "num_res_blocks": args.num_res_blocks,
            "dropout": args.dropout,
            "attention_resolutions": args.attention_resolutions,
            "class_cond": False,
            "use_fp16": False,
            "timestep_respacing": "",
            "noise_schedule": "linear",
        }
    )
    model, diffusion = sr_create_model_and_diffusion(**defaults)
    return model, diffusion, defaults


def run_epoch(loader, model, diffusion, optimizer, device: str, train: bool):
    model.train(train)
    total_loss = 0.0
    used = 0
    for batch in loader:
        x_low = batch["x_low"].to(device)
        x_high = batch["x_high"].to(device)
        t = torch.randint(0, diffusion.num_timesteps, (x_high.shape[0],), device=device)
        model_kwargs = {"low_res": x_low}
        if train:
            optimizer.zero_grad(set_to_none=True)
        losses = diffusion.training_losses(model, x_high, t, model_kwargs=model_kwargs)
        loss = losses["loss"].mean()
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += float(loss.detach().cpu().item()) * x_high.shape[0]
        used += x_high.shape[0]
    return {"loss": total_loss / max(used, 1), "used": used}


def main() -> None:
    args = build_parser().parse_args()
    device = setup_device()
    ensure_dir(args.save_dir)

    case_dirs = list(select_case_dirs(args.data_root))
    splits = split_indices(len(case_dirs), args.val_ratio)
    train_dirs = [case_dirs[idx] for idx in splits["train"]]
    val_dirs = [case_dirs[idx] for idx in splits["val"]]

    train_dataset = DDIPSliceDataset(train_dirs)
    val_dataset = DDIPSliceDataset(val_dirs) if val_dirs else None
    image_size = int(train_dataset[0]["x_low"].shape[-1])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if val_dataset is not None
        else None
    )

    model, diffusion, model_defaults = build_model_and_diffusion(image_size, args)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 0
    history = []
    best_val = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint.get("epoch", 0))
        history = checkpoint.get("history", [])
        best_val = float(checkpoint.get("best_val", best_val))

    for epoch in range(start_epoch, args.epochs):
        train_stats = run_epoch(train_loader, model, diffusion, optimizer, device, train=True)
        val_stats = None
        if val_loader is not None:
            with torch.no_grad():
                val_stats = run_epoch(val_loader, model, diffusion, optimizer, device, train=False)
            if val_stats["loss"] < best_val:
                best_val = val_stats["loss"]
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "model_defaults": model_defaults,
                        "history": history,
                        "best_val": best_val,
                    },
                    os.path.join(args.save_dir, "best.pt"),
                )
        history.append({"epoch": epoch + 1, "train": train_stats, "val": val_stats})
        if (epoch + 1) % args.save_every == 0:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "model_defaults": model_defaults,
                    "history": history,
                    "best_val": best_val,
                },
                os.path.join(args.save_dir, f"epoch_{epoch + 1:03d}.pt"),
            )
        print(
            f"[DDIP][epoch {epoch + 1}] train_loss={train_stats['loss']:.6f}"
            + (f" val_loss={val_stats['loss']:.6f}" if val_stats is not None else "")
        )

    final_ckpt = {
        "epoch": args.epochs,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "model_defaults": model_defaults,
        "history": history,
        "best_val": best_val,
    }
    torch.save(final_ckpt, os.path.join(args.save_dir, "last.pt"))
    write_json(
        os.path.join(args.save_dir, "train_summary.json"),
        {
            "epochs": args.epochs,
            "data_root": args.data_root,
            "num_train_cases": len(train_dirs),
            "num_val_cases": len(val_dirs),
            "image_size": image_size,
            "best_val": best_val,
        },
    )
    print("[DONE] SPECT-DDIP Lu177 training finished.")


if __name__ == "__main__":
    main()
