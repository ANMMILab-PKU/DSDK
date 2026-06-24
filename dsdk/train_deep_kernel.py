#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Train a prompt-aware CNN support generator for Deep-KEM on Lu177.

The paper release trains the support generator with differentiable
projection-domain supervision. KEM reconstruction remains available as a
monitoring path only.
"""

import argparse
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from pytomography.algorithms import KEM
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.projectors.shared import KEMSystemMatrix

from data.dataset_fp import FPKernelDataset
from deep_kem_experiment import (
    DEFAULT_KEM_PARAMS,
    DEFAULT_LU177_TRAIN_ROOT,
    SUPPORTED_DATASET_FORMATS,
    SUPPORTED_DOSE_SAMPLING,
    SUPPORTED_PROMPT_MODES,
    build_kem_transform,
    build_lu177_system_matrix,
    build_network_input,
    build_prompt_config,
    build_prompt_payload,
    build_support_volume,
    clamp_nonnegative,
    collate_case_list,
    compute_count_prompt_from_projection,
    crop_from_object_meta,
    detect_dataset_format,
    ensure_dir,
    estimate_count_prompt_range,
    load_case_projection,
    load_model_checkpoint,
    pad_to_object_meta,
    parse_dose_levels_arg,
    print_support_stats,
    resolve_output_dir,
    resolve_prompt_input_channels,
    save_checkpoint,
    save_prompt_config,
    setup_device,
    str2bool,
    summarize_case,
    write_json,
)
from nets.unet3d_kernel import UNet3DKernel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Deep-KEM support-learning branches.")
    parser.add_argument("--data-root", default=DEFAULT_LU177_TRAIN_ROOT)
    parser.add_argument("--save-dir", default="")
    parser.add_argument("--output-root", default="results/train_support_experiment")
    parser.add_argument(
        "--support-mode",
        choices=["initial_only"],
        default="initial_only",
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--kem-iters", type=int, default=10)
    parser.add_argument("--kem-subsets", type=int, default=4)
    parser.add_argument("--sigma-support", type=float, default=2.0)
    parser.add_argument("--sigma-distance", type=float, default=1.2)
    parser.add_argument("--top-n", type=int, default=60)
    parser.add_argument("--feat-reg", type=float, default=1e-4)
    parser.add_argument(
        "--supervision-loss",
        choices=["nmse", "l1", "mse"],
        default="nmse",
        help="Differentiable projection-domain loss for support supervision.",
    )
    parser.add_argument(
        "--projection-normalize",
        choices=["total", "none"],
        default="total",
        help="Normalize predicted/target projections before loss_sup.",
    )

    parser.add_argument("--dataset-format", choices=SUPPORTED_DATASET_FORMATS, default="auto")
    parser.add_argument("--dose-levels", default="1e5,1e6,1e7,1e8")
    parser.add_argument("--dose-sampling", choices=SUPPORTED_DOSE_SAMPLING, default="random")
    parser.add_argument("--use-prompts", type=str2bool, default=False)
    parser.add_argument("--prompt-mode", choices=SUPPORTED_PROMPT_MODES, default="none")
    parser.add_argument("--count-prompt-min", type=float, default=None)
    parser.add_argument("--count-prompt-max", type=float, default=None)
    parser.add_argument("--auto-count-prompt-range", action="store_true")
    parser.add_argument("--window", default="")
    parser.add_argument(
        "--debug-mode",
        action="store_true",
        help="Run one differentiable projection-supervision debug pass and exit.",
    )
    return parser


def split_indices(length: int, val_ratio: float) -> Dict[str, List[int]]:
    if length < 2 or val_ratio <= 0.0:
        return {"train": list(range(length)), "val": []}
    n_val = max(1, int(round(length * val_ratio)))
    n_val = min(n_val, length - 1)
    indices = list(range(length))
    return {"train": indices[:-n_val], "val": indices[-n_val:]}


def collect_projection_paths(dataset: FPKernelDataset, subset_indices: Sequence[int]) -> List[str]:
    paths: List[str] = []
    if dataset.dataset_format == "legacy":
        for index in subset_indices:
            item = dataset.get_case_item(index)
            paths.append(item["proj_low_path"])
        return paths

    if dataset.dose_sampling == "expand":
        for subset_index in subset_indices:
            case_index, dose_level = dataset.expand_items[subset_index]
            item = dataset.case_items[case_index]
            paths.append(item["dose_entries"][dose_level]["proj_path"])
        return paths

    for index in subset_indices:
        item = dataset.get_case_item(index)
        for dose_level in item["available_dose_levels"]:
            paths.append(item["dose_entries"][dose_level]["proj_path"])
    return paths


def log_dataset_prompt_overview(args: argparse.Namespace, dataset: FPKernelDataset, train_indices: Sequence[int]) -> None:
    print(f"[INFO] dataset_format={dataset.dataset_format}")
    print(f"[INFO] data_root={args.data_root}")
    print(f"[INFO] dose_levels={args.dose_levels}")
    print(f"[INFO] dose_sampling={args.dose_sampling}")
    print(f"[INFO] use_prompts={args.use_prompts}")
    print(f"[INFO] prompt_mode={args.prompt_mode}")
    print(f"[INFO] window_prompt={args.window or '<none>'}")

    if dataset.dataset_format != "multidose":
        return
    for index in train_indices:
        item = dataset.get_case_item(index)
        if item["dataset_format"] != "multidose":
            continue
        print(f"[SANITY][{item['patient_id']}] multi-dose count scan")
        for dose_level in item["available_dose_levels"]:
            proj_path = item["dose_entries"][dose_level]["proj_path"]
            proj = np.load(proj_path)
            total_counts = float(np.sum(proj, dtype=np.float64))
            raw = compute_count_prompt_from_projection(proj)
            print(f"  dose={dose_level} total_counts={total_counts:.4e} count_prompt_raw={raw:.6f}")
        break


def run_prompt_sanity_checks(
    model: UNet3DKernel,
    sample: Dict[str, torch.Tensor],
    device: str,
    args: argparse.Namespace,
) -> None:
    if not args.use_prompts:
        print(f"[SANITY] no-prompt input_channels={model.enc1.net[0].in_channels}")
        return
    x_init = sample["x_init"].to(device).squeeze(0)
    with torch.no_grad():
        low_input = build_network_input(
            x_init,
            args.support_mode,
            auxiliary_channel_np=None,
            use_prompts=True,
            prompt_mode=args.prompt_mode,
            count_prompt_norm=0.05,
            window_prompt=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )
        high_input = build_network_input(
            x_init,
            args.support_mode,
            auxiliary_channel_np=None,
            use_prompts=True,
            prompt_mode=args.prompt_mode,
            count_prompt_norm=0.95,
            window_prompt=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )
        win_a_input = build_network_input(
            x_init,
            args.support_mode,
            auxiliary_channel_np=None,
            use_prompts=True,
            prompt_mode=args.prompt_mode,
            count_prompt_norm=0.50,
            window_prompt=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )
        win_b_input = build_network_input(
            x_init,
            args.support_mode,
            auxiliary_channel_np=None,
            use_prompts=True,
            prompt_mode=args.prompt_mode,
            count_prompt_norm=0.50,
            window_prompt=np.array([0.0, 1.0, 1.0], dtype=np.float32),
        )
        support_prompt_low = model(low_input).squeeze(0).squeeze(0)
        support_prompt_high = model(high_input).squeeze(0).squeeze(0)
        support_window_218 = model(win_a_input).squeeze(0).squeeze(0)
        support_window_218_440 = model(win_b_input).squeeze(0).squeeze(0)
    print(
        "[SANITY] mean(abs(support_prompt_low - support_prompt_high))="
        f"{torch.mean(torch.abs(support_prompt_low - support_prompt_high)).item():.6e}"
    )
    print(
        "[SANITY] mean(abs(support_window_218 - support_window_218_440))="
        f"{torch.mean(torch.abs(support_window_218 - support_window_218_440)).item():.6e}"
    )


def _prepare_projection_for_loss(projection: torch.Tensor, mode: str, eps: float = 1e-8) -> torch.Tensor:
    projection = torch.clamp(
        torch.nan_to_num(projection.float(), nan=0.0, posinf=0.0, neginf=0.0),
        min=0.0,
    )
    if mode == "total":
        return projection / (torch.sum(projection) + eps)
    if mode == "none":
        return projection
    raise ValueError(f"Unsupported projection normalization: {mode}")


def projection_supervision_loss(
    pred_projection: torch.Tensor,
    target_projection: torch.Tensor,
    loss_type: str,
    normalize_mode: str,
) -> torch.Tensor:
    pred = _prepare_projection_for_loss(pred_projection, normalize_mode)
    target = _prepare_projection_for_loss(target_projection, normalize_mode)
    if loss_type == "nmse":
        return torch.mean((pred - target) ** 2) / (torch.mean(target ** 2) + 1e-8)
    if loss_type == "l1":
        return torch.mean(torch.abs(pred - target))
    if loss_type == "mse":
        return torch.mean((pred - target) ** 2)
    raise ValueError(f"Unsupported supervision loss: {loss_type}")


def image_nmse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2) / (torch.mean(target ** 2) + 1e-8)


def _grad_norm_value(grad: torch.Tensor) -> float:
    if grad is None:
        return float("nan")
    grad = torch.nan_to_num(grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    return float(grad.norm().item())


def _first_trainable_param(model: UNet3DKernel) -> Tuple[str, torch.nn.Parameter]:
    for name, param in model.named_parameters():
        if param.requires_grad:
            return name, param
    raise RuntimeError("Model has no trainable parameters.")


def _projection_residual_ratio(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    pred = _prepare_projection_for_loss(pred.detach(), "total", eps=eps)
    target = _prepare_projection_for_loss(target.detach(), "total", eps=eps)
    return float((torch.mean(torch.abs(pred - target)) / (torch.mean(torch.abs(target)) + eps)).cpu().item())


def run_epoch(
    loader: DataLoader,
    model: UNet3DKernel,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    device: str,
    train: bool,
    kem_params: Dict[str, float],
) -> Dict[str, float]:
    if train:
        model.train()
    else:
        model.eval()

    epoch_loss = 0.0
    epoch_loss_sup = 0.0
    epoch_loss_reg = 0.0
    epoch_loss_kem = 0.0
    epoch_proj_residual = 0.0
    used_cases = 0
    skipped_cases = 0

    for batch_idx, batch_cases in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        batch_losses = []
        batch_loss_sup = []
        batch_loss_reg = []
        batch_loss_kem = []
        batch_proj_residual = []

        for sample in batch_cases:
            case_dir = sample["case_dir"]
            case_name = sample["patient_id"]
            x_init = sample["x_init"].to(device).squeeze(0)
            x_target = sample["x_high"].to(device).squeeze(0)
            crop_shape = tuple(int(v) for v in x_target.shape)

            try:
                system_matrix, object_meta, _ = build_lu177_system_matrix(case_dir, device)
                proj_tensor = load_case_projection(
                    case_dir,
                    device,
                    projection_path=sample["projection_path"],
                    dose_level=sample["dose_level"],
                )
                target_proj_tensor = load_case_projection(
                    case_dir,
                    device,
                    projection_path=sample["target_projection_path"],
                    dose_level=sample["target_projection_dose"],
                )
                proj_np = np.load(sample["projection_path"])

                prompt_payload = build_prompt_payload(
                    projection=proj_np,
                    prompt_mode=args.prompt_mode if args.use_prompts else "none",
                    count_prompt_min=args.count_prompt_min,
                    count_prompt_max=args.count_prompt_max,
                    window=args.window,
                    warn_on_clip=False,
                )

                model_input = build_network_input(
                    x_init,
                    args.support_mode,
                    None,
                    use_prompts=args.use_prompts,
                    prompt_mode=args.prompt_mode,
                    count_prompt_norm=prompt_payload["count_prompt_norm"],
                    window_prompt=prompt_payload["window_prompt"],
                )

                if train:
                    learned_support_crop = model(model_input).squeeze(0).squeeze(0)
                else:
                    with torch.no_grad():
                        learned_support_crop = model(model_input).squeeze(0).squeeze(0)

                learned_support_crop = build_support_volume(
                    support_mode=args.support_mode,
                    x_low_crop=x_init,
                    learned_support_crop=learned_support_crop,
                )
                learned_support_full, crop_info = pad_to_object_meta(learned_support_crop, object_meta)

                pred_support_projection = system_matrix.forward(learned_support_full)
                loss_sup = projection_supervision_loss(
                    pred_projection=pred_support_projection,
                    target_projection=target_proj_tensor,
                    loss_type=args.supervision_loss,
                    normalize_mode=args.projection_normalize,
                )
                loss_reg = torch.mean(learned_support_crop ** 2)
                loss = loss_sup + args.feat_reg * loss_reg

                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite loss")

                with torch.no_grad():
                    kem_transform = build_kem_transform(learned_support_full.detach(), kem_params, device)
                    system_kem = KEMSystemMatrix(system_matrix, kem_transform)
                    likelihood = PoissonLogLikelihood(system_kem, proj_tensor)
                    x_kem = torch.nan_to_num(
                        clamp_nonnegative(
                            KEM(likelihood)(
                                n_iters=kem_params["n_iters"],
                                n_subsets=kem_params["n_subsets"],
                            )
                        ),
                        nan=1e-6,
                        posinf=1.0,
                        neginf=1e-6,
                    )
                    x_kem_crop = crop_from_object_meta(x_kem, crop_info, crop_shape)
                    loss_kem = image_nmse_loss(x_kem_crop, x_target)
                    proj_residual = _projection_residual_ratio(pred_support_projection, target_proj_tensor)

                batch_losses.append(loss)
                batch_loss_sup.append(float(loss_sup.detach().cpu().item()))
                batch_loss_reg.append(float(loss_reg.detach().cpu().item()))
                batch_loss_kem.append(float(loss_kem.detach().cpu().item()))
                batch_proj_residual.append(proj_residual)
                print_support_stats(
                    case_name=case_name,
                    x_low_np=x_init.detach().cpu().numpy(),
                    prior_np=None,
                    auxiliary_support_np=None,
                    learned_support_np=learned_support_crop.detach().cpu().numpy(),
                )
                if args.use_prompts:
                    print(
                        f"[PROMPT][{case_name}] dose={sample['dose_level']} "
                        f"target_projection_dose={sample['target_projection_dose']} "
                        f"raw={prompt_payload['count_prompt_raw']:.6f} "
                        f"norm={prompt_payload['count_prompt_norm']} "
                        f"window={prompt_payload['window_prompt']}"
                    )
                print(
                    f"[LOSS][{case_name}] loss_sup={batch_loss_sup[-1]:.6e} "
                    f"loss_reg={batch_loss_reg[-1]:.6e} loss_kem={batch_loss_kem[-1]:.6e} "
                    f"proj_residual={batch_proj_residual[-1]:.6e}"
                )
                print(
                    summarize_case(
                        case_name,
                        args.support_mode,
                        {
                            "nmse": batch_loss_kem[-1],
                            "rmse": batch_loss_kem[-1] ** 0.5,
                            "psnr": 0.0,
                            "ssim": 0.0,
                        },
                    )
                )
                used_cases += 1
            except Exception as exc:
                skipped_cases += 1
                print(f"[WARN] Skip {case_name} in {'train' if train else 'val'}: {exc}")

        if batch_losses:
            mean_loss = torch.stack(batch_losses).mean()
            if train:
                mean_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            epoch_loss += float(mean_loss.detach().cpu().item()) * len(batch_losses)
            epoch_loss_sup += float(np.mean(batch_loss_sup)) * len(batch_losses)
            epoch_loss_reg += float(np.mean(batch_loss_reg)) * len(batch_losses)
            epoch_loss_kem += float(np.mean(batch_loss_kem)) * len(batch_losses)
            epoch_proj_residual += float(np.mean(batch_proj_residual)) * len(batch_losses)

        print(
            f"[{'TRAIN' if train else 'VAL'}][batch {batch_idx}] "
            f"used={len(batch_losses)} skipped={len(batch_cases) - len(batch_losses)}"
        )

    denom = max(used_cases, 1)
    return {
        "loss": epoch_loss / denom,
        "loss_sup": epoch_loss_sup / denom,
        "loss_reg": epoch_loss_reg / denom,
        "loss_kem": epoch_loss_kem / denom,
        "proj_residual": epoch_proj_residual / denom,
        "nmse": epoch_loss_kem / denom,
        "used_cases": used_cases,
        "skipped_cases": skipped_cases,
    }


def run_debug_mode(
    loader: DataLoader,
    model: UNet3DKernel,
    args: argparse.Namespace,
    device: str,
) -> None:
    model.train()
    batch_cases = next(iter(loader))
    sample = batch_cases[0]
    case_dir = sample["case_dir"]
    case_name = sample["patient_id"]
    x_init = sample["x_init"].to(device).squeeze(0)

    model.zero_grad(set_to_none=True)
    system_matrix, object_meta, _ = build_lu177_system_matrix(case_dir, device)
    target_proj_tensor = load_case_projection(
        case_dir,
        device,
        projection_path=sample["target_projection_path"],
        dose_level=sample["target_projection_dose"],
    )

    prompt_payload = build_prompt_payload(
        projection=np.load(sample["projection_path"]),
        prompt_mode=args.prompt_mode if args.use_prompts else "none",
        count_prompt_min=args.count_prompt_min,
        count_prompt_max=args.count_prompt_max,
        window=args.window,
        warn_on_clip=False,
    )
    model_input = build_network_input(
        x_init,
        args.support_mode,
        None,
        use_prompts=args.use_prompts,
        prompt_mode=args.prompt_mode,
        count_prompt_norm=prompt_payload["count_prompt_norm"],
        window_prompt=prompt_payload["window_prompt"],
    )

    learned_support_raw = model(model_input).squeeze(0).squeeze(0)
    learned_support_crop = build_support_volume(
        support_mode=args.support_mode,
        x_low_crop=x_init,
        learned_support_crop=learned_support_raw,
    )
    learned_support_crop.retain_grad()
    learned_support_full, _ = pad_to_object_meta(learned_support_crop, object_meta)
    pred_support_projection = system_matrix.forward(learned_support_full)
    loss_sup = projection_supervision_loss(
        pred_projection=pred_support_projection,
        target_projection=target_proj_tensor,
        loss_type=args.supervision_loss,
        normalize_mode=args.projection_normalize,
    )
    loss_reg = torch.mean(learned_support_crop ** 2)
    loss = loss_sup + args.feat_reg * loss_reg

    first_name, first_param = _first_trainable_param(model)
    loss.backward()

    print("\n========== DEBUG MODE ==========")
    print(f"case: {case_name}")
    print(f"projection_path: {sample['projection_path']}")
    print(f"target_projection_path: {sample['target_projection_path']}")
    print(f"target_projection_dose: {sample['target_projection_dose']}")
    print(f"loss_sup.requires_grad: {loss_sup.requires_grad}")
    print(f"loss_reg.requires_grad: {loss_reg.requires_grad}")
    print(f"loss.requires_grad: {loss.requires_grad}")
    print(f"first trainable parameter name: {first_name}")
    print(f"first parameter grad norm: {_grad_norm_value(first_param.grad):.8e}")
    print(f"support grad norm: {_grad_norm_value(learned_support_crop.grad):.8e}")
    print(f"pred_support_projection.requires_grad: {pred_support_projection.requires_grad}")
    print(f"learned_support_crop.requires_grad: {learned_support_crop.requires_grad}")
    ok = (
        loss_sup.requires_grad
        and loss.requires_grad
        and first_param.grad is not None
        and learned_support_crop.grad is not None
    )
    print(f"loss_sup -> support -> UNet exists: {ok}")


def main() -> None:
    args = build_parser().parse_args()
    if args.use_prompts and args.prompt_mode == "none":
        raise ValueError("Prompt mode cannot be 'none' when --use-prompts true.")

    args.dose_levels = parse_dose_levels_arg(args.dose_levels)
    args.dataset_format = detect_dataset_format(args.data_root) if args.dataset_format == "auto" else args.dataset_format

    device = setup_device()
    output_dir = resolve_output_dir(save_dir=args.save_dir, output_root=args.output_root)
    ensure_dir(output_dir)

    dataset = FPKernelDataset(
        root=args.data_root,
        use_mumap=False,
        dataset_format=args.dataset_format,
        dose_levels=args.dose_levels or None,
        dose_sampling=args.dose_sampling,
    )
    args.dataset_format = dataset.dataset_format

    splits = split_indices(len(dataset), args.val_ratio)
    train_loader = DataLoader(
        Subset(dataset, splits["train"]),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_case_list,
    )
    val_loader = None
    if splits["val"]:
        val_loader = DataLoader(
            Subset(dataset, splits["val"]),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_case_list,
        )

    if args.use_prompts and args.prompt_mode in {"count", "count_window"}:
        if args.auto_count_prompt_range:
            projection_paths = collect_projection_paths(dataset, splits["train"])
            p_min, p_max, examples = estimate_count_prompt_range(projection_paths)
            args.count_prompt_min = p_min
            args.count_prompt_max = p_max
            print(f"[INFO] auto count_prompt_min={p_min:.6f} count_prompt_max={p_max:.6f}")
            for example in examples[:5]:
                example_norm = (example["count_prompt_raw"] - p_min) / (p_max - p_min + 1e-8)
                print(
                    f"[INFO] prompt example raw={example['count_prompt_raw']:.6f} "
                    f"norm={float(np.clip(example_norm, 0.0, 1.0)):.6f} "
                    f"path={example['projection_path']}"
                )
        elif args.count_prompt_min is None or args.count_prompt_max is None:
            raise ValueError(
                "Count prompt mode requires either --auto-count-prompt-range or both "
                "--count-prompt-min and --count-prompt-max."
            )

    input_channels = resolve_prompt_input_channels(args.support_mode, args.use_prompts)
    print(f"[INFO] input_channels={input_channels}")
    print(f"[INFO] count_prompt_min={args.count_prompt_min}")
    print(f"[INFO] count_prompt_max={args.count_prompt_max}")
    log_dataset_prompt_overview(args, dataset, splits["train"])

    model = UNet3DKernel(in_channels=input_channels, out_channels=1).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    if args.checkpoint:
        checkpoint = load_model_checkpoint(args.checkpoint, model, optimizer, map_location=device)
        start_epoch = int(checkpoint.get("epoch", 0))
        print(f"[INFO] Resumed from epoch {start_epoch} ({args.checkpoint})")

    kem_params = DEFAULT_KEM_PARAMS.copy()
    kem_params.update(
        {
            "sigma_support": args.sigma_support,
            "sigma_distance": args.sigma_distance,
            "top_N": args.top_n,
            "n_iters": args.kem_iters,
            "n_subsets": args.kem_subsets,
        }
    )

    prompt_config = build_prompt_config(
        use_prompts=args.use_prompts,
        prompt_mode=args.prompt_mode,
        input_channels=input_channels,
        count_prompt_min=args.count_prompt_min,
        count_prompt_max=args.count_prompt_max,
        dose_levels=args.dose_levels,
        dataset_format=args.dataset_format,
        window=args.window,
        support_mode=args.support_mode,
    )
    save_prompt_config(os.path.join(output_dir, "prompt_config.json"), prompt_config)
    write_json(os.path.join(output_dir, "train_config.json"), vars(args))

    sample_for_sanity = dataset[0]
    run_prompt_sanity_checks(model, sample_for_sanity, device, args)
    if args.debug_mode:
        run_debug_mode(
            train_loader,
            model,
            args,
            device,
        )
        return

    best_val = float("inf")
    history = []

    for epoch in range(start_epoch, args.epochs):
        print(f"\n========== Epoch {epoch + 1}/{args.epochs} ==========")
        train_stats = run_epoch(
            train_loader,
            model,
            optimizer,
            args,
            device,
            train=True,
            kem_params=kem_params,
        )
        print(
            f"[TRAIN][epoch {epoch + 1}] "
            f"loss={train_stats['loss']:.6f} loss_sup={train_stats['loss_sup']:.6f} "
            f"loss_reg={train_stats['loss_reg']:.6f} loss_kem={train_stats['loss_kem']:.6f} "
            f"proj_residual={train_stats['proj_residual']:.6f} "
            f"used={train_stats['used_cases']} skipped={train_stats['skipped_cases']}"
        )

        val_stats = None
        if val_loader is not None:
            with torch.no_grad():
                val_stats = run_epoch(
                    val_loader,
                    model,
                    optimizer,
                        args,
                        device,
                        train=False,
                        kem_params=kem_params,
                    )
            print(
                f"[VAL][epoch {epoch + 1}] "
                f"loss={val_stats['loss']:.6f} loss_sup={val_stats['loss_sup']:.6f} "
                f"loss_reg={val_stats['loss_reg']:.6f} loss_kem={val_stats['loss_kem']:.6f} "
                f"proj_residual={val_stats['proj_residual']:.6f} "
                f"used={val_stats['used_cases']} skipped={val_stats['skipped_cases']}"
            )
            if val_stats["loss"] < best_val:
                best_val = val_stats["loss"]
                save_checkpoint(
                    os.path.join(output_dir, "best.pth"),
                    model,
                    optimizer,
                    epoch + 1,
                    args,
                    extra={"best_val_loss": best_val},
                )
                print("[INFO] Saved new best checkpoint.")

        history.append(
            {
                "epoch": epoch + 1,
                "train": train_stats,
                "val": val_stats,
            }
        )

        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                os.path.join(output_dir, f"epoch_{epoch + 1:03d}.pth"),
                model,
                optimizer,
                epoch + 1,
                args,
            )
            save_checkpoint(
                os.path.join(output_dir, "checkpoint.pth"),
                model,
                optimizer,
                epoch + 1,
                args,
                extra={"history": history},
            )

    save_checkpoint(
        os.path.join(output_dir, "last.pth"),
        model,
        optimizer,
        args.epochs,
        args,
        extra={"history": history},
    )
    save_checkpoint(
        os.path.join(output_dir, "checkpoint.pth"),
        model,
        optimizer,
        args.epochs,
        args,
        extra={"history": history},
    )
    run_prompt_sanity_checks(model, sample_for_sanity, device, args)
    print("[DONE] Training finished.")


if __name__ == "__main__":
    main()
