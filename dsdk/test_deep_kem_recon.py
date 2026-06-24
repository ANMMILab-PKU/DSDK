#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Evaluate the Release V1 Deep-KEM branch on Lu177 test cases."""

import argparse
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from data.dataset_fp import FPKernelDataset
from deep_kem_experiment import (
    DEFAULT_KEM_PARAMS,
    DEFAULT_LU177_TEST_ROOT,
    SUPPORTED_DATASET_FORMATS,
    SUPPORTED_DOSE_SAMPLING,
    SUPPORTED_PROMPT_MODES,
    build_lu177_system_matrix,
    build_network_input,
    build_prompt_payload,
    build_support_volume,
    compute_metrics,
    crop_from_object_meta,
    detect_dataset_format,
    ensure_dir,
    get_target_path,
    load_case_projection,
    load_model_checkpoint,
    load_prompt_config,
    pad_to_object_meta,
    parse_dose_levels_arg,
    print_support_stats,
    resolve_output_dir,
    resolve_prompt_input_channels,
    run_kem_reconstruction,
    save_case_outputs,
    setup_device,
    str2bool,
    summarize_case,
    write_json,
)
from nets.unet3d_kernel import UNet3DKernel


def center_crop_or_pad_np(arr: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    """
    Force a 3D array to target_shape by center-cropping or zero-padding.

    This is mainly used to avoid shape mismatch caused by object_meta crop/pad
    boundary differences, for example:
        support_tta_crop:      (77, 128, 128)
        support_zero_shot_np:  (76, 128, 128)
    """
    arr = np.asarray(arr)

    if arr.ndim != len(target_shape):
        raise ValueError(f"Expected arr.ndim={len(target_shape)}, got arr.shape={arr.shape}")

    # ---------- center crop ----------
    slices = []
    for dim, target in zip(arr.shape, target_shape):
        if dim > target:
            start = (dim - target) // 2
            end = start + target
            slices.append(slice(start, end))
        else:
            slices.append(slice(0, dim))
    arr = arr[tuple(slices)]

    # ---------- center pad ----------
    pad_width = []
    for dim, target in zip(arr.shape, target_shape):
        if dim < target:
            before = (target - dim) // 2
            after = target - dim - before
            pad_width.append((before, after))
        else:
            pad_width.append((0, 0))

    if any(before > 0 or after > 0 for before, after in pad_width):
        arr = np.pad(arr, pad_width, mode="constant", constant_values=0)

    return arr.astype(np.float32)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test Deep-KEM support-learning branches on Lu177.")

    parser.add_argument("--data-root", default=DEFAULT_LU177_TEST_ROOT)
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--save-dir", default="")
    parser.add_argument("--output-dir", default="results/lu177_eval")

    parser.add_argument(
        "--support-mode",
        choices=["initial_only"],
        default=None,
    )
    parser.add_argument("--checkpoint", default=None)

    parser.add_argument("--kem-iters", type=int, default=5)
    parser.add_argument("--kem-subsets", type=int, default=4)
    parser.add_argument("--sigma-support", type=float, default=1.0)
    parser.add_argument("--sigma-distance", type=float, default=1.0)
    parser.add_argument("--top-n", type=int, default=40)

    parser.add_argument("--dataset-format", choices=SUPPORTED_DATASET_FORMATS, default="auto")
    parser.add_argument("--dose-level", default=None)
    parser.add_argument("--dose-levels", default=None)
    parser.add_argument("--dose-sampling", choices=SUPPORTED_DOSE_SAMPLING, default="expand")

    parser.add_argument("--use-prompts", default=None)
    parser.add_argument("--prompt-mode", choices=SUPPORTED_PROMPT_MODES, default=None)
    parser.add_argument("--window", default="")
    parser.add_argument("--prompt-config", default=None)

    parser.add_argument("--tta-mode", choices=["none"], default="none", help="Release V1 supports zero-shot inference only.")

    return parser


def resolve_runtime_prompt_settings(args: argparse.Namespace, prompt_config: Dict[str, Any]) -> None:
    checkpoint_use_prompts = bool(prompt_config.get("use_prompts", False))

    if args.use_prompts is None:
        args.use_prompts = checkpoint_use_prompts
    else:
        args.use_prompts = str2bool(args.use_prompts)
        if checkpoint_use_prompts and not args.use_prompts:
            print("[INFO] Overriding --use-prompts=False because checkpoint requires prompts.")
            args.use_prompts = True

    if args.prompt_mode is None:
        args.prompt_mode = prompt_config.get("prompt_mode", "none")

    if args.support_mode is None:
        args.support_mode = prompt_config.get("support_mode", "initial_only")

    if not args.window:
        args.window = prompt_config.get("window", "") or ""


def load_model_if_needed(
    args: argparse.Namespace,
    device: str,
    prompt_config: Dict[str, Any],
) -> Optional[UNet3DKernel]:
    if not args.checkpoint:
        raise ValueError("Learned support modes require --checkpoint")

    input_channels = resolve_prompt_input_channels(args.support_mode, args.use_prompts)

    model = UNet3DKernel(in_channels=input_channels, out_channels=1).to(device)
    load_model_checkpoint(args.checkpoint, model, map_location=device)

    if int(prompt_config.get("input_channels", input_channels)) != input_channels:
        raise RuntimeError(
            f"This checkpoint was trained with input_channels={prompt_config.get('input_channels')}, "
            f"but current model expects {input_channels}. "
            "Retrain with --use-prompts or disable prompts."
        )

    model.eval()
    return model


def build_test_samples(args: argparse.Namespace) -> List[Dict[str, Any]]:
    dose_levels = parse_dose_levels_arg(args.dose_levels) if args.dose_levels else []

    if args.dose_level:
        dose_levels = parse_dose_levels_arg(args.dose_level)

    dataset = FPKernelDataset(
        root=args.data_root,
        use_mumap=False,
        dataset_format=args.dataset_format,
        dose_levels=dose_levels or None,
        dose_sampling="expand" if (args.dataset_format == "multidose" or dose_levels) else args.dose_sampling,
    )

    samples: List[Dict[str, Any]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        if args.case_id and sample["patient_id"] != args.case_id:
            continue
        samples.append(sample)

    if not samples:
        raise RuntimeError("No Lu177 test samples matched the requested filters.")

    return samples


def main() -> None:
    args = build_parser().parse_args()

    args.dataset_format = detect_dataset_format(args.data_root) if args.dataset_format == "auto" else args.dataset_format

    device = setup_device()

    output_dir = resolve_output_dir(save_dir=args.save_dir, output_root=args.output_dir)
    ensure_dir(output_dir)

    prompt_config = (
        load_prompt_config(args.checkpoint, args.prompt_config)
        if args.checkpoint
        else {"use_prompts": False, "prompt_mode": "none", "input_channels": 1}
    )
    resolve_runtime_prompt_settings(args, prompt_config)

    count_prompt_min = prompt_config.get("count_prompt_min")
    count_prompt_max = prompt_config.get("count_prompt_max")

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

    model = load_model_if_needed(args, device, prompt_config)
    samples = build_test_samples(args)

    results = []

    for sample in samples:
        case_name = sample["patient_id"]
        case_suffix = f"{case_name}_{sample['dose_level']}" if sample["dose_level"] else case_name
        case_out_dir = os.path.join(output_dir, case_suffix)
        ensure_dir(case_out_dir)

        print("")
        print("============================================================")
        print(f"[CASE] {case_suffix}")
        print(f"[INFO] case_dir = {sample['case_dir']}")
        print(f"[INFO] projection = {sample['projection_path']}")
        print("[INFO] release_mode = zero_shot")
        print("============================================================")

        system_matrix, object_meta, _ = build_lu177_system_matrix(sample["case_dir"], device)

        x_init = sample["x_init"].to(device).squeeze(0)
        target_shape = tuple(int(v) for v in x_init.shape)

        proj_tensor = load_case_projection(
            sample["case_dir"],
            device,
            projection_path=sample["projection_path"],
            dose_level=sample["dose_level"],
        )

        proj_np = np.load(sample["projection_path"])

        prompt_info = build_prompt_payload(
            projection=proj_np,
            prompt_mode=args.prompt_mode if args.use_prompts else "none",
            count_prompt_min=count_prompt_min,
            count_prompt_max=count_prompt_max,
            window=args.window,
            warn_on_clip=True,
        )
        prompt_info.update(
            {
                "case_id": case_name,
                "dataset_format": sample["dataset_format"],
                "dose_level": sample["dose_level"],
                "projection_file": sample["projection_path"],
                "count_range_from_training": {
                    "count_prompt_min": count_prompt_min,
                    "count_prompt_max": count_prompt_max,
                },
            }
        )

        prior_np = None
        auxiliary_support_np = None

        # =====================================================
        # 1) Zero-shot support generation
        # =====================================================
        with torch.no_grad():
            model_input = build_network_input(
                x_init,
                args.support_mode,
                None,
                use_prompts=args.use_prompts,
                prompt_mode=args.prompt_mode,
                count_prompt_norm=prompt_info["count_prompt_norm"],
                window_prompt=prompt_info["window_prompt"],
            )

            learned_support_crop = model(model_input).squeeze(0).squeeze(0)
            learned_support_crop = build_support_volume(
                support_mode=args.support_mode,
                x_low_crop=x_init,
                learned_support_crop=learned_support_crop,
            )

        support_zero_shot_crop = learned_support_crop.detach().clone()

        # =====================================================
        # 2) Zero-shot KEM reconstruction
        # =====================================================
        support_zero_shot_full, crop_info = pad_to_object_meta(support_zero_shot_crop, object_meta)

        recon_zero_shot_full = run_kem_reconstruction(
            system_matrix,
            proj_tensor,
            support_zero_shot_full,
            kem_params,
            device,
        )

        recon_zero_shot_crop = crop_from_object_meta(
            recon_zero_shot_full,
            crop_info,
            target_shape,
        )

        # =====================================================
        # 3) Final KEM reconstruction using zero-shot support
        # =====================================================
        recon_full = run_kem_reconstruction(
            system_matrix,
            proj_tensor,
            support_zero_shot_full,
            kem_params,
            device,
        )

        recon_crop = crop_from_object_meta(
            recon_full,
            crop_info,
            target_shape,
        )

        support_final_crop = crop_from_object_meta(
            support_zero_shot_full,
            crop_info,
            target_shape,
        )

        # =====================================================
        # 3.5) Convert to numpy and force shape alignment
        # =====================================================
        recon_np = recon_crop.detach().cpu().numpy()
        recon_zero_shot_np = recon_zero_shot_crop.detach().cpu().numpy()
        x_low_np = x_init.detach().cpu().numpy()
        learned_support_np = support_final_crop.detach().cpu().numpy()
        support_zero_shot_np = support_zero_shot_crop.detach().cpu().numpy()

        recon_np = center_crop_or_pad_np(recon_np, target_shape)
        recon_zero_shot_np = center_crop_or_pad_np(recon_zero_shot_np, target_shape)
        x_low_np = center_crop_or_pad_np(x_low_np, target_shape)
        learned_support_np = center_crop_or_pad_np(learned_support_np, target_shape)
        support_zero_shot_np = center_crop_or_pad_np(support_zero_shot_np, target_shape)

        support_shift = float(np.mean(np.abs(learned_support_np - support_zero_shot_np)))
        recon_shift = float(np.mean(np.abs(recon_np - recon_zero_shot_np)))

        print(f"[INFO] Lu177 zero-shot comparison: support_mean_abs_shift={support_shift:.6e} recon_mean_abs_shift={recon_shift:.6e}")

        print_support_stats(
            case_name=case_suffix,
            x_low_np=x_low_np,
            prior_np=prior_np,
            auxiliary_support_np=auxiliary_support_np,
            learned_support_np=learned_support_np,
        )

        # =====================================================
        # 5) Metrics on final reconstruction
        # =====================================================
        target_path = sample["target_path"] or get_target_path(sample["case_dir"])

        metrics: Optional[Dict[str, float]] = None
        zero_shot_metrics: Optional[Dict[str, float]] = None

        if target_path is not None:
            target_np = np.load(target_path).astype(np.float32)
            target_np = target_np - float(target_np.min())
            target_np = target_np / (float(target_np.max()) + 1e-8)
            target_np = center_crop_or_pad_np(target_np, target_shape)

            metrics = compute_metrics(recon_np, target_np)
            zero_shot_metrics = compute_metrics(recon_zero_shot_np, target_np)

        # =====================================================
        # 6) Save outputs
        # =====================================================
        save_case_outputs(
            case_out_dir=case_out_dir,
            recon_np=recon_np,
            x_low_np=x_low_np,
            learned_support_np=learned_support_np,
            prior_np=prior_np,
            auxiliary_support_np=auxiliary_support_np,
            metrics=metrics,
        )

        write_json(os.path.join(case_out_dir, "prompt_info.json"), prompt_info)

        case_summary = {
            "case_name": case_suffix,
            "metrics": metrics,
            "zero_shot_metrics": zero_shot_metrics,
            "prompt_info": prompt_info,
            "release_mode": "zero_shot",
            "support_mean_abs_shift": support_shift,
            "recon_mean_abs_shift": recon_shift,
        }

        write_json(os.path.join(case_out_dir, "case_summary.json"), case_summary)

        print(summarize_case(case_suffix, args.support_mode, metrics))

        results.append(case_summary)

    # =========================================================
    # Aggregate summary
    # =========================================================
    aggregate = {
        "cases": results,
        "support_mode": args.support_mode,
        "checkpoint": args.checkpoint,
        "use_prompts": args.use_prompts,
        "prompt_mode": args.prompt_mode,
        "dataset_format": args.dataset_format,
        "release_mode": "zero_shot",
        "note": "Lu177 Release V1 evaluation with zero-shot DSDK support generation.",
    }

    valid_metrics = [item["metrics"] for item in results if item["metrics"] is not None]
    if valid_metrics:
        aggregate["mean_metrics"] = {
            key: float(np.mean([metrics[key] for metrics in valid_metrics]))
            for key in valid_metrics[0]
        }

    valid_zero_shot_metrics = [
        item["zero_shot_metrics"]
        for item in results
        if item["zero_shot_metrics"] is not None
    ]
    if valid_zero_shot_metrics:
        aggregate["mean_zero_shot_metrics"] = {
            key: float(np.mean([metrics[key] for metrics in valid_zero_shot_metrics]))
            for key in valid_zero_shot_metrics[0]
        }

    if results:
        aggregate["mean_support_abs_shift"] = float(
            np.mean([item["support_mean_abs_shift"] for item in results])
        )
        aggregate["mean_recon_abs_shift"] = float(
            np.mean([item["recon_mean_abs_shift"] for item in results])
        )

    write_json(os.path.join(output_dir, "summary.json"), aggregate)

    print("[DONE] Lu177 evaluation finished.")


if __name__ == "__main__":
    main()
