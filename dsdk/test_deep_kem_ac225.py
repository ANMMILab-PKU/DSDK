#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Zero-shot Ac225 evaluation for Release V1 Deep-KEM support branches."""

import argparse
import os
from typing import Any, Dict, Optional

import numpy as np
import torch

from physics.qspect_crosstalk import run_qspect_joint_self_consistent, run_qspect_projection_approx, save_qspect_outputs
from deep_kem_experiment import (
    AC225_WINDOW_CHOICES,
    DEFAULT_AC225_CT_DIR,
    DEFAULT_AC225_FILE_NM,
    DEFAULT_KEM_PARAMS,
    SUPPORTED_PROMPT_MODES,
    build_ac225_multi_energy_system,
    build_network_input,
    build_project_v3_test_case,
    build_prompt_payload,
    build_support_volume,
    ensure_dir,
    load_model_checkpoint,
    load_prompt_config,
    print_support_stats,
    resolve_output_dir,
    resolve_prompt_input_channels,
    run_kem_reconstruction,
    run_osem_initialization,
    save_case_outputs,
    setup_device,
    str2bool,
    summarize_case,
    write_json,
)
from nets.unet3d_kernel import UNet3DKernel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Zero-shot Ac225 Deep-KEM evaluation.")
    parser.add_argument("--window", choices=sorted(AC225_WINDOW_CHOICES.keys()), required=True)
    parser.add_argument("--save-dir", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-mode", choices=["patient", "iq"], default=None)
    parser.add_argument("--data-root", default="")
    parser.add_argument("--patient", default="")
    parser.add_argument("--iq-case", default="")
    parser.add_argument("--support-mode", choices=["initial_only"], default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--file-nm", default=DEFAULT_AC225_FILE_NM)
    parser.add_argument("--ct-dir", default=DEFAULT_AC225_CT_DIR)
    parser.add_argument("--collimator-name", default="SY-HE")
    parser.add_argument("--osem-iters", type=int, default=5)
    parser.add_argument("--osem-subsets", type=int, default=4)
    parser.add_argument("--kem-iters", type=int, default=5)
    parser.add_argument("--kem-subsets", type=int, default=4)
    parser.add_argument("--sigma-support", type=float, default=1.0)
    parser.add_argument("--sigma-distance", type=float, default=1.0)
    parser.add_argument("--top-n", type=int, default=40)
    parser.add_argument("--kem-size", type=int, default=5)
    parser.add_argument("--use-prompts", default=None)
    parser.add_argument("--prompt-mode", choices=SUPPORTED_PROMPT_MODES, default=None)
    parser.add_argument("--prompt-config", default=None)
    parser.add_argument("--tta-mode", choices=["none"], default="none", help="Release V1 supports zero-shot inference only.")
    parser.add_argument("--crosstalk-mode", choices=["none", "qspect", "projection_approx"], default="none")
    parser.add_argument("--qspect-outer-iters", type=int, default=3)
    parser.add_argument("--qspect-inner-iters", type=int, default=3)
    parser.add_argument("--qspect-alpha-init", default="")
    parser.add_argument("--qspect-alpha-calibrate", default="true")
    parser.add_argument("--qspect-blur-ksize", type=int, default=7)
    parser.add_argument("--qspect-esse", default="true")
    parser.add_argument("--qspect-esse-sigma", type=float, default=1.5)
    parser.add_argument("--qspect-esse-alpha", type=float, default=0.10)
    parser.add_argument("--qspect-fuse", default="true")
    parser.add_argument("--qspect-fuse-weights", default="1.0,1.0")
    parser.add_argument("--qspect-save-alpha", default="true")
    parser.add_argument(
        "--qspect-joint-mode",
        choices=["precorrect", "pre_correction", "self_consistent"],
        default="precorrect",
        help="How QSPECT additive terms are coupled with original multi-window DSDK/KEM.",
    )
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


def load_model_if_needed(args: argparse.Namespace, device: str, prompt_config: Dict[str, Any]):
    if not args.checkpoint:
        raise ValueError("Learned support modes require --checkpoint for zero-shot Ac225 testing.")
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


def projection_counts_by_window(photo: torch.Tensor, window: str) -> Dict[str, float]:
    photo_np = photo.detach().cpu().numpy()
    window_names = AC225_WINDOW_CHOICES[window]
    if photo_np.ndim >= 4 and len(window_names) == int(photo_np.shape[0]):
        return {
            window_name: float(np.sum(photo_np[index], dtype=np.float64))
            for index, window_name in enumerate(window_names)
        }
    return {window: float(np.sum(photo_np, dtype=np.float64))}


def main() -> None:
    args = build_parser().parse_args()
    args.qspect_alpha_calibrate = str2bool(args.qspect_alpha_calibrate)
    args.qspect_esse = str2bool(args.qspect_esse)
    args.qspect_fuse = str2bool(args.qspect_fuse)
    args.qspect_save_alpha = str2bool(args.qspect_save_alpha)
    device = setup_device()
    output_dir = resolve_output_dir(save_dir=args.save_dir, output_root=args.output_dir)
    ensure_dir(output_dir)

    prompt_config = load_prompt_config(args.checkpoint, args.prompt_config) if args.checkpoint else {"use_prompts": False, "prompt_mode": "none", "input_channels": 1}
    resolve_runtime_prompt_settings(args, prompt_config)
    count_prompt_min = prompt_config.get("count_prompt_min")
    count_prompt_max = prompt_config.get("count_prompt_max")

    if args.data_mode in {"patient", "iq"}:
        payload = build_project_v3_test_case(args, device)
        system_matrix = payload["system_matrix"]
        photo = payload["photo"]
        scatter = payload["scatter"]
        case_name = payload["case_name"]
        summary_dataset = args.data_mode
    else:
        systems = build_ac225_multi_energy_system(
            file_nm=args.file_nm,
            ct_dir=args.ct_dir,
            collimator_name=args.collimator_name,
        )
        system_matrix, photo, scatter = systems[args.window]
        photo = photo.to(device)
        scatter = scatter.to(device)
        case_name = args.window
        summary_dataset = "ac225"

    x_low = run_osem_initialization(
        system_matrix,
        projection=photo,
        scatter=scatter,
        n_iters=args.osem_iters,
        n_subsets=args.osem_subsets,
    )

    model = load_model_if_needed(args, device, prompt_config)
    prior_np = None
    auxiliary_support_np = None

    prompt_info = build_prompt_payload(
        projection=photo.detach().cpu().numpy(),
        prompt_mode=args.prompt_mode if args.use_prompts else "none",
        count_prompt_min=count_prompt_min,
        count_prompt_max=count_prompt_max,
        window=args.window,
        warn_on_clip=True,
    )
    prompt_info.update(
        {
            "patient": args.patient or None,
            "iq_case": args.iq_case or None,
            "data_mode": args.data_mode or "ac225",
            "window_count_breakdown": projection_counts_by_window(photo, args.window),
            "count_range_from_training": {
                "count_prompt_min": count_prompt_min,
                "count_prompt_max": count_prompt_max,
            },
        }
    )

    with torch.no_grad():
        model_input = build_network_input(
            x_low,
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
            x_low_crop=x_low,
            learned_support_crop=learned_support_crop,
        )
    kem_params = DEFAULT_KEM_PARAMS.copy()
    kem_params.update(
        {
            "sigma_support": args.sigma_support,
            "sigma_distance": args.sigma_distance,
            "top_N": args.top_n,
            "n_iters": args.kem_iters,
            "n_subsets": args.kem_subsets,
            "size": args.kem_size,
        }
    )

    recon_zero_shot = run_kem_reconstruction(
        system_matrix=system_matrix,
        projection=photo,
        support_full=learned_support_crop,
        kem_params=kem_params,
        device=device,
        scatter=scatter,
    )
    support_zero_shot = learned_support_crop.detach().clone()

    scatter_for_recon = scatter
    qspect_result: Dict[str, Any] = {
        "enabled": False,
        "used_baseline": True,
        "fallback_reason": None,
        "trace": [],
        "alpha": {},
    }
    if args.crosstalk_mode != "none":
        if args.data_mode not in {"patient", "iq"}:
            qspect_result["fallback_reason"] = "QSPECT correction currently requires --data-mode patient/iq."
        else:
            qspect_joint_mode = "precorrect" if args.qspect_joint_mode == "pre_correction" else args.qspect_joint_mode
            print(
                f"[INFO] Starting projection-approximate QSPECT crosstalk correction: "
                f"mode={args.crosstalk_mode} joint_mode={qspect_joint_mode}"
            )
            if qspect_joint_mode == "self_consistent":
                qspect_result = run_qspect_joint_self_consistent(
                    case=payload["case"],
                    selected_window=args.window,
                    collimator_name=args.collimator_name,
                    joint_system_matrix=system_matrix,
                    joint_projection=photo,
                    joint_scatter=scatter,
                    support_full=support_zero_shot,
                    kem_params=kem_params,
                    device=device,
                    outer_iters=args.qspect_outer_iters,
                    inner_iters=args.qspect_inner_iters,
                    alpha_init=args.qspect_alpha_init,
                    alpha_calibrate=args.qspect_alpha_calibrate,
                    blur_ksize=args.qspect_blur_ksize,
                    esse=args.qspect_esse,
                    esse_sigma=args.qspect_esse_sigma,
                    esse_alpha=args.qspect_esse_alpha,
                    fuse=args.qspect_fuse,
                    fuse_weights=args.qspect_fuse_weights,
                )
                if qspect_result.get("used_baseline", True):
                    print("[WARN] self_consistent QSPECT joint mode fell back; trying precorrect QSPECT.")
                    qspect_result = run_qspect_projection_approx(
                        case=payload["case"],
                        selected_window=args.window,
                        collimator_name=args.collimator_name,
                        support_full=support_zero_shot,
                        kem_params=kem_params,
                        device=device,
                        osem_iters=args.osem_iters,
                        osem_subsets=args.osem_subsets,
                        outer_iters=args.qspect_outer_iters,
                        inner_iters=args.qspect_inner_iters,
                        alpha_init=args.qspect_alpha_init,
                        alpha_calibrate=args.qspect_alpha_calibrate,
                        blur_ksize=args.qspect_blur_ksize,
                        esse=args.qspect_esse,
                        esse_sigma=args.qspect_esse_sigma,
                        esse_alpha=args.qspect_esse_alpha,
                        fuse=args.qspect_fuse,
                        fuse_weights=args.qspect_fuse_weights,
                    )
                    qspect_result["fallback_from_requested_joint_mode"] = "self_consistent"
            else:
                qspect_result = run_qspect_projection_approx(
                    case=payload["case"],
                    selected_window=args.window,
                    collimator_name=args.collimator_name,
                    support_full=support_zero_shot,
                    kem_params=kem_params,
                    device=device,
                    osem_iters=args.osem_iters,
                    osem_subsets=args.osem_subsets,
                    outer_iters=args.qspect_outer_iters,
                    inner_iters=args.qspect_inner_iters,
                    alpha_init=args.qspect_alpha_init,
                    alpha_calibrate=args.qspect_alpha_calibrate,
                    blur_ksize=args.qspect_blur_ksize,
                    esse=args.qspect_esse,
                    esse_sigma=args.qspect_esse_sigma,
                    esse_alpha=args.qspect_esse_alpha,
                    fuse=args.qspect_fuse,
                    fuse_weights=args.qspect_fuse_weights,
                )
            additive_selected = qspect_result.get("additive_selected")
            if additive_selected is not None:
                scatter_for_recon = scatter + additive_selected.to(device=scatter.device, dtype=scatter.dtype)
            if qspect_result.get("fallback_reason"):
                print(f"[WARN] QSPECT fallback: {qspect_result['fallback_reason']}")

    recon = run_kem_reconstruction(
        system_matrix=system_matrix,
        projection=photo,
        support_full=support_zero_shot,
        kem_params=kem_params,
        device=device,
        scatter=scatter_for_recon,
    )

    learned_support_np = support_zero_shot.detach().cpu().numpy()
    support_zero_shot_np = support_zero_shot.detach().cpu().numpy()
    recon_zero_shot_np = recon_zero_shot.detach().cpu().numpy()
    recon_np = recon.detach().cpu().numpy()
    x_low_np = x_low.detach().cpu().numpy()
    support_shift = float(np.mean(np.abs(learned_support_np - support_zero_shot_np)))
    recon_shift = float(np.mean(np.abs(recon_np - recon_zero_shot_np)))
    print(
        f"[INFO] zero-shot reconstruction comparison: "
        f"support_mean_abs_shift={support_shift:.6e} recon_mean_abs_shift={recon_shift:.6e}"
    )

    print_support_stats(
        case_name=case_name,
        x_low_np=x_low_np,
        prior_np=prior_np,
        auxiliary_support_np=auxiliary_support_np,
        learned_support_np=learned_support_np,
    )

    if args.crosstalk_mode != "none":
        save_qspect_outputs(output_dir, qspect_result, args.window)

    save_case_outputs(
        case_out_dir=output_dir,
        recon_np=recon_np,
        x_low_np=x_low_np,
        learned_support_np=learned_support_np,
        prior_np=prior_np,
        auxiliary_support_np=auxiliary_support_np,
        metrics=None,
    )
    write_json(os.path.join(output_dir, "prompt_info.json"), prompt_info)
    write_json(
        os.path.join(output_dir, "summary.json"),
        {
            "dataset": summary_dataset,
            "data_mode": args.data_mode or "ac225",
            "case_name": case_name,
            "window": args.window,
            "support_mode": args.support_mode,
            "checkpoint": args.checkpoint,
            "use_prompts": args.use_prompts,
            "prompt_mode": args.prompt_mode,
            "release_mode": "zero_shot",
            "crosstalk_mode": args.crosstalk_mode,
            "qspect": {
                "enabled": bool(qspect_result.get("enabled", False)),
                "used_baseline": bool(qspect_result.get("used_baseline", True)),
                "fallback_reason": qspect_result.get("fallback_reason"),
                "requested_joint_mode": args.qspect_joint_mode,
                "actual_joint_mode": qspect_result.get("joint_mode"),
                "fallback_from_requested_joint_mode": qspect_result.get("fallback_from_requested_joint_mode"),
                "application": "additive_crosstalk_for_original_dsdk_kem",
                "multi_window_recon": "original_extended_system_matrix" if args.window in {"218+440", "78+218+440"} else "single_window_system_matrix",
                "recon_npy_source": "dsdk_kem_with_qspect_additive",
                "recon_fused_saved_as_auxiliary": bool(qspect_result.get("fused") is not None),
                "outer_iters": args.qspect_outer_iters,
                "inner_iters": args.qspect_inner_iters,
                "blur_ksize": args.qspect_blur_ksize,
                "alpha_calibrate": args.qspect_alpha_calibrate,
            },
            "note": "Ac225 Release V1 zero-shot evaluation. No Ac225 fine-tuning was performed.",
        },
    )
    print(summarize_case(case_name, args.support_mode, None))
    print("[DONE] Ac225 zero-shot evaluation finished.")


if __name__ == "__main__":
    main()
