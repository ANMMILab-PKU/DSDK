#!/usr/bin/env python3

"""Run Lu177 or Ac225 SPECT-DDIP zero-shot / TTA inference inside the main project."""

import argparse
import os
import sys
from typing import Dict, Optional

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DSDK_ROOT = os.path.join(REPO_ROOT, "dsdk")
if DSDK_ROOT not in sys.path:
    sys.path.insert(0, DSDK_ROOT)

from baselines.ddip.data.dataset_ddip_spect import triplets_to_volume, volume_to_triplets
from deep_kem_experiment import (
    AC225_WINDOW_CHOICES,
    DEFAULT_AC225_CT_DIR,
    DEFAULT_AC225_FILE_NM,
    DEFAULT_LU177_TEST_ROOT,
    build_ac225_multi_energy_system,
    build_project_v3_test_case,
    compute_metrics,
    ensure_dir,
    get_target_path,
    resolve_output_dir,
    run_osem_initialization,
    save_case_outputs,
    select_case_dirs,
    setup_device,
    summarize_case,
    write_json,
)
from baselines.ddip.guided_diffusion.script_util import sr_create_model_and_diffusion
from baselines.ddip.solver_spect_ddip import SpectDDIPSolver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SPECT-DDIP on Lu177 or Ac225 patient/IQ data.")
    parser.add_argument("--dataset", choices=["lu177", "ac225"], default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--save-dir", default="")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--t-sampling", type=int, default=100)
    parser.add_argument("--start-t", type=int, default=200)
    parser.add_argument("--end-t", type=int, default=0)
    parser.add_argument("--eta", type=float, default=0.85)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--num-steps", type=int, default=1)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--tta", action="store_true")

    parser.add_argument("--data-root", default=DEFAULT_LU177_TEST_ROOT)
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--data-mode", choices=["patient", "iq"], default=None)
    parser.add_argument("--patient", default="")
    parser.add_argument("--iq-case", default="")

    parser.add_argument("--window", default="218", choices=sorted(AC225_WINDOW_CHOICES.keys()))
    parser.add_argument("--file-nm", default=DEFAULT_AC225_FILE_NM)
    parser.add_argument("--ct-dir", default=DEFAULT_AC225_CT_DIR)
    parser.add_argument("--collimator-name", default="SY-HE")
    parser.add_argument("--osem-iters", type=int, default=5)
    parser.add_argument("--osem-subsets", type=int, default=4)
    parser.add_argument("--sigma-f", type=float, default=0.03)
    parser.add_argument("--spatial-radius", type=int, default=1)
    parser.add_argument("--prior-type", default="ct")
    return parser


def load_model_bundle(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_defaults = checkpoint["model_defaults"]
    model, diffusion = sr_create_model_and_diffusion(**model_defaults)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, diffusion


def run_lu177(args: argparse.Namespace, model, diffusion, device: str) -> None:
    save_dir = resolve_output_dir(save_dir=args.save_dir, output_root=args.output_root)
    solver = SpectDDIPSolver(
        model=model,
        diffusion=diffusion,
        device=device,
        t_sampling=args.t_sampling,
        start_t=args.start_t,
        end_t=args.end_t,
        eta=args.eta,
        lr=args.lr,
        num_steps=args.num_steps,
        lora_rank=args.lora_rank,
        adaptation=args.tta,
    )

    results = []
    for case_dir in select_case_dirs(args.data_root, args.case_id):
        case_name = os.path.basename(case_dir.rstrip("/\\"))
        case_out_dir = os.path.join(save_dir, case_name)
        x_low = np.load(os.path.join(case_dir, "x_low.npy")).astype(np.float32)
        x_low = np.clip(x_low - x_low.min(), 0.0, None)
        x_low = x_low / (x_low.max() + 1e-8)
        x_low_t = torch.from_numpy(x_low).float()

        cond_triplets = volume_to_triplets(x_low_t)
        teacher_triplets = cond_triplets if args.tta else None
        recon_triplets = solver.reconstruct(cond_triplets, teacher_triplets=teacher_triplets, batch_size=args.batch_size)
        recon_np = triplets_to_volume(recon_triplets).detach().cpu().numpy()

        target_path = get_target_path(case_dir)
        metrics: Optional[Dict[str, float]] = None
        if target_path is not None:
            target_np = np.load(target_path).astype(np.float32)
            target_np = np.clip(target_np - target_np.min(), 0.0, None)
            target_np = target_np / (target_np.max() + 1e-8)
            metrics = compute_metrics(recon_np, target_np)

        save_case_outputs(
            case_out_dir=case_out_dir,
            recon_np=recon_np,
            x_low_np=x_low,
            metrics=metrics,
        )
        print(summarize_case(case_name, "spect_ddip_tta" if args.tta else "spect_ddip", metrics))
        results.append({"case_name": case_name, "metrics": metrics})

    summary = {"dataset": "lu177", "tta": args.tta, "cases": results}
    valid_metrics = [item["metrics"] for item in results if item["metrics"] is not None]
    if valid_metrics:
        summary["mean_metrics"] = {
            key: float(np.mean([metrics[key] for metrics in valid_metrics])) for key in valid_metrics[0]
        }
    write_json(os.path.join(save_dir, "summary.json"), summary)


def run_ac225(args: argparse.Namespace, model, diffusion, device: str) -> None:
    save_dir = resolve_output_dir(save_dir=args.save_dir, output_root=args.output_root)
    if args.data_mode in {"patient", "iq"}:
        payload = build_project_v3_test_case(args, device)
        system_matrix = payload["system_matrix"]
        photo = payload["photo"]
        scatter = payload["scatter"]
        case_name = payload["case_name"]
        data_mode = args.data_mode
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
        data_mode = "ac225"
    x_low = run_osem_initialization(
        system_matrix,
        projection=photo,
        scatter=scatter,
        n_iters=args.osem_iters,
        n_subsets=args.osem_subsets,
    )
    cond_triplets = volume_to_triplets(x_low.detach().cpu())

    solver = SpectDDIPSolver(
        model=model,
        diffusion=diffusion,
        device=device,
        t_sampling=args.t_sampling,
        start_t=args.start_t,
        end_t=args.end_t,
        eta=args.eta,
        lr=args.lr,
        num_steps=args.num_steps,
        lora_rank=args.lora_rank,
        adaptation=args.tta,
    )
    teacher_triplets = cond_triplets if args.tta else None
    recon_triplets = solver.reconstruct(cond_triplets, teacher_triplets=teacher_triplets, batch_size=args.batch_size)
    recon_np = triplets_to_volume(recon_triplets).detach().cpu().numpy()
    x_low_np = x_low.detach().cpu().numpy()

    save_case_outputs(
        case_out_dir=save_dir,
        recon_np=recon_np,
        x_low_np=x_low_np,
        metrics=None,
    )
    write_json(
        os.path.join(save_dir, "summary.json"),
        {
            "dataset": "ac225" if data_mode == "ac225" else data_mode,
            "data_mode": data_mode,
            "case_name": case_name,
            "window": args.window,
            "tta": args.tta,
            "checkpoint": args.checkpoint,
        },
    )
    print(summarize_case(case_name, "spect_ddip_tta" if args.tta else "spect_ddip", None))


def main() -> None:
    args = build_parser().parse_args()
    device = setup_device()
    model, diffusion = load_model_bundle(args.checkpoint, device)
    if args.dataset == "lu177":
        run_lu177(args, model, diffusion, device)
        return
    if args.data_mode in {"patient", "iq"} or args.dataset == "ac225":
        run_ac225(args, model, diffusion, device)
        return
    raise ValueError("Use either --dataset lu177/ac225 or --data-mode patient/iq.")


if __name__ == "__main__":
    main()
