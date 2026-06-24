from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from baselines.common.datasets.reconstruction_dataset import ReconstructionDataset
from baselines.deepkernel.kernel_recon import train_feature_extractor
from baselines.common.utils.projector import WINDOW_CHOICES, build_windowed_system_matrix
from baselines.common.utils.prior import build_prior


def parse_args():
    parser = argparse.ArgumentParser(description="Train a patient-specific Deep Kernel feature extractor")
    parser.add_argument("--data-root", default="")
    parser.add_argument("--data-mode", default="patient", choices=["patient", "iq"])
    parser.add_argument("--patient", default="", help="Patient id folder name, e.g. patient_013")
    parser.add_argument("--iq-case", default="", help="IQ phantom case name, e.g. IQ_withSC_30_2")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-ch", type=int, default=16)
    parser.add_argument("--prior-type", default="ct", choices=["ct", "pet", "random", "backproj"])
    parser.add_argument("--window", default="78+218+440", choices=sorted(WINDOW_CHOICES.keys()))
    parser.add_argument("--collimator-name", default="SY-HE")
    parser.add_argument("--output-root", default="results", help="Root folder for patient-specific results")
    parser.add_argument("--device", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.data_mode == "patient":
        if not args.patient:
            raise ValueError("--patient is required when --data-mode patient")
        dataset = ReconstructionDataset(mode="patient", data_root=args.data_root, patient_ids=[args.patient])
        case_id = args.patient
    else:
        if not args.iq_case:
            raise ValueError("--iq-case is required when --data-mode iq")
        dataset = ReconstructionDataset(mode="iq", iq_cases=[args.iq_case])
        case_id = args.iq_case

    case = dataset[0]
    print("[INFO] Data mode:", case["mode"])
    if case["data_mode"] == "iq":
        print("[INFO] Running IQ case:", case["case_name"])
        if case["acquisition_time"] is not None:
            print("[INFO] IQ acquisition time:", case["acquisition_time"], "min")
    print("[INFO] Prior type:", args.prior_type)
    physics = build_windowed_system_matrix(
        proj_path=case["proj_path"],
        ct_dir=case["ct_dir"],
        window_mode=args.window,
        collimator_name=args.collimator_name,
    )
    prior = build_prior(case, args.prior_type, projector=physics).to(device)

    # Stage 1 is image-domain only: the network learns a patient-specific PET feature image with MSE.
    result = train_feature_extractor(
        prior_image=prior,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        base_ch=args.base_ch,
    )

    save_dir = os.path.join(args.output_root, case_id)
    os.makedirs(save_dir, exist_ok=True)

    checkpoint_path = os.path.join(save_dir, "kernel_model.pth")
    history_path = os.path.join(save_dir, "kernel_train_history.npz")
    feature_path = os.path.join(save_dir, "feature_stage1.npy")
    prior_path = os.path.join(save_dir, "prior_input.npy")

    torch.save(
        {
            "model_state": result.model.state_dict(),
            "patient_id": case_id,
            "base_ch": args.base_ch,
            "epochs": args.epochs,
            "lr": args.lr,
            "data_mode": args.data_mode,
        },
        checkpoint_path,
    )
    np.savez(history_path, loss=np.asarray(result.loss_history, dtype=np.float32))
    np.save(feature_path, result.feature_image.detach().cpu().numpy())
    np.save(prior_path, prior.detach().cpu().numpy())

    print("[TRAIN] patient:", case_id)
    print("[TRAIN] checkpoint:", checkpoint_path)
    print("[TRAIN] history:", history_path)
    print("[TRAIN] feature:", feature_path)
    print("[TRAIN] prior:", prior_path)


if __name__ == "__main__":
    main()
