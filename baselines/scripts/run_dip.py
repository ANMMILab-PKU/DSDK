from __future__ import annotations

import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from baselines.common.datasets.reconstruction_dataset import ReconstructionDataset
from baselines.dip.dip_recon import DIPReconSPECT
from baselines.common.utils.projector import WINDOW_CHOICES, build_windowed_system_matrix
from baselines.common.utils.prior import build_prior


def parse_args():
    parser = argparse.ArgumentParser(description="DIP reconstruction")

    parser.add_argument("--data-root", default="")
    parser.add_argument("--data-mode", default="patient", choices=["patient", "iq"])
    parser.add_argument("--patient", default="")
    parser.add_argument("--iq-case", default="")

    parser.add_argument("--window", default="78+218+440", choices=sorted(WINDOW_CHOICES.keys()))
    parser.add_argument("--num-iters", type=int, default=50)

    parser.add_argument("--rho", type=float, default=0.1)
    parser.add_argument("--x-inner", type=int, default=5)
    parser.add_argument("--theta-inner", type=int, default=20)

    parser.add_argument("--x-lr", type=float, default=1e-2)
    parser.add_argument("--theta-lr", type=float, default=1e-3)

    parser.add_argument("--init-mode", default="osem", choices=["osem", "zeros"])
    parser.add_argument("--init-iters", type=int, default=3)

    parser.add_argument("--collimator-name", default="SY-HE")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--prior-type", default="ct", choices=["ct", "pet", "random", "backproj"])

    # 新增：控制中间迭代保存
    # save_every=0 表示不保存中间迭代
    # save_every=1 表示每一轮都保存，即 iter_1 到 iter_num_iters
    parser.add_argument("--save-every", type=int, default=0)

    return parser.parse_args()


def main():
    args = parse_args()

    if args.data_mode == "iq":
        dataset = ReconstructionDataset(mode="iq", iq_cases=[args.iq_case])
        case = dataset[0]
    else:
        dataset = ReconstructionDataset(
            mode="patient",
            data_root=args.data_root,
            patient_ids=[args.patient],
        )
        case = dataset[0]

    print("[INFO] Case:", case["case_name"])
    print("[INFO] Prior:", args.prior_type)
    print("[INFO] Window:", args.window)
    print("[INFO] num_iters:", args.num_iters)
    print("[INFO] save_every:", args.save_every)

    output_dir = args.output_dir or case["case_dir"]
    os.makedirs(output_dir, exist_ok=True)

    physics = build_windowed_system_matrix(
        proj_path=case["proj_path"],
        ct_dir=case["ct_dir"],
        window_mode=args.window,
        collimator_name=args.collimator_name,
    )

    prior = build_prior(case, args.prior_type, projector=physics)

    recon = DIPReconSPECT(
        rho=args.rho,
        n_x_inner=args.x_inner,
        n_theta_inner=args.theta_inner,
        x_lr=args.x_lr,
        theta_lr=args.theta_lr,
    )

    result = recon.run(
        case=case,
        physics=physics,
        prior_image=prior,
        window=args.window,
        collimator_name=args.collimator_name,
        num_iters=args.num_iters,
        init_mode=args.init_mode,
        init_iters=args.init_iters,
        output_dir=output_dir,
        save_every=args.save_every,
    )

    print("✅ DIP done")
    print(result)


if __name__ == "__main__":
    main()