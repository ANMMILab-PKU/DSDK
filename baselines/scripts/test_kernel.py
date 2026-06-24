from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from baselines.common.datasets.reconstruction_dataset import ReconstructionDataset
from baselines.deepkernel.kernel_recon import (
    DeepKernelReconstructor,
    GuobaoKEMReconstructor,
    build_deep_kernel,
)
from baselines.common.utils.projector import WINDOW_CHOICES, build_windowed_system_matrix
from baselines.common.utils.prior import build_prior


def parse_args():
    parser = argparse.ArgumentParser(description="Deep KEM reconstruction with iteration saving")

    parser.add_argument("--data-root", default="")
    parser.add_argument("--data-mode", default="patient", choices=["patient", "iq"])
    parser.add_argument("--patient", default="")
    parser.add_argument("--iq-case", default="")

    parser.add_argument("--window", default="78+218+440", choices=sorted(WINDOW_CHOICES.keys()))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output-root", default="results")

    parser.add_argument("--collimator-name", default="SY-HE")
    parser.add_argument("--kem-iters", type=int, default=20)
    parser.add_argument("--sigma-f", type=float, default=0.1)
    parser.add_argument("--spatial-radius", type=int, default=2)

    parser.add_argument("--base-ch", type=int, default=16)
    parser.add_argument("--body-threshold", type=float, default=0.01)
    parser.add_argument("--prior-type", default="ct", choices=["ct", "pet", "random", "backproj"])

    parser.add_argument("--device", default="")
    parser.add_argument("--save-iters", default="")
    parser.add_argument("--debug-osem-iters", type=int, default=5)
    parser.add_argument(
        "--use-prior-as-feature",
        action="store_true",
        help="If set, skip CNN and directly use prior as kernel feature",
    )

    return parser.parse_args()


def _normalize_for_display(volume: np.ndarray) -> np.ndarray:
    array = np.asarray(volume, dtype=np.float32)
    low = float(np.percentile(array, 1.0))
    high = float(np.percentile(array, 99.0))
    if high <= low:
        array = array - float(array.min())
        peak = float(array.max())
        return np.zeros_like(array) if peak <= 1e-8 else array / peak
    array = np.clip(array, low, high)
    return (array - low) / (high - low)


def _compute_osem_reference(system_matrix, measured_projection: torch.Tensor, additive_term: torch.Tensor, n_iters: int) -> torch.Tensor:
    x = system_matrix._get_object_initial(device=measured_projection.device).to(dtype=measured_projection.dtype)
    norm = system_matrix.backward(torch.ones_like(measured_projection)).clamp_min(1e-8)
    for _ in range(max(int(n_iters), 0)):
        pred = (system_matrix.forward(x) + additive_term).clamp_min(1e-8)
        ratio = measured_projection / pred
        x = (x * system_matrix.backward(ratio) / norm).clamp_min(0.0)
    return x


def _save_overlay(prior_image: torch.Tensor, osem_image: torch.Tensor, output_dir: str) -> None:
    prior_np = prior_image.detach().cpu().numpy()
    osem_np = osem_image.detach().cpu().numpy()
    z = prior_np.shape[0] // 2

    np.save(os.path.join(output_dir, "feature_input_ctspect.npy"), prior_np.astype(np.float32))
    np.save(os.path.join(output_dir, "osem_reference.npy"), osem_np.astype(np.float32))

    prior_show = _normalize_for_display(prior_np)
    osem_show = _normalize_for_display(osem_np)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(prior_show[z], cmap="gray")
    axes[0].set_title("Feature Input (CT->SPECT)")
    axes[1].imshow(osem_show[z], cmap="hot")
    axes[1].set_title("OSEM Reference")
    axes[2].imshow(prior_show[z], cmap="gray")
    axes[2].imshow(osem_show[z], cmap="hot", alpha=0.45)
    axes[2].set_title("Overlay")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "overlay_feature_input_vs_osem.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_prior_feature_overlay(prior_image: torch.Tensor, feature_map: torch.Tensor, output_dir: str) -> None:
    prior_np = prior_image.detach().cpu().numpy().astype(np.float32)
    feature_np = feature_map.detach().cpu().numpy().astype(np.float32)
    if feature_np.ndim == 4:
        feature_np = feature_np[0]
    difference_np = np.abs(feature_np - prior_np).astype(np.float32)
    z = prior_np.shape[0] // 2

    np.save(os.path.join(output_dir, "prior.npy"), prior_np)
    np.save(os.path.join(output_dir, "feature.npy"), feature_np)

    prior_show = _normalize_for_display(prior_np)
    feature_show = _normalize_for_display(feature_np)
    diff_show = _normalize_for_display(difference_np)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(prior_show[z], cmap="gray")
    axes[0].set_title("Prior")
    axes[1].imshow(feature_show[z], cmap="hot")
    axes[1].set_title("Feature")
    axes[2].imshow(diff_show[z], cmap="magma")
    axes[2].set_title("|Feature - Prior|")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "overlay_prior_vs_feature.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()

    # ===== save iters =====
    save_iters = [int(x) for x in args.save_iters.split(",")] if args.save_iters else []

    # ===== dataset =====
    if args.data_mode == "iq":
        dataset = ReconstructionDataset(mode="iq", iq_cases=[args.iq_case])
        case_id = args.iq_case
    else:
        dataset = ReconstructionDataset(mode="patient", data_root=args.data_root, patient_ids=[args.patient])
        case_id = args.patient

    case = dataset[0]

    output_dir = args.output_root
    os.makedirs(output_dir, exist_ok=True)

    # ===== checkpoint =====
    checkpoint_path = args.checkpoint
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    reconstructor = DeepKernelReconstructor(device=args.device or None)

    # ===== physics =====
    physics = build_windowed_system_matrix(
        proj_path=case["proj_path"],
        ct_dir=case["ct_dir"],
        window_mode=args.window,
        collimator_name=args.collimator_name,
    )

    measured_projection = physics["photo"].float().to(reconstructor.device)
    additive_term = physics["scatter"].float().to(reconstructor.device)

    # ===== prior =====
    prior_image = build_prior(case, args.prior_type, projector=physics).to(reconstructor.device)
    body_mask = prior_image > args.body_threshold
    print("[INFO] Prior shape (SPECT grid):", tuple(prior_image.shape))

    # ===== kernel =====
    if args.use_prior_as_feature:
        print("[DEBUG] Using PRIOR as feature (skip CNN)")
        kernel_result = build_deep_kernel(
            prior_image=prior_image,
            feature_extractor=None,
            sigma_f=args.sigma_f,
            spatial_radius=args.spatial_radius,
            body_mask=body_mask,
            body_threshold=args.body_threshold,
            device=reconstructor.device,
        )
    else:
        feature_extractor = reconstructor.load_feature_extractor(
            checkpoint_path=checkpoint_path,
            base_ch=args.base_ch
        )

        kernel_result = build_deep_kernel(
            prior_image=prior_image,
            feature_extractor=feature_extractor,
            sigma_f=args.sigma_f,
            spatial_radius=args.spatial_radius,
            body_mask=body_mask,
            body_threshold=args.body_threshold,
            device=reconstructor.device,
        )

    kem = GuobaoKEMReconstructor(
        system_matrix=physics["system_matrix"],
        kernel_operator=kernel_result.kernel,
        additive_term=additive_term,
        support_mask=kernel_result.body_mask.float(),
    )

    # ===== 初始化 alpha =====
    alpha = torch.ones(
        kem.kernel_operator.volume_shape,
        dtype=measured_projection.dtype,
        device=measured_projection.device
    )

    alpha = kem._apply_support(alpha)

    # ===== denominator（只算一次）=====
    denominator = kem.compute_denominator(
        measured_projection.dtype,
        measured_projection.device,
        measured_projection.shape
    )

    # ===== iteration =====
    for it in range(args.kem_iters):

        # ---- x = Kα ----
        image = kem.kernel_operator.forward(alpha)
        image = kem._apply_support(image)

        # ---- forward ----
        prediction = kem._project(image).clamp_min(1e-8)

        # ---- ratio ----
        ratio = measured_projection / prediction

        # ---- backproj ----
        numerator = kem.kernel_operator.transpose(
            kem._backproject(ratio)
        )
        numerator = kem._apply_support(numerator)

        # ---- update alpha ----
        alpha = (alpha * numerator / denominator).clamp_min(1e-8)
        alpha = kem._apply_support(alpha)

        # ---- save iteration ----
        if (it + 1) in save_iters:
            np.save(
                os.path.join(output_dir, f"iter_{it+1}.npy"),
                image.detach().cpu().numpy()
            )
            print(f"[SAVE] iter {it+1}")

    # ===== final =====
    final_image = kem.kernel_operator.forward(alpha)
    osem_reference = _compute_osem_reference(
        physics["system_matrix"],
        measured_projection,
        additive_term,
        args.debug_osem_iters,
    )

    np.save(os.path.join(output_dir, "x_kernel.npy"), final_image.detach().cpu().numpy())
    np.save(os.path.join(output_dir, "feature.npy"), kernel_result.features.detach().cpu().numpy())
    np.save(os.path.join(output_dir, "prior.npy"), prior_image.detach().cpu().numpy())
    _save_overlay(prior_image, osem_reference, output_dir)
    _save_prior_feature_overlay(prior_image, kernel_result.features, output_dir)

    print("✅ Reconstruction done")
    print("[DEBUG] feature input:", os.path.join(output_dir, "feature_input_ctspect.npy"))
    print("[DEBUG] OSEM ref:", os.path.join(output_dir, "osem_reference.npy"))
    print("[DEBUG] overlay:", os.path.join(output_dir, "overlay_feature_input_vs_osem.png"))
    print("[DEBUG] prior:", os.path.join(output_dir, "prior.npy"))
    print("[DEBUG] feature:", os.path.join(output_dir, "feature.npy"))
    print("[DEBUG] prior-vs-feature:", os.path.join(output_dir, "overlay_prior_vs_feature.png"))


if __name__ == "__main__":
    main()
