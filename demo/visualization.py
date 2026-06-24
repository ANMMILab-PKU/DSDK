"""GT/OSEM/DSDK visualization and metrics for the Lu177 demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COUNT_TAG = "1e+05"
Z_SLICE = 64 + 5
Y_SLICE = 70 - 2
X_SLICE = 60 + 7
ALPHA = 0.5
SAVE_DPI = 300


def pad_to_128_z(volume: np.ndarray) -> np.ndarray:
    depth, _, _ = volume.shape
    if depth == 128:
        return volume.astype(np.float32)
    if depth > 128:
        raise ValueError(f"Z dimension {depth} > 128, unexpected. shape={volume.shape}")

    pad_total = 128 - depth
    pad_before = pad_total // 2
    pad_after = pad_total - pad_before
    return np.pad(volume, ((pad_before, pad_after), (0, 0), (0, 0)), mode="constant").astype(np.float32)


def mu_to_pseudo_hu(mu: np.ndarray, thr: float = 1e-4) -> np.ndarray:
    body = mu > thr
    mu_water = float(np.median(mu[body])) if np.any(body) else 0.01
    return 1000.0 * (mu - mu_water) / max(mu_water, 1e-6)


def ct_window(volume: np.ndarray, wl: float = 40.0, ww: float = 400.0) -> np.ndarray:
    lo = wl - ww / 2.0
    hi = wl + ww / 2.0
    return np.clip((volume - lo) / (hi - lo), 0.0, 1.0)


def normalize_display(volume: np.ndarray) -> np.ndarray:
    return volume / (float(volume.max()) + 1e-8)


def normalize_by_mask(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    volume = volume.astype(np.float64)
    masked = volume[mask]
    vmax = float(np.max(masked)) if masked.size else float(np.max(volume))
    return volume / max(vmax, 1e-8)


def compute_masked_psnr(ref: np.ndarray, pred: np.ndarray, mask: np.ndarray, data_range: float = 1.0) -> float:
    ref_n = normalize_by_mask(ref, mask)
    pred_n = normalize_by_mask(pred, mask)
    mse = float(np.mean((ref_n[mask] - pred_n[mask]) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(20.0 * np.log10(float(data_range) / np.sqrt(mse)))


def compute_masked_rmse(ref: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    ref_n = normalize_by_mask(ref, mask)
    pred_n = normalize_by_mask(pred, mask)
    return float(np.sqrt(np.mean((ref_n[mask] - pred_n[mask]) ** 2)))


def get_mask_bbox(mask: np.ndarray) -> Optional[tuple[int, int, int, int, int, int]]:
    coords = np.where(mask)
    if len(coords[0]) == 0:
        return None
    zmin, zmax = int(coords[0].min()), int(coords[0].max()) + 1
    ymin, ymax = int(coords[1].min()), int(coords[1].max()) + 1
    xmin, xmax = int(coords[2].min()), int(coords[2].max()) + 1
    return zmin, zmax, ymin, ymax, xmin, xmax


def compute_masked_ssim(ref: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity as ssim_3d
    except ImportError:
        return float("nan")

    bbox = get_mask_bbox(mask)
    if bbox is None:
        return float("nan")

    ref_n = np.where(mask, normalize_by_mask(ref, mask), 0.0)
    pred_n = np.where(mask, normalize_by_mask(pred, mask), 0.0)
    zmin, zmax, ymin, ymax, xmin, xmax = bbox
    ref_crop = ref_n[zmin:zmax, ymin:ymax, xmin:xmax]
    pred_crop = pred_n[zmin:zmax, ymin:ymax, xmin:xmax]
    if min(ref_crop.shape) < 7:
        return float("nan")
    return float(ssim_3d(ref_crop, pred_crop, data_range=1.0))


def disp_axial(img: np.ndarray) -> np.ndarray:
    return img


def disp_coronal(img: np.ndarray) -> np.ndarray:
    return np.fliplr(np.rot90(img, 2))


def disp_sagittal(img: np.ndarray) -> np.ndarray:
    return np.fliplr(np.rot90(img, 2))


def load_volume(path: Path, name: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}: {path}")
    return np.load(path).astype(np.float32)


def load_existing_metrics(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def method_metrics(gt: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    rmse = compute_masked_rmse(gt, pred, mask)
    return {
        "PSNR": compute_masked_psnr(gt, pred, mask),
        "SSIM": compute_masked_ssim(gt, pred, mask),
        "NRMSE": rmse,
        "RMSE": rmse,
    }


def save_overlay_figure(
    output_path: Path,
    mumap: np.ndarray,
    volumes: list[np.ndarray],
    titles: list[str],
) -> None:
    mumap_axial_raw = mumap[Z_SLICE, :, :]
    mumap_coronal_raw = mumap[:, Y_SLICE, :]
    mumap_sagittal_raw = mumap[:, :, X_SLICE]

    ct_imgs = [
        ct_window(mu_to_pseudo_hu(disp_axial(mumap_axial_raw))),
        ct_window(mu_to_pseudo_hu(disp_coronal(mumap_coronal_raw))),
        ct_window(mu_to_pseudo_hu(disp_sagittal(mumap_sagittal_raw))),
    ]

    all_imgs = [[], [], []]
    for volume in volumes:
        all_imgs[0].append(normalize_display(disp_axial(volume[Z_SLICE, :, :])))
        all_imgs[1].append(normalize_display(disp_coronal(volume[:, Y_SLICE, :])))
        all_imgs[2].append(normalize_display(disp_sagittal(volume[:, :, X_SLICE])))

    fig, axes = plt.subplots(
        3,
        len(titles),
        figsize=(3.0 * len(titles), 9.5),
        gridspec_kw={"hspace": 0.02, "wspace": 0.04},
    )
    plane_names = ["Axial", "Coronal", "Sagittal"]

    for row in range(3):
        for col in range(len(titles)):
            axes[row, col].imshow(ct_imgs[row], cmap="bone")
            axes[row, col].imshow(all_imgs[row][col], cmap="hot", alpha=ALPHA, vmin=0.0, vmax=1.0)
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=15, fontweight="bold", pad=6)
            if col == 0:
                axes[row, col].set_ylabel(plane_names[row], fontsize=15, fontweight="bold", labelpad=8)
            axes[row, col].axis("off")

    plt.subplots_adjust(left=0.02, right=0.995, top=0.90, bottom=0.03, hspace=0.02, wspace=0.04)
    fig.savefig(output_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.02, facecolor="white", format="png")
    plt.close(fig)


def create_demo_outputs(
    case_dir: Path,
    recon_path: Path,
    x_low_path: Path,
    raw_metrics_path: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    gt = pad_to_128_z(load_volume(case_dir / "gt.npy", "GT"))
    osem = pad_to_128_z(load_volume(case_dir / "x_dose1e+05.npy", "OSEM"))
    dsdk = pad_to_128_z(load_volume(recon_path, "DSDK"))
    mumap = pad_to_128_z(load_volume(case_dir / "mumap.npy", "mumap"))
    mumap = np.transpose(mumap, (2, 1, 0))

    body_mask = mumap > 1e-4
    if body_mask.shape != gt.shape:
        raise ValueError(f"body mask shape {body_mask.shape} != GT shape {gt.shape}")

    osem_metrics = method_metrics(gt, osem, body_mask)
    dsdk_metrics = method_metrics(gt, dsdk, body_mask)
    raw_dsdk_metrics = load_existing_metrics(raw_metrics_path)

    metrics = {
        "case": "case_lu177_1e5",
        "count_level": COUNT_TAG,
        "mask_voxels": int(body_mask.sum()),
        "methods": {
            "OSEM": osem_metrics,
            "DSDK": {
                **dsdk_metrics,
                "raw_current_demo_metrics": raw_dsdk_metrics,
            },
        },
    }

    figure_path = output_dir / "gt_osem_dsdk_overlay.png"
    titles = [
        "Ground truth",
        f"OSEM\n({osem_metrics['PSNR']:.2f} dB)",
        f"DSDK\n({dsdk_metrics['PSNR']:.2f} dB)",
    ]
    save_overlay_figure(figure_path, mumap, [gt, osem, dsdk], titles)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file_obj:
        json.dump(metrics, file_obj, indent=2, ensure_ascii=False, allow_nan=True)

    np.save(output_dir / "x_low.npy", load_volume(x_low_path, "x_low"))
    return metrics
