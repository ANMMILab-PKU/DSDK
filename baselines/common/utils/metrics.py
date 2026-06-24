from __future__ import annotations

import math
from typing import Dict

import numpy as np

try:
    from skimage.metrics import structural_similarity as structural_similarity
except Exception:  # pragma: no cover
    structural_similarity = None


def compute_recon_metrics(reconstruction: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    reconstruction = np.asarray(reconstruction, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)

    mse = float(np.mean((reconstruction - target) ** 2))
    rmse = float(math.sqrt(max(mse, 0.0)))
    data_range = float(target.max() - target.min() + 1e-8)
    psnr = float(20.0 * math.log10(data_range / (rmse + 1e-8)))

    metrics = {
        "mse": mse,
        "rmse": rmse,
        "psnr": psnr,
    }

    if structural_similarity is not None and reconstruction.ndim == 3:
        ssim_values = []
        for slice_idx in range(reconstruction.shape[0]):
            ssim_values.append(
                float(
                    structural_similarity(
                        target[slice_idx],
                        reconstruction[slice_idx],
                        data_range=data_range,
                    )
                )
            )
        metrics["ssim"] = float(np.mean(ssim_values))

    return metrics
