from __future__ import annotations

from typing import Union

import numpy as np
from scipy.ndimage import gaussian_filter
import torch


ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_numpy(image: ArrayLike) -> np.ndarray:
    """Detach tensors safely and return a float32 NumPy array."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    return np.asarray(image, dtype=np.float32)


def normalize_prior(prior: ArrayLike) -> np.ndarray:
    """Normalize a prior map/volume to a stable non-negative range."""
    prior_np = _to_numpy(prior)
    prior_np = np.nan_to_num(prior_np, nan=0.0, posinf=0.0, neginf=0.0)
    prior_np = np.clip(prior_np, 0.0, None)
    max_val = float(np.max(prior_np))
    if max_val <= 1e-8:
        return np.zeros_like(prior_np, dtype=np.float32)
    return (prior_np / (max_val + 1e-8)).astype(np.float32)


def standardize_feature_map(feature: ArrayLike) -> np.ndarray:
    """Z-score then rescale to [0, 1] to keep kernel features numerically stable."""
    feature_np = _to_numpy(feature)
    feature_np = np.nan_to_num(feature_np, nan=0.0, posinf=0.0, neginf=0.0)
    mean_val = float(feature_np.mean())
    std_val = float(feature_np.std())
    feature_np = (feature_np - mean_val) / (std_val + 1e-8)
    feature_np = np.clip(feature_np, -6.0, 6.0)
    feature_np = feature_np - float(feature_np.min())
    denom = float(feature_np.max())
    if denom <= 1e-8:
        return np.zeros_like(feature_np, dtype=np.float32)
    return (feature_np / (denom + 1e-8)).astype(np.float32)


def l2_normalize_feature(feature: ArrayLike) -> np.ndarray:
    """L2-normalize multi-channel features per-voxel when a channel axis exists."""
    feature_np = _to_numpy(feature)
    if feature_np.ndim < 4:
        return feature_np.astype(np.float32)

    if feature_np.shape[0] <= 8:
        norm = np.linalg.norm(feature_np, axis=0, keepdims=True)
        return (feature_np / (norm + 1e-8)).astype(np.float32)

    norm = np.linalg.norm(feature_np, axis=-1, keepdims=True)
    return (feature_np / (norm + 1e-8)).astype(np.float32)


def build_stable_support(
    image: ArrayLike,
    prior: ArrayLike,
    alpha: float = 0.7,
    l2_normalize: bool = False,
    smooth_sigma: tuple[float, float, float] = (1.5, 1.0, 1.0),
    fuse_weights: tuple[float, float, float] | None = None,
    cnn_prior: ArrayLike | None = None,
) -> np.ndarray:
    """Build a non-negative, normalized support volume for KEM."""
    image_np = normalize_prior(image)
    prior_np = standardize_feature_map(prior)

    if prior_np.ndim == 3:
        prior_np = gaussian_filter(prior_np, sigma=smooth_sigma)
        if prior_np.max() > 0:
            prior_np = prior_np / (prior_np.max() + 1e-8)
        prior_np = np.clip(prior_np, 0.0, 1.0)

    if cnn_prior is not None:
        w_cnn, w_x, w_prior = fuse_weights or (0.5, 0.3, 0.2)
        cnn_np = normalize_prior(cnn_prior)
        support_np = w_cnn * cnn_np + w_x * image_np + w_prior * prior_np
    else:
        support_np = alpha * image_np + (1.0 - alpha) * prior_np

    if l2_normalize:
        support_np = l2_normalize_feature(support_np)

    return support_np.astype(np.float32)


def describe_array(name: str, array: ArrayLike) -> str:
    """Return a compact numeric summary string for debug logging."""
    arr = _to_numpy(array)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return (
        f"{name}: min={float(arr.min()):.6e} "
        f"max={float(arr.max()):.6e} mean={float(arr.mean()):.6e} "
        f"std={float(arr.std()):.6e}"
    )
