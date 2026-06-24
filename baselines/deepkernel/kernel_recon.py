from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.common.utils.prior import build_ct_prior_in_spect_space
from baselines.common.utils.projector import build_windowed_system_matrix, load_pet_support


EPS = 1e-8


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet3DKernel(nn.Module):
    """Single-channel image-domain feature extractor for patient-specific kernel learning."""

    def __init__(self, feat_ch: int = 1, base: int = 16) -> None:
        super().__init__()
        self.enc1 = ConvBlock(1, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool3d(2)
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.dec1 = ConvBlock(base * 2, base)
        self.out = nn.Conv3d(base, feat_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(self.up(e3))
        d1 = self.dec1(self.up(d2))
        return self.out(d1)


class SparseKernelOperator:
    """Sparse kernel operator used by KEM after the kernel graph is frozen."""

    def __init__(
        self,
        indices: torch.Tensor,
        values: torch.Tensor,
        shape: Tuple[int, int],
        volume_shape: Tuple[int, int, int],
        device: torch.device,
    ) -> None:
        indices = indices.long()
        values = values.to(dtype=torch.float32)
        self.shape = shape
        self.volume_shape = volume_shape
        self.device = device

        self.K = torch.sparse_coo_tensor(indices, values, size=shape, device=device, dtype=values.dtype).coalesce()
        self.K_t = torch.sparse_coo_tensor(
            torch.stack([indices[1], indices[0]], dim=0),
            values,
            size=(shape[1], shape[0]),
            device=device,
            dtype=values.dtype,
        ).coalesce()

    def _flatten(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape == torch.Size(self.volume_shape):
            return x.reshape(-1)
        if x.ndim == 1 and x.numel() == self.shape[1]:
            return x
        raise ValueError("Expected a flat vector or a 3D volume matching the kernel shape")

    def _restore(self, x: torch.Tensor, like_volume: bool) -> torch.Tensor:
        if like_volume:
            return x.reshape(self.volume_shape)
        return x

    def forward(self, coefficients: torch.Tensor) -> torch.Tensor:
        like_volume = coefficients.shape == torch.Size(self.volume_shape)
        flat = self._flatten(coefficients).to(device=self.device, dtype=self.K.dtype)
        output = torch.sparse.mm(self.K, flat.unsqueeze(1)).squeeze(1)
        return self._restore(output, like_volume)

    def transpose(self, image: torch.Tensor) -> torch.Tensor:
        like_volume = image.shape == torch.Size(self.volume_shape)
        flat = self._flatten(image).to(device=self.device, dtype=self.K_t.dtype)
        output = torch.sparse.mm(self.K_t, flat.unsqueeze(1)).squeeze(1)
        return self._restore(output, like_volume)


@dataclass
class KernelBuildResult:
    neighbor_indices: torch.Tensor
    neighbor_weights: torch.Tensor
    features: torch.Tensor
    body_mask: torch.Tensor
    kernel: SparseKernelOperator


@dataclass
class KEMReconstructionResult:
    alpha: torch.Tensor
    image: torch.Tensor
    denominator: torch.Tensor


@dataclass
class FeatureTrainingResult:
    model: UNet3DKernel
    loss_history: List[float]
    feature_image: torch.Tensor


def _feature_table_from_tensor(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 4:
        raise ValueError("features must have shape [C, D, H, W]")
    return features.permute(1, 2, 3, 0).reshape(-1, features.shape[0])


def _coordinate_table(volume_shape: Tuple[int, int, int], device: torch.device) -> torch.Tensor:
    grid = torch.meshgrid(
        [torch.arange(size, device=device, dtype=torch.long) for size in volume_shape],
        indexing="ij",
    )
    return torch.stack(grid, dim=-1).reshape(-1, 3)


def _build_local_offsets(spatial_radius: int, device: torch.device) -> torch.Tensor:
    radius = max(int(spatial_radius), 0)
    offsets = []
    for dz in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                offsets.append((dz, dy, dx))

    # Keep the center voxel first so every in-body row has at least one valid neighbor.
    offsets.sort(key=lambda item: (item != (0, 0, 0), abs(item[0]) + abs(item[1]) + abs(item[2]), item))
    return torch.as_tensor(offsets, dtype=torch.long, device=device)


def _flatten_indices(coords: torch.Tensor, volume_shape: Tuple[int, int, int]) -> torch.Tensor:
    depth, height, width = volume_shape
    return coords[:, 0] * (height * width) + coords[:, 1] * width + coords[:, 2]


def _default_body_mask(prior: torch.Tensor, threshold: float) -> torch.Tensor:
    return prior > float(threshold)


def train_feature_extractor(
    prior_image: Union[torch.Tensor, np.ndarray],
    epochs: int,
    lr: float,
    device: Optional[Union[torch.device, str]] = None,
    base_ch: int = 16,
) -> FeatureTrainingResult:
    """Stage 1: patient-specific image-domain training with MSE to the prior image."""

    device = torch.device(device) if device is not None else torch.device("cpu")
    prior = torch.as_tensor(prior_image, dtype=torch.float32, device=device)
    if prior.ndim != 3:
        raise ValueError("prior_image must be a 3D volume")

    model = UNet3DKernel(feat_ch=1, base=base_ch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    target = prior.unsqueeze(0).unsqueeze(0)
    loss_history: List[float] = []

    model.train()
    for _ in range(max(int(epochs), 1)):
        #pred = model(target)
        pred = model(target)

        _, _, Dp, Hp, Wp = pred.shape
        _, _, Dt, Ht, Wt = target.shape

        # ===== align shape =====
        def match_shape(pred, target):
            _, _, Dp, Hp, Wp = pred.shape
            _, _, Dt, Ht, Wt = target.shape

            # ---- depth ----
            if Dp > Dt:
                d0 = (Dp - Dt) // 2
                pred = pred[:, :, d0:d0+Dt, :, :]
            elif Dp < Dt:
                pad = (Dt - Dp) // 2
                pred = F.pad(pred, (0,0,0,0,pad,Dt-Dp-pad))

            # ---- height ----
            if Hp > Ht:
                h0 = (Hp - Ht) // 2
                pred = pred[:, :, :, h0:h0+Ht, :]
            elif Hp < Ht:
                pad = (Ht - Hp) // 2
                pred = F.pad(pred, (0,0,pad,Ht-Hp-pad,0,0))

            # ---- width ----
            if Wp > Wt:
                w0 = (Wp - Wt) // 2
                pred = pred[:, :, :, :, w0:w0+Wt]
            elif Wp < Wt:
                pad = (Wt - Wp) // 2
                pred = F.pad(pred, (pad,Wt-Wp-pad,0,0,0,0))

            return pred

        pred = match_shape(pred, target)

        loss = F.mse_loss(pred, target)
        loss = F.mse_loss(pred, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.detach().cpu()))

    model.eval()
    with torch.no_grad():
        feature_image = model(target).squeeze(0)

    return FeatureTrainingResult(model=model, loss_history=loss_history, feature_image=feature_image)


def build_deep_kernel(
    prior_image: Union[torch.Tensor, np.ndarray],
    feature_extractor: Optional[nn.Module] = None,
    sigma_f: float = 0.1,
    spatial_radius: int = 2,
    body_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
    body_threshold: float = 0.01,
    device: Optional[Union[torch.device, str]] = None,
    chunk_size: int = 4096,
) -> KernelBuildResult:
    """Stage 2: build a fixed local kernel graph once per patient."""

    device = torch.device(device) if device is not None else torch.device("cpu")
    prior = torch.as_tensor(prior_image, dtype=torch.float32, device=device)
    if prior.ndim != 3:
        raise ValueError("prior_image must be a 3D volume")

    if feature_extractor is None:
        features = prior.unsqueeze(0)
    else:
        feature_extractor.eval()
        with torch.no_grad():
            output = feature_extractor(prior.unsqueeze(0).unsqueeze(0))
        if output.ndim != 5 or output.shape[0] != 1:
            raise ValueError("feature_extractor must output [1, C, D, H, W]")
        features = output.squeeze(0)

    if body_mask is None:
        mask = _default_body_mask(prior, body_threshold)
    else:
        mask = torch.as_tensor(body_mask, dtype=torch.bool, device=device)
    if mask.shape != prior.shape:
        raise ValueError("body_mask must have the same spatial shape as prior_image")

    feature_table = _feature_table_from_tensor(features)
    mask_flat = mask.reshape(-1)
    coords = _coordinate_table(tuple(int(v) for v in prior.shape), device=device)
    active_indices = torch.nonzero(mask_flat, as_tuple=False).squeeze(1)
    if active_indices.numel() == 0:
        raise RuntimeError("Body mask removed all voxels; cannot build kernel")

    offsets = _build_local_offsets(spatial_radius=spatial_radius, device=device)
    sigma_sq = max(float(sigma_f), EPS) ** 2
    volume_shape = tuple(int(v) for v in prior.shape)
    max_neighbors = offsets.shape[0]

    neighbor_index_rows = []
    neighbor_weight_rows = []
    sparse_row_chunks = []
    sparse_col_chunks = []
    sparse_val_chunks = []

    for start in range(0, active_indices.numel(), chunk_size):
        end = min(start + chunk_size, active_indices.numel())
        center_lin = active_indices[start:end]
        center_coords = coords[center_lin]
        center_features = feature_table[center_lin]
        chunk_len = center_lin.numel()

        candidate_indices = torch.full((chunk_len, max_neighbors), -1, dtype=torch.long, device=device)
        valid_mask = torch.zeros((chunk_len, max_neighbors), dtype=torch.bool, device=device)

        for offset_idx, offset in enumerate(offsets):
            candidate_coords = center_coords + offset.unsqueeze(0)
            in_bounds = (
                (candidate_coords[:, 0] >= 0)
                & (candidate_coords[:, 0] < volume_shape[0])
                & (candidate_coords[:, 1] >= 0)
                & (candidate_coords[:, 1] < volume_shape[1])
                & (candidate_coords[:, 2] >= 0)
                & (candidate_coords[:, 2] < volume_shape[2])
            )
            if not in_bounds.any():
                continue

            bounded_coords = candidate_coords[in_bounds]
            bounded_lin = _flatten_indices(bounded_coords, volume_shape)
            bounded_valid = mask_flat[bounded_lin]
            if not bounded_valid.any():
                continue

            valid_rows = torch.nonzero(in_bounds, as_tuple=False).squeeze(1)[bounded_valid]
            candidate_indices[valid_rows, offset_idx] = bounded_lin[bounded_valid]
            valid_mask[valid_rows, offset_idx] = True

        if not valid_mask[:, 0].all():
            raise RuntimeError("Center voxel must remain in the local kernel neighborhood")

        gathered = feature_table[candidate_indices.clamp_min(0)]
        dist2 = torch.sum((gathered - center_features.unsqueeze(1)) ** 2, dim=-1)
        dist2 = torch.where(valid_mask, dist2, torch.full_like(dist2, float("inf")))

        weights = torch.exp(-dist2 / (2.0 * sigma_sq))
        weights = weights * valid_mask.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(EPS)

        neighbor_index_rows.append(candidate_indices.detach().cpu())
        neighbor_weight_rows.append(weights.detach().cpu())

        valid_rows, valid_cols = torch.nonzero(valid_mask, as_tuple=True)
        sparse_row_chunks.append(center_lin[valid_rows].detach().cpu())
        sparse_col_chunks.append(candidate_indices[valid_rows, valid_cols].detach().cpu())
        sparse_val_chunks.append(weights[valid_rows, valid_cols].detach().cpu())

    sparse_indices = torch.stack(
        [torch.cat(sparse_row_chunks, dim=0), torch.cat(sparse_col_chunks, dim=0)],
        dim=0,
    ).to(device)
    sparse_values = torch.cat(sparse_val_chunks, dim=0).to(device)

    kernel = SparseKernelOperator(
        indices=sparse_indices,
        values=sparse_values,
        shape=(prior.numel(), prior.numel()),
        volume_shape=volume_shape,
        device=device,
    )

    return KernelBuildResult(
        neighbor_indices=torch.cat(neighbor_index_rows, dim=0),
        neighbor_weights=torch.cat(neighbor_weight_rows, dim=0),
        features=features,
        body_mask=mask,
        kernel=kernel,
    )


class GuobaoKEMReconstructor:
    """Stage 3: pure KEM update with a frozen kernel and no CNN gradients."""

    def __init__(
        self,
        system_matrix,
        kernel_operator: SparseKernelOperator,
        additive_term=None,
        support_mask: Optional[torch.Tensor] = None,
        eps: float = EPS,
    ) -> None:
        self.system_matrix = system_matrix
        self.kernel_operator = kernel_operator
        self.additive_term = additive_term
        self.support_mask = support_mask
        self.eps = eps

    def _project(self, image: torch.Tensor) -> torch.Tensor:
        projection = self.system_matrix.forward(image)
        if self.additive_term is None:
            return projection
        return projection + self.additive_term.to(device=projection.device, dtype=projection.dtype)

    def _backproject(self, projection: torch.Tensor) -> torch.Tensor:
        return self.system_matrix.backward(projection)

    def _apply_support(self, image: torch.Tensor) -> torch.Tensor:
        if self.support_mask is None:
            return image
        return image * self.support_mask.to(device=image.device, dtype=image.dtype)

    def compute_denominator(self, dtype: torch.dtype, device: torch.device, projection_shape) -> torch.Tensor:
        ones = torch.ones(projection_shape, dtype=dtype, device=device)
        denominator = self.kernel_operator.transpose(self._backproject(ones))
        denominator = self._apply_support(denominator)
        return denominator.clamp_min(self.eps)

    def run(self, measured_projection: torch.Tensor, n_iters: int, alpha_init: Optional[torch.Tensor] = None):
        measured_projection = measured_projection.float()
        device = measured_projection.device
        dtype = measured_projection.dtype

        if alpha_init is None:
            alpha = torch.ones(self.kernel_operator.volume_shape, dtype=dtype, device=device)
        else:
            alpha = alpha_init.to(device=device, dtype=dtype).reshape(self.kernel_operator.volume_shape)
        alpha = self._apply_support(alpha).clamp_min(0.0)

        denominator = self.compute_denominator(dtype, device, measured_projection.shape)
        for _ in range(n_iters):
            image = self._apply_support(self.kernel_operator.forward(alpha))
            prediction = self._project(image).clamp_min(self.eps)
            ratio = measured_projection / prediction
            numerator = self.kernel_operator.transpose(self._backproject(ratio))
            numerator = self._apply_support(numerator)
            alpha = (alpha * numerator / denominator).clamp_min(self.eps)
            alpha = self._apply_support(alpha)

        image = self._apply_support(self.kernel_operator.forward(alpha))
        return KEMReconstructionResult(alpha=alpha, image=image, denominator=denominator)


class DeepKernelReconstructor:
    """Patient-specific Deep KEM inference with a fixed precomputed kernel."""

    def __init__(self, device: Optional[Union[torch.device, str]] = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

    def load_feature_extractor(
        self,
        checkpoint_path: str,
        base_ch: int = 16,
    ) -> UNet3DKernel:
        feature_extractor = UNet3DKernel(feat_ch=1, base=base_ch).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
        feature_extractor.load_state_dict(state_dict)
        for parameter in feature_extractor.parameters():
            parameter.requires_grad_(False)
        feature_extractor.eval()
        return feature_extractor

    def _normalize_support_from_volume(self, volume, amap, body_threshold: float) -> torch.Tensor:
        prior = torch.as_tensor(volume, dtype=torch.float32, device=self.device)
        amap_tensor = torch.as_tensor(amap, dtype=torch.float32, device=self.device)
        if tuple(int(v) for v in prior.shape) != tuple(int(v) for v in amap_tensor.shape):
            prior = F.interpolate(
                prior.unsqueeze(0).unsqueeze(0),
                size=tuple(int(v) for v in amap_tensor.shape),
                mode="trilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)

        body_mask = amap_tensor > float(body_threshold)
        prior = prior.clone()
        prior[~body_mask] = 0.0
        if body_mask.any():
            body_values = prior[body_mask]
            min_value = float(body_values.min())
            max_value = float(body_values.max())
            if max_value > min_value:
                prior[body_mask] = (body_values - min_value) / (max_value - min_value)
            else:
                prior[body_mask] = 0.0
        return prior

    def run_patient(
        self,
        checkpoint_path: str,
        patient_dir: Optional[str] = None,
        case: Optional[dict] = None,
        window: str = "78+218+440",
        collimator_name: str = "SY-HE",
        kem_iters: int = 30,
        sigma_f: float = 0.1,
        spatial_radius: int = 2,
        base_ch: int = 16,
        body_threshold: float = 0.01,
        output_dir: Optional[str] = None,
    ) -> dict:
        if case is not None:
            proj_path = str(case["proj_path"])
            ct_dir = str(case["ct_dir"])
            pet_path = case.get("pet_path")
            case_id = str(case["case_name"])
            case_dir = str(case["case_dir"])
        else:
            if patient_dir is None:
                raise ValueError("Either case or patient_dir must be provided")
            proj_path = os.path.join(patient_dir, "tomo", "1d", "proj", "proj.dcm")
            ct_dir = os.path.join(patient_dir, "tomo", "1d", "ct_ac")
            pet_path = os.path.join(patient_dir, "pre_reg", "pre_pet2tomo_reg.nii.gz")
            case_id = os.path.basename(os.path.normpath(patient_dir))
            case_dir = patient_dir

        if not os.path.isfile(proj_path):
            raise FileNotFoundError("Missing projection DICOM for physics model: %s" % proj_path)
        if not os.path.isdir(ct_dir):
            raise FileNotFoundError("Missing CT DICOM folder for physics model: %s" % ct_dir)

        physics = build_windowed_system_matrix(
            proj_path=proj_path,
            ct_dir=ct_dir,
            window_mode=window,
            collimator_name=collimator_name,
        )

        measured_projection = physics["photo"].float().to(self.device)
        additive_term = physics["scatter"].float().to(self.device)
        if pet_path and os.path.isfile(str(pet_path)):
            prior_image = load_pet_support(
                str(pet_path),
                proj_path,
                physics["files_ct"],
                physics["amap"],
                body_threshold,
            ).float().to(self.device)
        elif case is not None and case.get("ct") is not None:
            prior_image = build_ct_prior_in_spect_space(case, projector=physics).to(self.device)
        elif case is not None and case.get("mumap") is not None:
            prior_image = self._normalize_support_from_volume(case["mumap"], physics["amap"], body_threshold)
        else:
            raise FileNotFoundError("Missing PET/CT/mumap prior for kernel reconstruction")
        body_mask = prior_image > body_threshold

        feature_extractor = self.load_feature_extractor(checkpoint_path=checkpoint_path, base_ch=base_ch)
        kernel_result = build_deep_kernel(
            prior_image=prior_image,
            feature_extractor=feature_extractor,
            sigma_f=sigma_f,
            #spatial_radius=spatial_radius,
            spatial_radius = 1,
            body_mask=body_mask,
            body_threshold=body_threshold,
            device=self.device,
        )

        reconstructor = GuobaoKEMReconstructor(
            system_matrix=physics["system_matrix"],
            kernel_operator=kernel_result.kernel,
            additive_term=additive_term,
            support_mask=kernel_result.body_mask.float(),
        )
        result = reconstructor.run(measured_projection=measured_projection, n_iters=kem_iters)

        save_dir = output_dir or case_dir
        os.makedirs(save_dir, exist_ok=True)

        x_path = os.path.join(save_dir, "x_kernel.npy")
        alpha_path = os.path.join(save_dir, "alpha.npy")
        feature_path = os.path.join(save_dir, "feature.npy")

        np.save(x_path, result.image.detach().cpu().numpy())
        np.save(alpha_path, result.alpha.detach().cpu().numpy())
        np.save(feature_path, kernel_result.features.detach().cpu().numpy())

        return {
            "case_id": case_id,
            "x_path": x_path,
            "alpha_path": alpha_path,
            "feature_path": feature_path,
            "neighbor_count": int(kernel_result.neighbor_weights.shape[1]),
        }
