from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy.ndimage import affine_transform

from pytomography.io.SPECT import dicom

from baselines.common.utils.io import detect_ac225_window_layout


EPS = 1e-11

WINDOW_SPECS = {
    "78": {"energy_keV": 78},
    "218": {"energy_keV": 218},
    "440": {"energy_keV": 440},
}

AC225_DEW_PARAMETERS = {
    218: {"weighting_lower": 0.54, "sigma_r": 0.79, "sigma_z": 0.79},
    440: {"weighting_lower": 0.54, "sigma_r": 0.54, "sigma_z": 0.42},
}

WINDOW_CHOICES = {
    "78": ["78"],
    "218": ["218"],
    "440": ["440"],
    "218+440": ["218", "440"],
    "78+218+440": ["78", "218", "440"],
}


def resolve_windows(window_mode: str) -> List[str]:
    if window_mode not in WINDOW_CHOICES:
        raise ValueError("Unsupported window mode: %s" % window_mode)
    return WINDOW_CHOICES[window_mode]


def get_ac225_dew_parameters(energy_keV: int) -> Dict[str, float]:
    return dict(AC225_DEW_PARAMETERS.get(int(energy_keV), {}))


def get_ct_files(ct_dir: str) -> List[str]:
    files_ct = []
    for file_name in sorted(os.listdir(ct_dir)):
        file_path = os.path.join(ct_dir, file_name)
        if os.path.isfile(file_path):
            files_ct.append(file_path)
    if not files_ct:
        raise RuntimeError("No CT DICOM slices found in %s" % ct_dir)
    return files_ct


def compute_pad_size(width: int) -> int:
    return int(math.ceil((math.sqrt(2.0) * width - width) / 2.0))


def compute_pad_size_padded(width: int) -> int:
    a = (math.sqrt(2.0) - 1.0) / 2.0
    if width % 2 == 0:
        width_old = int(2 * math.floor((width / 2) / (1 + 2 * a)))
    else:
        width_old = int(2 * math.floor(((width - 1) / 2) / (1 + 2 * a)))
    return int((width - width_old) / 2)


def pad_object(x: torch.Tensor, mode: str = "constant") -> torch.Tensor:
    pad_size = compute_pad_size(x.shape[-2])
    if mode == "back_project":
        x = F.pad(x.unsqueeze(0), [0, 0, 0, 0, pad_size, pad_size], mode="replicate").squeeze(0)
        return F.pad(x, [0, 0, pad_size, pad_size], mode="constant")
    return F.pad(x, [0, 0, pad_size, pad_size, pad_size, pad_size], mode=mode)


def unpad_object(x: torch.Tensor) -> torch.Tensor:
    pad_size = compute_pad_size_padded(x.shape[-2])
    return x[pad_size:-pad_size, pad_size:-pad_size, :]


def pad_proj(x: torch.Tensor, mode: str = "constant", value: float = 0.0) -> torch.Tensor:
    pad_size = compute_pad_size(x.shape[-2])
    return F.pad(x, [0, 0, pad_size, pad_size], mode=mode, value=value)


def unpad_proj(x: torch.Tensor) -> torch.Tensor:
    pad_size = compute_pad_size_padded(x.shape[-2])
    return x[:, pad_size:-pad_size, :]


def reverse_cumsum(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x.flip(dims=(0,)), dim=0).flip(dims=(0,)) - x / 2.0


def get_distance(length_x: int, radius: float, dx: float) -> List[float]:
    if length_x % 2 == 0:
        distance = [radius + (length_x / 2 - idx - 0.5) * dx for idx in range(length_x)]
    else:
        distance = [radius + ((length_x - 1) / 2 - idx) * dx for idx in range(length_x)]
    return [max(0.0, value) for value in distance]


def rotate_slices_xy(x: torch.Tensor, angle_degrees: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    angle = torch.as_tensor(angle_degrees, dtype=x.dtype, device=x.device)
    radians = torch.deg2rad(angle)
    cos_theta = torch.cos(radians)
    sin_theta = torch.sin(radians)
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    theta = torch.stack(
        [
            torch.stack([cos_theta, -sin_theta, zero]),
            torch.stack([sin_theta, cos_theta, zero]),
        ],
        dim=0,
    ).unsqueeze(0)
    image = x.permute(2, 0, 1).unsqueeze(0)
    grid = F.affine_grid(theta, image.shape, align_corners=False)
    rotated = F.grid_sample(image, grid, mode=mode, padding_mode="zeros", align_corners=False)
    return rotated.squeeze(0).permute(1, 2, 0)


def rotate_detector_z(x: torch.Tensor, angle_degrees: torch.Tensor, negative: bool = False) -> torch.Tensor:
    phi = torch.as_tensor(270.0, dtype=x.dtype, device=x.device) - torch.as_tensor(
        angle_degrees,
        dtype=x.dtype,
        device=x.device,
    )
    rotation = phi if negative else -phi
    return rotate_slices_xy(x, rotation)


def get_prob_of_detection_matrix(attenuation_map: torch.Tensor, dx: float) -> torch.Tensor:
    return torch.exp(-reverse_cumsum(attenuation_map * dx))


class FixedKernel1D:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight


class DifferentiableSPECTAttenuationTransform:
    def __init__(self, attenuation_map: torch.Tensor, assume_padded: bool = True) -> None:
        self.attenuation_map = attenuation_map
        self.assume_padded = assume_padded

    def configure(self, object_meta, proj_meta) -> None:
        self.object_meta = object_meta
        self.proj_meta = proj_meta

    def _padded_map(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        attenuation_map = self.attenuation_map.to(device=device, dtype=dtype)
        if self.assume_padded:
            return pad_object(attenuation_map)
        return attenuation_map

    def forward(self, object_i: torch.Tensor, angle_idx: Union[int, torch.Tensor]) -> torch.Tensor:
        attenuation_map = self._padded_map(object_i.device, object_i.dtype)
        rotated = rotate_detector_z(attenuation_map, self.proj_meta.angles[angle_idx])
        norm_factor = get_prob_of_detection_matrix(rotated, self.object_meta.dx)
        return object_i * norm_factor

    def backward(self, object_i: torch.Tensor, angle_idx: Union[int, torch.Tensor]) -> torch.Tensor:
        return self.forward(object_i, angle_idx)


class DifferentiableSPECTPSFTransform:
    def __init__(self, psf_meta, assume_padded: bool = True) -> None:
        self.psf_meta = psf_meta
        self.assume_padded = assume_padded
        self.radius_layers = {}

    def configure(self, object_meta, proj_meta) -> None:
        self.object_meta = object_meta
        self.proj_meta = proj_meta
        self.radius_layers = {}
        for radius in sorted({float(radius) for radius in self.proj_meta.radii}):
            kernel_size_r = self._compute_kernel_size(radius, axis=0)
            kernel_size_z = self._compute_kernel_size(radius, axis=2)
            sigma_r = self._get_sigma(radius) / self.object_meta.dx
            sigma_z = self._get_sigma(radius) / self.object_meta.dz
            kernel_r = self._make_kernel(torch.as_tensor(sigma_r, dtype=torch.float32), kernel_size_r)
            kernel_z = self._make_kernel(torch.as_tensor(sigma_z, dtype=torch.float32), kernel_size_z)
            if self.psf_meta.kernel_dimensions == "2D":
                self.radius_layers[float(radius)] = (FixedKernel1D(kernel_r), FixedKernel1D(kernel_z))
            else:
                self.radius_layers[float(radius)] = (FixedKernel1D(kernel_r), None)

    def _compute_kernel_size(self, radius: float, axis: int) -> int:
        sigma_max = max(self._get_sigma(radius)) / self.object_meta.dr[axis]
        return int(math.ceil(sigma_max * self.psf_meta.min_sigmas) * 2 + 1)

    def _get_sigma(self, radius: float) -> torch.Tensor:
        dim = self.object_meta.shape[0]
        if self.assume_padded:
            dim += 2 * compute_pad_size(self.object_meta.shape[0])
        distances = get_distance(dim, radius, self.object_meta.dx)
        distances = torch.as_tensor(distances, dtype=torch.float32)
        sigma = self.psf_meta.sigma_fit(distances, *self.psf_meta.sigma_fit_params)
        return torch.as_tensor(sigma, dtype=torch.float32)

    def _make_kernel(self, sigmas: torch.Tensor, kernel_size: int) -> torch.Tensor:
        sigmas = sigmas.clamp_min(1e-6)
        x = torch.arange(-int(kernel_size // 2), int(kernel_size // 2) + 1, dtype=sigmas.dtype).view(1, 1, -1)
        sigma_view = sigmas.view(-1, 1, 1)
        if self.psf_meta.shape == "square":
            kernel = 1.0 - torch.abs(x) / sigma_view
            kernel = torch.clamp(kernel, min=0.0)
        else:
            kernel = torch.exp(-(x**2) / (2.0 * sigma_view**2 + EPS))
        kernel = kernel / kernel.sum(dim=-1, keepdim=True).clamp_min(EPS)
        return kernel

    def _blur_r(self, x: torch.Tensor, kernel: FixedKernel1D) -> torch.Tensor:
        data = x.permute(2, 0, 1)
        weight = kernel.weight.to(device=x.device, dtype=x.dtype)
        padding = weight.shape[-1] // 2
        output = F.conv1d(data, weight, padding=padding, groups=weight.shape[0])
        return output.permute(1, 2, 0)

    def _blur_z(self, x: torch.Tensor, kernel: FixedKernel1D) -> torch.Tensor:
        data = x.permute(1, 0, 2)
        weight = kernel.weight.to(device=x.device, dtype=x.dtype)
        padding = weight.shape[-1] // 2
        output = F.conv1d(data, weight, padding=padding, groups=weight.shape[0])
        return output.permute(1, 0, 2)

    def forward(self, object_i: torch.Tensor, angle_idx: Union[int, torch.Tensor]) -> torch.Tensor:
        radius = float(self.proj_meta.radii[angle_idx])
        kernel_r, kernel_z = self.radius_layers[radius]
        output = self._blur_r(object_i, kernel_r)
        if kernel_z is not None:
            output = self._blur_z(output, kernel_z)
        return output

    def backward(self, object_i: torch.Tensor, angle_idx: Union[int, torch.Tensor]) -> torch.Tensor:
        return self.forward(object_i, angle_idx)


class DifferentiableSPECTSystemMatrix:
    def __init__(
        self,
        object_meta,
        proj_meta,
        obj2obj_transforms: Optional[List] = None,
        proj2proj_transforms: Optional[List] = None,
    ) -> None:
        self.object_meta = object_meta
        self.proj_meta = proj_meta
        self.obj2obj_transforms = obj2obj_transforms or []
        self.proj2proj_transforms = proj2proj_transforms or []
        for transform in self.obj2obj_transforms:
            transform.configure(self.object_meta, self.proj_meta)
        for transform in self.proj2proj_transforms:
            transform.configure(self.object_meta, self.proj_meta)

    def _get_object_initial(self, device: Optional[Union[torch.device, str]] = None) -> torch.Tensor:
        if device is None:
            device = self.proj_meta.angles.device
        return torch.ones(self.object_meta.shape, device=device)

    def forward(self, image: torch.Tensor, subset_idx: Optional[int] = None) -> torch.Tensor:
        if subset_idx is not None:
            angle_indices = self.subset_indices_array[subset_idx]
        else:
            angle_indices = torch.arange(self.proj_meta.num_projections, device=image.device)
        proj = torch.zeros((len(angle_indices), *self.proj_meta.padded_shape[1:]), device=image.device, dtype=image.dtype)
        for out_idx, angle_idx in enumerate(angle_indices.tolist()):
            image_i = pad_object(image)
            image_i = rotate_slices_xy(image_i, -(270.0 - self.proj_meta.angles[angle_idx].to(image.device)))
            for transform in self.obj2obj_transforms:
                image_i = transform.forward(image_i, angle_idx)
            proj[out_idx] = image_i.sum(dim=0)
        for transform in self.proj2proj_transforms:
            proj = transform.forward(proj)
        return unpad_proj(proj)

    def backward(self, proj: torch.Tensor, subset_idx: Optional[int] = None) -> torch.Tensor:
        if subset_idx is not None:
            angle_indices = self.subset_indices_array[subset_idx]
        else:
            angle_indices = torch.arange(self.proj_meta.num_projections, device=proj.device)
        boundary_box_bp = pad_object(torch.ones(self.object_meta.shape, device=proj.device, dtype=proj.dtype), mode="back_project")
        proj_padded = pad_proj(proj)
        for transform in reversed(self.proj2proj_transforms):
            proj_padded = transform.backward(proj_padded)
        image = torch.zeros(self.object_meta.padded_shape, device=proj.device, dtype=proj.dtype)
        for proj_idx, angle_idx in enumerate(angle_indices.tolist()):
            image_i = proj_padded[proj_idx].unsqueeze(0) * boundary_box_bp
            for transform in reversed(self.obj2obj_transforms):
                image_i = transform.backward(image_i, angle_idx)
            image_i = rotate_slices_xy(image_i, 270.0 - self.proj_meta.angles[angle_idx].to(proj.device))
            image = image + image_i
        return unpad_object(image)


class DifferentiableExtendedSystemMatrix:
    def __init__(self, system_matrices: Sequence[DifferentiableSPECTSystemMatrix]) -> None:
        self.system_matrices = list(system_matrices)
        self.object_meta = self.system_matrices[0].object_meta
        self.proj_meta = self.system_matrices[0].proj_meta

    def _get_object_initial(self, device: Optional[Union[torch.device, str]] = None) -> torch.Tensor:
        return self.system_matrices[0]._get_object_initial(device=device)

    def forward(self, image: torch.Tensor, subset_idx: Optional[int] = None) -> torch.Tensor:
        return torch.stack([system_matrix.forward(image, subset_idx) for system_matrix in self.system_matrices], dim=0)

    def backward(self, proj: torch.Tensor, subset_idx: Optional[int] = None) -> torch.Tensor:
        return torch.stack(
            [system_matrix.backward(proj_i, subset_idx) for system_matrix, proj_i in zip(self.system_matrices, proj)],
            dim=0,
        ).sum(dim=0)


def build_windowed_system_matrix(
    proj_path: str,
    ct_dir: str,
    window_mode: str,
    collimator_name: str,
) -> Dict[str, object]:
    files_ct = get_ct_files(ct_dir)
    window_names = resolve_windows(window_mode)
    layout = detect_ac225_window_layout(proj_path)
    peak_indices = layout["peak"]
    scatter_indices = layout["scatter"]

    components = []
    object_meta = None
    proj_meta = None

    for window_name in window_names:
        spec = WINDOW_SPECS[window_name]
        index_peak = peak_indices[window_name]
        index_scatter = scatter_indices[window_name]
        object_meta_i, proj_meta_i = dicom.get_metadata(proj_path)
        print(
            "[INFO] Ac225 window %s uses index_peak=%s index_scatter=%s"
            % (window_name, index_peak, index_scatter)
        )
        photo_i = dicom.get_projections(proj_path, index_peak=index_peak)
        if index_scatter is None:
            print(f"[WARNING] No scatter window for Ac225 {window_name}; using zeros_like(photo).")
            scatter_i = torch.zeros_like(photo_i)
        else:
            dew_params = get_ac225_dew_parameters(spec["energy_keV"])
            scatter_i = dicom.get_energy_window_scatter_estimate(
                proj_path,
                index_peak=index_peak,
                index_lower=index_scatter,
                proj_meta=proj_meta_i,
                **dew_params,
            )
        amap_i = dicom.get_attenuation_map_from_CT_slices(files_ct, proj_path, index_peak=index_peak)
        psf_meta_i = dicom.get_psfmeta_from_scanner_params(collimator_name, energy_keV=spec["energy_keV"])

        system_i = DifferentiableSPECTSystemMatrix(
            obj2obj_transforms=[
                DifferentiableSPECTAttenuationTransform(amap_i),
                DifferentiableSPECTPSFTransform(psf_meta_i),
            ],
            proj2proj_transforms=[],
            object_meta=object_meta_i,
            proj_meta=proj_meta_i,
        )

        components.append(
            {
                "window_name": window_name,
                "photo": photo_i,
                "scatter": scatter_i,
                "amap": amap_i,
                "system_matrix": system_i,
            }
        )
        if object_meta is None:
            object_meta = object_meta_i
        if proj_meta is None:
            proj_meta = proj_meta_i

    if len(components) == 1:
        system_matrix = components[0]["system_matrix"]
        photo = components[0]["photo"]
        scatter = components[0]["scatter"]
        amap = components[0]["amap"]
    else:
        system_matrix = DifferentiableExtendedSystemMatrix([component["system_matrix"] for component in components])
        photo = torch.stack([component["photo"] for component in components], dim=0)
        scatter = torch.stack([component["scatter"] for component in components], dim=0)
        amap = torch.stack([component["amap"] for component in components], dim=0).mean(0)

    return {
        "object_meta": object_meta,
        "proj_meta": proj_meta,
        "system_matrix": system_matrix,
        "photo": photo,
        "scatter": scatter,
        "amap": amap,
        "files_ct": files_ct,
        "window_names": window_names,
        "window_layout": layout,
    }


def _to_numpy(array_like) -> np.ndarray:
    if isinstance(array_like, np.ndarray):
        return array_like
    if torch.is_tensor(array_like):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like)


def load_pet_support(
    pet_path: str,
    proj_path: str,
    files_ct: List[str],
    amap,
    body_threshold: float,
) -> torch.Tensor:
    pet_img = sitk.ReadImage(pet_path)
    pet = sitk.GetArrayFromImage(pet_img).astype(np.float32)

    ct_affine = dicom._get_affine_multifile(files_ct)
    nm_affine = dicom._get_affine_spect_projections(proj_path)
    nm_to_ct = np.linalg.inv(ct_affine).dot(nm_affine)

    amap_np = _to_numpy(amap).astype(np.float32)
    output_shape = tuple(int(v) for v in amap_np.shape)

    pet_spect = affine_transform(
        pet,
        matrix=nm_to_ct[:3, :3],
        offset=nm_to_ct[:3, 3],
        output_shape=output_shape,
        order=1,
        mode="constant",
        cval=0.0,
    ).astype(np.float32)

    body_mask = amap_np > body_threshold
    pet_spect[~body_mask] = 0.0

    if body_mask.any():
        body_values = pet_spect[body_mask]
        min_value = float(body_values.min())
        max_value = float(body_values.max())
        if max_value > min_value:
            pet_spect[body_mask] = (body_values - min_value) / (max_value - min_value)
        else:
            pet_spect[body_mask] = 0.0

    return torch.from_numpy(pet_spect)


def forward_project(system_matrix, image: torch.Tensor) -> torch.Tensor:
    if hasattr(system_matrix, "forward"):
        return system_matrix.forward(image)
    if callable(system_matrix):
        return system_matrix(image)
    raise AttributeError("System matrix does not expose a forward projector")
