from __future__ import annotations

import os
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from baselines.common.utils.projector import get_ct_files, load_pet_support

try:
    from pytomography.io.SPECT import dicom as spect_dicom
except Exception:  # pragma: no cover - optional at import time
    spect_dicom = None


def _match_volume_shape(volume: torch.Tensor, target_shape) -> torch.Tensor:
    if tuple(int(v) for v in volume.shape) == tuple(int(v) for v in target_shape):
        return volume
    return F.interpolate(
        volume.unsqueeze(0).unsqueeze(0),
        size=tuple(int(v) for v in target_shape),
        mode="trilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)


def _normalize_prior(prior: torch.Tensor) -> torch.Tensor:
    prior = torch.nan_to_num(prior.float(), nan=0.0, posinf=0.0, neginf=0.0)
    prior = torch.clamp(prior, min=0.0)
    scale = torch.clamp(prior.max(), min=1e-8)
    return prior / scale


def _as_float_tensor(volume) -> torch.Tensor:
    if torch.is_tensor(volume):
        return volume.float()
    return torch.as_tensor(volume, dtype=torch.float32)


def _case_mode(case: Dict[str, object]) -> str:
    mode = case.get("mode", case.get("data_mode", "patient"))
    return str(mode)


def build_ct_prior_in_spect_space(
    case: Dict[str, object],
    projector: Optional[Dict[str, object]] = None,
    index_peak: int = 0,
):
    """Return CT-derived support already mapped onto the SPECT/object grid.

    The preferred path is the exact attenuation map used by the current system matrix.
    That matches PyTomography KEM voxel-for-voxel and avoids ad-hoc interpolation.
    """

    if projector is not None and projector.get("amap") is not None:
        return _normalize_prior(_as_float_tensor(projector["amap"]))

    proj_path = case.get("proj_path")
    ct_dir = case.get("ct_dir")
    if spect_dicom is None or not proj_path or not ct_dir:
        raise ValueError("CT prior requires projector['amap'] or accessible CT/NM DICOM data")

    files_ct = get_ct_files(str(ct_dir))
    aligned = spect_dicom.get_attenuation_map_from_CT_slices(
        files_ct,
        str(proj_path),
        index_peak=index_peak,
    )
    return _normalize_prior(_as_float_tensor(aligned))


def build_prior(
    case: Dict[str, object],
    prior_type: str,
    projector: Optional[Dict[str, object]] = None,
) -> torch.Tensor:
    mode = _case_mode(case)
    prior_key = str(prior_type).lower()

    if prior_key == "pet":
        if mode == "iq":
            raise ValueError("IQ data does not support PET prior")
        pet_path = case.get("pet_path")
        if not pet_path or not os.path.isfile(str(pet_path)):
            raise ValueError("PET prior not available for this case")
        if projector is None:
            raise ValueError("PET prior requires the current projector context")
        prior = load_pet_support(
            str(pet_path),
            str(case["proj_path"]),
            projector["files_ct"],
            projector["amap"],
            body_threshold=0.01,
        )
        return _normalize_prior(prior)

    if prior_key == "ct":
        return build_ct_prior_in_spect_space(case, projector=projector)

    if prior_key == "random":
        if projector is None:
            raise ValueError("Random prior requires the current projector context")
        shape = tuple(int(v) for v in projector["system_matrix"].object_meta.shape)
        prior = torch.randn(shape, dtype=torch.float32)
        return _normalize_prior(prior)

    if prior_key == "backproj":
        if projector is None:
            raise ValueError("Backprojection prior requires the current projector context")
        measurement = projector["photo"]
        system_matrix = projector["system_matrix"]
        prior = system_matrix.backward(measurement.float())
        return _normalize_prior(prior)

    raise ValueError("Unsupported prior type: %s" % prior_type)
