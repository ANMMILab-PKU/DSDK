#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared helpers for the small comparative Deep-KEM support-learning experiments."""

from __future__ import annotations

import io
import json
import os
import pickle
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
try:
    import pydicom
except Exception:  # pragma: no cover - optional at import time
    pydicom = None
try:
    import SimpleITK as sitk
except Exception:  # pragma: no cover - optional at import time
    sitk = None

from priors.support_utils import describe_array, normalize_prior


_PYTOMOGRAPHY_READY = False


def _require_pytomography() -> None:
    """Load PyTomography symbols when a reconstruction path actually needs them."""
    global _PYTOMOGRAPHY_READY
    global pytomography, KEM, OSEM, dicom, PoissonLogLikelihood
    global ExtendedSystemMatrix, SPECTSystemMatrix, KEMSystemMatrix
    global SPECTAttenuationTransform, SPECTPSFTransform, KEMTransform

    if _PYTOMOGRAPHY_READY:
        return

    try:
        import pytomography as _pytomography
        from pytomography.algorithms import KEM as _KEM
        from pytomography.algorithms import OSEM as _OSEM
        from pytomography.io.SPECT import dicom as _dicom
        from pytomography.likelihoods import PoissonLogLikelihood as _PoissonLogLikelihood
        from pytomography.projectors import ExtendedSystemMatrix as _ExtendedSystemMatrix
        from pytomography.projectors.SPECT import SPECTSystemMatrix as _SPECTSystemMatrix
        from pytomography.projectors.shared import KEMSystemMatrix as _KEMSystemMatrix
        from pytomography.transforms.SPECT import SPECTAttenuationTransform as _SPECTAttenuationTransform
        from pytomography.transforms.SPECT import SPECTPSFTransform as _SPECTPSFTransform
        from pytomography.transforms.shared import KEMTransform as _KEMTransform
    except ImportError as exc:
        raise ImportError(
            "PyTomography is required for DSDK reconstruction. Install the release "
            "environment with `pip install -r requirements.txt` or "
            "`conda env create -f environment.yml`."
        ) from exc

    pytomography = _pytomography
    KEM = _KEM
    OSEM = _OSEM
    dicom = _dicom
    PoissonLogLikelihood = _PoissonLogLikelihood
    ExtendedSystemMatrix = _ExtendedSystemMatrix
    SPECTSystemMatrix = _SPECTSystemMatrix
    KEMSystemMatrix = _KEMSystemMatrix
    SPECTAttenuationTransform = _SPECTAttenuationTransform
    SPECTPSFTransform = _SPECTPSFTransform
    KEMTransform = _KEMTransform
    _PYTOMOGRAPHY_READY = True


def _env_path(name: str, default: str) -> str:
    return os.environ.get(name, default)


DEFAULT_LU177_TRAIN_ROOT = _env_path("LU177_TRAIN_ROOT", "path/to/lu177/train")
DEFAULT_LU177_TEST_ROOT = _env_path("LU177_TEST_ROOT", "path/to/lu177/test")
DEFAULT_AC225_PATIENT_ROOT = _env_path("AC225_PATIENT_ROOT", "path/to/ac225/patient_root")
DEFAULT_AC225_PATIENT_ID = _env_path("AC225_PATIENT_ID", "patient_001")
DEFAULT_AC225_FILE_NM = _env_path(
    "AC225_FILE_NM",
    os.path.join(DEFAULT_AC225_PATIENT_ROOT, DEFAULT_AC225_PATIENT_ID, "tomo/1d/proj/proj.dcm"),
)
DEFAULT_AC225_CT_DIR = _env_path(
    "AC225_CT_DIR",
    os.path.join(DEFAULT_AC225_PATIENT_ROOT, DEFAULT_AC225_PATIENT_ID, "tomo/1d/ct_ac"),
)
AC225_WINDOW_CHOICES = {
    "78": ["78"],
    "218": ["218"],
    "440": ["440"],
    "218+440": ["218", "440"],
    "78+218+440": ["78", "218", "440"],
}
AC225_WINDOW_SPECS = {
    "78": {"energy_keV": 78},
    "218": {"energy_keV": 218},
    "440": {"energy_keV": 440},
}
AC225_DEW_PARAMETERS = {
    218: {"weighting_lower": 0.54, "sigma_r": 0.79, "sigma_z": 0.79},
    440: {"weighting_lower": 0.54, "sigma_r": 0.54, "sigma_z": 0.42},
}
AC225_WINDOW_LAYOUTS = {
    6: {
        "name": "6-window",
        "peak": {"78": 0, "218": 2, "440": 4},
        "scatter": {"78": 1, "218": 3, "440": 5},
    },
    3: {
        "name": "3-window",
        "peak": {"78": 0, "218": 1, "440": 2},
        "scatter": {"78": None, "218": None, "440": None},
    },
}
IQ_CASES = [
    {
        "name": "IQ_withSC_15_2",
        "file_nm": _env_path("IQ_WITHSC_15_2_PROJ", "path/to/iq/IQ_withSC_15_2/proj.dcm"),
        "ct_dir": _env_path("IQ_WITHSC_15_2_CT_DIR", "path/to/iq/IQ_withSC_15_2/ct"),
    },
    {
        "name": "IQ_withSC_15_1",
        "file_nm": _env_path("IQ_WITHSC_15_1_PROJ", "path/to/iq/IQ_withSC_15_1/proj.dcm"),
        "ct_dir": _env_path("IQ_WITHSC_15_1_CT_DIR", "path/to/iq/IQ_withSC_15_1/ct"),
    },
    {
        "name": "IQ_withSC_30_2",
        "file_nm": _env_path("IQ_WITHSC_30_2_PROJ", "path/to/iq/IQ_withSC_30_2/proj.dcm"),
        "ct_dir": _env_path("IQ_WITHSC_30_2_CT_DIR", "path/to/iq/IQ_withSC_30_2/ct"),
    },
    {
        "name": "IQ_withSC_30_1",
        "file_nm": _env_path("IQ_WITHSC_30_1_PROJ", "path/to/iq/IQ_withSC_30_1/proj.dcm"),
        "ct_dir": _env_path("IQ_WITHSC_30_1_CT_DIR", "path/to/iq/IQ_withSC_30_1/ct"),
    },
    {
        "name": "IQ_withSC_60_2",
        "file_nm": _env_path("IQ_WITHSC_60_2_PROJ", "path/to/iq/IQ_withSC_60_2/proj.dcm"),
        "ct_dir": _env_path("IQ_WITHSC_60_2_CT_DIR", "path/to/iq/IQ_withSC_60_2/ct"),
    },
    {
        "name": "IQ_withSC_60_1",
        "file_nm": _env_path("IQ_WITHSC_60_1_PROJ", "path/to/iq/IQ_withSC_60_1/proj.dcm"),
        "ct_dir": _env_path("IQ_WITHSC_60_1_CT_DIR", "path/to/iq/IQ_withSC_60_1/ct"),
    },
]

SUPPORTED_MODES = ("initial_only",)
SUPPORTED_DATASET_FORMATS = ("auto", "legacy", "multidose")
SUPPORTED_DOSE_SAMPLING = ("random", "expand")
SUPPORTED_PROMPT_MODES = ("none", "count", "window", "count_window")
DEFAULT_KEM_PARAMS = dict(
    sigma_support=1.0,
    sigma_distance=1.0,
    top_N=40,
    n_iters=5,
    n_subsets=4,
    size=None,
)
KEM_CLAMP_MAX = 5.0


def setup_device() -> str:
    """Configure pytomography and return the active torch device string."""
    _require_pytomography()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pytomography.set_device(device)
    return device


def collate_case_list(batch: Sequence[Dict[str, Any]]) -> Sequence[Dict[str, Any]]:
    """Keep per-case dictionaries intact so paths and metadata stay aligned."""
    return batch


def ensure_dir(path: str) -> None:
    """Create a directory if needed."""
    os.makedirs(path, exist_ok=True)


def str2bool(value: Any) -> bool:
    """Parse flexible CLI booleans."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value from: {value}")


def _dicom_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _dicom_sequence_len(value: Any) -> Optional[int]:
    try:
        length = len(value)
    except TypeError:
        return None
    return int(length) if length in AC225_WINDOW_LAYOUTS else None


def detect_ac225_window_layout(proj_path: str) -> Dict[str, Any]:
    """Detect whether an Ac-225 projection DICOM stores 3 or 6 energy windows."""
    if not os.path.isfile(proj_path):
        raise FileNotFoundError(proj_path)
    if pydicom is None:
        print("[WARNING] pydicom is unavailable; assuming Ac225 6-window layout.")
        layout = AC225_WINDOW_LAYOUTS[6]
        return {
            "num_windows": 6,
            "layout": layout["name"],
            "peak": dict(layout["peak"]),
            "scatter": dict(layout["scatter"]),
        }

    ds = pydicom.dcmread(proj_path, force=True, stop_before_pixels=True)
    n_windows = _dicom_int(getattr(ds, "NumberOfEnergyWindows", None))
    if n_windows not in AC225_WINDOW_LAYOUTS:
        n_windows = _dicom_sequence_len(getattr(ds, "EnergyWindowInformationSequence", None))
    n_frames = _dicom_int(getattr(ds, "NumberOfFrames", None))
    n_angles = _dicom_int(getattr(ds, "NumberOfFramesInRotation", None))

    if n_windows not in AC225_WINDOW_LAYOUTS and n_frames is not None:
        if n_angles and n_angles > 0 and n_frames % n_angles == 0:
            inferred = n_frames // n_angles
            if inferred in AC225_WINDOW_LAYOUTS:
                n_windows = inferred
        elif n_frames % 6 == 0:
            n_windows = 6
        elif n_frames % 3 == 0:
            n_windows = 3

    if n_windows not in AC225_WINDOW_LAYOUTS:
        raise ValueError(
            f"Unable to detect Ac225 energy-window layout for {proj_path} "
            f"(NumberOfEnergyWindows={n_windows}, NumberOfFrames={n_frames}, "
            f"NumberOfFramesInRotation={n_angles})"
        )

    layout = AC225_WINDOW_LAYOUTS[n_windows]
    result = {
        "num_windows": n_windows,
        "layout": layout["name"],
        "peak": dict(layout["peak"]),
        "scatter": dict(layout["scatter"]),
    }
    print(
        f"[INFO] Ac225 DICOM layout: {result['layout']} | "
        f"peak={result['peak']} | scatter={result['scatter']} | {proj_path}"
    )
    if n_windows == 3:
        print("[WARNING] Ac225 DICOM has no scatter windows; scatter will be None or zeros_like(photo).")
    return result


def get_ac225_dew_parameters(energy_keV: int) -> Dict[str, float]:
    """Return MC-optimized DEW parameters for Ac-225 windows with calibrated values."""
    return dict(AC225_DEW_PARAMETERS.get(int(energy_keV), {}))


def canonicalize_dose_level(value: Any) -> str:
    """Normalize scientific-notation dose labels such as 1e5 -> 1e+05."""
    text = str(value).strip().lower().replace(" ", "")
    if not text:
        raise ValueError("Dose level cannot be empty.")
    try:
        numeric = float(text)
    except ValueError as exc:
        raise ValueError(f"Unsupported dose level: {value}") from exc
    return f"{numeric:.0e}"


def parse_dose_levels_arg(value: Optional[str]) -> List[str]:
    """Parse comma-separated dose levels while preserving order."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        items = [part.strip() for part in str(value).split(",") if part.strip()]
    ordered: List[str] = []
    seen = set()
    for item in items:
        canonical = canonicalize_dose_level(item)
        if canonical not in seen:
            ordered.append(canonical)
            seen.add(canonical)
    return ordered


def detect_case_dataset_format(case_dir: str) -> Optional[str]:
    """Inspect a case folder and infer whether it is legacy or multidose."""
    has_legacy = os.path.isfile(os.path.join(case_dir, "x_low.npy")) and os.path.isfile(
        os.path.join(case_dir, "proj_low.npy")
    )
    has_multidose = any(name.startswith("x_dose") and name.endswith(".npy") for name in os.listdir(case_dir)) and any(
        name.startswith("proj_dose") and name.endswith(".npy") for name in os.listdir(case_dir)
    )
    if has_legacy and not has_multidose:
        return "legacy"
    if has_multidose:
        return "multidose"
    return None


def detect_dataset_format(data_root: str) -> str:
    """Infer dataset format from the first valid case under the data root."""
    found: List[str] = []
    for name in sorted(os.listdir(data_root)):
        case_dir = os.path.join(data_root, name)
        if not os.path.isdir(case_dir) or not name.startswith("pat"):
            continue
        fmt = detect_case_dataset_format(case_dir)
        if fmt is not None:
            found.append(fmt)
    if not found:
        raise RuntimeError(f"Unable to detect dataset format under {data_root}")
    return "multidose" if "multidose" in found else "legacy"


def compute_count_prompt_from_projection(proj: np.ndarray, eps: float = 1.0) -> float:
    """Count prompt raw value derived only from observed projections."""
    total_counts = float(np.sum(np.asarray(proj, dtype=np.float64)))
    return float(np.log10(total_counts + eps))


def normalize_count_prompt(
    raw: float,
    p_min: float,
    p_max: float,
    eps: float = 1e-8,
) -> Tuple[float, bool]:
    """Normalize a raw count prompt into [0, 1] and report whether clipping happened."""
    value = (float(raw) - float(p_min)) / (float(p_max) - float(p_min) + eps)
    clipped = value < 0.0 or value > 1.0
    value = float(np.clip(value, 0.0, 1.0))
    return value, clipped


def build_window_prompt(window: Optional[str]) -> np.ndarray:
    """Encode acquisition window metadata into a simple 3D binary prompt."""
    mapping = {
        "78": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "218": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "440": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "218+440": np.array([0.0, 1.0, 1.0], dtype=np.float32),
        "78+218+440": np.array([1.0, 1.0, 1.0], dtype=np.float32),
        None: np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "": np.array([0.0, 0.0, 0.0], dtype=np.float32),
    }
    key = window if window in mapping else str(window) if window is not None else None
    if key not in mapping:
        raise ValueError(f"Unsupported window prompt: {window}")
    return mapping[key].copy()


def build_prompt_maps(
    x_init: torch.Tensor,
    count_prompt_norm: Optional[float] = None,
    window_prompt: Optional[np.ndarray] = None,
    prompt_mode: str = "none",
) -> torch.Tensor:
    """Concatenate x_init with constant count/window maps in channel dimension."""
    if prompt_mode not in SUPPORTED_PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode}")
    if x_init.ndim == 3:
        base = x_init.unsqueeze(0).unsqueeze(0)
    elif x_init.ndim == 4:
        base = x_init.unsqueeze(0)
    elif x_init.ndim == 5:
        base = x_init
    else:
        raise ValueError(f"x_init must be 3D, 4D, or 5D, got shape={tuple(x_init.shape)}")
    if base.shape[1] != 1:
        raise ValueError(f"Prompt map builder expects a single image channel, got {base.shape[1]}")
    if prompt_mode == "none":
        return base

    batch, _, depth, height, width = base.shape
    dtype = base.dtype
    device = base.device

    count_value = float(count_prompt_norm) if prompt_mode in {"count", "count_window"} and count_prompt_norm is not None else 0.0
    window_values = (
        np.asarray(window_prompt, dtype=np.float32).reshape(3)
        if prompt_mode in {"window", "count_window"} and window_prompt is not None
        else np.zeros(3, dtype=np.float32)
    )

    count_map = torch.full((batch, 1, depth, height, width), count_value, dtype=dtype, device=device)
    window_maps = []
    for index in range(3):
        window_maps.append(
            torch.full(
                (batch, 1, depth, height, width),
                float(window_values[index]),
                dtype=dtype,
                device=device,
            )
        )
    return torch.cat([base, count_map, *window_maps], dim=1)


def resolve_prompt_input_channels(
    support_mode: str,
    use_prompts: bool,
) -> int:
    """Translate support-mode/prompt settings into the network input channel count."""
    if use_prompts:
        if support_mode != "initial_only":
            raise ValueError(
                "Prompt-conditioned support generation currently supports support_mode=initial_only only. "
                "Disable prompts or switch to --support-mode initial_only."
            )
        return 5
    return 1 if support_mode == "initial_only" else 2


def build_prompt_config(
    use_prompts: bool,
    prompt_mode: str,
    input_channels: int,
    count_prompt_min: Optional[float],
    count_prompt_max: Optional[float],
    dose_levels: Sequence[str],
    dataset_format: str,
    window: Optional[str],
    support_mode: str = "initial_only",
) -> Dict[str, Any]:
    """Create a serializable prompt configuration payload."""
    return {
        "use_prompts": bool(use_prompts),
        "prompt_mode": prompt_mode,
        "input_channels": int(input_channels),
        "count_prompt_min": None if count_prompt_min is None else float(count_prompt_min),
        "count_prompt_max": None if count_prompt_max is None else float(count_prompt_max),
        "count_prompt_formula": "log10(sum(projection) + eps), eps=1.0",
        "window_prompt_dim": 3,
        "window": window,
        "window_prompt_default": build_window_prompt(window).tolist(),
        "dose_levels": list(dose_levels),
        "dataset_format": dataset_format,
        "support_mode": support_mode,
    }


def save_prompt_config(path: str, config: Dict[str, Any]) -> None:
    write_json(path, config)


def load_prompt_config(
    checkpoint_path: str,
    prompt_config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load prompt config from sidecar JSON or fall back to checkpoint metadata."""
    candidate_paths = [prompt_config_path] if prompt_config_path else []
    candidate_paths.append(os.path.join(os.path.dirname(checkpoint_path), "prompt_config.json"))
    for path in candidate_paths:
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as file_obj:
                return json.load(file_obj)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "prompt_config" in checkpoint:
        return checkpoint["prompt_config"]
    args = checkpoint.get("args", {})
    input_channels = int(checkpoint.get("input_channels", checkpoint.get("in_channels", 1)))
    return {
        "use_prompts": bool(args.get("use_prompts", False)),
        "prompt_mode": args.get("prompt_mode", "none"),
        "input_channels": input_channels,
        "count_prompt_min": args.get("count_prompt_min"),
        "count_prompt_max": args.get("count_prompt_max"),
        "count_prompt_formula": "log10(sum(projection) + eps), eps=1.0",
        "window_prompt_dim": 3,
        "window": args.get("window"),
        "window_prompt_default": build_window_prompt(args.get("window")).tolist(),
        "dose_levels": args.get("dose_levels", []),
        "dataset_format": args.get("dataset_format", "legacy"),
        "support_mode": checkpoint.get("support_mode", args.get("support_mode", "initial_only")),
    }


def estimate_count_prompt_range(
    projection_paths: Sequence[str],
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Scan projections and return min/max raw count prompt plus debug examples."""
    raw_values: List[float] = []
    examples: List[Dict[str, Any]] = []
    for path in projection_paths:
        proj = np.load(path)
        raw = compute_count_prompt_from_projection(proj)
        raw_values.append(raw)
        if len(examples) < 8:
            examples.append(
                {
                    "projection_path": path,
                    "total_counts": float(np.sum(proj, dtype=np.float64)),
                    "count_prompt_raw": float(raw),
                }
            )
    if not raw_values:
        raise RuntimeError("No projection paths found while estimating count prompt range.")
    return float(np.min(raw_values)), float(np.max(raw_values)), examples


def build_prompt_payload(
    projection: np.ndarray,
    prompt_mode: str,
    count_prompt_min: Optional[float],
    count_prompt_max: Optional[float],
    window: Optional[str],
    warn_on_clip: bool = False,
) -> Dict[str, Any]:
    """Compute per-sample prompt metadata from projection and acquisition window."""
    total_counts = float(np.sum(projection, dtype=np.float64))
    raw = compute_count_prompt_from_projection(projection)
    count_norm = None
    clipped = False
    if prompt_mode in {"count", "count_window"}:
        if count_prompt_min is None or count_prompt_max is None:
            raise ValueError("count_prompt_min/max are required when prompt_mode includes count.")
        count_norm, clipped = normalize_count_prompt(raw, count_prompt_min, count_prompt_max)
        if clipped and warn_on_clip:
            print("Warning: count prompt raw value outside training range; clipped.")
    window_prompt = build_window_prompt(window)
    return {
        "total_counts": total_counts,
        "count_prompt_raw": raw,
        "count_prompt_norm": count_norm,
        "count_prompt_min": count_prompt_min,
        "count_prompt_max": count_prompt_max,
        "window": window,
        "window_prompt": window_prompt.tolist(),
        "prompt_mode": prompt_mode,
        "clipped_or_not": bool(clipped),
    }


def resolve_output_dir(
    save_dir: Optional[str] = None,
    output_root: Optional[str] = None,
    case_name: Optional[str] = None,
    make_case_subdir: bool = False,
) -> str:
    """Resolve legacy save-dir / new output-root into one concrete folder."""
    out_dir = output_root or save_dir
    if not out_dir:
        raise ValueError("Either --save-dir or --output-root must be provided.")
    if make_case_subdir and case_name:
        out_dir = os.path.join(out_dir, case_name)
    ensure_dir(out_dir)
    return out_dir


def clamp_nonnegative(
    x: torch.Tensor,
    min_value: float = 1e-6,
    max_value: float = KEM_CLAMP_MAX,
) -> torch.Tensor:
    """Clamp tensors into a stable positive range."""
    x = torch.nan_to_num(x.float(), nan=min_value, posinf=max_value, neginf=min_value)
    return torch.clamp(x, min=min_value, max=max_value)


def normalize_support_tensor(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Turn arbitrary CNN output into a non-negative support volume."""
    x = F.softplus(x.float())
    x = x - torch.amin(x)
    x = x / (torch.amax(x) + eps)
    return clamp_nonnegative(x, min_value=eps, max_value=1.0)


def pad_to_object_meta(
    vol: torch.Tensor, object_meta: Any
) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """Center-pad a cropped volume to the full field of view."""
    z_full, y_full, x_full = object_meta.shape
    z_crop, y_crop, x_crop = vol.shape

    out = torch.zeros((z_full, y_full, x_full), device=vol.device, dtype=vol.dtype)
    z0 = (z_full - z_crop) // 2
    y0 = (y_full - y_crop) // 2
    x0 = (x_full - x_crop) // 2
    out[z0 : z0 + z_crop, y0 : y0 + y_crop, x0 : x0 + x_crop] = vol
    return out, (z0, y0, x0)


def crop_from_object_meta(
    x: torch.Tensor,
    crop_info: Tuple[int, int, int],
    crop_shape: Tuple[int, int, int],
) -> torch.Tensor:
    """Crop a full-FOV reconstruction back to the crop size."""
    z0, y0, x0 = crop_info
    z_crop, y_crop, x_crop = crop_shape
    return x[z0 : z0 + z_crop, y0 : y0 + y_crop, x0 : x0 + x_crop]


def normalize_kernel_rows(kernel: torch.Tensor) -> torch.Tensor:
    """Row-stochastic normalization with safe handling of near-zero rows."""
    kernel = torch.nan_to_num(kernel, nan=0.0, posinf=0.0, neginf=0.0)
    row_sum = kernel.sum(dim=1, keepdim=True)
    near_zero = row_sum < 1e-8
    kernel = kernel / (row_sum + 1e-8)
    if near_zero.any():
        kernel = kernel.masked_fill(near_zero, 0.0)
        kernel[near_zero.squeeze(1), 0] = 1.0
    return kernel


def try_normalize_kernel(kem_transform: Any) -> None:
    """Best-effort normalization when the transform exposes a dense kernel tensor."""
    kernel = getattr(kem_transform, "kernel", None)
    if kernel is None:
        kernel = getattr(kem_transform, "kernels", None)
    if kernel is None or not torch.is_tensor(kernel) or kernel.ndim != 2:
        return
    setattr(kem_transform, "kernel", normalize_kernel_rows(kernel))


def load_pickle(path: str) -> Any:
    """Load a pickle file."""
    with open(path, "rb") as file_obj:
        original_load_from_bytes = torch.storage._load_from_bytes

        def load_from_bytes_cpu(buffer: bytes) -> Any:
            return torch.load(io.BytesIO(buffer), map_location="cpu", weights_only=False)

        torch.storage._load_from_bytes = load_from_bytes_cpu
        try:
            return pickle.load(file_obj)
        finally:
            torch.storage._load_from_bytes = original_load_from_bytes


def load_case_metadata(case_dir: str, device: str) -> Tuple[Any, Any]:
    """Load object and projection metadata for one Lu177 case."""
    object_meta = load_pickle(os.path.join(case_dir, "object_meta.pkl"))
    proj_meta = load_pickle(os.path.join(case_dir, "proj_meta.pkl"))
    if hasattr(proj_meta, "angles"):
        proj_meta.angles = torch.as_tensor(
            proj_meta.angles,
            device=device,
            dtype=torch.float32,
        )
    return object_meta, proj_meta


def build_lu177_system_matrix(case_dir: str, device: str) -> Tuple[Any, Any, Any]:
    """Build the Lu177 system matrix and metadata for one case."""
    object_meta, proj_meta = load_case_metadata(case_dir, device)
    system_matrix = SPECTSystemMatrix(
        object_meta=object_meta,
        proj_meta=proj_meta,
        obj2obj_transforms=[],
        proj2proj_transforms=[],
    )
    return system_matrix, object_meta, proj_meta


def load_case_projection(
    case_dir: str,
    device: str,
    projection_path: Optional[str] = None,
    dose_level: Optional[str] = None,
) -> torch.Tensor:
    """Load a Lu177 projection from legacy or multidose data."""
    if projection_path is None:
        if dose_level is not None:
            canonical = canonicalize_dose_level(dose_level)
            explicit_name = os.path.join(case_dir, f"proj_dose{canonical}.npy")
            if os.path.isfile(explicit_name):
                projection_path = explicit_name
        if projection_path is None:
            projection_path = os.path.join(case_dir, "proj_low.npy")
    if not os.path.isfile(projection_path):
        raise FileNotFoundError(f"Projection file not found: {projection_path}")
    proj = np.load(projection_path)
    return clamp_nonnegative(torch.from_numpy(proj).float().to(device), min_value=0.0, max_value=1e6)


def _load_npy_if_exists(path: str) -> Optional[np.ndarray]:
    if os.path.isfile(path):
        return np.load(path)
    return None


def _first_not_none(*values: Optional[Any]) -> Optional[Any]:
    for value in values:
        if value is not None:
            return value
    return None


def _infer_acquisition_time(case_name: str) -> Optional[int]:
    for part in str(case_name).split("_"):
        if part.isdigit():
            return int(part)
    return None


def _iq_case_map() -> Dict[str, Dict[str, str]]:
    return {item["name"]: item for item in IQ_CASES}


def _get_ct_files(ct_dir: str) -> Sequence[str]:
    if not ct_dir or not os.path.isdir(ct_dir):
        raise FileNotFoundError(f"CT directory does not exist: {ct_dir}")
    files_ct = [
        os.path.join(ct_dir, name)
        for name in sorted(os.listdir(ct_dir))
        if os.path.isfile(os.path.join(ct_dir, name))
    ]
    if not files_ct:
        raise RuntimeError(f"No CT DICOM slices found in {ct_dir}")
    return files_ct


def _load_ct_array_from_dir(ct_dir: str) -> Optional[np.ndarray]:
    if pydicom is None or not ct_dir or not os.path.isdir(ct_dir):
        return None
    slices = []
    slice_positions = []
    for name in sorted(os.listdir(ct_dir)):
        full_path = os.path.join(ct_dir, name)
        if not os.path.isfile(full_path):
            continue
        dcm = pydicom.dcmread(full_path)
        array = dcm.pixel_array.astype(np.float32)
        slope = float(getattr(dcm, "RescaleSlope", 1.0))
        intercept = float(getattr(dcm, "RescaleIntercept", 0.0))
        slices.append(array * slope + intercept)
        position = getattr(dcm, "ImagePositionPatient", None)
        slice_positions.append(float(position[2]) if position is not None and len(position) >= 3 else float(len(slice_positions)))
    if not slices:
        return None
    order = np.argsort(np.asarray(slice_positions, dtype=np.float32))
    volume = np.asarray(slices, dtype=np.float32)[order]
    return np.transpose(volume, (2, 1, 0)).astype(np.float32)


def _load_pet_array(patient_dir: str) -> Optional[np.ndarray]:
    pet_npy = _load_npy_if_exists(os.path.join(patient_dir, "pet.npy"))
    if pet_npy is not None:
        return pet_npy
    pet_nifti = os.path.join(patient_dir, "pre_reg", "pre_pet2tomo_reg.nii.gz")
    if sitk is not None and os.path.isfile(pet_nifti):
        return sitk.GetArrayFromImage(sitk.ReadImage(pet_nifti)).astype(np.float32)
    return None


def _load_case_target(case_dir: Optional[str]) -> Optional[np.ndarray]:
    if not case_dir:
        return None
    for filename in ("target.npy", "gt.npy", "x_high.npy"):
        target = _load_npy_if_exists(os.path.join(case_dir, filename))
        if target is not None:
            return target.astype(np.float32)
    return None


def resolve_ac225_case_paths(
    data_mode: str,
    data_root: str = "",
    patient: str = "",
    iq_case: str = "",
    file_nm: Optional[str] = None,
    ct_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve patient/IQ/legacy Ac225 inputs into a shared case payload."""
    if data_mode == "patient":
        if not data_root:
            raise ValueError("--data-root is required when --data-mode patient")
        if not patient:
            raise ValueError("--patient is required when --data-mode patient")
        patient_dir = os.path.join(data_root, patient)
        proj_path = file_nm or os.path.join(patient_dir, "tomo", "1d", "proj", "proj.dcm")
        resolved_ct_dir = ct_dir or os.path.join(patient_dir, "tomo", "1d", "ct_ac")
        if not os.path.isfile(proj_path):
            raise FileNotFoundError(
                f"Patient projection not found: {proj_path}\n"
                f"[DEBUG] patient_dir={patient_dir}"
            )
        if not os.path.isdir(resolved_ct_dir):
            raise FileNotFoundError(
                f"Patient CT directory not found: {resolved_ct_dir}\n"
                f"[DEBUG] patient_dir={patient_dir}"
            )
        return {
            "case_name": patient,
            "patient_id": patient,
            "mode": "patient",
            "data_mode": "patient",
            "patient_dir": patient_dir,
            "case_dir": patient_dir,
            "proj_path": proj_path,
            "ct_dir": resolved_ct_dir,
            "pet_path": os.path.join(patient_dir, "pre_reg", "pre_pet2tomo_reg.nii.gz"),
            "pet": _load_pet_array(patient_dir),
            "ct": _first_not_none(
                _load_npy_if_exists(os.path.join(patient_dir, "ct.npy")),
                _load_ct_array_from_dir(resolved_ct_dir),
            ),
            "mumap": _load_npy_if_exists(os.path.join(patient_dir, "mumap.npy")),
            "acquisition_time": None,
        }

    if data_mode == "iq":
        if not iq_case:
            raise ValueError("--iq-case is required when --data-mode iq")
        case_meta = _iq_case_map().get(iq_case)
        if case_meta is None:
            available = ", ".join(sorted(_iq_case_map().keys()))
            raise KeyError(f"Unknown IQ case: {iq_case}. Available: {available}")
        proj_path = file_nm or case_meta["file_nm"]
        resolved_ct_dir = ct_dir or case_meta["ct_dir"]
        if not os.path.isfile(proj_path):
            raise FileNotFoundError(f"IQ projection not found: {proj_path}")
        if not os.path.isdir(resolved_ct_dir):
            raise FileNotFoundError(f"IQ CT directory not found: {resolved_ct_dir}")
        case_dir = os.path.dirname(os.path.dirname(proj_path))
        return {
            "case_name": iq_case,
            "patient_id": iq_case,
            "mode": "iq",
            "data_mode": "iq",
            "patient_dir": case_dir,
            "case_dir": case_dir,
            "proj_path": proj_path,
            "ct_dir": resolved_ct_dir,
            "pet_path": None,
            "pet": None,
            "ct": _load_ct_array_from_dir(resolved_ct_dir),
            "mumap": None,
            "acquisition_time": _infer_acquisition_time(iq_case),
        }

    if data_mode == "ac225":
        if not file_nm or not ct_dir:
            raise ValueError("Legacy ac225 mode requires both file_nm and ct_dir")
        return {
            "case_name": os.path.basename(os.path.dirname(os.path.dirname(file_nm.rstrip('/\\')))) or "ac225",
            "patient_id": None,
            "mode": "ac225",
            "data_mode": "ac225",
            "patient_dir": None,
            "case_dir": os.path.dirname(os.path.dirname(file_nm)),
            "proj_path": file_nm,
            "ct_dir": ct_dir,
            "pet_path": None,
            "pet": None,
            "ct": _load_ct_array_from_dir(ct_dir),
            "mumap": None,
            "acquisition_time": None,
        }

    raise ValueError(f"Unsupported data_mode: {data_mode}")


def build_windowed_ac225_system(
    proj_path: str,
    ct_dir: str,
    window_mode: str,
    collimator_name: str,
) -> Dict[str, Any]:
    """Project-v3 style Ac225 projector construction on a shared case payload."""
    if window_mode not in AC225_WINDOW_CHOICES:
        choices = ", ".join(sorted(AC225_WINDOW_CHOICES))
        raise ValueError(f"Unsupported window mode: {window_mode}. Choices: {choices}")

    files_ct = _get_ct_files(ct_dir)
    window_names = AC225_WINDOW_CHOICES[window_mode]
    layout = detect_ac225_window_layout(proj_path)
    peak_indices = layout["peak"]
    scatter_indices = layout["scatter"]

    object_meta = None
    proj_meta = None
    systems = []
    photo_list = []
    scatter_list = []
    amap_list = []

    for window_name in window_names:
        spec = AC225_WINDOW_SPECS[window_name]
        index_peak = peak_indices[window_name]
        index_scatter = scatter_indices[window_name]
        object_meta_i, proj_meta_i = dicom.get_metadata(proj_path)
        print(
            f"[INFO] Ac225 window {window_name} uses "
            f"index_peak={index_peak} index_scatter={index_scatter}"
        )
        photo_i = dicom.get_projections(proj_path, index_peak=index_peak)
        if index_scatter is None:
            print(f"[WARNING] No scatter window for Ac225 {window_name}; using zeros_like(photo).")
            scatter_i = torch.zeros_like(photo_i)
        else:
            dew_params = get_ac225_dew_parameters(spec["energy_keV"])
            if dew_params:
                print(f"[INFO] Ac225 window {window_name} DEW parameters: {dew_params}")
            scatter_i = dicom.get_energy_window_scatter_estimate(
                proj_path,
                index_peak=index_peak,
                index_lower=index_scatter,
                proj_meta=proj_meta_i,
                **dew_params,
            )
        attenuation_i = dicom.get_attenuation_map_from_CT_slices(
            files_ct,
            proj_path,
            index_peak=index_peak,
        )
        psf_meta_i = dicom.get_psfmeta_from_scanner_params(
            collimator_name,
            energy_keV=spec["energy_keV"],
        )
        system_i = SPECTSystemMatrix(
            obj2obj_transforms=[
                SPECTAttenuationTransform(attenuation_i),
                SPECTPSFTransform(psf_meta_i),
            ],
            proj2proj_transforms=[],
            object_meta=object_meta_i,
            proj_meta=proj_meta_i,
        )
        systems.append(system_i)
        photo_list.append(photo_i)
        scatter_list.append(scatter_i)
        amap_list.append(attenuation_i)
        object_meta = object_meta or object_meta_i
        proj_meta = proj_meta or proj_meta_i

    if len(systems) == 1:
        system_matrix = systems[0]
        photo = photo_list[0]
        scatter = scatter_list[0]
        amap = amap_list[0]
    else:
        system_matrix = ExtendedSystemMatrix(systems)
        photo = torch.stack(photo_list, dim=0)
        scatter = torch.stack(scatter_list, dim=0)
        amap = torch.stack(amap_list, dim=0).mean(dim=0)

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


def _normalize_prior_tensor(prior: torch.Tensor) -> torch.Tensor:
    prior = torch.nan_to_num(prior.float(), nan=0.0, posinf=0.0, neginf=0.0)
    prior = torch.clamp(prior, min=0.0)
    scale = torch.clamp(prior.max(), min=1e-8)
    return prior / scale


def build_project_v3_prior(
    case: Dict[str, Any],
    projector: Dict[str, Any],
    prior_type: str = "ct",
) -> torch.Tensor:
    """Project-v3 compatible prior builder for Ac225 patient / IQ modes."""
    prior_key = str(prior_type).lower()

    if prior_key == "ct":
        if projector.get("amap") is None:
            raise ValueError("CT prior requires projector['amap']")
        return _normalize_prior_tensor(projector["amap"])

    if prior_key == "random":
        shape = tuple(int(v) for v in projector["system_matrix"].object_meta.shape)
        return _normalize_prior_tensor(torch.randn(shape, dtype=torch.float32))

    if prior_key == "backproj":
        return _normalize_prior_tensor(projector["system_matrix"].backward(projector["photo"].float()))

    if prior_key == "pet":
        pet = case.get("pet")
        if pet is None:
            raise ValueError(
                "PET prior requested but PET is unavailable for this case. "
                f"[DEBUG] case={case.get('case_name')} pet_path={case.get('pet_path')}"
            )
        pet_t = torch.as_tensor(pet, dtype=torch.float32)
        target_shape = tuple(int(v) for v in projector["system_matrix"].object_meta.shape)
        if tuple(int(v) for v in pet_t.shape) != target_shape:
            pet_t = F.interpolate(
                pet_t.unsqueeze(0).unsqueeze(0),
                size=target_shape,
                mode="trilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)
        return _normalize_prior_tensor(pet_t)

    raise ValueError(f"Unsupported prior_type: {prior_type}")


def _shape_tuple(value: Optional[Any]) -> Optional[Tuple[int, ...]]:
    if value is None or not hasattr(value, "shape"):
        return None
    return tuple(int(v) for v in value.shape)


def _validate_project_v3_test_case(
    payload: Dict[str, Any],
    window: str,
) -> None:
    system_matrix = payload["system_matrix"]
    object_shape = tuple(int(v) for v in system_matrix.object_meta.shape)
    photo_shape = _shape_tuple(payload["photo"])
    scatter_shape = _shape_tuple(payload["scatter"])
    prior_shape = _shape_tuple(payload.get("prior"))
    target_shape = _shape_tuple(payload.get("target"))
    ct_shape = _shape_tuple(payload.get("ct"))

    if photo_shape != scatter_shape:
        raise RuntimeError(
            "Projection/scatter shape mismatch for project_v3 test case.\n"
            f"[DEBUG] case={payload['case_name']} window={window} "
            f"photo_shape={photo_shape} scatter_shape={scatter_shape}"
        )
    if prior_shape is not None and prior_shape != object_shape:
        raise RuntimeError(
            "Prior shape does not match system matrix object shape.\n"
            f"[DEBUG] case={payload['case_name']} window={window} "
            f"prior_shape={prior_shape} object_shape={object_shape}"
        )
    if target_shape is not None and len(target_shape) != 3:
        raise RuntimeError(
            "Target volume must be 3D when provided.\n"
            f"[DEBUG] case={payload['case_name']} window={window} target_shape={target_shape}"
        )
    if ct_shape is not None and len(ct_shape) != 3:
        raise RuntimeError(
            "CT volume must be 3D when provided.\n"
            f"[DEBUG] case={payload['case_name']} window={window} ct_shape={ct_shape}"
        )


def debug_print_project_v3_test_case(payload: Dict[str, Any], window: str) -> None:
    projector = payload["projector"]
    case = payload["case"]
    print(
        f"[DEBUG][{payload['case_name']}] mode={case['data_mode']} window={window} "
        f"object_shape={tuple(int(v) for v in payload['system_matrix'].object_meta.shape)} "
        f"photo_shape={_shape_tuple(payload['photo'])} "
        f"scatter_shape={_shape_tuple(payload['scatter'])} "
        f"ct_shape={_shape_tuple(payload.get('ct'))} "
        f"prior_shape={_shape_tuple(payload.get('prior'))} "
        f"target_shape={_shape_tuple(payload.get('target'))}"
    )
    print(
        f"[DEBUG][{payload['case_name']}] proj_path={case['proj_path']} "
        f"ct_dir={case['ct_dir']} windows={projector['window_names']}"
    )


def build_project_v3_test_case(args: Any, device: str) -> Dict[str, Any]:
    """Build a project_v3-style test case without loading any model checkpoint."""
    if getattr(args, "data_mode", None) not in {"patient", "iq"}:
        raise ValueError(
            "build_project_v3_test_case only supports --data-mode patient/iq. "
            f"Got: {getattr(args, 'data_mode', None)}"
        )
    file_nm = getattr(args, "file_nm", None)
    ct_dir = getattr(args, "ct_dir", None)
    if file_nm in ("", DEFAULT_AC225_FILE_NM):
        file_nm = None
    if ct_dir in ("", DEFAULT_AC225_CT_DIR):
        ct_dir = None
    case = resolve_ac225_case_paths(
        data_mode=args.data_mode,
        data_root=getattr(args, "data_root", "") or "",
        patient=getattr(args, "patient", "") or "",
        iq_case=getattr(args, "iq_case", "") or "",
        file_nm=file_nm,
        ct_dir=ct_dir,
    )
    projector = build_windowed_ac225_system(
        proj_path=case["proj_path"],
        ct_dir=case["ct_dir"],
        window_mode=args.window,
        collimator_name=args.collimator_name,
    )
    photo = projector["photo"].float().to(device)
    scatter = projector["scatter"].float().to(device)
    prior = None
    prior_type = getattr(args, "prior_type", None)
    if prior_type:
        prior = build_project_v3_prior(case, projector, prior_type=prior_type).to(device)
    payload = {
        "case": case,
        "case_name": case["case_name"],
        "system_matrix": projector["system_matrix"],
        "photo": photo,
        "scatter": scatter,
        "ct": case.get("ct"),
        "prior": prior,
        "target": _load_case_target(case.get("case_dir")),
        "projector": projector,
    }
    _validate_project_v3_test_case(payload, window=args.window)
    debug_print_project_v3_test_case(payload, window=args.window)
    return payload


def build_project_v3_case(args: Any, device: str) -> Dict[str, Any]:
    """Backward-compatible alias for older callers."""
    return build_project_v3_test_case(args, device)


def build_system_matrix_operators(system_matrix: Any) -> Tuple[Any, Any]:
    """Wrap a pytomography system matrix into simple forward/backprojector callables."""

    def A(x: torch.Tensor) -> torch.Tensor:
        return system_matrix.forward(x)

    def AT(y: torch.Tensor) -> torch.Tensor:
        return system_matrix.backward(y)

    return A, AT


def get_target_path(case_dir: str) -> Optional[str]:
    """Resolve the best available target path for a Lu177 case."""
    for filename in ("x_high.npy", "gt.npy"):
        path = os.path.join(case_dir, filename)
        if os.path.exists(path):
            return path
    return None


def build_network_input(
    x_low: torch.Tensor,
    support_mode: str,
    auxiliary_channel_np: Optional[np.ndarray] = None,
    use_prompts: bool = False,
    prompt_mode: str = "none",
    count_prompt_norm: Optional[float] = None,
    window_prompt: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """Create the CNN input tensor for the selected support mode."""
    x_low = x_low.float()
    if use_prompts:
        return build_prompt_maps(
            x_low,
            count_prompt_norm=count_prompt_norm,
            window_prompt=window_prompt,
            prompt_mode=prompt_mode,
        )
    if support_mode == "initial_only":
        return x_low.unsqueeze(0).unsqueeze(0)
    raise ValueError(f"CNN input is not defined for support_mode={support_mode}")


def build_kem_transform(
    support_full: torch.Tensor,
    kem_params: Dict[str, Any],
    device: str,
) -> KEMTransform:
    """Create a KEM transform with safe defaults."""
    kwargs = dict(
        support_objects=[support_full],
        support_kernels_params=[[kem_params["sigma_support"]]],
        distance_kernel_params=[kem_params["sigma_distance"]],
        top_N=kem_params["top_N"],
        kernel_on_gpu=(device == "cuda"),
    )
    if kem_params.get("size") is not None:
        kwargs["size"] = kem_params["size"]
    kem_transform = KEMTransform(**kwargs)
    try_normalize_kernel(kem_transform)
    return kem_transform


def run_kem_reconstruction(
    system_matrix: Any,
    projection: torch.Tensor,
    support_full: torch.Tensor,
    kem_params: Dict[str, Any],
    device: str,
    scatter: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run one KEM reconstruction using either single- or multi-energy likelihood."""
    kem_transform = build_kem_transform(support_full, kem_params, device)
    system_kem = KEMSystemMatrix(system_matrix, kem_transform)
    if scatter is None:
        likelihood = PoissonLogLikelihood(system_kem, projection)
    else:
        likelihood = PoissonLogLikelihood(system_kem, projection, scatter)
    recon = KEM(likelihood)(
        n_iters=kem_params["n_iters"],
        n_subsets=kem_params["n_subsets"],
    )
    return clamp_nonnegative(recon)



def build_support_volume(
    support_mode: str,
    x_low_crop: torch.Tensor,
    learned_support_crop: Optional[torch.Tensor] = None,
    prior_np: Optional[np.ndarray] = None,
    auxiliary_support_np: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """Resolve the final cropped support volume for KEM."""
    if support_mode == "initial_only":
        if learned_support_crop is None:
            raise ValueError(f"{support_mode} requires learned_support_crop")
        return normalize_support_tensor(learned_support_crop)
    raise ValueError(f"Unsupported support_mode: {support_mode}")


def compute_metrics(x: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    """Compute simple image-quality metrics."""
    mse = float(np.mean((x - ref) ** 2))
    rmse = float(np.sqrt(mse))
    denom = float(np.mean(ref ** 2) + 1e-8)
    nmse = float(mse / denom)
    data_range = float(ref.max() - ref.min() + 1e-8)
    psnr = float(20 * np.log10(data_range / (rmse + 1e-8)))
    try:
        from skimage.metrics import structural_similarity as ssim

        ssim_vals = [
            ssim(ref[z_index], x[z_index], data_range=data_range)
            for z_index in range(x.shape[0])
        ]
        ssim_value = float(np.mean(ssim_vals))
    except ImportError:
        ssim_value = float("nan")
    return {
        "rmse": rmse,
        "nmse": nmse,
        "psnr": psnr,
        "ssim": ssim_value,
    }


def write_json(path: str, payload: Dict[str, Any]) -> None:
    """Write a compact JSON file."""
    with open(path, "w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2, ensure_ascii=False)


def save_mid_slices(path: str, volume: np.ndarray, title: str, cmap: str = "hot") -> None:
    """Save a three-view PNG for quick inspection."""
    z, y, x = volume.shape
    views = [
        volume[z // 2, :, :],
        volume[:, y // 2, :],
        volume[:, :, x // 2],
    ]
    labels = ["axial", "coronal", "sagittal"]

    plt.figure(figsize=(12, 4))
    for idx, view in enumerate(views):
        plt.subplot(1, 3, idx + 1)
        plt.imshow(view, cmap=cmap)
        plt.title(f"{title}-{labels[idx]}")
        plt.axis("off")
        plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_case_outputs(
    case_out_dir: str,
    recon_np: np.ndarray,
    x_low_np: np.ndarray,
    learned_support_np: Optional[np.ndarray] = None,
    prior_np: Optional[np.ndarray] = None,
    auxiliary_support_np: Optional[np.ndarray] = None,
    metrics: Optional[Dict[str, float]] = None,
) -> None:
    """Persist reconstruction outputs for one case."""
    ensure_dir(case_out_dir)
    np.save(os.path.join(case_out_dir, "x_low.npy"), x_low_np)
    np.save(os.path.join(case_out_dir, "recon.npy"), recon_np)
    save_mid_slices(os.path.join(case_out_dir, "x_low.png"), x_low_np, "x_low")
    save_mid_slices(os.path.join(case_out_dir, "recon.png"), recon_np, "recon")

    if learned_support_np is not None:
        np.save(os.path.join(case_out_dir, "support.npy"), learned_support_np)
        np.save(os.path.join(case_out_dir, "learned_support.npy"), learned_support_np)
        save_mid_slices(
            os.path.join(case_out_dir, "learned_support.png"),
            learned_support_np,
            "learned_support",
        )
    if metrics is not None:
        write_json(os.path.join(case_out_dir, "metrics.json"), metrics)


def select_case_dirs(data_root: str, case_id: Optional[str] = None) -> Sequence[str]:
    """List Lu177 case directories, optionally filtering to one case."""
    if case_id is not None:
        return [os.path.join(data_root, case_id)]
    case_dirs = []
    for name in sorted(os.listdir(data_root)):
        path = os.path.join(data_root, name)
        if name.startswith("pat") and os.path.isdir(path):
            case_dirs.append(path)
    return case_dirs


def load_model_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint into model and optional optimizer."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    checkpoint_in_channels = int(
        checkpoint.get("input_channels", checkpoint.get("in_channels", model.enc1.net[0].in_channels))
    )
    model_in_channels = int(model.enc1.net[0].in_channels)
    if checkpoint_in_channels != model_in_channels:
        raise RuntimeError(
            f"This checkpoint was trained with input_channels={checkpoint_in_channels}, "
            f"but current model expects {model_in_channels}. "
            "Retrain with --use-prompts or disable prompts."
        )
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    args: Any,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist model, optimizer, and experiment configuration."""
    input_channels = int(model.enc1.net[0].in_channels)
    prompt_config = build_prompt_config(
        use_prompts=bool(getattr(args, "use_prompts", False)),
        prompt_mode=getattr(args, "prompt_mode", "none"),
        input_channels=input_channels,
        count_prompt_min=getattr(args, "count_prompt_min", None),
        count_prompt_max=getattr(args, "count_prompt_max", None),
        dose_levels=getattr(args, "dose_levels", []),
        dataset_format=getattr(args, "dataset_format", "legacy"),
        window=getattr(args, "window", None),
        support_mode=getattr(args, "support_mode", "initial_only"),
    )
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "support_mode": args.support_mode,
        "in_channels": input_channels,
        "input_channels": input_channels,
        "prompt_config": prompt_config,
        "args": vars(args),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def build_ac225_multi_energy_system(
    file_nm: str,
    ct_dir: str,
    collimator_name: str,
) -> Dict[str, Tuple[Any, torch.Tensor, torch.Tensor]]:
    """Backward-compatible wrapper around the shared Ac225 window builder."""
    outputs: Dict[str, Tuple[Any, torch.Tensor, torch.Tensor]] = {}
    for window_name in AC225_WINDOW_CHOICES:
        projector = build_windowed_ac225_system(
            proj_path=file_nm,
            ct_dir=ct_dir,
            window_mode=window_name,
            collimator_name=collimator_name,
        )
        outputs[window_name] = (
            projector["system_matrix"],
            projector["photo"],
            projector["scatter"],
        )
    return outputs


def run_osem_initialization(
    system_matrix: Any,
    projection: torch.Tensor,
    scatter: Optional[torch.Tensor],
    n_iters: int,
    n_subsets: int,
) -> torch.Tensor:
    """Create the low-dose initial reconstruction."""
    if scatter is None:
        likelihood = PoissonLogLikelihood(system_matrix, projection)
    else:
        likelihood = PoissonLogLikelihood(system_matrix, projection, scatter)
    recon = OSEM(likelihood)(n_iters=n_iters, n_subsets=n_subsets)
    recon = clamp_nonnegative(recon)
    recon = recon / (torch.amax(recon) + 1e-8)
    return recon


def summarize_case(case_name: str, support_mode: str, metrics: Optional[Dict[str, float]]) -> str:
    """Format a short one-line summary."""
    if metrics is None:
        return f"[CASE] {case_name} | mode={support_mode}"
    return (
        f"[CASE] {case_name} | mode={support_mode} "
        f"| nmse={metrics['nmse']:.6f} rmse={metrics['rmse']:.6f} "
        f"psnr={metrics['psnr']:.3f} ssim={metrics['ssim']:.4f}"
    )


def print_support_stats(
    case_name: str,
    x_low_np: np.ndarray,
    prior_np: Optional[np.ndarray],
    auxiliary_support_np: Optional[np.ndarray],
    learned_support_np: Optional[np.ndarray],
) -> None:
    """Emit concise debug stats for support volumes."""
    print(f"[DEBUG][{case_name}] {describe_array('x_low', x_low_np)}")
    if prior_np is not None:
        print(f"[DEBUG][{case_name}] {describe_array('prior', prior_np)}")
    if auxiliary_support_np is not None:
        print(f"[DEBUG][{case_name}] {describe_array('auxiliary_support', auxiliary_support_np)}")
    if learned_support_np is not None:
        print(f"[DEBUG][{case_name}] {describe_array('learned_support', learned_support_np)}")
