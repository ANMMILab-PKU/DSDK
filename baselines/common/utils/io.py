from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pydicom
import SimpleITK as sitk

try:
    from pytomography.io.SPECT import dicom as spect_dicom
except Exception:  # pragma: no cover - optional at import time
    spect_dicom = None


AC225_IQ_DATA_ROOT = os.environ.get("AC225_IQ_DATA_ROOT", "path/to/ac225_iq/datasets")


IQ_CASES = [
    {
        "name": "IQ_withSC_15_2",
        "file_NM": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_15_2_output/AC225-3E3S-64-15-2/_0/1000_Tomo/proj.dcm"),
        "path_CT": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_15_2_output/AC225-3E3S-64-15-2/_0/2_AC  Spine  5.0"),
    },
    {
        "name": "IQ_withSC_15_1",
        "file_NM": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_15_1_output/AC225-3E3S-64-15-1/_0/1000_Tomo/proj.dcm"),
        "path_CT": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_15_1_output/AC225-3E3S-64-15-1/_0/2_AC  Spine  5.0"),
    },
    {
        "name": "IQ_withSC_30_2",
        "file_NM": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_30_2_output/AC225-3E3S-64-30-2/_0/1000_Tomo/proj.dcm"),
        "path_CT": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_30_2_output/AC225-3E3S-64-30-2/_0/2_AC  Spine  5.0"),
    },
    {
        "name": "IQ_withSC_30_1",
        "file_NM": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_30_1_output/AC225-3E3S-64-30-1/_0/1000_Tomo/proj.dcm"),
        "path_CT": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_30_1_output/AC225-3E3S-64-30-1/_0/2_AC  Spine  5.0"),
    },
    {
        "name": "IQ_withSC_60_2",
        "file_NM": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_60_2_output/AC225-3E3S-64-60-2/_0/1000_Tomo/proj.dcm"),
        "path_CT": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_60_2_output/AC225-3E3S-64-60-2/_0/2_AC  Spine  5.0"),
    },
    {
        "name": "IQ_withSC_60_1",
        "file_NM": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_60_1_output/AC225-3E3S-64-60-1/_0/1000_Tomo/proj.dcm"),
        "path_CT": os.path.join(AC225_IQ_DATA_ROOT, "IQ_3E3S_60_1_output/AC225-3E3S-64-60-1/_0/2_AC  Spine  5.0"),
    },
]

WINDOW_ENERGIES = ["78", "218", "440"]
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


def _dicom_int(value) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _dicom_sequence_len(value) -> Optional[int]:
    try:
        length = len(value)
    except TypeError:
        return None
    return int(length) if length in AC225_WINDOW_LAYOUTS else None


def detect_ac225_window_layout(proj_path: str) -> Dict[str, object]:
    """Detect whether an Ac-225 projection DICOM stores 3 or 6 energy windows."""
    if not os.path.isfile(proj_path):
        raise FileNotFoundError(proj_path)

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
            "Unable to detect Ac225 energy-window layout for %s "
            "(NumberOfEnergyWindows=%r, NumberOfFrames=%r, NumberOfFramesInRotation=%r)"
            % (proj_path, n_windows, n_frames, n_angles)
        )

    layout = AC225_WINDOW_LAYOUTS[n_windows]
    result = {
        "num_windows": n_windows,
        "layout": layout["name"],
        "peak": dict(layout["peak"]),
        "scatter": dict(layout["scatter"]),
    }
    print(
        "[INFO] Ac225 DICOM layout: %s | peak=%s | scatter=%s | %s"
        % (result["layout"], result["peak"], result["scatter"], proj_path)
    )
    if n_windows == 3:
        print("[WARNING] Ac225 DICOM has no scatter windows; scatter will be None or zeros_like(photo).")
    return result


def _load_npy_if_exists(path: str):
    if os.path.isfile(path):
        return np.load(path)
    return None


def _load_projection_array_from_dicom(proj_path: str):
    """Load Ac-225 projection from legacy DICOM.

    Preferred path:
        use pytomography get_projections with detected photopeak indices.

    Fallback:
        use pydicom pixel_array, reshape as energy windows x views x H x W,
        then return the 78, 218, and 440 photopeak windows.
    """
    if not os.path.isfile(proj_path):
        return None

    try:
        layout = detect_ac225_window_layout(proj_path)
    except Exception as exc:
        print(f"[WARNING] Failed to detect Ac225 DICOM window layout: {proj_path}")
        print(f"[WARNING] {type(exc).__name__}: {exc}")
        layout = {
            "num_windows": 6,
            "layout": "6-window",
            "peak": {"78": 0, "218": 2, "440": 4},
            "scatter": {"78": 1, "218": 3, "440": 5},
        }

    peak_indices = [layout["peak"][energy] for energy in WINDOW_ENERGIES]

    # ---------------------------------------------------------
    # 1. Preferred: PyTomography DICOM reader
    # ---------------------------------------------------------
    if spect_dicom is not None:
        try:
            windows = [
                spect_dicom.get_projections(proj_path, index_peak=index)
                for index in peak_indices
            ]

            arrays = []
            for window in windows:
                if hasattr(window, "detach"):
                    arrays.append(window.detach().cpu().numpy())
                else:
                    arrays.append(np.asarray(window))

            projection = np.stack(arrays, axis=0).astype(np.float32)
            print(f"[INFO] Loaded projection by pytomography: {proj_path}")
            print(f"[INFO] projection shape: {projection.shape}")
            return projection

        except Exception as exc:
            print(f"[WARNING] pytomography failed to load projection DICOM: {proj_path}")
            print(f"[WARNING] {type(exc).__name__}: {exc}")

    # ---------------------------------------------------------
    # 2. Fallback: raw pydicom pixel_array
    # ---------------------------------------------------------
    try:
        ds = pydicom.dcmread(proj_path, force=True)
        arr = ds.pixel_array.astype(np.float32)

        print(f"[INFO] Loaded raw projection DICOM by pydicom: {proj_path}")
        print(f"[INFO] raw projection shape: {arr.shape}")

        # Typical Ac-225 DICOM:
        #   6 windows: [78, SC78, 218, SC218, 440, SC440]
        #   3 windows: [78, 218, 440]
        if arr.ndim == 3 and arr.shape[0] % int(layout["num_windows"]) == 0:
            n_energy = int(layout["num_windows"])
            n_angles = arr.shape[0] // n_energy
            arr = arr.reshape(n_energy, n_angles, arr.shape[1], arr.shape[2])

            # Keep photopeak windows: 78, 218, 440
            projection = arr[peak_indices].astype(np.float32)

            print(f"[INFO] reshaped projection shape: {projection.shape}")
            return projection

        # If already stored as window x angle x H x W
        if arr.ndim == 4:
            if arr.shape[0] >= max(peak_indices) + 1:
                projection = arr[peak_indices].astype(np.float32)
                print(f"[INFO] selected projection shape: {projection.shape}")
                return projection
            return arr.astype(np.float32)

        # Last-resort return raw array
        return arr.astype(np.float32)

    except Exception as exc:
        print(f"[WARNING] pydicom also failed to load projection DICOM: {proj_path}")
        print(f"[WARNING] {type(exc).__name__}: {exc}")
        return None


def _load_projection_array(patient_dir: str):
    """Load projection data from standardized patient folder."""

    proj_path = os.path.join(patient_dir, "proj.npy")
    proj = _load_npy_if_exists(proj_path)
    if proj is not None:
        return proj

    projections_path = os.path.join(patient_dir, "projections.npy")
    proj = _load_npy_if_exists(projections_path)
    if proj is not None:
        return proj

    projections_dir = os.path.join(patient_dir, "projections")
    if os.path.isdir(projections_dir):
        window_files = sorted(
            [
                os.path.join(projections_dir, name)
                for name in os.listdir(projections_dir)
                if name.endswith(".npy")
            ]
        )
        if window_files:
            return np.stack([np.load(path) for path in window_files], axis=0)

    legacy_proj_dcm = os.path.join(patient_dir, "tomo", "1d", "proj", "proj.dcm")
    return _load_projection_array_from_dicom(legacy_proj_dcm)


def _load_ct_array_from_dir(ct_dir: str):
    if not os.path.isdir(ct_dir):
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
        if position is not None and len(position) >= 3:
            slice_positions.append(float(position[2]))
        else:
            slice_positions.append(float(len(slice_positions)))
    if slices:
        order = np.argsort(np.asarray(slice_positions, dtype=np.float32))
        volume = np.asarray(slices, dtype=np.float32)[order]
        return np.transpose(volume, (2, 1, 0)).astype(np.float32)
    return None


def _load_ct_array(patient_dir: str):
    ct_npy = _load_npy_if_exists(os.path.join(patient_dir, "ct.npy"))
    if ct_npy is not None:
        return ct_npy
    return _load_ct_array_from_dir(os.path.join(patient_dir, "tomo", "1d", "ct_ac"))


def _load_pet_array(patient_dir: str):
    pet_npy = _load_npy_if_exists(os.path.join(patient_dir, "pet.npy"))
    if pet_npy is not None:
        return pet_npy

    pet_nifti = os.path.join(patient_dir, "pre_reg", "pre_pet2tomo_reg.nii.gz")
    if os.path.isfile(pet_nifti):
        image = sitk.ReadImage(pet_nifti)
        return sitk.GetArrayFromImage(image).astype(np.float32)

    return None


def _to_numpy_maybe(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _load_projection_metadata(proj_path: str) -> Tuple[Optional[np.ndarray], List[str]]:
    angles = None
    if spect_dicom is not None and os.path.isfile(proj_path):
        try:
            _, proj_meta = spect_dicom.get_metadata(proj_path)
            angles = _to_numpy_maybe(getattr(proj_meta, "angles", None))
        except Exception:
            angles = None
    return angles, list(WINDOW_ENERGIES)


def _infer_acquisition_time(case_name: str) -> Optional[int]:
    parts = case_name.split("_")
    for part in parts:
        if part.isdigit():
            return int(part)
    return None


def _iq_case_map() -> Dict[str, Dict[str, str]]:
    return {case["name"]: case for case in IQ_CASES}


def load_patient_case(patient_dir: str) -> Dict[str, Optional[np.ndarray]]:
    """Return unified patient payload used by kernel, DIP, and DDIP baseline paths."""

    projection = _load_projection_array(patient_dir)
    pet = _load_pet_array(patient_dir)
    ct = _load_ct_array(patient_dir)
    mumap = _load_npy_if_exists(os.path.join(patient_dir, "mumap.npy"))
    proj_path = os.path.join(patient_dir, "tomo", "1d", "proj", "proj.dcm")
    ct_dir = os.path.join(patient_dir, "tomo", "1d", "ct_ac")
    pet_path = os.path.join(patient_dir, "pre_reg", "pre_pet2tomo_reg.nii.gz")
    angles, energy_windows = _load_projection_metadata(proj_path)

    if pet is None:
        raise FileNotFoundError(
            "PET prior not found. Expected pet.npy or pre_reg/pre_pet2tomo_reg.nii.gz in %s" % patient_dir
        )

    if projection is None:
        raise FileNotFoundError(
            "Projection not found. Expected proj.npy, projections(.npy|/*.npy), or legacy tomo/1d/proj/proj.dcm in %s"
            % patient_dir
        )

    return {
        "case_name": os.path.basename(patient_dir),
        "mode": "patient",
        "data_mode": "patient",
        "projection": projection,
        "pet": pet,
        "ct": ct,
        "mumap": mumap,
        "angles": angles,
        "energy_windows": energy_windows,
        "acquisition_time": None,
        "patient_dir": patient_dir,
        "case_dir": patient_dir,
        "proj_path": proj_path,
        "ct_dir": ct_dir,
        "pet_path": pet_path if os.path.isfile(pet_path) else None,
    }


def load_iq_case(case_name: str) -> Dict[str, Optional[np.ndarray]]:
    case = _iq_case_map().get(case_name)
    if case is None:
        raise KeyError("Unknown IQ case: %s" % case_name)

    proj_path = case["file_NM"]
    ct_dir = case["path_CT"]
    projection = _load_projection_array_from_dicom(proj_path)
    ct = _load_ct_array_from_dir(ct_dir)
    angles, energy_windows = _load_projection_metadata(proj_path)
    acquisition_time = _infer_acquisition_time(case_name)

    return {
        "case_name": case_name,
        "mode": "iq",
        "data_mode": "iq",
        "projection": projection,
        "pet": None,
        "ct": ct,
        "mumap": None,
        "angles": angles,
        "energy_windows": energy_windows,
        "acquisition_time": acquisition_time,
        "patient_dir": os.path.dirname(os.path.dirname(proj_path)),
        "case_dir": os.path.dirname(os.path.dirname(proj_path)),
        "proj_path": proj_path,
        "ct_dir": ct_dir,
        "pet_path": None,
    }


def load_data(
    mode: str,
    data_root: Optional[str] = None,
    patient_id: Optional[str] = None,
    iq_case: Optional[str] = None,
) -> Dict[str, Optional[np.ndarray]]:
    if mode == "patient":
        if not data_root or not patient_id:
            raise ValueError("patient mode requires data_root and patient_id")
        return load_patient_case(os.path.join(data_root, patient_id))
    if mode == "iq":
        if not iq_case:
            raise ValueError("iq mode requires iq_case")
        return load_iq_case(iq_case)
    raise ValueError("Unsupported mode: %s" % mode)


def find_patient_dirs(data_root: str) -> List[str]:
    if not os.path.isdir(data_root):
        raise FileNotFoundError("Data root does not exist: %s" % data_root)
    patient_dirs = [
        os.path.join(data_root, name)
        for name in sorted(os.listdir(data_root))
        if os.path.isdir(os.path.join(data_root, name))
    ]
    if not patient_dirs:
        raise RuntimeError("No patient folders found under %s" % data_root)
    return patient_dirs
