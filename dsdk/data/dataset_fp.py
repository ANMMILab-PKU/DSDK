import os
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def _normalize_image(volume: torch.Tensor) -> torch.Tensor:
    """Keep image-domain inputs non-negative and in a stable [0, 1] range."""
    volume = torch.nan_to_num(volume.float(), nan=0.0, posinf=0.0, neginf=0.0)
    volume = torch.clamp(volume, min=0.0)
    volume = volume - volume.min()
    return volume / (volume.max() + 1e-8)


def _canonicalize_dose_level(value: str) -> str:
    text = str(value).strip().lower().replace(" ", "")
    if not text:
        raise ValueError("Dose level cannot be empty.")
    try:
        numeric = float(text)
    except ValueError as exc:
        raise ValueError(f"Unsupported dose level: {value}") from exc
    return f"{numeric:.0e}"


def _parse_dose_levels(dose_levels: Optional[Sequence[str]]) -> Optional[List[str]]:
    if dose_levels is None:
        return None
    if isinstance(dose_levels, str):
        items = [part.strip() for part in dose_levels.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in dose_levels if str(part).strip()]
    if not items:
        return None
    ordered: List[str] = []
    seen = set()
    for item in items:
        canonical = _canonicalize_dose_level(item)
        if canonical not in seen:
            ordered.append(canonical)
            seen.add(canonical)
    return ordered


def _dose_sort_key(dose_level: str) -> float:
    return float(_canonicalize_dose_level(dose_level))


def _list_case_dirs(root: str) -> List[str]:
    case_dirs: List[str] = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path) and name.startswith("pat"):
            case_dirs.append(path)
    if not case_dirs:
        raise RuntimeError(f"No valid patient case directories found in {root}")
    return case_dirs


def _find_dose_files(case_dir: str, prefix: str) -> Dict[str, Dict[str, str]]:
    pattern = re.compile(rf"^{re.escape(prefix)}_dose(.+)\.npy$", re.IGNORECASE)
    matched: Dict[str, Dict[str, str]] = {}
    for name in sorted(os.listdir(case_dir)):
        match = pattern.match(name)
        if not match:
            continue
        dose_suffix = match.group(1)
        canonical = _canonicalize_dose_level(dose_suffix)
        matched[canonical] = {
            "path": os.path.join(case_dir, name),
            "suffix": dose_suffix,
            "filename": name,
        }
    return matched


def detect_case_dataset_format(case_dir: str) -> Optional[str]:
    has_legacy = os.path.isfile(os.path.join(case_dir, "x_low.npy")) and os.path.isfile(
        os.path.join(case_dir, "proj_low.npy")
    )
    has_multidose = bool(_find_dose_files(case_dir, "x")) and bool(_find_dose_files(case_dir, "proj"))
    if has_legacy and not has_multidose:
        return "legacy"
    if has_multidose and not has_legacy:
        return "multidose"
    if has_legacy and has_multidose:
        return "multidose"
    return None


def detect_dataset_format(root: str) -> str:
    formats = []
    for case_dir in _list_case_dirs(root):
        fmt = detect_case_dataset_format(case_dir)
        if fmt is not None:
            formats.append(fmt)
    if not formats:
        raise RuntimeError(f"Unable to detect dataset format under {root}")
    if "multidose" in formats:
        return "multidose"
    return "legacy"


class FPKernelDataset(Dataset):
    """Dataset for Deep-KEM image-domain training and evaluation data."""

    def __init__(
        self,
        root: str,
        use_mumap: bool = False,
        dataset_format: str = "auto",
        dose_levels: Optional[Sequence[str]] = None,
        dose_sampling: str = "random",
    ) -> None:
        self.root = root
        self.use_mumap = use_mumap
        self.requested_format = dataset_format
        self.dataset_format = detect_dataset_format(root) if dataset_format == "auto" else dataset_format
        if self.dataset_format not in {"legacy", "multidose"}:
            raise ValueError(f"Unsupported dataset_format: {self.dataset_format}")
        if dose_sampling not in {"random", "expand"}:
            raise ValueError(f"Unsupported dose_sampling: {dose_sampling}")
        self.dose_sampling = dose_sampling
        self.requested_dose_levels = _parse_dose_levels(dose_levels)

        self.case_items: List[Dict[str, Any]] = []
        self.expand_items: List[Tuple[int, str]] = []
        for case_dir in _list_case_dirs(root):
            item = self._build_case_item(case_dir)
            if item is None:
                continue
            case_index = len(self.case_items)
            self.case_items.append(item)
            if self.dataset_format == "multidose" and self.dose_sampling == "expand":
                for dose_level in item["available_dose_levels"]:
                    self.expand_items.append((case_index, dose_level))

        if not self.case_items:
            raise RuntimeError(f"No valid cases found in {root} for dataset_format={self.dataset_format}")

        if self.dataset_format == "multidose" and self.dose_sampling == "expand" and not self.expand_items:
            raise RuntimeError("No multidose samples available after dose filtering.")

    def _build_case_item(self, case_dir: str) -> Optional[Dict[str, Any]]:
        case_format = detect_case_dataset_format(case_dir)
        if case_format is None:
            return None
        if self.dataset_format != case_format and not (
            self.dataset_format == "multidose" and case_format == "multidose"
        ):
            return None

        patient_id = os.path.basename(case_dir.rstrip("/\\"))
        target_path = os.path.join(case_dir, "x_high.npy")
        target_source = "x_high.npy"
        if not os.path.isfile(target_path):
            target_path = os.path.join(case_dir, "gt.npy")
            target_source = "gt.npy"

        item: Dict[str, Any] = {
            "patient_id": patient_id,
            "case_dir": case_dir,
            "dataset_format": case_format,
            "object_meta_path": os.path.join(case_dir, "object_meta.pkl"),
            "proj_meta_path": os.path.join(case_dir, "proj_meta.pkl"),
            "mumap_path": os.path.join(case_dir, "mumap.npy"),
            "support_highdose_path": os.path.join(case_dir, "support_highdose.npy"),
            "target_path": target_path,
            "target_source": target_source,
        }

        if case_format == "legacy":
            x_low = os.path.join(case_dir, "x_low.npy")
            proj_low = os.path.join(case_dir, "proj_low.npy")
            proj_high = os.path.join(case_dir, "proj_high.npy")
            if not (os.path.isfile(x_low) and os.path.isfile(proj_low) and os.path.isfile(target_path)):
                return None
            item.update(
                {
                    "x_low_path": x_low,
                    "proj_low_path": proj_low,
                    "proj_high_path": proj_high if os.path.isfile(proj_high) else None,
                    "available_dose_levels": [],
                }
            )
            return item

        x_files = _find_dose_files(case_dir, "x")
        proj_files = _find_dose_files(case_dir, "proj")
        available = sorted(set(x_files) & set(proj_files))
        if self.requested_dose_levels is not None:
            available = [dose for dose in self.requested_dose_levels if dose in available]
        if not available or not os.path.isfile(target_path):
            return None

        mumap_files = _find_dose_files(case_dir, "kem_mumap")
        support_files = _find_dose_files(case_dir, "kem_highdose_support")
        dose_entries: Dict[str, Dict[str, Optional[str]]] = {}
        for dose in available:
            dose_entries[dose] = {
                "x_path": x_files[dose]["path"],
                "x_filename": x_files[dose]["filename"],
                "proj_path": proj_files[dose]["path"],
                "proj_filename": proj_files[dose]["filename"],
                "dose_suffix": x_files[dose]["suffix"],
                "mumap_path": mumap_files.get(dose, {}).get("path"),
                "support_path": support_files.get(dose, {}).get("path"),
            }

        item.update(
            {
                "dose_entries": dose_entries,
                "available_dose_levels": available,
            }
        )
        return item

    def __len__(self) -> int:
        if self.dataset_format == "multidose" and self.dose_sampling == "expand":
            return len(self.expand_items)
        return len(self.case_items)

    def _resolve_case_and_dose(self, idx: int) -> Tuple[Dict[str, Any], Optional[str]]:
        if self.dataset_format == "multidose" and self.dose_sampling == "expand":
            case_index, dose_level = self.expand_items[idx]
            return self.case_items[case_index], dose_level
        item = self.case_items[idx]
        if self.dataset_format == "multidose":
            dose_level = random.choice(item["available_dose_levels"])
            return item, dose_level
        return item, None

    def _load_target_tensor(self, item: Dict[str, Any]) -> torch.Tensor:
        return _normalize_image(torch.from_numpy(np.load(item["target_path"])).float())

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item, dose_level = self._resolve_case_and_dose(idx)
        target = self._load_target_tensor(item)

        if item["dataset_format"] == "legacy":
            x_init_path = item["x_low_path"]
            projection_path = item["proj_low_path"]
            target_projection_path = item.get("proj_high_path") or projection_path
            target_projection_dose = None
            mumap_path = item["mumap_path"]
            support_target_path = item["support_highdose_path"] if os.path.isfile(item["support_highdose_path"]) else None
            dose_display = None
        else:
            dose_entry = item["dose_entries"][dose_level]
            target_dose = max(item["available_dose_levels"], key=_dose_sort_key)
            target_entry = item["dose_entries"][target_dose]
            x_init_path = dose_entry["x_path"]
            projection_path = dose_entry["proj_path"]
            target_projection_path = target_entry["proj_path"]
            target_projection_dose = target_dose
            mumap_path = dose_entry["mumap_path"] or item["mumap_path"]
            support_target_path = dose_entry["support_path"] or (
                item["support_highdose_path"] if os.path.isfile(item["support_highdose_path"]) else None
            )
            dose_display = dose_level

        x_init = _normalize_image(torch.from_numpy(np.load(x_init_path)).float())
        sample: Dict[str, Any] = {
            "patient_id": item["patient_id"],
            "case_dir": item["case_dir"],
            "dataset_format": item["dataset_format"],
            "dose_level": dose_display,
            "dose_levels_available": item["available_dose_levels"],
            "x_init_path": x_init_path,
            "projection_path": projection_path,
            "target_projection_path": target_projection_path,
            "target_projection_dose": target_projection_dose,
            "target_path": item["target_path"],
            "target_source": item["target_source"],
            "mumap_path": mumap_path,
            "support_target_path": support_target_path,
            "object_meta_path": item["object_meta_path"],
            "proj_meta_path": item["proj_meta_path"],
            "x_init": x_init.unsqueeze(0),
            "x_low": x_init.unsqueeze(0),
            "x_high": target.unsqueeze(0),
        }

        if self.use_mumap and mumap_path and os.path.isfile(mumap_path):
            mumap = _normalize_image(torch.from_numpy(np.load(mumap_path)).float())
            sample["mumap"] = mumap.unsqueeze(0)
            sample["x_in"] = torch.stack([x_init, mumap], dim=0)
        else:
            sample["x_in"] = x_init.unsqueeze(0)
        return sample

    def iter_prompt_scan_entries(self) -> Iterable[Dict[str, Any]]:
        """Yield projection metadata for count-prompt range estimation."""
        for item in self.case_items:
            if item["dataset_format"] == "legacy":
                yield {
                    "patient_id": item["patient_id"],
                    "case_dir": item["case_dir"],
                    "dataset_format": "legacy",
                    "dose_level": None,
                    "projection_path": item["proj_low_path"],
                }
                continue
            for dose_level in item["available_dose_levels"]:
                dose_entry = item["dose_entries"][dose_level]
                yield {
                    "patient_id": item["patient_id"],
                    "case_dir": item["case_dir"],
                    "dataset_format": "multidose",
                    "dose_level": dose_level,
                    "projection_path": dose_entry["proj_path"],
                }

    def get_case_item(self, idx: int) -> Dict[str, Any]:
        return self.case_items[idx]
