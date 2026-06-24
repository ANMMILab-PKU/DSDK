from __future__ import annotations

import os
from typing import Dict, List, Optional

from torch.utils.data import Dataset

from baselines.common.utils.io import IQ_CASES, find_patient_dirs, load_iq_case, load_patient_case


class ReconstructionDataset(Dataset):
    """Unified dataset for patient and IQ phantom reconstruction."""

    def __init__(
        self,
        mode: str,
        data_root: Optional[str] = None,
        patient_ids: Optional[List[str]] = None,
        iq_cases: Optional[List[str]] = None,
    ) -> None:
        self.mode = mode
        self.data_root = data_root

        if self.mode == "patient":
            if not data_root:
                raise ValueError("data_root is required for patient mode")
            all_dirs = find_patient_dirs(data_root)
            if patient_ids is None:
                self.items = all_dirs
            else:
                id_set = set(patient_ids)
                self.items = [path for path in all_dirs if os.path.basename(path) in id_set]
            if not self.items:
                raise RuntimeError("No matching patients found in %s" % data_root)
        elif self.mode == "iq":
            available = [case["name"] for case in IQ_CASES]
            if iq_cases is None:
                self.items = available
            else:
                wanted = set(iq_cases)
                self.items = [name for name in available if name in wanted]
            if not self.items:
                raise RuntimeError("No matching IQ cases found. Available: %s" % ", ".join(available))
        else:
            raise ValueError("Unsupported mode: %s" % mode)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, object]:
        if self.mode == "patient":
            patient_dir = self.items[index]
            case = load_patient_case(patient_dir)
            patient_id = os.path.basename(patient_dir)
            case["patient_id"] = patient_id
            return case

        case_name = self.items[index]
        case = load_iq_case(case_name)
        case["patient_id"] = case["case_name"]
        return case
