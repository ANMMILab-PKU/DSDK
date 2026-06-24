from __future__ import annotations

import os
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

from baselines.dip.networks import UNetCustom
from baselines.common.utils.prior import build_ct_prior_in_spect_space
from baselines.common.utils.projector import build_windowed_system_matrix


class DIPReconSPECT:
    """PyTomography-style DIP prior reconstruction for SPECT."""

    def __init__(
        self,
        network: Optional[torch.nn.Module] = None,
        rho: float = 0.1,
        n_x_inner: int = 5,
        n_theta_inner: int = 20,
        x_lr: float = 1e-2,
        theta_lr: float = 1e-3,
        eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.network = network if network is not None else UNetCustom()
        self.network = self.network.to(self.device)

        self.rho = float(rho)
        self.n_x_inner = int(n_x_inner)
        self.n_theta_inner = int(n_theta_inner)
        self.x_lr = float(x_lr)
        self.theta_lr = float(theta_lr)
        self.eps = float(eps)

    def _poisson_nll(self, prediction: torch.Tensor, measurement: torch.Tensor) -> torch.Tensor:
        pred = prediction.clamp_min(self.eps)
        y = measurement.clamp_min(0.0)
        return (pred - y * torch.log(pred)).mean()

    def _initialize_x(
        self,
        system_matrix,
        y: torch.Tensor,
        scatter: torch.Tensor,
        mode: str,
        init_iters: int,
    ) -> torch.Tensor:
        if mode == "zeros":
            return torch.zeros(system_matrix.object_meta.shape, dtype=y.dtype, device=y.device)

        x = system_matrix._get_object_initial(device=y.device).to(dtype=y.dtype)
        if mode != "osem":
            raise ValueError("init_mode must be 'osem' or 'zeros'")

        norm = system_matrix.backward(torch.ones_like(y)).clamp_min(self.eps)
        for _ in range(max(0, init_iters)):
            pred = (system_matrix.forward(x) + scatter).clamp_min(self.eps)
            ratio = y / pred
            x = x * system_matrix.backward(ratio) / norm
            x = x.clamp_min(0.0)
        return x

    def _x_step(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        system_matrix,
        y: torch.Tensor,
        scatter: torch.Tensor,
    ) -> torch.Tensor:
        x_new = x
        for _ in range(self.n_x_inner):
            pred = (system_matrix.forward(x_new) + scatter).clamp_min(self.eps)
            grad_poisson = system_matrix.backward(1.0 - y / pred)
            grad_quadratic = self.rho * (x_new - v)
            grad = grad_poisson + grad_quadratic
            x_new = (x_new - self.x_lr * grad).clamp_min(0.0)
        return x_new

    def _theta_step(self, z: torch.Tensor, x_target: torch.Tensor) -> float:
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.theta_lr)
        self.network.train()

        last_loss = 0.0
        target = x_target.detach()
        for _ in range(self.n_theta_inner):
            optimizer.zero_grad(set_to_none=True)
            v = F.softplus(self.network(z)).squeeze(0).squeeze(0)
            loss = F.mse_loss(v, target)
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())
        return last_loss

    def _resolve_case_paths(self, case: Optional[Dict[str, object]], patient_dir: Optional[str]):
        if case is not None:
            case_id = str(case["case_name"])
            return case_id, str(case["proj_path"]), str(case["ct_dir"]), case.get("pet_path"), str(case["case_dir"])

        if patient_dir is None:
            raise ValueError("Either case or patient_dir must be provided")

        proj_path = os.path.join(patient_dir, "tomo", "1d", "proj", "proj.dcm")
        ct_dir = os.path.join(patient_dir, "tomo", "1d", "ct_ac")
        pet_path = os.path.join(patient_dir, "pre_reg", "pre_pet2tomo_reg.nii.gz")
        case_id = os.path.basename(os.path.normpath(patient_dir))
        return case_id, proj_path, ct_dir, pet_path, patient_dir

    def _load_support_input(
        self,
        case: Optional[Dict[str, object]],
        proj_path: str,
        physics,
        body_threshold: float,
    ) -> torch.Tensor:
        pet_path = case.get("pet_path") if case is not None else None
        if pet_path and os.path.isfile(str(pet_path)):
            return load_pet_support(
                str(pet_path),
                proj_path,
                physics["files_ct"],
                physics["amap"],
                body_threshold,
            ).float()

        if case is not None and case.get("ct") is not None:
            return build_ct_prior_in_spect_space(case, projector=physics).float()

        if case is not None and case.get("mumap") is not None:
            return _normalize_support_from_volume(case["mumap"], physics["amap"], body_threshold).float()

        raise FileNotFoundError("No supported prior found for DIP input")

    def run(
        self,
        patient_dir: Optional[str] = None,
        case: Optional[Dict[str, object]] = None,
        physics: Optional[Dict[str, object]] = None,
        prior_image: Optional[torch.Tensor] = None,
        window: str = "78+218+440",
        collimator_name: str = "SY-HE",
        num_iters: int = 100,
        body_threshold: float = 0.01,
        init_mode: str = "osem",
        init_iters: int = 3,
        save_every: int = 0,
        output_dir: Optional[str] = None,
    ) -> Dict[str, object]:
        case_id, proj_path, ct_dir, _, case_dir = self._resolve_case_paths(case=case, patient_dir=patient_dir)

        if not os.path.isfile(proj_path):
            raise FileNotFoundError("Missing projection DICOM for physics model: %s" % proj_path)
        if not os.path.isdir(ct_dir):
            raise FileNotFoundError("Missing CT DICOM folder for physics model: %s" % ct_dir)

        if physics is None:
            physics = build_windowed_system_matrix(
                proj_path=proj_path,
                ct_dir=ct_dir,
                window_mode=window,
                collimator_name=collimator_name,
            )

        y = physics["photo"].float().to(self.device)
        scatter = physics["scatter"].float().to(self.device)
        if prior_image is None:
            raise ValueError("prior_image must be provided")
        support = torch.as_tensor(prior_image, dtype=torch.float32, device=self.device)
        z = support.unsqueeze(0).unsqueeze(0)

        x = self._initialize_x(
            system_matrix=physics["system_matrix"],
            y=y,
            scatter=scatter,
            mode=init_mode,
            init_iters=init_iters,
        )

        with torch.no_grad():
            v = F.softplus(self.network(z)).squeeze(0).squeeze(0)

        history_poisson: List[float] = []
        history_quadratic: List[float] = []
        history_total: List[float] = []
        history_theta: List[float] = []
        snapshots: List[np.ndarray] = []

        for outer_iter in range(num_iters):
            x = self._x_step(
                x=x,
                v=v.detach(),
                system_matrix=physics["system_matrix"],
                y=y,
                scatter=scatter,
            )

            theta_loss = self._theta_step(z=z, x_target=x)

            with torch.no_grad():
                v = F.softplus(self.network(z)).squeeze(0).squeeze(0)
                pred = physics["system_matrix"].forward(x) + scatter
                poisson = self._poisson_nll(pred, y)
                quadratic = 0.5 * self.rho * torch.mean((x - v) ** 2)
                total = poisson + quadratic

            history_poisson.append(float(poisson.item()))
            history_quadratic.append(float(quadratic.item()))
            history_total.append(float(total.item()))
            history_theta.append(float(theta_loss))

            if save_every > 0 and ((outer_iter + 1) % save_every == 0):
                snapshots.append(x.detach().cpu().numpy())

        save_dir = output_dir or case_dir
        os.makedirs(save_dir, exist_ok=True)

        recon_path = os.path.join(save_dir, "%s_diprecon_x_%s.npy" % (case_id, window))
        history_path = os.path.join(save_dir, "%s_diprecon_history_%s.npz" % (case_id, window))
        snapshots_path = None

        np.save(recon_path, x.detach().cpu().numpy())
        np.savez(
            history_path,
            poisson=np.asarray(history_poisson, dtype=np.float32),
            quadratic=np.asarray(history_quadratic, dtype=np.float32),
            total=np.asarray(history_total, dtype=np.float32),
            theta_mse=np.asarray(history_theta, dtype=np.float32),
        )

        if snapshots:
            snapshots_path = os.path.join(save_dir, "%s_diprecon_snapshots_%s.npy" % (case_id, window))
            np.save(snapshots_path, np.stack(snapshots, axis=0))

        return {
            "patient_id": case_id,
            "window": window,
            "recon_path": recon_path,
            "history_path": history_path,
            "snapshots_path": snapshots_path,
            "num_iters": num_iters,
            "rho": self.rho,
        }


class DIPSPECTReconstructor(DIPReconSPECT):
    """Backward-compatible alias."""
