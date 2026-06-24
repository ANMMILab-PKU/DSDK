"""Projection-approximate QSPECT crosstalk correction for Ac225 windows."""

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from deep_kem_experiment import (
    AC225_WINDOW_CHOICES,
    build_windowed_ac225_system,
    clamp_nonnegative,
    ensure_dir,
    run_kem_reconstruction,
    run_osem_initialization,
    write_json,
)


def proj_blur(p: torch.Tensor, ksize: int = 7) -> torch.Tensor:
    """Light projection-domain box blur applied independently per view/window."""
    if int(ksize) <= 1:
        return p
    if p.ndim == 3:
        p4 = p.unsqueeze(1)
        kernel = torch.ones((1, 1, int(ksize), int(ksize)), device=p.device, dtype=p.dtype) / float(ksize * ksize)
        return F.conv2d(p4, kernel, padding=int(ksize) // 2).squeeze(1)
    if p.ndim == 4:
        return torch.stack([proj_blur(p_i, ksize=ksize) for p_i in p], dim=0)
    raise ValueError(f"Projection tensor must be [views,H,W] or [W,views,H,W], got {tuple(p.shape)}")


def estimate_scatter_essc(photopeaks: Sequence[torch.Tensor], sigma_blur: float = 1.5, alpha_values: Optional[Sequence[float]] = None) -> List[torch.Tensor]:
    """Estimate a conservative ESSE-like scatter term from blurred photopeaks."""
    ksize = max(3, int(round(6.0 * float(sigma_blur))) | 1)
    outputs = []
    for index, photo in enumerate(photopeaks):
        alpha = float(alpha_values[index]) if alpha_values is not None else 0.10
        outputs.append(alpha * proj_blur(photo, ksize=ksize))
    return outputs


def default_alpha(window_names: Sequence[str]) -> Dict[Tuple[str, str], float]:
    """Small, conservative directed crosstalk coefficients."""
    defaults = {
        ("218", "440"): 0.07,
        ("440", "218"): 0.09,
        ("78", "218"): 0.12,
        ("218", "78"): 0.10,
        ("78", "440"): 0.08,
        ("440", "78"): 0.05,
    }
    return {
        (w, wp): float(defaults.get((w, wp), 0.08))
        for w in window_names
        for wp in window_names
        if w != wp
    }


@torch.no_grad()
def calibrate_alpha(
    alpha: Dict[Tuple[str, str], float],
    systems: Dict[str, Any],
    recons: Dict[str, torch.Tensor],
    photopeaks: Dict[str, torch.Tensor],
    esse_additive: Optional[Dict[str, torch.Tensor]] = None,
    blur_ksize: int = 7,
    max_alpha: float = 0.5,
) -> Dict[Tuple[str, str], float]:
    """Least-squares alpha calibration in projection space."""
    updated = dict(alpha)
    for w, system_w in systems.items():
        residual = photopeaks[w] - system_w.forward(recons[w])
        if esse_additive is not None and w in esse_additive:
            residual = residual - esse_additive[w]
        for wp, system_wp in systems.items():
            if wp == w:
                continue
            basis = proj_blur(system_wp.forward(recons[wp]), ksize=blur_ksize)
            num = torch.sum(residual * basis)
            den = torch.sum(basis * basis) + 1e-6
            updated[(w, wp)] = float(torch.clamp(num / den, min=0.0, max=float(max_alpha)).detach().cpu().item())
    return updated


def parse_float_list(value: str, default: Sequence[float]) -> List[float]:
    if value is None or str(value).strip() == "":
        return [float(v) for v in default]
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_alpha_init(value: Optional[str], window_names: Sequence[str]) -> Optional[Dict[Tuple[str, str], float]]:
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip()
    try:
        raw = json.loads(text)
        parsed: Dict[Tuple[str, str], float] = {}
        for key, alpha_value in raw.items():
            if isinstance(key, str) and "<-" in key:
                w, wp = [part.strip() for part in key.split("<-", 1)]
            elif isinstance(key, str) and "," in key:
                w, wp = [part.strip() for part in key.split(",", 1)]
            else:
                continue
            parsed[(w, wp)] = float(alpha_value)
        return parsed
    except Exception:
        vals = parse_float_list(text, [])
        pairs = [(w, wp) for w in window_names for wp in window_names if w != wp]
        return {pair: float(vals[i]) for i, pair in enumerate(pairs[: len(vals)])}


def alpha_to_jsonable(alpha: Dict[Tuple[str, str], float]) -> Dict[str, float]:
    return {f"{w}<-{wp}": float(value) for (w, wp), value in alpha.items()}


def _wanted_windows(window: str) -> List[str]:
    if window == "218+440":
        return ["218", "440"]
    if window == "78+218+440":
        return ["78", "218", "440"]
    if window in {"218", "440"}:
        return ["218", "440"]
    if window == "78":
        return ["78"]
    return list(AC225_WINDOW_CHOICES.get(window, [window]))


def run_qspect_projection_approx(
    case: Dict[str, Any],
    selected_window: str,
    collimator_name: str,
    support_full: torch.Tensor,
    kem_params: Dict[str, Any],
    device: str,
    osem_iters: int = 5,
    osem_subsets: int = 4,
    outer_iters: int = 3,
    inner_iters: int = 3,
    alpha_init: Optional[str] = None,
    alpha_calibrate: bool = True,
    blur_ksize: int = 7,
    esse: bool = True,
    esse_sigma: float = 1.5,
    esse_alpha: float = 0.10,
    fuse: bool = True,
    fuse_weights: str = "1.0,1.0",
) -> Dict[str, Any]:
    """Estimate additive crosstalk terms and per-window corrected reconstructions."""
    window_names = _wanted_windows(selected_window)
    if len(window_names) < 2:
        return {
            "enabled": False,
            "used_baseline": True,
            "fallback_reason": f"QSPECT needs paired windows; selected_window={selected_window}",
            "additive_selected": None,
            "trace": [],
            "alpha": {},
            "recons": {},
            "fused": None,
        }

    try:
        projectors = {
            w: build_windowed_ac225_system(
                proj_path=case["proj_path"],
                ct_dir=case["ct_dir"],
                window_mode=w,
                collimator_name=collimator_name,
            )
            for w in window_names
        }
    except Exception as exc:
        return {
            "enabled": False,
            "used_baseline": True,
            "fallback_reason": f"failed_to_build_paired_window_systems: {exc}",
            "additive_selected": None,
            "trace": [],
            "alpha": {},
            "recons": {},
            "fused": None,
        }

    systems = {w: projectors[w]["system_matrix"] for w in window_names}
    photos = {w: projectors[w]["photo"].float().to(device) for w in window_names}
    scatters = {w: projectors[w]["scatter"].float().to(device) for w in window_names}
    esse_terms = {}
    if esse:
        esse_list = estimate_scatter_essc(
            [photos[w] for w in window_names],
            sigma_blur=esse_sigma,
            alpha_values=[float(esse_alpha)] * len(window_names),
        )
        esse_terms = {w: esse_list[i] for i, w in enumerate(window_names)}

    alpha = default_alpha(window_names)
    parsed_alpha = parse_alpha_init(alpha_init, window_names)
    if parsed_alpha:
        alpha.update(parsed_alpha)

    recons = {
        w: run_kem_reconstruction(
            systems[w],
            photos[w],
            support_full,
            dict(kem_params, n_iters=max(1, int(inner_iters))),
            device,
            scatter=scatters[w],
        ).detach()
        for w in window_names
    }

    additive_terms = {w: torch.zeros_like(photos[w]) for w in window_names}
    trace: List[Dict[str, Any]] = []
    for outer in range(max(1, int(outer_iters))):
        prev = {w: recons[w].detach().clone() for w in window_names}
        for w in window_names:
            additive = torch.zeros_like(photos[w])
            if esse and w in esse_terms:
                additive = additive + esse_terms[w]
            for wp in window_names:
                if wp == w:
                    continue
                additive = additive + float(alpha[(w, wp)]) * proj_blur(systems[wp].forward(recons[wp]), ksize=blur_ksize)
            additive_terms[w] = torch.clamp(additive, min=0.0).detach()
            recons[w] = run_kem_reconstruction(
                systems[w],
                photos[w],
                support_full,
                dict(kem_params, n_iters=max(1, int(inner_iters))),
                device,
                scatter=scatters[w] + additive_terms[w],
            ).detach()
            recons[w] = clamp_nonnegative(recons[w])
        if alpha_calibrate:
            alpha = calibrate_alpha(alpha, systems, recons, photos, esse_terms if esse else None, blur_ksize=blur_ksize)
        mean_change = float(
            np.mean([
                torch.mean(torch.abs(recons[w] - prev[w])).detach().cpu().item()
                for w in window_names
            ])
        )
        trace.append(
            {
                "outer_iter": int(outer),
                "mean_abs_recon_change": mean_change,
                "alpha": alpha_to_jsonable(alpha),
                "additive_counts": {w: float(torch.sum(additive_terms[w]).detach().cpu().item()) for w in window_names},
            }
        )

    weights = parse_float_list(fuse_weights, [1.0] * len(window_names))
    if len(weights) < len(window_names):
        weights.extend([weights[-1] if weights else 1.0] * (len(window_names) - len(weights)))
    weights_t = torch.tensor(weights[: len(window_names)], device=device, dtype=support_full.dtype)
    weights_t = weights_t / (weights_t.sum() + 1e-12)
    fused = torch.stack([recons[w] for w in window_names], dim=0)
    fused = torch.sum(fused * weights_t.view(len(window_names), 1, 1, 1), dim=0) if fuse else None

    if selected_window in {"218", "440", "78"}:
        additive_selected = additive_terms.get(selected_window)
    elif selected_window in {"218+440", "78+218+440"}:
        additive_selected = torch.stack([additive_terms[w] for w in AC225_WINDOW_CHOICES[selected_window]], dim=0)
    else:
        additive_selected = None

    return {
        "enabled": True,
        "used_baseline": False,
        "fallback_reason": None,
        "joint_mode": "precorrect",
        "additive_selected": additive_selected,
        "trace": trace,
        "alpha": alpha,
        "recons": recons,
        "fused": fused,
        "additive_terms": additive_terms,
        "window_names": window_names,
    }


def run_qspect_joint_self_consistent(
    case: Dict[str, Any],
    selected_window: str,
    collimator_name: str,
    joint_system_matrix: Any,
    joint_projection: torch.Tensor,
    joint_scatter: torch.Tensor,
    support_full: torch.Tensor,
    kem_params: Dict[str, Any],
    device: str,
    outer_iters: int = 3,
    inner_iters: int = 3,
    alpha_init: Optional[str] = None,
    alpha_calibrate: bool = True,
    blur_ksize: int = 7,
    esse: bool = True,
    esse_sigma: float = 1.5,
    esse_alpha: float = 0.10,
    fuse: bool = True,
    fuse_weights: str = "1.0,1.0",
) -> Dict[str, Any]:
    """Self-consistent QSPECT additive updates around the original joint DSDK/KEM model."""
    if selected_window not in {"218+440", "78+218+440"}:
        return {
            "enabled": False,
            "used_baseline": True,
            "fallback_reason": f"self_consistent joint mode requires a multi-window selection; got {selected_window}",
            "joint_mode": "self_consistent",
            "additive_selected": None,
            "trace": [],
            "alpha": {},
            "recons": {},
            "fused": None,
        }

    window_names = list(AC225_WINDOW_CHOICES[selected_window])
    try:
        projectors = {
            w: build_windowed_ac225_system(
                proj_path=case["proj_path"],
                ct_dir=case["ct_dir"],
                window_mode=w,
                collimator_name=collimator_name,
            )
            for w in window_names
        }
    except Exception as exc:
        return {
            "enabled": False,
            "used_baseline": True,
            "fallback_reason": f"failed_to_build_paired_window_systems: {exc}",
            "joint_mode": "self_consistent",
            "additive_selected": None,
            "trace": [],
            "alpha": {},
            "recons": {},
            "fused": None,
        }

    systems = {w: projectors[w]["system_matrix"] for w in window_names}
    photos = {w: projectors[w]["photo"].float().to(device) for w in window_names}
    esse_terms = {}
    if esse:
        esse_list = estimate_scatter_essc(
            [photos[w] for w in window_names],
            sigma_blur=esse_sigma,
            alpha_values=[float(esse_alpha)] * len(window_names),
        )
        esse_terms = {w: esse_list[i] for i, w in enumerate(window_names)}

    alpha = default_alpha(window_names)
    parsed_alpha = parse_alpha_init(alpha_init, window_names)
    if parsed_alpha:
        alpha.update(parsed_alpha)

    inner_kem_params = dict(kem_params)
    inner_kem_params["n_iters"] = max(1, int(inner_iters))
    f_joint = run_kem_reconstruction(
        joint_system_matrix,
        joint_projection,
        support_full,
        inner_kem_params,
        device,
        scatter=joint_scatter,
    ).detach()

    additive_terms = {w: torch.zeros_like(photos[w]) for w in window_names}
    trace: List[Dict[str, Any]] = []
    additive_stack = torch.zeros_like(joint_scatter)

    for outer in range(max(1, int(outer_iters))):
        prev = f_joint.detach().clone()
        for w in window_names:
            additive = torch.zeros_like(photos[w])
            if esse and w in esse_terms:
                additive = additive + esse_terms[w]
            for wp in window_names:
                if wp == w:
                    continue
                additive = additive + float(alpha[(w, wp)]) * proj_blur(systems[wp].forward(f_joint), ksize=blur_ksize)
            additive_terms[w] = torch.clamp(additive, min=0.0).detach()

        additive_stack = torch.stack([additive_terms[w] for w in window_names], dim=0)
        f_joint = run_kem_reconstruction(
            joint_system_matrix,
            joint_projection,
            support_full,
            inner_kem_params,
            device,
            scatter=joint_scatter + additive_stack.to(device=joint_scatter.device, dtype=joint_scatter.dtype),
        ).detach()
        f_joint = clamp_nonnegative(f_joint)

        if alpha_calibrate:
            shared_recons = {w: f_joint for w in window_names}
            alpha = calibrate_alpha(
                alpha,
                systems,
                shared_recons,
                photos,
                esse_terms if esse else None,
                blur_ksize=blur_ksize,
            )

        mean_change = float(torch.mean(torch.abs(f_joint - prev)).detach().cpu().item())
        pred_counts = {}
        for w in window_names:
            pred_counts[w] = float(torch.sum(systems[w].forward(f_joint)).detach().cpu().item())
        trace.append(
            {
                "outer_iter": int(outer),
                "mean_abs_joint_recon_change": mean_change,
                "alpha": alpha_to_jsonable(alpha),
                "additive_counts": {w: float(torch.sum(additive_terms[w]).detach().cpu().item()) for w in window_names},
                "joint_forward_counts": pred_counts,
            }
        )

    weights = parse_float_list(fuse_weights, [1.0] * len(window_names))
    if len(weights) < len(window_names):
        weights.extend([weights[-1] if weights else 1.0] * (len(window_names) - len(weights)))
    weights_t = torch.tensor(weights[: len(window_names)], device=device, dtype=support_full.dtype)
    weights_t = weights_t / (weights_t.sum() + 1e-12)
    fused = torch.sum(torch.stack([f_joint for _ in window_names], dim=0) * weights_t.view(len(window_names), 1, 1, 1), dim=0) if fuse else None

    return {
        "enabled": True,
        "used_baseline": False,
        "fallback_reason": None,
        "joint_mode": "self_consistent",
        "additive_selected": additive_stack,
        "trace": trace,
        "alpha": alpha,
        "recons": {"joint": f_joint},
        "fused": fused,
        "joint_recon": f_joint,
        "additive_terms": additive_terms,
        "window_names": window_names,
    }


def save_qspect_outputs(output_dir: str, result: Dict[str, Any], selected_window: str) -> None:
    ensure_dir(output_dir)
    for w, recon in result.get("recons", {}).items():
        if str(w) == "joint":
            np.save(os.path.join(output_dir, "recon_joint_qspect.npy"), recon.detach().cpu().numpy())
        else:
            np.save(os.path.join(output_dir, f"recon_w{w}.npy"), recon.detach().cpu().numpy())
    for w, additive in result.get("additive_terms", {}).items():
        np.save(os.path.join(output_dir, f"crosstalk_additive_w{w}.npy"), additive.detach().cpu().numpy())
    fused = result.get("fused")
    if fused is not None:
        np.save(os.path.join(output_dir, "recon_fused.npy"), fused.detach().cpu().numpy())
    joint_recon = result.get("joint_recon")
    if joint_recon is not None:
        np.save(os.path.join(output_dir, "recon_joint_qspect.npy"), joint_recon.detach().cpu().numpy())
    write_json(os.path.join(output_dir, "alpha_qspect.json"), alpha_to_jsonable(result.get("alpha", {})))
    write_json(
        os.path.join(output_dir, "qspect_trace.json"),
        {
            "enabled": bool(result.get("enabled", False)),
            "used_baseline": bool(result.get("used_baseline", True)),
            "fallback_reason": result.get("fallback_reason"),
            "joint_mode": result.get("joint_mode"),
            "selected_window": selected_window,
            "trace": result.get("trace", []),
        },
    )
