#!/usr/bin/env python3
"""Run or inspect the Lu177 10^5-count DSDK demo.

The public release ships demo data and demo results, but not model weights. When
an external checkpoint is supplied, this wrapper reuses the existing DSDK Lu177
inference entry point without modifying the main code path. Without a
checkpoint, it validates the bundled demo results for display.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from visualization import create_demo_outputs


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE_DIR = REPO_ROOT / "sample_data" / "lu177_1e5" / "case_lu177_1e5"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "demo" / "demo_results" / "lu177_1e5"
DEMO_RESULT_FILES = ("recon.npy", "x_low.npy", "metrics.json", "gt_osem_dsdk_overlay.png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run or inspect the Lu177 10^5-count DSDK demo case.")
    parser.add_argument("--data-root", default=str(DEFAULT_CASE_DIR), help="Demo case directory or parent data root.")
    parser.add_argument(
        "--checkpoint",
        default="",
        help="Optional external DSDK checkpoint path. Public Release Candidate does not bundle weights.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for demo results.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Device preference.")
    parser.add_argument("--dose-level", default="1e5", help="Dose level to run. Demo V1 supports 1e5.")
    parser.add_argument("--kem-iters", type=int, default=5, help="KEM iterations passed to DSDK inference.")
    parser.add_argument("--kem-subsets", type=int, default=4, help="KEM subsets passed to DSDK inference.")
    return parser


def validate_existing_demo_results(output_dir: Path) -> None:
    missing = [name for name in DEMO_RESULT_FILES if not (output_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "No checkpoint was supplied, and bundled demo results are incomplete. "
            f"Missing under {output_dir}: {', '.join(missing)}. "
            "Provide --checkpoint with a local, non-public weight file to run inference."
        )


def resolve_case_dir(path: Path) -> Path:
    if (path / "gt.npy").is_file() and (path / "proj_dose1e+05.npy").is_file():
        return path

    candidate = path / "case_lu177_1e5"
    if (candidate / "gt.npy").is_file() and (candidate / "proj_dose1e+05.npy").is_file():
        return candidate

    raise FileNotFoundError(
        "Could not find the Lu177 demo case. Expected either a case directory "
        "containing gt.npy/proj_dose1e+05.npy or a parent containing case_lu177_1e5/."
    )


def create_runtime_data_root(case_dir: Path, tmp_dir: Path) -> Path:
    """Expose the release case under a temporary pat* name expected by DSDK."""
    runtime_root = tmp_dir / "sample_data"
    runtime_root.mkdir(parents=True, exist_ok=True)
    runtime_case = runtime_root / "pat_demo"

    try:
        runtime_case.symlink_to(case_dir, target_is_directory=True)
    except OSError:
        shutil.copytree(case_dir, runtime_case)

    return runtime_root


def run_existing_inference(args: argparse.Namespace, runtime_root: Path, raw_output_dir: Path) -> None:
    command = [
        sys.executable,
        str(REPO_ROOT / "dsdk" / "test_deep_kem_recon.py"),
        "--data-root",
        str(runtime_root),
        "--case-id",
        "pat_demo",
        "--dataset-format",
        "multidose",
        "--dose-level",
        args.dose_level,
        "--checkpoint",
        str(Path(args.checkpoint).resolve()),
        "--output-dir",
        str(raw_output_dir),
        "--support-mode",
        "initial_only",
        "--use-prompts",
        "false",
        "--prompt-mode",
        "none",
        "--tta-mode",
        "none",
        "--kem-iters",
        str(args.kem_iters),
        "--kem-subsets",
        str(args.kem_subsets),
    ]

    env = os.environ.copy()
    python_paths = [str(REPO_ROOT), str(REPO_ROOT / "dsdk")]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    mpl_config_dir = raw_output_dir / "_mplconfig"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    subprocess.run(command, cwd=str(REPO_ROOT), env=env, check=True)


def reset_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def publish_demo_outputs(raw_output_dir: Path, output_dir: Path, case_dir: Path) -> Path:
    matches = sorted(raw_output_dir.glob("pat_demo*/recon.npy"))
    if not matches:
        raise FileNotFoundError(f"DSDK inference finished but no recon.npy was found under {raw_output_dir}")

    reset_output_dir(output_dir)
    final_recon = output_dir / "recon.npy"
    shutil.copy2(matches[0], final_recon)

    raw_case_dir = matches[0].parent
    raw_x_low = raw_case_dir / "x_low.npy"
    raw_metrics = raw_case_dir / "metrics.json"
    create_demo_outputs(
        case_dir=case_dir,
        recon_path=final_recon,
        x_low_path=raw_x_low,
        raw_metrics_path=raw_metrics,
        output_dir=output_dir,
    )

    return final_recon


def main() -> None:
    args = build_parser().parse_args()

    if args.dose_level not in {"1e5", "1e+05", "100000", "100000.0"}:
        raise ValueError("Demo V1 only supports the Lu177 10^5 count case.")

    case_dir = resolve_case_dir(Path(args.data_root).expanduser().resolve())
    output_dir = Path(args.output_dir).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None

    if checkpoint is None:
        validate_existing_demo_results(output_dir)
        print("[INFO] No checkpoint supplied. Public release mode: using bundled demo_results.")
        print(f"[DONE] Demo reconstruction: {output_dir / 'recon.npy'}")
        print(f"[DONE] Demo overlay: {output_dir / 'gt_osem_dsdk_overlay.png'}")
        return

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    with tempfile.TemporaryDirectory(prefix="dsdk_demo_") as tmp:
        tmp_dir = Path(tmp)
        runtime_root = create_runtime_data_root(case_dir, tmp_dir)
        raw_output_dir = tmp_dir / "raw_outputs"
        run_existing_inference(args, runtime_root, raw_output_dir)
        final_recon = publish_demo_outputs(raw_output_dir, output_dir, case_dir)

    print(f"[DONE] Wrote demo reconstruction: {final_recon}")
    print(f"[DONE] Wrote demo overlay: {output_dir / 'gt_osem_dsdk_overlay.png'}")


if __name__ == "__main__":
    main()
