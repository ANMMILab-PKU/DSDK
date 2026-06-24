# Developer Quickstart

## Environment

Install dependencies from the repository root:

```bash
pip install -r requirements.txt
```

or create a conda environment:

```bash
conda env create -f environment.yml
conda activate ac225-spect-dsdk
```

PyTomography is required for reconstruction paths that use SPECT system matrices, OSEM, and KEM.

## Demo

Run the released Lu-177 demo:

```bash
python3 demo/run_dsdk_demo.py --device cpu
```

CUDA can be used when available:

```bash
python3 demo/run_dsdk_demo.py --device cuda
```

The public demo reads:

```text
sample_data/lu177_1e5/case_lu177_1e5/
```

and validates bundled demo results:

```text
demo/demo_results/lu177_1e5/recon.npy
demo/demo_results/lu177_1e5/x_low.npy
demo/demo_results/lu177_1e5/metrics.json
demo/demo_results/lu177_1e5/gt_osem_dsdk_overlay.png
```

Model weights are not included in the public Release Candidate. To run local
inference, provide an external checkpoint with `--checkpoint`.

## Lu-177 Evaluation Path

The released Lu-177 DSDK evaluation entry point is:

```bash
python3 dsdk/test_deep_kem_recon.py --help
```

Use this path with external Lu-177 data and private local checkpoints when reproducing full experiments.

## Ac-225 Inference Path

The released Ac-225 DSDK inference entry point is:

```bash
python3 dsdk/test_deep_kem_ac225.py --help
```

Ac-225 patient or phantom inference requires external DICOM projection and CT data. These private data are not included in the GitHub release.

The Ac-225 path supports the released DSDK/KEM flow and QSPECT crosstalk correction options exposed by the CLI.

## Baselines

Baseline code is organized under:

```text
baselines/dip/
baselines/ddip/
baselines/deepkernel/
baselines/scripts/
```

Run individual scripts with `--help` before using external data paths.

## Configuration

`config/config.example.yaml` documents the expected external path structure. Copy it outside the repository or adapt it for local paths when running private data.
