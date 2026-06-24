# DSDK

This repository contains the public release code for **Deep Support-Driven Kernel Reconstruction (DSDK)** and the associated baselines used in the manuscript.

The release includes method code, a small Lu177 simulation demo, and bundled demo results for inspection. Clinical Ac225 data and model weights are not included.

## Methods Included

- **DSDK**
- **Deep Kernel**
- **DDIP**
- **DIP**

## Repository Structure

```text
dsdk/                 DSDK method code
baselines/            DIP, DDIP, and Deep Kernel baselines
demo/                 Lu177 demo runner, visualization, and demo_results
sample_data/          Lu177 simulation demo data
docs/                 Setup notes and paper-to-code mapping
config/               Example local configuration
requirements.txt      Python dependencies
environment.yml       Conda environment file
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the public demo:

```bash
python3 demo/run_dsdk_demo.py --device cpu
```

The demo uses:

```text
sample_data/lu177_1e5/case_lu177_1e5/
demo/demo_results/lu177_1e5/
```

More details are in [`demo/README.md`](demo/README.md).

## Data Availability

This public release does **not** include:

- clinical Ac225 patient data
- Ac225 IQ data
- PET data
- model weights or checkpoints
- parameter sweeps
- ablation records
- full training outputs

The included Lu177 simulation demo is intended for lightweight repository inspection and demo visualization.

## Documentation

- [`docs/developer_quickstart.md`](docs/developer_quickstart.md)

## Citation

Manuscript under review.

If you use this code, please cite the manuscript once the final citation is available.

## License

Please see the repository license file when published.
