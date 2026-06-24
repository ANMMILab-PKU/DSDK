# Lu177 DSDK Demo V1

This demo presents one Lu177 `10^5` count case. The public repository ships sanitized demo data and demo visualization results, but it does not ship
model weights. It is intentionally limited to GT, OSEM, and DSDK.

## Contents

```text
sample_data/
  lu177_1e5/
    case_lu177_1e5/
      gt.npy
      x_dose1e+05.npy
      proj_dose1e+05.npy
      mumap.npy
      object_meta.pkl
      proj_meta.pkl
      meta.json

demo/
  demo_results/
    lu177_1e5/
      recon.npy
      x_low.npy
      metrics.json
      gt_osem_dsdk_overlay.png
  run_dsdk_demo.py
  visualize_lu177_demo.ipynb
```

## Inspect Public Demo Results

From the repository root:

```bash
python3 demo/run_dsdk_demo.py --device cpu
```

The default public demo result is:

```text
demo/demo_results/lu177_1e5/recon.npy
```

## Optional Local Inference

Model weights are not included in the public repository. To run inference
locally, provide your own non-public checkpoint with `--checkpoint`. The same
script will then regenerate `demo_results` from the demo data.

## Outputs

The public demo results contain exactly four files:

```text
demo/demo_results/lu177_1e5/
  recon.npy
  x_low.npy
  metrics.json
  gt_osem_dsdk_overlay.png
```

The overlay figure uses the Lu177 `mumap.npy` as a pseudo-CT background and
overlays GT, OSEM, and DSDK SPECT activity in axial, coronal, and sagittal
views.

The notebook remains available for inspection:

```text
demo/visualize_lu177_demo.ipynb
```

## Notes

- Demo V1 supports only Lu177, `10^5` count, DSDK.
- The original `buchong/` resources are not required for running the demo.
