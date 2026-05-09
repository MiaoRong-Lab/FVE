# FVE for Dynamic Streaming Constrained Multiobjective Optimization

This repository contains the public code and data release for:

> Chi Zhang, Miao Rong, Shengxiang Yang, Quanke Pan, and Chen Peng, "Dynamic Multi-objective Optimization for Integrated Coal Mine Energy Systems With Streaming Constraints," IEEE Transactions on Industrial Informatics, 22(4):3319-3329, 2026. DOI: 10.1109/TII.2025.3648713.

The paper proposes **FVE**, a federated learning variational autoencoder evolutionary algorithm for dynamic streaming constrained multiobjective optimization problems. In FVE, active constraints are modeled as federated clients, local VAEs learn constraint-specific feasible subspaces, FedAvg fuses the local models, and the generated population is refined by a dynamic evolutionary optimizer.

## Repository Layout

```text
.
|-- main_vae_fed.py                 # Clean runnable FVE/VAFL demo entry point
|-- DCNSGA_II_A.py                  # Baseline script
|-- DCNSGA_II_B.py                  # Baseline script
|-- DMOEA.py                        # Baseline script
|-- mEDCMOA.py                      # Baseline script
|-- PWDCMO.py                       # Baseline script
|-- TDCEA.py                        # Baseline script
|-- Metric.py                       # Metric calculation utility
|-- pf_picture.py                   # Pareto front plotting utility
|-- initialize_population_picture.py# Initial population plotting utility
|-- data_all/                       # Public benchmark/result arrays used for analysis
|-- DATA/                           # ICMES balance data used by the study
|-- Metrics/                        # Published metric CSV snapshots
|-- models/                         # VAE and FedAvg components
|-- utils/                          # Objectives, constraints, sorting, sampling, operators
`-- experiments/
    `-- original_main_vae_fed.txt   # Original experimental script kept for traceability
```

Generated files are written under `outputs/`, which is ignored by Git.

## Installation

Use Python 3.10 or 3.11 for the TensorFlow 2.15 dependency.

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`.

## Quick Start

Run the cleaned FVE VAFL demo on the DCP8 streaming-constraint benchmark:

```bash
python main_vae_fed.py --epochs 1 --population-size 200 --sample-number 1000
```

The demo writes:

```text
outputs/FVE/weight/
outputs/FVE/initialization_pop/
outputs/FVE/front_solu/
outputs/FVE/compromise_solu/
outputs/FVE/summary.csv
```

This entry point is intended as a reproducible public starting point. The original full experimental scripts are also retained, but they follow the paper-development workflow where a problem and time schedule are selected inside each script.

## Plotting and Metrics

Plot saved Pareto front snapshots from `data_all`:

```bash
python pf_picture.py --problem DCP6 --time-steps 0,0.05,0.1
```

Plot initial population snapshots:

```bash
python initialize_population_picture.py --problem DCP8 --time-steps 0,1,2
```

Compute indicator CSV files for one algorithm/problem pair:

```bash
python Metric.py --algorithm FVE --problem DCP8
python Metric.py --algorithm PWDCMO --problem DCP8
```

## Data Notes

`data_all/` contains public `.npy` arrays for FVE and the compared methods used by the plotting and metric utilities. The original release package also contained IDE files, MNIST data, local caches, manuscript sources, and many generated figures; those have been removed from this GitHub-ready release.

## Citation

```bibtex
@article{zhang2026fve,
  title   = {Dynamic Multi-objective Optimization for Integrated Coal Mine Energy Systems With Streaming Constraints},
  author  = {Zhang, Chi and Rong, Miao and Yang, Shengxiang and Pan, Quanke and Peng, Chen},
  journal = {IEEE Transactions on Industrial Informatics},
  volume  = {22},
  number  = {4},
  pages   = {3319--3329},
  year    = {2026},
  doi     = {10.1109/TII.2025.3648713}
}
```

## License

This project is released under the MIT License. Portions adapted from earlier MIT-licensed federated learning example code retain their original attribution in `LICENSE`.
