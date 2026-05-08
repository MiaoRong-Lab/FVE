# Data Files

This directory stores public experiment arrays used by the analysis utilities.

Each algorithm directory is organized by problem name and usually contains:

- `initialization_pop/`: initial populations at each time step
- `front_solu/`: saved approximated Pareto front solutions
- `compromise_solu/`: saved compromise solutions
- `PF_picture/`: optional generated figure snapshots retained from the release data

The plotting scripts read these files directly and write regenerated figures to
`outputs/figures/`.
