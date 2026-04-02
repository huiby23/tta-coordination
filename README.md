# Cross-Environment Cooperation Enables Zero-shot Multi-agent Coordination
Repository with environment and training scripts for paper *Cross-Environment Cooperation Enables Zero-shot Multi-agent Coordination* (Jha et. al, 2025)

This repository is now the merged standalone codebase:
- CEC's training and evaluation pipeline lives in `baselines/CEC/`.
- The local `jaxmarl/` package includes the environment runtime, including `overcooked`, `overcooked_v2`, and `ToyCoop`.

Use `crossEnvCooperation/` as the canonical project root. The sibling `JaxMARL/` checkout is no longer required for running CEC experiments.
The original external snapshot is archived at `_archive/JaxMARL_snapshot/` only for reference and is ignored by git.

## Installation

```bash
pip install -e .
```

## Usage

All merged experiment entrypoints are in `baselines/CEC/`.
Customize `baselines/CEC/config/ippo_final.yaml` or start from `baselines/CEC/config/ippo_overcooked_v2.yaml`.

```bash
python baselines/CEC/ippo_general.py
```

For Overcooked V2 experiments:

```bash
python baselines/CEC/ippo_general.py --config-name ippo_overcooked_v2
```

Main merged experiment scripts:

```bash
python baselines/CEC/ippo_general.py
python baselines/CEC/test_general.py
python baselines/CEC/fcp_general.py
python baselines/CEC/e3t.py
python baselines/CEC/test_e3t.py
python baselines/CEC/test_oracle.py
python baselines/CEC/cross_algo.py
```

## Environment Code

The Dual Destination, Overcooked, and Overcooked V2 environments can be found in the `jaxmarl/environments/` directory under the `ToyCoop`, `overcooked`, and `overcooked_v2` subdirectories respectively.
