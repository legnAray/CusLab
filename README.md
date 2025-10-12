# CusLab: Direct IsaacLab Workflow using CusRL

A robotics simulation framework for legged robots built on Isaac Lab & Cusrl, focusing on legged robot control using Deep Reinforcement Learning.

## 📋 Requirements

- Python 3.11
- Isaac Lab (see [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html))
- CUDA-capable GPU (recommended)


## 🛠️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/legnAray/CusLab.git
cd CusLab
```

### 2. Install Isaac Lab
Follow the official [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html).

### 3. Install CusLab
```bash
pip install -e .

# For development (optional)
pip install -e ".[dev]"
```

### 4. Setup pre-commit hooks (for development)
```bash
pre-commit install
```

## 🏃 Quick Start

### List Available Environments
```bash
python scripts/list_envs.py
```

### Training with CusRL
```bash
# Train a policy
python scripts/cusrl/train.py --task g1_base --run_name your_experiment --headless

# Play with trained model
python scripts/cusrl/play.py --task g1_base --run_name your_experiment

# Export trained model
python scripts/cusrl/export.py --task g1_base --run_name your_experiment
```

## References and Thanks

- [IsaacLab](https://github.com/isaac-sim/IsaacLab)
- [LeggedLab](https://github.com/Hellod035/LeggedLab)
- [CusRL](https://github.com/chengruiz/cusrl)

