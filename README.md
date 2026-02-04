# CusLab: Direct IsaacLab Workflow using CusRL

A robotics simulation framework for legged robots built on [IsaacLab](https://github.com/isaac-sim/IsaacLab) & [CusRL](https://github.com/chengruiz/cusrl), focusing on legged robot control using Deep Reinforcement Learning.

## 📋 Requirements

- Python 3.10
- CUDA-capable GPU (recommended)

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone --recurse-submodules https://github.com/legnAray/CusLab.git

# If already cloned, initialize submodules
git submodule update --init --recursive
```

### 2. Install Isaac Lab v2.1.0 (submodule)
```bash
cd third_party/IsaacLab
```
then follow the official [Isaac Lab v2.1.0 installation guide](https://isaac-sim.github.io/IsaacLab/release/2.1.0/source/setup/installation/pip_installation.html).

### 4. Install CusLab
```bash
pip install -e .

# Optional: Install development dependencies
pip install -e ".[dev]"
```
### 5. Setup Pre-commit Hooks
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
python scripts/cusrl_cli/train.py --task b2_base --run_name your_experiment --headless

# Play with a trained model
python scripts/cusrl_cli/play.py --task b2_base --num_envs 1 --load_run path/to/your_experiment --controller joystick
```

## 🚀 Export and Deployment
### Export the Policy

To export a trained model, run:

```bash
python scripts/cusrl_cli/export.py --task b2_base --load_run path/to/your_experiment
```
Upon completion, a folder containing actor.onnx and actor.yml will be generated in the exported/ directory.

### Configuration for StepIt

To prepare for deployment, please follow the requirements of [StepIt](https://github.com/chengruiz/stepit) by modifying and adding necessary configuration files. Below is a standard example:

policy.yml
```yaml
control_freq: 50
actuator:
  type: position
  Kp: 30.0
  Kd: 0.5
  scale: [1,1,1,1,1,1,1,1,1,1,1,1]
  bias:  [0,0,0,0,0,0,0,0,0,0,0,0]
action_mean: [0.0, 0.7, -1.5, 0.0, 0.7, -1.5, 0.0, 0.7, -1.5, 0.0, 0.7, -1.5]
module:
  - cmd_vel
  - action_history
  - actor
```
actor.yml
```yaml
input_field:
  observation:
    - { name: ang_vel,    size: 3  }
    - { name: gravity,    size: 3  }
    - { name: cmd_vel,    size: 3  }
    - { name: joint_pos,  size: 12 }
    - { name: joint_vel,  size: 12 }
    - { name: action_p1,  size: 12 }
output_field:
  - { name: action, size: 12 }
```
cmd_vel.yml
```yaml
velocity_scale_factor: [1.5, 0.5, 1.5]
velocity_turbo_factor: [0.0, 0.0, 0.0]
velocity_deadzone: 0.1
```
Once configured, you can perform Sim2Sim or Sim2Real verification using [StepIt Sim](https://github.com/legnAray/stepit_sim) and [StepIt](https://github.com/chengruiz/stepit).

## 🤝 Acknowledgements

The project uses some code from the following open-source code repositories:

- [IsaacLab](https://github.com/isaac-sim/IsaacLab)
- [LeggedLab](https://github.com/Hellod035/LeggedLab)
- [CusRL](https://github.com/chengruiz/cusrl)
- [BeyondMimic Motion Tracking Code](https://github.com/HybridRobotics/whole_body_tracking)
- [robot_lab](https://github.com/fan-ziqi/robot_lab)

